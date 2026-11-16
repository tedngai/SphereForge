"""Tests for Stage 7: Occlusion Recovery & Refinement.

Tests cover:
1. Novel camera placement (correct count, correct viewing direction)
2. Hole detection on known alpha map
3. Gap classification on synthetic depth with intentional holes
4. LPIPS filtering threshold (high difference → filtered out)
5. ShareGS homogenization geometry (new Gaussians placed in gaps)
6. Iterative convergence (holes decrease each round)

Heavy model inference is mocked.
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch


# ===================================================================
# T7.1 — Novel camera placement
# ===================================================================


class TestNovelCameras:
    """Tests for generate_novel_cameras (T7.1)."""

    def test_correct_count_default(self) -> None:
        """Default 12 directions × 3 distances = 36 cameras."""
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_novel_cameras

        centre = np.array([0.0, 0.0, 0.0])
        cameras = generate_novel_cameras(centre, scene_radius=1.0)
        assert len(cameras) == 36

    def test_correct_count_custom(self) -> None:
        """Custom n_directions × n_distances."""
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_novel_cameras

        centre = np.array([0.0, 0.0, 0.0])
        cameras = generate_novel_cameras(centre, scene_radius=1.0, n_directions=8, n_distances=2)
        assert len(cameras) == 16  # 8 × 2

    def test_viewmat_shape(self) -> None:
        """Each camera dict has a 4×4 viewmat."""
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_novel_cameras

        centre = np.array([1.0, 2.0, 3.0])
        cameras = generate_novel_cameras(centre, scene_radius=2.0, n_directions=4, n_distances=1)
        for cam in cameras:
            assert cam["viewmat"].shape == (4, 4)

    def test_cameras_look_at_centre(self) -> None:
        """Camera forward direction should point towards scene centre."""
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_novel_cameras

        centre = np.array([0.0, 0.0, 0.0])
        cameras = generate_novel_cameras(centre, scene_radius=5.0, n_directions=6, n_distances=1)

        for cam in cameras:
            viewmat = cam["viewmat"]
            # The third row of the viewmat is -forward (OpenGL convention)
            neg_forward = viewmat[2, :3]
            # The camera position can be recovered: t = -R^T * t_vec
            R = viewmat[:3, :3]
            t = viewmat[:3, 3]
            cam_pos = -R.T @ t

            # Forward = centre - position
            expected_forward = centre - cam_pos
            expected_forward = expected_forward / (np.linalg.norm(expected_forward) + 1e-12)

            # neg_forward should be opposite to expected_forward
            cos_angle = np.dot(-neg_forward, expected_forward)
            assert cos_angle > 0.99, f"Camera doesn't look at centre: cos={cos_angle:.4f}"

    def test_fov_and_resolution(self) -> None:
        """Each camera has fov=90, height=1024, width=1024."""
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_novel_cameras

        cameras = generate_novel_cameras(np.zeros(3), 1.0, n_directions=3, n_distances=1)
        for cam in cameras:
            assert cam["fov"] == 90.0
            assert cam["height"] == 1024
            assert cam["width"] == 1024

    def test_extra_views_appended(self) -> None:
        """Extra views are appended to the generated cameras."""
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_novel_cameras

        extra = [{"viewmat": np.eye(4, dtype=np.float32), "fov": 60.0, "height": 512, "width": 512}]
        cameras = generate_novel_cameras(np.zeros(3), 1.0, n_directions=2, n_distances=1, extra_views=extra)
        assert len(cameras) == 3  # 2 + 1 extra

    def test_distances_scale_with_radius(self) -> None:
        """Cameras should be at 0.5x, 1.0x, 1.5x scene_radius from centre."""
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_novel_cameras

        centre = np.array([0.0, 0.0, 0.0])
        radius = 3.0
        cameras = generate_novel_cameras(centre, scene_radius=radius, n_directions=1, n_distances=3)

        distances = []
        for cam in cameras:
            viewmat = cam["viewmat"]
            R = viewmat[:3, :3]
            t = viewmat[:3, 3]
            cam_pos = -R.T @ t
            dist = np.linalg.norm(cam_pos - centre)
            distances.append(dist)

        distances = sorted(distances)
        expected = sorted([0.5 * radius, 1.0 * radius, 1.5 * radius])
        for d, e in zip(distances, expected):
            assert abs(d - e) < 0.1, f"Distance {d:.3f} not close to expected {e:.3f}"


# ===================================================================
# T7.2 — Hole detection
# ===================================================================


class TestHoleDetection:
    """Tests for detect_holes and compute_hole_coverage (T7.2)."""

    def test_all_solid_no_holes(self) -> None:
        """Alpha map of all 1.0 should have no holes."""
        from sphereforge.stages.stage07_occlusion.hole_detection import (
            compute_hole_coverage,
            detect_holes,
        )

        alpha = np.ones((64, 64), dtype=np.float32)
        mask = detect_holes(alpha, threshold=0.5)
        assert mask.shape == (64, 64)
        assert not np.any(mask)
        assert compute_hole_coverage(mask) == 0.0

    def test_all_holes(self) -> None:
        """Alpha map of all 0.0 should be entirely holes."""
        from sphereforge.stages.stage07_occlusion.hole_detection import (
            compute_hole_coverage,
            detect_holes,
        )

        alpha = np.zeros((32, 48), dtype=np.float32)
        mask = detect_holes(alpha, threshold=0.5)
        assert np.all(mask)
        assert compute_hole_coverage(mask) == 1.0

    def test_partial_holes(self) -> None:
        """Known partial coverage."""
        from sphereforge.stages.stage07_occlusion.hole_detection import (
            compute_hole_coverage,
            detect_holes,
        )

        alpha = np.ones((10, 10), dtype=np.float32)
        alpha[:5, :] = 0.0  # top half is holes
        mask = detect_holes(alpha, threshold=0.5)
        assert mask.shape == (10, 10)
        assert np.all(mask[:5, :])
        assert not np.any(mask[5:, :])
        assert abs(compute_hole_coverage(mask) - 0.5) < 1e-6

    def test_threshold_boundary(self) -> None:
        """Pixels exactly at threshold are NOT holes (< threshold)."""
        from sphereforge.stages.stage07_occlusion.hole_detection import detect_holes

        alpha = np.full((4, 4), 0.5, dtype=np.float32)
        mask = detect_holes(alpha, threshold=0.5)
        assert not np.any(mask)  # 0.5 is NOT < 0.5

    def test_3d_alpha_input(self) -> None:
        """Accepts (H, W, 1) alpha input."""
        from sphereforge.stages.stage07_occlusion.hole_detection import detect_holes

        alpha = np.zeros((8, 8, 1), dtype=np.float32)
        mask = detect_holes(alpha)
        assert mask.shape == (8, 8)
        assert np.all(mask)


# ===================================================================
# T7.3 — Gap classification
# ===================================================================


class TestGapClassification:
    """Tests for classify_gaps (T7.3)."""

    def test_no_holes_returns_zeros(self) -> None:
        """No holes → all zeros classification."""
        from sphereforge.stages.stage07_occlusion.gap_classification import (
            NOT_HOLE,
            classify_gaps,
        )

        hole_mask = np.zeros((32, 32), dtype=bool)
        depth = np.random.rand(32, 32).astype(np.float32) + 1.0
        result = classify_gaps(hole_mask, depth)
        assert np.all(result == NOT_HOLE)

    def test_edge_holes_classified_as_boundary(self) -> None:
        """Holes at the image edge should be AT_BOUNDARY (2)."""
        from sphereforge.stages.stage07_occlusion.gap_classification import (
            AT_BOUNDARY,
            classify_gaps,
        )

        hole_mask = np.zeros((32, 32), dtype=bool)
        hole_mask[0, :] = True  # top row is a hole
        depth = np.ones((32, 32), dtype=np.float32)  # uniform depth
        result = classify_gaps(hole_mask, depth)
        assert np.all(result[0, :] == AT_BOUNDARY)

    def test_interior_holes_classified(self) -> None:
        """Interior holes surrounded by valid pixels → MISSING_GEOMETRY (3)."""
        from sphereforge.stages.stage07_occlusion.gap_classification import (
            MISSING_GEOMETRY,
            classify_gaps,
        )

        hole_mask = np.zeros((64, 64), dtype=bool)
        hole_mask[28:36, 28:36] = True  # square hole in the centre
        depth = np.ones((64, 64), dtype=np.float32)
        result = classify_gaps(hole_mask, depth)
        # The interior of the hole should be classified as missing_geometry
        assert np.all(result[30:34, 30:34] == MISSING_GEOMETRY)

    def test_depth_discontinuity_classification(self) -> None:
        """Holes at depth discontinuities should be BEHIND_FOREGROUND (1)."""
        from sphereforge.stages.stage07_occlusion.gap_classification import (
            BEHIND_FOREGROUND,
            classify_gaps,
        )

        H, W = 64, 64
        hole_mask = np.zeros((H, W), dtype=bool)
        # Place holes right at a depth jump (but not at image edge)
        hole_mask[28:35, 10:54] = True

        # Create a sharp depth discontinuity
        depth = np.ones((H, W), dtype=np.float32)
        depth[:30, :] = 1.0
        depth[30:, :] = 10.0  # big jump at row 30

        result = classify_gaps(hole_mask, depth)
        # At least some of the hole pixels near the discontinuity should be behind_foreground
        assert np.any(result[28:35, 10:54] == BEHIND_FOREGROUND)

    def test_output_shape_and_dtype(self) -> None:
        """Output should be (H, W) int32."""
        from sphereforge.stages.stage07_occlusion.gap_classification import classify_gaps

        H, W = 16, 24
        hole_mask = np.zeros((H, W), dtype=bool)
        depth = np.random.rand(H, W).astype(np.float32)
        result = classify_gaps(hole_mask, depth)
        assert result.shape == (H, W)
        assert result.dtype == np.int32


# ===================================================================
# T7.8 — LPIPS filtering
# ===================================================================


class TestLpipsFilter:
    """Tests for filter_hallucinations (T7.8)."""

    def test_identical_images_no_hallucination(self) -> None:
        """Identical images should have no flagged pixels."""
        from sphereforge.stages.stage07_occlusion.lpips_filter import filter_hallucinations

        img = np.random.rand(64, 64, 3).astype(np.float32)
        mask = filter_hallucinations(img, img, threshold=0.4, window_size=32, stride=32)
        assert not np.any(mask)

    def test_very_different_images_flagged(self) -> None:
        """Images that are completely different should be flagged."""
        from sphereforge.stages.stage07_occlusion.lpips_filter import filter_hallucinations

        original = np.zeros((64, 64, 3), dtype=np.float32)
        inpainted = np.ones((64, 64, 3), dtype=np.float32)  # maximally different
        mask = filter_hallucinations(original, inpainted, threshold=0.4, window_size=32, stride=32)
        # Most/all windows should be flagged
        assert np.mean(mask) > 0.5

    def test_output_shape(self) -> None:
        """Output mask has same (H, W) shape as input."""
        from sphereforge.stages.stage07_occlusion.lpips_filter import filter_hallucinations

        H, W = 48, 64
        img1 = np.random.rand(H, W, 3).astype(np.float32)
        img2 = np.random.rand(H, W, 3).astype(np.float32)
        mask = filter_hallucinations(img1, img2, threshold=0.4, window_size=32, stride=32)
        assert mask.shape == (H, W)

    def test_partial_difference(self) -> None:
        """Partially different images: only the different region is flagged."""
        from sphereforge.stages.stage07_occlusion.lpips_filter import filter_hallucinations

        H, W = 64, 64
        original = np.zeros((H, W, 3), dtype=np.float32)
        inpainted = original.copy()
        # Make the top half very different
        inpainted[:32, :, :] = 1.0

        mask = filter_hallucinations(original, inpainted, threshold=0.4, window_size=32, stride=16)
        # Top half should be flagged, bottom half should not
        assert np.mean(mask[:32, :]) > np.mean(mask[32:, :])


# ===================================================================
# T7.4 — ShareGS homogenization
# ===================================================================


class TestShareGSHomogenize:
    """Tests for homogenize_gaussians (T7.4)."""

    def _make_gaussians(self, n: int = 20) -> dict:
        """Create a small synthetic Gaussian dict for testing."""
        rng = np.random.default_rng(42)
        return {
            "positions": rng.normal(0, 1, (n, 3)).astype(np.float32),
            "colors": rng.uniform(0, 1, (n, 3)).astype(np.float32),
            "opacities": np.ones(n, dtype=np.float32) * 0.9,
            "scales": np.full((n, 3), -2.0, dtype=np.float32),  # log-scale
            "rotations": np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
        }

    def _make_camera(self, cam_pos: np.ndarray = None) -> tuple[np.ndarray, dict]:
        """Build a simple viewmat + intrinsics for a camera at (0,0,5) looking at origin."""
        if cam_pos is None:
            cam_pos = np.array([0.0, 0.0, 5.0])

        forward = np.array([0.0, 0.0, -1.0])
        right = np.array([1.0, 0.0, 0.0])
        up = np.array([0.0, 1.0, 0.0])

        viewmat = np.eye(4, dtype=np.float32)
        viewmat[0, :3] = right
        viewmat[1, :3] = up
        viewmat[2, :3] = -forward
        viewmat[0, 3] = -np.dot(right, cam_pos)
        viewmat[1, 3] = -np.dot(up, cam_pos)
        viewmat[2, 3] = np.dot(forward, cam_pos)

        intrinsics = {
            "fx": 500.0,
            "fy": 500.0,
            "cx": 256.0,
            "cy": 256.0,
            "height": 512,
            "width": 512,
        }
        return viewmat, intrinsics

    def test_new_gaussians_added(self) -> None:
        """Homogenization should add new Gaussians when holes exist."""
        from sphereforge.stages.stage07_occlusion.sharegs_homogenize import homogenize_gaussians

        gaussians = self._make_gaussians(50)
        viewmat, intrinsics = self._make_camera()

        # Create holes in the centre of the image
        hole_mask = np.zeros((512, 512), dtype=bool)
        hole_mask[240:280, 240:280] = True

        n_before = gaussians["positions"].shape[0]
        result = homogenize_gaussians(gaussians, hole_mask, viewmat, intrinsics)
        n_after = result["positions"].shape[0]

        assert n_after > n_before, "Homogenization should add new Gaussians"

    def test_no_holes_no_change(self) -> None:
        """No holes → gaussians unchanged."""
        from sphereforge.stages.stage07_occlusion.sharegs_homogenize import homogenize_gaussians

        gaussians = self._make_gaussians(30)
        viewmat, intrinsics = self._make_camera()
        hole_mask = np.zeros((512, 512), dtype=bool)

        result = homogenize_gaussians(gaussians, hole_mask, viewmat, intrinsics)
        assert result["positions"].shape[0] == 30

    def test_output_keys_preserved(self) -> None:
        """Output dict should have the same keys as input."""
        from sphereforge.stages.stage07_occlusion.sharegs_homogenize import homogenize_gaussians

        gaussians = self._make_gaussians(50)
        viewmat, intrinsics = self._make_camera()
        hole_mask = np.zeros((512, 512), dtype=bool)
        hole_mask[200:300, 200:300] = True

        result = homogenize_gaussians(gaussians, hole_mask, viewmat, intrinsics)
        for key in gaussians:
            assert key in result, f"Missing key: {key}"

    def test_respects_max_new_gaussians(self) -> None:
        """Homogenization should honor an explicit per-call growth cap."""
        from sphereforge.stages.stage07_occlusion.sharegs_homogenize import homogenize_gaussians

        gaussians = self._make_gaussians(50)
        viewmat, intrinsics = self._make_camera(np.array([0.0, 0.0, -5.0]))
        hole_mask = np.zeros((512, 512), dtype=bool)
        hole_mask[160:352, 160:352] = True

        result = homogenize_gaussians(
            gaussians,
            hole_mask,
            viewmat,
            intrinsics,
            max_new_gaussians=7,
        )
        assert result["positions"].shape[0] - gaussians["positions"].shape[0] <= 7


# ===================================================================
# T7.9 — Softmax depth loss
# ===================================================================


class TestSoftmaxDepthLoss:
    """Tests for softmax_depth_loss (T7.9)."""

    def test_output_is_scalar(self) -> None:
        """Loss should be a scalar tensor."""
        from sphereforge.stages.stage07_occlusion.softmax_depth import softmax_depth_loss

        rendered = torch.rand(32, 32) + 0.5
        prior = torch.rand(32, 32) + 0.5
        loss = softmax_depth_loss(rendered, prior)
        assert loss.dim() == 0

    def test_identical_depths_low_loss(self) -> None:
        """Identical depth maps should have near-zero loss (after alignment)."""
        from sphereforge.stages.stage07_occlusion.softmax_depth import softmax_depth_loss

        depth = torch.rand(32, 32) + 0.5
        loss = softmax_depth_loss(depth, depth.clone(), temperature=0.1)
        assert loss.item() < 0.01, f"Expected low loss for identical depths, got {loss.item()}"

    def test_requires_grad(self) -> None:
        """Loss should be differentiable w.r.t. rendered_depth."""
        from sphereforge.stages.stage07_occlusion.softmax_depth import softmax_depth_loss

        rendered = (torch.rand(16, 16) + 0.5).detach().requires_grad_(True)
        prior = torch.rand(16, 16) + 0.5
        loss = softmax_depth_loss(rendered, prior)
        loss.backward()
        assert rendered.grad is not None
        assert rendered.grad.shape == rendered.shape

    def test_invalid_depths_zero_loss(self) -> None:
        """All-invalid depth maps should return zero loss."""
        from sphereforge.stages.stage07_occlusion.softmax_depth import softmax_depth_loss

        rendered = torch.zeros(8, 8)  # all zero → invalid
        prior = torch.zeros(8, 8)
        loss = softmax_depth_loss(rendered, prior)
        assert loss.item() == 0.0


# ===================================================================
# T7.11 — Iterative fill
# ===================================================================


class TestIterativeFill:
    """Tests for fill_holes_iterative (T7.11)."""

    def _make_gaussians(self, n: int = 100) -> dict:
        """Create synthetic Gaussians spread around the origin."""
        rng = np.random.default_rng(42)
        positions = rng.normal(0, 0.5, (n, 3)).astype(np.float32)
        return {
            "positions": positions,
            "colors": rng.uniform(0, 1, (n, 3)).astype(np.float32),
            "opacities": np.ones(n, dtype=np.float32) * 0.9,
            "scales": np.full((n, 3), -2.0, dtype=np.float32),
            "rotations": np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
        }

    def _make_cameras(self, n: int = 3) -> list[dict]:
        """Create a few novel cameras."""
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_novel_cameras

        centre = np.array([0.0, 0.0, 0.0])
        return generate_novel_cameras(centre, scene_radius=2.0, n_directions=n, n_distances=1)

    def test_holes_decrease_each_round(self) -> None:
        """After each round, hole coverage should not increase."""
        from sphereforge.stages.stage07_occlusion.iterative_fill import fill_holes_iterative
        from sphereforge.stages.stage07_occlusion.hole_detection import detect_holes

        from sphereforge.config import Stage07Config

        config = Stage07Config(
            refine_backend="gsfix3d",
            refine_rounds=2,
            refine_hole_threshold=0.001,
            sharegs_enabled=True,
            sharegs_homogenization=True,
            sharegs_patch_reuse=False,
            sharegs_optimize_iters=0,  # disable blend for unit-test speed
        )

        gaussians = self._make_gaussians(200)
        cameras = self._make_cameras(3)
        colmap_model = {"cameras": {}, "images": {}}

        # Measure initial hole coverage
        initial_coverages = []
        for cam in cameras:
            from sphereforge.stages.stage07_occlusion.iterative_fill import _approximate_alpha_render
            alpha = _approximate_alpha_render(gaussians, cam)
            mask = detect_holes(alpha, threshold=0.5)
            initial_coverages.append(np.mean(mask))
        avg_initial = np.mean(initial_coverages)

        result = fill_holes_iterative(gaussians, config, cameras, colmap_model)

        # Measure final hole coverage
        final_coverages = []
        for cam in cameras:
            from sphereforge.stages.stage07_occlusion.iterative_fill import _approximate_alpha_render
            alpha = _approximate_alpha_render(result, cam)
            mask = detect_holes(alpha, threshold=0.5)
            final_coverages.append(np.mean(mask))
        avg_final = np.mean(final_coverages)

        # After adding Gaussians, coverage should not be worse
        # (it may stay the same if the Gaussians project to the same pixels)
        assert avg_final <= avg_initial + 0.05, (
            f"Hole coverage should not increase: initial={avg_initial:.4f}, final={avg_final:.4f}"
        )

    def test_output_has_more_gaussians(self) -> None:
        """After filling, the Gaussian count should increase (or stay same)."""
        from sphereforge.stages.stage07_occlusion.iterative_fill import fill_holes_iterative
        from sphereforge.config import Stage07Config

        config = Stage07Config(
            refine_backend="gsfix3d",
            refine_rounds=1,
            refine_hole_threshold=0.001,
            sharegs_enabled=True,
            sharegs_homogenization=True,
            sharegs_patch_reuse=False,
            sharegs_optimize_iters=0,  # disable blend for unit-test speed
        )

        gaussians = self._make_gaussians(50)
        cameras = self._make_cameras(2)
        colmap_model = {"cameras": {}, "images": {}}

        n_before = gaussians["positions"].shape[0]
        result = fill_holes_iterative(gaussians, config, cameras, colmap_model)
        n_after = result["positions"].shape[0]

        assert n_after >= n_before

    def test_approximate_alpha_render_activates_raw_logits(self) -> None:
        """Stage 7 coverage checks should treat raw logit opacities as visible."""
        from sphereforge.stages.stage07_occlusion.iterative_fill import _approximate_alpha_render

        gaussians = {
            "positions": np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
            "colors": np.array([[1.0, 1.0, 1.0]], dtype=np.float32),
            "opacities": np.array([-2.0], dtype=np.float32),
            "scales": np.array([[-2.0, -2.0, -2.0]], dtype=np.float32),
            "rotations": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        }
        cam = {"viewmat": np.eye(4, dtype=np.float32), "fov": 90.0, "height": 32, "width": 32}

        alpha = _approximate_alpha_render(gaussians, cam)
        assert alpha.max() > 0.1

    def test_gsdiff_strict_backend_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Strict GS-Diff mode should fail fast when the backend is unavailable."""
        from sphereforge.config import Stage07Config
        from sphereforge.stages.stage07_occlusion.iterative_fill import _apply_gsdiff_fill

        def _raise_backend_error(**_kwargs):
            raise ImportError("transformers missing")

        monkeypatch.setattr(
            "sphereforge.stages.stage07_occlusion.inpainting.create_inpainter",
            _raise_backend_error,
        )

        with pytest.raises(RuntimeError, match="backend unavailable"):
            _apply_gsdiff_fill(
                gaussians=self._make_gaussians(10),
                config=Stage07Config(gsdiff_strict_backend=True),
                novel_cameras=[{"viewmat": np.eye(4, dtype=np.float32), "fov": 90.0, "height": 16, "width": 16}],
                per_cam_masks=[np.ones((16, 16), dtype=bool)],
                round_idx=0,
            )

    def test_approximate_alpha_render_uses_scale_footprint(self) -> None:
        """Large Gaussian scales should cover more than one projected pixel."""
        from sphereforge.stages.stage07_occlusion.iterative_fill import _approximate_alpha_render

        gaussians = {
            "positions": np.array([[0.0, 0.0, 4.0]], dtype=np.float32),
            "colors": np.array([[1.0, 1.0, 1.0]], dtype=np.float32),
            "opacities": np.array([2.0], dtype=np.float32),
            "scales": np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            "rotations": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        }
        cam = {"viewmat": np.eye(4, dtype=np.float32), "fov": 90.0, "height": 32, "width": 32}

        alpha = _approximate_alpha_render(gaussians, cam)
        assert int((alpha > 0).sum()) > 1

    def test_allocate_camera_budget_tracks_hole_severity(self) -> None:
        """Cameras with more holes should receive a larger share of the budget."""
        from sphereforge.stages.stage07_occlusion.iterative_fill import _allocate_camera_budget

        large = _allocate_camera_budget(remaining_budget=100, camera_holes=80, remaining_holes=100)
        small = _allocate_camera_budget(remaining_budget=100, camera_holes=20, remaining_holes=100)

        assert large > small
        assert large == 80
        assert small == 20

    def test_allocate_camera_budget_minimum_one_when_active(self) -> None:
        """Nonzero hole counts still get a minimal budget share."""
        from sphereforge.stages.stage07_occlusion.iterative_fill import _allocate_camera_budget

        assert _allocate_camera_budget(remaining_budget=5, camera_holes=1, remaining_holes=100) == 1


# ===================================================================
# T7.7 — EscherNet stub
# ===================================================================


class TestEscherNet:
    """Tests for EscherNetWrapper (T7.7)."""

    def test_inpaint_raises_not_implemented(self) -> None:
        """Inpainting should raise ImportError or NotImplementedError without proper setup."""
        from sphereforge.stages.stage07_occlusion.eschernet import EscherNetWrapper

        wrapper = EscherNetWrapper()
        with pytest.raises((NotImplementedError, ImportError), match="EscherNet"):
            wrapper.inpaint_holes(
                rendered_image=np.zeros((64, 64, 3), dtype=np.float32),
                hole_mask=np.zeros((64, 64), dtype=bool),
                reference_images=[np.zeros((64, 64, 3), dtype=np.float32)],
            )


# ===================================================================
# T7.7 — Flux inpainting backends
# ===================================================================


class TestFluxInpainters:
    """Tests for Flux2KleinInpainter and FluxFillInpainter."""

    def test_flux2_klein_factory(self) -> None:
        """create_inpainter('flux2_klein') should return Flux2KleinInpainter."""
        from sphereforge.stages.stage07_occlusion.inpainting import (
            Flux2KleinInpainter,
            create_inpainter,
        )

        inpainter = create_inpainter("flux2_klein")
        assert isinstance(inpainter, Flux2KleinInpainter)

    def test_flux_fill_factory(self) -> None:
        """create_inpainter('flux_fill') should return FluxFillInpainter."""
        from sphereforge.stages.stage07_occlusion.inpainting import (
            FluxFillInpainter,
            create_inpainter,
        )

        inpainter = create_inpainter("flux_fill")
        assert isinstance(inpainter, FluxFillInpainter)

    def test_unknown_backend_raises(self) -> None:
        """Unknown backend name should raise ValueError."""
        from sphereforge.stages.stage07_occlusion.inpainting import create_inpainter

        with pytest.raises(ValueError, match="Unknown inpainting backend"):
            create_inpainter("nonexistent_model")


# ===================================================================
# T7.12 — OmniRoam stub
# ===================================================================


class TestOmniRoam:
    """Tests for omniroam_fill (T7.12)."""

    def test_raises_not_implemented(self) -> None:
        """OmniRoam should raise NotImplementedError."""
        from sphereforge.stages.stage07_occlusion.omniroam import omniroam_fill

        with pytest.raises(NotImplementedError, match="Adobe Research License"):
            omniroam_fill({}, object(), {})


# ===================================================================
# T7.5 — ShareGS patch reuse
# ===================================================================


class TestShareGSReuse:
    """Tests for reuse_patches (T7.5)."""

    def test_no_holes_no_change(self) -> None:
        """No holes → Gaussians unchanged."""
        from sphereforge.stages.stage07_occlusion.sharegs_reuse import reuse_patches

        gaussians = {
            "positions": np.random.randn(20, 3).astype(np.float32),
            "colors": np.random.rand(20, 3).astype(np.float32),
            "opacities": np.ones(20, dtype=np.float32) * 0.8,
            "scales": np.full((20, 3), -2.0, dtype=np.float32),
            "rotations": np.tile([1, 0, 0, 0], (20, 1)).astype(np.float32),
        }
        hole_mask = np.zeros((64, 64), dtype=bool)
        target_view = {"viewmat": np.eye(4, dtype=np.float32), "fov": 90.0, "height": 64, "width": 64}

        result = reuse_patches(gaussians, hole_mask, target_view, [], {})
        assert result["positions"].shape[0] == 20

    def test_patches_added_with_source_views(self) -> None:
        """Patches should be reused from source views when holes exist."""
        from sphereforge.stages.stage07_occlusion.sharegs_reuse import reuse_patches

        rng = np.random.default_rng(42)
        gaussians = {
            "positions": rng.normal(0, 0.5, (50, 3)).astype(np.float32),
            "colors": rng.uniform(0, 1, (50, 3)).astype(np.float32),
            "opacities": np.ones(50, dtype=np.float32) * 0.9,
            "scales": np.full((50, 3), -2.0, dtype=np.float32),
            "rotations": np.tile([1, 0, 0, 0], (50, 1)).astype(np.float32),
        }

        hole_mask = np.zeros((128, 128), dtype=bool)
        hole_mask[40:80, 40:80] = True

        # Create a simple source view camera looking at the origin
        viewmat = np.eye(4, dtype=np.float32)
        viewmat[2, 3] = 5.0  # camera at z=5 looking toward origin

        source_views = [
            {"viewmat": viewmat, "fov": 90.0, "height": 128, "width": 128},
        ]
        target_view = {"viewmat": viewmat, "fov": 90.0, "height": 128, "width": 128}

        result = reuse_patches(
            gaussians,
            hole_mask,
            target_view,
            source_views,
            {"cameras": {}, "images": {}},
        )
        n_after = result["positions"].shape[0]
        assert n_after > 50, "Patch reuse should add Gaussians"

    def test_patch_reuse_respects_budget(self) -> None:
        """Patch reuse should cap growth per call."""
        from sphereforge.stages.stage07_occlusion.sharegs_reuse import reuse_patches

        rng = np.random.default_rng(0)
        gaussians = {
            "positions": rng.normal(0, 0.5, (80, 3)).astype(np.float32),
            "colors": rng.uniform(0, 1, (80, 3)).astype(np.float32),
            "opacities": np.zeros(80, dtype=np.float32),
            "scales": np.full((80, 3), -2.0, dtype=np.float32),
            "rotations": np.tile([1, 0, 0, 0], (80, 1)).astype(np.float32),
        }
        hole_mask = np.ones((256, 256), dtype=bool)
        source_views = [
            {"viewmat": np.eye(4, dtype=np.float32), "fov": 90.0, "height": 256, "width": 256},
            {"viewmat": np.eye(4, dtype=np.float32), "fov": 90.0, "height": 256, "width": 256},
        ]
        target_view = {"viewmat": np.eye(4, dtype=np.float32), "fov": 90.0, "height": 256, "width": 256}

        result = reuse_patches(
            gaussians,
            hole_mask,
            target_view,
            source_views,
            {"cameras": {}, "images": {}},
            max_new_gaussians=7,
        )
        assert result["positions"].shape[0] - gaussians["positions"].shape[0] <= 7

    def test_patch_reuse_places_gaussians_into_target_holes(self) -> None:
        """Patch reuse should place clones according to the target hole geometry."""
        from sphereforge.stages.stage07_occlusion.sharegs_reuse import reuse_patches

        gaussians = {
            "positions": np.array([[0.0, 0.0, 5.0]], dtype=np.float32),
            "colors": np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
            "opacities": np.array([2.0], dtype=np.float32),
            "scales": np.array([[-2.0, -2.0, -2.0]], dtype=np.float32),
            "rotations": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        }
        hole_mask = np.zeros((128, 128), dtype=bool)
        hole_mask[64, 96] = True
        target_view = {"viewmat": np.eye(4, dtype=np.float32), "fov": 90.0, "height": 128, "width": 128}
        source_views = [target_view]

        result = reuse_patches(
            gaussians,
            hole_mask,
            target_view,
            source_views,
            {"cameras": {}, "images": {}},
            max_new_gaussians=1,
        )

        new_pos = result["positions"][-1]
        assert not np.allclose(new_pos, gaussians["positions"][0])
        assert new_pos[0] > 0.0

    def test_novel_cameras_project_visible_points(self) -> None:
        """Novel-camera view matrices should still produce visible depth for Stage 7 projection."""
        from sphereforge.stages.stage07_occlusion.iterative_fill import _approximate_alpha_render
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_novel_cameras

        gaussians = {
            "positions": np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            "colors": np.array([[1.0, 1.0, 1.0]], dtype=np.float32),
            "opacities": np.array([2.0], dtype=np.float32),
            "scales": np.array([[-2.0, -2.0, -2.0]], dtype=np.float32),
            "rotations": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        }

        cams = generate_novel_cameras(np.zeros(3, dtype=np.float32), scene_radius=2.0, n_directions=4, n_distances=1)
        nonzero = []
        for cam in cams:
            alpha = _approximate_alpha_render(gaussians, cam)
            nonzero.append(float(alpha.max()))

        assert any(value > 0.0 for value in nonzero)


# ===================================================================
# T7.10 — Distillation
# ===================================================================


class TestDistillation:
    """Tests for distill_inpaint (T7.10)."""

    def test_no_views_returns_unchanged(self) -> None:
        """No novel views → Gaussians returned unchanged."""
        from sphereforge.stages.stage07_occlusion.distillation import distill_inpaint

        gaussians = {
            "positions": np.random.randn(10, 3).astype(np.float32),
            "colors": np.random.rand(10, 3).astype(np.float32),
            "opacities": np.ones(10, dtype=np.float32),
            "scales": np.full((10, 3), -2.0, dtype=np.float32),
            "rotations": np.tile([1, 0, 0, 0], (10, 1)).astype(np.float32),
        }
        result = distill_inpaint(gaussians, [])
        assert result["positions"].shape[0] == 10


# ===================================================================
# T7.13 — Pipeline (smoke test)
# ===================================================================


class TestPipeline:
    """Smoke tests for run_stage07 (T7.13)."""

    def test_pipeline_config_resolve_cameras(self) -> None:
        """Camera layout resolver works for typical values."""
        from sphereforge.stages.stage07_occlusion.pipeline import _resolve_camera_layout

        assert _resolve_camera_layout(36) == (12, 3)
        assert _resolve_camera_layout(24) == (8, 3)  # 24 % 3 == 0, prefers 3 rings
        assert _resolve_camera_layout(16) == (8, 2)
        assert _resolve_camera_layout(7) == (7, 1)

    def test_scene_bounds(self) -> None:
        """Scene bounds computed from Gaussian positions."""
        from sphereforge.stages.stage07_occlusion.pipeline import _compute_scene_bounds

        gaussians = {
            "positions": np.array(
                [[1, 0, 0], [-1, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 3], [0, 0, -3]],
                dtype=np.float32,
            )
        }
        centre, radius = _compute_scene_bounds(gaussians)
        np.testing.assert_allclose(centre, [0, 0, 0], atol=0.1)
        assert radius > 0


# ===================================================================
# T7.15 — Blend fill
# ===================================================================


class TestBlendFill:
    """Tests for blend_fill (new lightweight optimization)."""

    def test_blend_smoothes_new_gaussians(self) -> None:
        """New Gaussians should move toward original neighbours."""
        from sphereforge.stages.stage07_occlusion.blend_fill import blend_fill

        rng = np.random.default_rng(42)
        n_orig = 50
        positions = rng.normal(0, 1.0, (n_orig, 3)).astype(np.float32)
        colors = rng.uniform(0, 1, (n_orig, 3)).astype(np.float32)
        opacities = np.ones(n_orig, dtype=np.float32) * 0.9
        scales = np.full((n_orig, 3), -2.0, dtype=np.float32)
        rotations = np.tile([1, 0, 0, 0], (n_orig, 1)).astype(np.float32)

        # Place newcomers far from originals so blending has a clear effect
        new_positions = positions[:5] + np.array([5.0, 0.0, 0.0], dtype=np.float32)
        new_colors = colors[:5]
        new_opacities = opacities[:5]
        new_scales = scales[:5]
        new_rotations = rotations[:5]

        gaussians = {
            "positions": np.concatenate([positions, new_positions], axis=0),
            "colors": np.concatenate([colors, new_colors], axis=0),
            "opacities": np.concatenate([opacities, new_opacities], axis=0),
            "scales": np.concatenate([scales, new_scales], axis=0),
            "rotations": np.concatenate([rotations, new_rotations], axis=0),
        }

        result = blend_fill(gaussians, original_count=n_orig, n_iterations=100)
        moved_positions = result["positions"][n_orig:]

        # After blending, newcomers should be closer to the original cluster
        original_centroid = positions.mean(axis=0)
        dist_before = np.linalg.norm(new_positions.mean(axis=0) - original_centroid)
        dist_after = np.linalg.norm(moved_positions.mean(axis=0) - original_centroid)
        assert dist_after < dist_before, (
            f"Blending should pull newcomers toward originals: "
            f"before={dist_before:.4f}, after={dist_after:.4f}"
        )

    def test_blend_preserves_count(self) -> None:
        """blend_fill should not add or remove Gaussians."""
        from sphereforge.stages.stage07_occlusion.blend_fill import blend_fill

        rng = np.random.default_rng(0)
        n = 30
        gaussians = {
            "positions": rng.normal(0, 0.5, (n, 3)).astype(np.float32),
            "colors": rng.uniform(0, 1, (n, 3)).astype(np.float32),
            "opacities": np.ones(n, dtype=np.float32) * 0.8,
            "scales": np.full((n, 3), -2.0, dtype=np.float32),
            "rotations": np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
        }

        result = blend_fill(gaussians, original_count=20, n_iterations=50)
        assert result["positions"].shape[0] == n
        assert result["colors"].shape[0] == n

    def test_blend_no_new_gaussians_returns_unchanged(self) -> None:
        """If original_count >= total, return unchanged."""
        from sphereforge.stages.stage07_occlusion.blend_fill import blend_fill

        rng = np.random.default_rng(1)
        n = 10
        gaussians = {
            "positions": rng.normal(0, 0.5, (n, 3)).astype(np.float32),
            "colors": rng.uniform(0, 1, (n, 3)).astype(np.float32),
            "opacities": np.ones(n, dtype=np.float32) * 0.8,
            "scales": np.full((n, 3), -2.0, dtype=np.float32),
            "rotations": np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
        }

        result = blend_fill(gaussians, original_count=n, n_iterations=50)
        np.testing.assert_array_equal(result["positions"], gaussians["positions"])


# ===================================================================
# T7.16 — Weighted budget allocation
# ===================================================================


class TestWeightedBudgetAllocation:
    """Tests for gap-aware budget allocation."""

    def test_weighted_budget_prioritises_missing_geometry(self) -> None:
        """Cameras with more missing_geometry holes should get larger budgets."""
        from sphereforge.stages.stage07_occlusion.iterative_fill import (
            _allocate_weighted_camera_budget,
        )

        high = _allocate_weighted_camera_budget(
            remaining_budget=100, camera_weighted_holes=800.0, remaining_weighted_holes=1000.0
        )
        low = _allocate_weighted_camera_budget(
            remaining_budget=100, camera_weighted_holes=200.0, remaining_weighted_holes=1000.0
        )
        assert high > low
        assert high == 80
        assert low == 20

    def test_weighted_budget_zero_holes(self) -> None:
        """Zero weighted holes get zero budget."""
        from sphereforge.stages.stage07_occlusion.iterative_fill import (
            _allocate_weighted_camera_budget,
        )

        assert (
            _allocate_weighted_camera_budget(
                remaining_budget=100, camera_weighted_holes=0.0, remaining_weighted_holes=1000.0
            )
            == 0
        )

    def test_compute_weighted_hole_count_weights(self) -> None:
        """Weighted count should reflect gap type priorities."""
        from sphereforge.stages.stage07_occlusion.gap_classification import MISSING_GEOMETRY
        from sphereforge.stages.stage07_occlusion.iterative_fill import _compute_weighted_hole_count

        hole_mask = np.zeros((32, 32), dtype=bool)
        hole_mask[10:20, 10:20] = True  # 100 missing_geometry pixels

        gap_classes = np.zeros((32, 32), dtype=np.int32)
        gap_classes[10:20, 10:20] = MISSING_GEOMETRY

        class FakeConfig:
            gap_missing_geo_weight = 2.0
            gap_behind_fg_weight = 1.0
            gap_boundary_weight = 0.0

        weighted = _compute_weighted_hole_count(hole_mask, gap_classes, FakeConfig())
        assert weighted == 100 * 2.0  # all missing_geometry at weight 2.0


class TestGsDiffCameraCap:
    """Diffusion inpainting must be bounded so Stage 7 cannot run unbounded."""

    def test_cap_defaults_to_a_finite_number(self) -> None:
        """The default limits how many cameras get a diffusion pass."""
        from sphereforge.config import Stage07Config

        config = Stage07Config()
        assert config.gsdiff_max_cameras > 0

    def test_cap_of_zero_means_unlimited(self) -> None:
        """0 is the documented escape hatch for no limit."""
        from sphereforge.config import Stage07Config

        assert Stage07Config(gsdiff_max_cameras=0).gsdiff_max_cameras == 0

    def test_negative_cap_is_rejected(self) -> None:
        """A negative cap is meaningless and must fail validation."""
        import pydantic
        import pytest

        from sphereforge.config import Stage07Config

        with pytest.raises(pydantic.ValidationError):
            Stage07Config(gsdiff_max_cameras=-1)


# ===================================================================
# Stage 7 must not damage the trained scene
# ===================================================================


def _trained_scene(n: int = 20) -> dict:
    rng = np.random.default_rng(0)
    return {
        "positions": rng.normal(size=(n, 3)).astype(np.float32),
        "colors": rng.normal(size=(n, 3)).astype(np.float32),
        "opacities": rng.uniform(0.05, 0.95, size=n).astype(np.float32),
        "scales": rng.uniform(0.01, 0.1, size=(n, 3)).astype(np.float32),
        "rotations": np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
    }


class TestStage7KeepsTrainedGaussians:
    """An input above ``max_gaussians`` is passed through, never truncated."""

    def test_no_gaussians_dropped_when_over_cap(self, tmp_path, monkeypatch) -> None:
        """30 trained Gaussians with max_gaussians=10 all reach refined.ply."""
        from sphereforge.common.io import read_ply, write_ply
        from sphereforge.config import Stage07Config
        from sphereforge.stages.stage07_occlusion import pipeline

        scene = _trained_scene(30)
        source = tmp_path / "optimized.ply"
        write_ply(source, **scene)

        seen: dict = {}

        def fake_fill(gaussians, config, novel_cameras, colmap_model):
            seen["n"] = gaussians["positions"].shape[0]
            return gaussians

        monkeypatch.setattr(pipeline, "fill_holes_iterative", fake_fill)
        monkeypatch.setattr(pipeline, "log_task_completion", lambda **_: None)

        config = Stage07Config(max_gaussians=10, training_view_guard=False)
        out = pipeline.run_stage07(
            config, source, tmp_path / "colmap", tmp_path / "depth", tmp_path / "refined"
        )

        assert seen["n"] == 30
        refined = read_ply(out)
        assert refined["positions"].shape[0] == 30
        np.testing.assert_allclose(refined["positions"], scene["positions"])


class TestDistillationFreezesTrainedGaussians:
    """GS-Diff distillation only updates Gaussians Stage 7 added."""

    @staticmethod
    def _fake_render(**kwargs):
        means, quats = kwargs["means"], kwargs["quats"]
        scales, opacities, colors = kwargs["scales"], kwargs["opacities"], kwargs["colors"]
        h, w = kwargs["image_height"], kwargs["image_width"]
        value = (colors[:, 0, :] * opacities[:, None]).mean(0) + 0.1 * (
            means.mean() + scales.mean() + quats.mean()
        )
        image = value[:, None, None].expand(3, h, w)
        return image, torch.zeros(h, w), torch.ones(h, w)

    def test_frozen_prefix_unchanged_and_tail_updated(self, monkeypatch) -> None:
        """The first 15 of 20 Gaussians keep their values; the last 5 move."""
        from sphereforge.stages.stage06_optimization import training_loop
        from sphereforge.stages.stage07_occlusion.distillation import run_gsplat_distillation

        monkeypatch.setattr(training_loop, "render_gaussians", self._fake_render)
        scene = _trained_scene(20)
        before = {k: v.copy() for k, v in scene.items()}
        view = {
            "viewmat": np.eye(4),
            "fov": 90.0,
            "height": 8,
            "width": 8,
            "target": np.full((8, 8, 3), 255, dtype=np.uint8),
            "valid_mask": np.ones((8, 8), dtype=bool),
        }
        out = run_gsplat_distillation(scene, view, iterations=5, trainable_from=15)

        for key in ("positions", "colors", "opacities", "scales", "rotations"):
            np.testing.assert_allclose(out[key][:15], before[key][:15], rtol=1e-5, atol=1e-6)
        assert not np.allclose(out["colors"][15:], before["colors"][15:])
        # Activated values round-trip: an opacity of 0.3 must not become sigmoid(0.3).
        assert np.all((out["opacities"] >= 0.0) & (out["opacities"] <= 1.0))

    def test_nothing_to_train_returns_input(self) -> None:
        """With every Gaussian frozen the call is a no-op."""
        from sphereforge.stages.stage07_occlusion.distillation import run_gsplat_distillation

        scene = _trained_scene(5)
        before = scene["positions"].copy()
        out = run_gsplat_distillation(scene, {"valid_mask": None}, iterations=5, trainable_from=5)
        np.testing.assert_array_equal(out["positions"], before)


class TestTrainingViewGuard:
    """Stage 7 additions visible from a training camera are dropped."""

    @staticmethod
    def _view_and_surface():
        K = np.array([[10.0, 0.0, 10.0], [0.0, 10.0, 10.0], [0.0, 0.0, 1.0]])
        view = {"viewmat": np.eye(4), "K": K, "width": 20, "height": 20}
        depth = np.full((20, 20), 5.0, dtype=np.float32)
        alpha = np.ones((20, 20), dtype=np.float32)
        alpha[:, 15:] = 0.0  # this strip saw nothing
        return view, (depth, alpha)

    def test_visibility_classification(self) -> None:
        """In front, on the wall or in empty pixels is visible; behind or off-frame is not."""
        from sphereforge.stages.stage07_occlusion.training_view_guard import visible_in_views

        view, surface = self._view_and_surface()
        positions = np.array(
            [
                [0.0, 0.0, 2.0],  # in front of the wall
                [0.0, 0.0, 5.0],  # on the wall
                [0.0, 0.0, 8.0],  # behind the wall
                [50.0, 0.0, 5.0],  # outside the frame
                [0.0, 0.0, -3.0],  # behind the camera
                [3.0, 0.0, 6.0],  # projects into the empty strip (u = 15)
            ]
        )
        radii = np.full(len(positions), 0.1)
        visible = visible_in_views(positions, radii, [view], [surface])
        assert visible.tolist() == [True, True, False, False, False, True]

    def test_large_gaussian_poking_through_is_visible(self) -> None:
        """A centre behind the wall still counts if its extent reaches the wall."""
        from sphereforge.stages.stage07_occlusion.training_view_guard import visible_in_views

        view, surface = self._view_and_surface()
        positions = np.array([[0.0, 0.0, 6.0]])
        assert visible_in_views(positions, np.array([2.0]), [view], [surface]).tolist() == [True]
        assert visible_in_views(positions, np.array([0.1]), [view], [surface]).tolist() == [False]

    def test_no_additions_or_no_cameras_is_a_no_op(self, tmp_path) -> None:
        """Nothing to check, or no sparse model, leaves the scene unchanged."""
        from sphereforge.stages.stage07_occlusion.training_view_guard import (
            drop_additions_visible_in_training_views,
        )

        scene = _trained_scene(6)
        out, dropped = drop_additions_visible_in_training_views(scene, 6, tmp_path)
        assert dropped == 0 and out is scene
        out, dropped = drop_additions_visible_in_training_views(scene, 4, tmp_path / "missing")
        assert dropped == 0 and out["positions"].shape[0] == 6


# ===================================================================
# Interior novel cameras (placed along the training camera path)
# ===================================================================


def _yaw_viewmat(center: np.ndarray, yaw: float) -> np.ndarray:
    """COLMAP-style (+Z forward, +Y down) world-to-camera matrix rotated about Y."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    viewmat = np.eye(4)
    viewmat[:3, :3] = R
    viewmat[:3, 3] = -R @ center
    return viewmat


def _rig_path(n_frames: int = 8, n_yaw: int = 4) -> tuple[list[np.ndarray], np.ndarray]:
    """A rig walking a straight line from (-2, 0, -1) to (2, 0, 1), several yaws per stop."""
    centers = np.stack(
        [np.linspace(-2.0, 2.0, n_frames), np.zeros(n_frames), np.linspace(-1.0, 1.0, n_frames)],
        axis=1,
    )
    mats = [_yaw_viewmat(c, 2.0 * math.pi * k / n_yaw) for c in centers for k in range(n_yaw)]
    return mats, centers


def _center(viewmat: np.ndarray) -> np.ndarray:
    viewmat = np.asarray(viewmat, dtype=np.float64)
    return -viewmat[:3, :3].T @ viewmat[:3, 3]


def _distance_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * (b - a))))


class TestInteriorNovelCameras:
    """generate_interior_cameras keeps novel cameras inside the captured volume."""

    def test_camera_centers_from_viewmats(self) -> None:
        from sphereforge.stages.stage07_occlusion.novel_cameras import (
            camera_centers_from_viewmats,
        )

        expected = np.array([[1.0, 2.0, 3.0], [-0.5, 0.0, 4.0]])
        mats = [_yaw_viewmat(expected[0], 0.3), _yaw_viewmat(expected[1], -1.2)]
        np.testing.assert_allclose(camera_centers_from_viewmats(mats), expected, atol=1e-9)

    def test_up_vector_from_pitched_rig(self) -> None:
        """Pitched views average out; +Y-down COLMAP cameras give world up = -Y."""
        from sphereforge.stages.stage07_occlusion.novel_cameras import estimate_up_vector

        mats = []
        for pitch in (-0.6, 0.0, 0.6):
            cp, sp = math.cos(pitch), math.sin(pitch)
            pitch_R = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
            for k in range(4):
                m = _yaw_viewmat(np.zeros(3), k * math.pi / 2)
                m[:3, :3] = pitch_R @ m[:3, :3]
                mats.append(m)
        up = estimate_up_vector(mats)
        assert up is not None
        assert float(up @ np.array([0.0, -1.0, 0.0])) > 0.99

    def test_cameras_stay_near_training_path(self) -> None:
        """Every camera is within the jitter radius of the path, spread along it."""
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_interior_cameras

        mats, centers = _rig_path()
        extent = float(np.linalg.norm(centers.max(0) - centers.min(0)))
        jitter = 0.2
        cams = generate_interior_cameras(mats, n_cameras=12, jitter_fraction=jitter)

        assert len(cams) == 12
        for cam in cams:
            assert cam["viewmat"].shape == (4, 4)
            assert cam["forward_sign"] == -1.0
            d = _distance_to_segment(_center(cam["viewmat"]), centers[0], centers[-1])
            assert d <= jitter * extent + 1e-4
        # Positions spread along the whole path rather than bunching at one end.
        positions = np.array([_center(c["viewmat"]) for c in cams])
        span = centers[-1] - centers[0]
        along = (positions - centers[0]) @ span / float(span @ span)
        assert along.min() < 0.35 and along.max() > 0.65

    def test_cameras_look_outward_horizontally(self) -> None:
        """Each position looks in n_look_directions horizontal directions, -Z forward."""
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_interior_cameras

        mats, _centers = _rig_path()
        cams = generate_interior_cameras(mats, n_cameras=8, n_look_directions=4)
        quarter_turns = np.array([[1, 0, -1, 0], [0, 1, 0, -1], [-1, 0, 1, 0], [0, -1, 0, 1]])
        for group in (cams[:4], cams[4:]):
            positions = [_center(c["viewmat"]) for c in group]
            np.testing.assert_allclose(positions, [positions[0]] * 4, atol=1e-4)
            forwards = np.array(
                [-np.asarray(c["viewmat"], dtype=np.float64)[2, :3] for c in group]
            )
            np.testing.assert_allclose(forwards[:, 1], 0.0, atol=1e-6)  # perpendicular to up
            np.testing.assert_allclose(forwards @ forwards.T, quarter_turns, atol=1e-6)
            # A point straight ahead has negative camera Z (the Stage 7 convention).
            ahead = positions[0] + forwards[0]
            z = (np.asarray(group[0]["viewmat"], dtype=np.float64) @ np.append(ahead, 1.0))[2]
            assert z == pytest.approx(-1.0, abs=1e-4)

    def test_independent_of_image_order(self) -> None:
        """COLMAP image ids do not follow capture order; placement must not depend on it."""
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_interior_cameras

        mats, _centers = _rig_path()
        shuffled = [mats[i] for i in np.random.default_rng(3).permutation(len(mats))]
        a = generate_interior_cameras(mats, n_cameras=12, seed=1)
        b = generate_interior_cameras(shuffled, n_cameras=12, seed=1)
        for ca, cb in zip(a, b, strict=True):
            np.testing.assert_allclose(ca["viewmat"], cb["viewmat"], atol=1e-5)

    def test_static_capture_uses_min_offset(self) -> None:
        """A capture that never moved still gets cameras offset by about min_offset."""
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_interior_cameras

        centre = np.array([0.5, -0.2, 1.0])
        mats = [_yaw_viewmat(centre, k * math.pi / 2) for k in range(4)]
        cams = generate_interior_cameras(mats, n_cameras=8, min_offset=0.4)
        assert len(cams) == 8
        for cam in cams:
            d = float(np.linalg.norm(_center(cam["viewmat"]) - centre))
            assert 0.2 - 1e-4 <= d <= 0.4 + 1e-4

    def test_empty_training_set(self) -> None:
        from sphereforge.stages.stage07_occlusion.novel_cameras import generate_interior_cameras

        assert generate_interior_cameras([], n_cameras=12) == []

    def test_interior_camera_projects_what_is_ahead(self) -> None:
        """Inside a room most points can lie behind a camera; the known sign still works.

        The majority-vote fallback in the projection helper flips such a camera
        to look backwards, which is why novel cameras carry ``forward_sign``.
        """
        from sphereforge.stages.stage07_occlusion.novel_cameras import look_at_viewmat
        from sphereforge.stages.stage07_occlusion.projection import (
            world_to_camera_with_positive_depth,
        )

        viewmat = look_at_viewmat(np.zeros(3), np.array([1.0, 0.0, 0.0]))
        ahead = np.array([[3.0, 0.0, 0.0]])
        behind = np.tile([[-3.0, 0.0, 0.0]], (5, 1))
        points = np.concatenate([ahead, behind]).astype(np.float32)

        _, depth, sign = world_to_camera_with_positive_depth(points, viewmat, -1.0)
        assert sign == -1.0
        assert depth[0] == pytest.approx(3.0) and np.all(depth[1:] < 0)

        _, guessed_depth, guessed_sign = world_to_camera_with_positive_depth(points, viewmat)
        assert guessed_sign == 1.0 and guessed_depth[0] < 0  # the vote gets it wrong


def _patch_scene(viewmat: np.ndarray) -> dict:
    """A dense plane of small Gaussians filling the upper-left quadrant of a view."""
    cam_to_world = np.linalg.inv(np.asarray(viewmat, dtype=np.float64))
    xs, ys = np.meshgrid(np.linspace(-0.95, -0.05, 60), np.linspace(0.05, 0.95, 60))
    # Stage 7 camera space: +X right, +Y up, looking down -Z; plane at depth 1.
    cam_pts = np.stack([xs.ravel(), ys.ravel(), -np.ones(xs.size), np.ones(xs.size)], axis=1)
    world = (cam_to_world @ cam_pts.T).T[:, :3]
    n = world.shape[0]
    return {
        "positions": world.astype(np.float32),
        "colors": np.full((n, 3), 0.5, dtype=np.float32),
        "opacities": np.full(n, 0.99, dtype=np.float32),
        "scales": np.full((n, 3), 0.02, dtype=np.float32),
        "rotations": np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
    }


def _gsplat_cuda_available() -> bool:
    from sphereforge.stages.stage06_optimization import training_loop

    return bool(training_loop._HAS_GSPLAT and torch.cuda.is_available())


class TestHoleDetectionRenderer:
    """Novel-view hole detection renders real coverage when gsplat is available."""

    @staticmethod
    def _camera() -> dict:
        from sphereforge.stages.stage07_occlusion.novel_cameras import look_at_viewmat

        viewmat = look_at_viewmat(np.array([0.3, -0.1, 0.2]), np.array([1.0, 0.0, 0.5]))
        return {
            "viewmat": viewmat.astype(np.float32),
            "fov": 90.0,
            "height": 64,
            "width": 64,
            "forward_sign": -1.0,
        }

    def test_approximate_renderer_is_selectable(self) -> None:
        from sphereforge.stages.stage07_occlusion.iterative_fill import (
            _approximate_alpha_and_depth_render,
            _render_alpha_and_depth,
        )

        cam = self._camera()
        scene = _patch_scene(cam["viewmat"])
        a_alpha, a_depth = _render_alpha_and_depth(scene, cam, "approximate")
        e_alpha, e_depth = _approximate_alpha_and_depth_render(scene, cam)
        np.testing.assert_array_equal(a_alpha, e_alpha)
        np.testing.assert_array_equal(a_depth, e_depth)

    def test_falls_back_without_gsplat(self, monkeypatch) -> None:
        from sphereforge.stages.stage06_optimization import training_loop
        from sphereforge.stages.stage07_occlusion.iterative_fill import (
            _approximate_alpha_and_depth_render,
            _render_alpha_and_depth,
        )

        monkeypatch.setattr(training_loop, "_HAS_GSPLAT", False)
        cam = self._camera()
        scene = _patch_scene(cam["viewmat"])
        alpha, _ = _render_alpha_and_depth(scene, cam, "gsplat")
        np.testing.assert_array_equal(alpha, _approximate_alpha_and_depth_render(scene, cam)[0])

    @pytest.mark.gpu
    @pytest.mark.skipif(not _gsplat_cuda_available(), reason="needs gsplat with CUDA")
    def test_gsplat_matches_approximate_pixel_layout(self) -> None:
        """Both renders put the patch in the same pixels; ShareGS back-projects by them."""
        from sphereforge.stages.stage07_occlusion.iterative_fill import (
            _approximate_alpha_and_depth_render,
            _render_alpha_and_depth,
        )

        cam = self._camera()
        scene = _patch_scene(cam["viewmat"])
        g_alpha, g_depth = _render_alpha_and_depth(scene, cam, "gsplat")
        a_alpha, _ = _approximate_alpha_and_depth_render(scene, cam)

        g_cov, a_cov = g_alpha > 0.5, a_alpha > 0.5
        iou = np.logical_and(g_cov, a_cov).sum() / np.logical_or(g_cov, a_cov).sum()
        assert iou > 0.7
        # Mostly one quadrant covered: about a quarter of the frame, not more.
        assert 0.15 < g_cov.mean() < 0.4
        assert np.median(g_depth[g_cov]) == pytest.approx(1.0, rel=0.1)


def _write_text_sparse_model(model_dir, viewmats: list[np.ndarray]) -> None:
    """Write a minimal COLMAP text model with one PINHOLE camera."""
    from scipy.spatial.transform import Rotation

    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "cameras.txt").write_text("1 PINHOLE 64 64 32 32 32 32\n", encoding="utf-8")
    lines = []
    for image_id, viewmat in enumerate(viewmats, start=1):
        qx, qy, qz, qw = Rotation.from_matrix(viewmat[:3, :3]).as_quat()
        tx, ty, tz = viewmat[:3, 3]
        lines.append(f"{image_id} {qw} {qx} {qy} {qz} {tx} {ty} {tz} 1 img{image_id:03d}.png")
        lines.append("0 0 -1")
    (model_dir / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestPipelineNovelCameraPlacement:
    """run_stage07 places novel cameras from the sparse model when it can."""

    def test_interior_from_sparse_model(self, tmp_path) -> None:
        from sphereforge.config import Stage07Config
        from sphereforge.stages.stage07_occlusion.pipeline import _make_novel_cameras

        mats, centers = _rig_path()
        _write_text_sparse_model(tmp_path / "sparse" / "0", mats)
        config = Stage07Config(refine_cameras=12)
        cams = _make_novel_cameras(config, tmp_path / "sparse", np.zeros(3), scene_radius=10.0)

        assert len(cams) == 12
        extent = float(np.linalg.norm(centers.max(0) - centers.min(0)))
        for cam in cams:
            d = _distance_to_segment(_center(cam["viewmat"]), centers[0], centers[-1])
            # The orbit fallback would sit 5-15 units out; interior cameras hug the path.
            assert d <= config.novel_camera_jitter * extent + 1e-4

    def test_orbit_fallback_without_sparse_model(self, tmp_path) -> None:
        from sphereforge.config import Stage07Config
        from sphereforge.stages.stage07_occlusion.pipeline import _make_novel_cameras

        cams = _make_novel_cameras(
            Stage07Config(refine_cameras=12), tmp_path / "missing", np.zeros(3), 2.0
        )
        assert len(cams) == 12
        radii = sorted({round(float(np.linalg.norm(_center(c["viewmat"]))), 3) for c in cams})
        assert radii == [1.0, 2.0, 3.0]

    def test_orbit_placement_can_be_forced(self, tmp_path) -> None:
        from sphereforge.config import Stage07Config
        from sphereforge.stages.stage07_occlusion.pipeline import _make_novel_cameras

        mats, _centers = _rig_path()
        _write_text_sparse_model(tmp_path / "sparse", mats)
        config = Stage07Config(refine_cameras=12, novel_camera_placement="orbit")
        cams = _make_novel_cameras(config, tmp_path / "sparse", np.zeros(3), 2.0)
        radii = sorted({round(float(np.linalg.norm(_center(c["viewmat"]))), 3) for c in cams})
        assert radii == [1.0, 2.0, 3.0]


# ===================================================================
# ShareGS clone depth: copies go onto the visible surface
# ===================================================================


def _plane_gaussians(depth: float, half: float, n: int = 60, scale: float = 0.05) -> dict:
    """Grid of Gaussians on the plane z = -depth (in front of a -Z camera at the origin)."""
    xs, ys = np.meshgrid(np.linspace(-half, half, n), np.linspace(-half, half, n))
    count = xs.size
    return {
        "positions": np.stack([xs.ravel(), ys.ravel(), np.full(count, -depth)], 1).astype(
            np.float32
        ),
        "colors": np.full((count, 3), 0.5, dtype=np.float32),
        "opacities": np.full(count, 0.9, dtype=np.float32),
        "scales": np.full((count, 3), scale, dtype=np.float32),
        "rotations": np.tile([1.0, 0.0, 0.0, 0.0], (count, 1)).astype(np.float32),
    }


def _concat_gaussians(*parts: dict) -> dict:
    return {key: np.concatenate([p[key] for p in parts], axis=0) for key in parts[0]}


_SHAREGS_INTRINSICS = {"fx": 32.0, "fy": 32.0, "cx": 32.0, "cy": 32.0, "height": 64, "width": 64}
_SHAREGS_CAM = {"viewmat": np.eye(4, dtype=np.float32), "fov": 90.0, "height": 64, "width": 64,
                "forward_sign": -1.0}


def _new_depths(result: dict, n_before: int) -> np.ndarray:
    return -result["positions"][n_before:, 2]


class TestShareGSCloneDepth:
    """Clones must land on the surface the novel camera sees, not behind or before it."""

    def test_front_most_index_map_keeps_the_nearest_point(self) -> None:
        from sphereforge.stages.stage07_occlusion.projection import front_most_index_map

        index_map = front_most_index_map(
            np.array([7, 3, 9, 4]),
            px=np.array([1, 1, 1, 0]),
            py=np.array([0, 0, 0, 1]),
            depth=np.array([5.0, 2.0, 8.0, 1.0]),
            height=2,
            width=2,
        )
        assert index_map.tolist() == [[-1, 3], [4, -1]]

    def test_homogenize_clones_the_visible_surface_not_what_it_hides(self) -> None:
        """A wall at depth 10 hides a second layer at depth 20 that projects onto the same pixels.

        The old index map kept whichever Gaussian numpy wrote last (the hidden one) and
        cloned it at depth 20, behind the wall.
        """
        from sphereforge.stages.stage07_occlusion.sharegs_homogenize import homogenize_gaussians

        gaussians = _concat_gaussians(_plane_gaussians(10.0, 9.0), _plane_gaussians(20.0, 18.0))
        n_before = gaussians["positions"].shape[0]
        hole = np.zeros((64, 64), dtype=bool)
        hole[24:40, 24:40] = True
        result = homogenize_gaussians(
            gaussians, hole, _SHAREGS_CAM["viewmat"], _SHAREGS_INTRINSICS, forward_sign=-1.0
        )
        depths = _new_depths(result, n_before)
        assert depths.size > 0
        np.testing.assert_allclose(depths, 10.0, atol=1e-3)

    def test_homogenize_skips_floaters_off_the_rendered_surface(self) -> None:
        from sphereforge.stages.stage07_occlusion.sharegs_homogenize import homogenize_gaussians

        floaters = _plane_gaussians(5.0, 1.5, n=20)
        gaussians = _concat_gaussians(_plane_gaussians(10.0, 9.0), floaters)
        n_before = gaussians["positions"].shape[0]
        hole = np.zeros((64, 64), dtype=bool)
        hole[24:40, 24:40] = True

        plain = homogenize_gaussians(
            gaussians, hole, _SHAREGS_CAM["viewmat"], _SHAREGS_INTRINSICS, forward_sign=-1.0
        )
        assert np.any(np.abs(_new_depths(plain, n_before) - 5.0) < 1e-3)

        result = homogenize_gaussians(
            gaussians,
            hole,
            _SHAREGS_CAM["viewmat"],
            _SHAREGS_INTRINSICS,
            forward_sign=-1.0,
            surface_depth=np.full((64, 64), 10.0, dtype=np.float32),
        )
        depths = _new_depths(result, n_before)
        assert depths.size > 0
        np.testing.assert_allclose(depths, 10.0, atol=1e-3)

    def test_homogenize_caps_clone_scale_at_the_sampling_spacing(self) -> None:
        from sphereforge.common.gaussian_parameters import scales_to_activated
        from sphereforge.stages.stage07_occlusion.sharegs_homogenize import homogenize_gaussians

        gaussians = _plane_gaussians(10.0, 9.0, scale=2.0)  # 3-sigma reach of 6 units
        n_before = gaussians["positions"].shape[0]
        hole = np.zeros((64, 64), dtype=bool)
        hole[24:40, 24:40] = True
        result = homogenize_gaussians(
            gaussians, hole, _SHAREGS_CAM["viewmat"], _SHAREGS_INTRINSICS, forward_sign=-1.0
        )
        new_scales = scales_to_activated(result["scales"][n_before:])
        assert new_scales.size > 0
        # stride 4 px at depth 10 with fx 32 -> 1.25 units, well under the 2.4 inflated source.
        assert float(new_scales.max()) <= 4 * 10.0 / 32.0 + 1e-4

    def test_cap_scales_preserves_log_encoding(self) -> None:
        from sphereforge.common.gaussian_parameters import cap_scales

        log_scales = np.log(np.array([[0.5, 2.0, 4.0]], dtype=np.float32))
        capped = cap_scales(log_scales, 1.0, log_encoded=True)
        np.testing.assert_allclose(np.exp(capped), [[0.5, 1.0, 1.0]], rtol=1e-6)
        np.testing.assert_allclose(
            cap_scales(np.array([[0.5, 2.0, 4.0]]), np.array([3.0])), [[0.5, 2.0, 3.0]]
        )

    def test_hole_background_depth_takes_the_far_rim(self) -> None:
        from sphereforge.stages.stage07_occlusion.sharegs_reuse import hole_background_depth

        surface = np.full((64, 64), 10.0, dtype=np.float32)
        surface[:, :28] = 4.0  # an occluder on the left rim
        hole = np.zeros((64, 64), dtype=bool)
        hole[20:44, 28:36] = True
        hole[2:5, 50:53] = True  # a second hole entirely on the background
        background = hole_background_depth(hole, surface)
        assert np.all(background[hole] == 10.0)
        assert np.all(background[~hole] == 0.0)

    def _occluded_wall_scene(self) -> tuple[dict, np.ndarray, np.ndarray]:
        wall = _plane_gaussians(10.0, 9.0)
        occluder = _plane_gaussians(4.0, 1.0, n=30)
        occluder["positions"][:, 0] -= 2.2  # x in [-3.2, -1.2], left of the hole
        surface = np.full((64, 64), 10.0, dtype=np.float32)
        surface[:, :28] = 4.0
        hole = np.zeros((64, 64), dtype=bool)
        hole[20:44, 28:36] = True
        return _concat_gaussians(wall, occluder), hole, surface

    def test_reuse_fills_behind_foreground_holes_at_the_background_depth(self) -> None:
        from sphereforge.stages.stage07_occlusion.novel_cameras import look_at_viewmat
        from sphereforge.stages.stage07_occlusion.sharegs_reuse import reuse_patches

        gaussians, hole, surface = self._occluded_wall_scene()
        n_before = gaussians["positions"].shape[0]
        source = dict(_SHAREGS_CAM)
        source["viewmat"] = look_at_viewmat(
            np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])
        )
        result = reuse_patches(
            gaussians, hole, _SHAREGS_CAM, [source], {}, surface_depth=surface
        )
        depths = _new_depths(result, n_before)
        assert depths.size > 0
        np.testing.assert_allclose(depths, 10.0, atol=1e-3)
        # Each copy projects back into the hole it fills.
        pos = result["positions"][n_before:]
        px = np.round(pos[:, 0] / depths * 32 + 32).astype(int)
        py = np.round(pos[:, 1] / depths * 32 + 32).astype(int)
        assert np.all(hole[py, px])

    def test_reuse_ignores_source_views_blocked_in_front_of_the_hole(self) -> None:
        from sphereforge.stages.stage07_occlusion.sharegs_reuse import reuse_patches

        gaussians, hole, surface = self._occluded_wall_scene()
        blocker = _plane_gaussians(4.0, 3.0, n=40)  # covers the whole hole from the origin
        gaussians = _concat_gaussians(gaussians, blocker)
        n_before = gaussians["positions"].shape[0]
        # The blocker's centres leave pixel gaps where the wall shows through, so the
        # source view's rendered depth decides what it can see.
        source = dict(_SHAREGS_CAM)
        source["surface_depth"] = surface.copy()
        source["surface_depth"][8:56, 8:56] = 4.0
        result = reuse_patches(gaussians, hole, _SHAREGS_CAM, [source], {}, surface_depth=surface)
        assert result["positions"].shape[0] == n_before

        # The same source with an unblocked rendered depth is used.
        source["surface_depth"] = np.full((64, 64), 10.0, dtype=np.float32)
        result = reuse_patches(gaussians, hole, _SHAREGS_CAM, [source], {}, surface_depth=surface)
        assert result["positions"].shape[0] > n_before
