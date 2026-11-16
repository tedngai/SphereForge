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
