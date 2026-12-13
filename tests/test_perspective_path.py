"""Tests for the native perspective (pinhole) pipeline path.

These cover the pieces that ordinary camera footage needs and that an
equirectangular dataset never exercises: Stage 2 passthrough, pinhole
unprojection, the frame-to-world pose direction, and the guards that stop an
ERP-only assumption from silently corrupting perspective input.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest


class TestPerspectiveIntrinsics:
    """Stage 2 must derive usable PINHOLE intrinsics from a field of view."""

    def test_fov_gives_horizontal_focal_length(self) -> None:
        """A 90 degree horizontal FOV makes fx = width / 2."""
        from sphereforge.stages.stage02_cubemap.perspective import (
            compute_perspective_intrinsics,
        )

        intr = compute_perspective_intrinsics(640, 480, fov_deg=90.0)

        assert intr["model"] == "PINHOLE"
        assert intr["params"][0] == pytest.approx(320.0, rel=1e-6)
        # Square pixels.
        assert intr["params"][1] == pytest.approx(intr["params"][0])
        # Principal point at the image centre.
        assert intr["params"][2] == pytest.approx(320.0)
        assert intr["params"][3] == pytest.approx(240.0)

    def test_explicit_focal_overrides_fov(self) -> None:
        """An explicit focal length is used verbatim."""
        from sphereforge.stages.stage02_cubemap.perspective import (
            compute_perspective_intrinsics,
        )

        intr = compute_perspective_intrinsics(640, 480, focal_px=500.0)

        assert intr["params"][0] == pytest.approx(500.0)

    def test_ambiguous_focal_specification_is_rejected(self) -> None:
        """Neither or both focal specifications is a configuration error."""
        from sphereforge.stages.stage02_cubemap.perspective import (
            compute_perspective_intrinsics,
        )

        with pytest.raises(ValueError, match="exactly one"):
            compute_perspective_intrinsics(640, 480)
        with pytest.raises(ValueError, match="exactly one"):
            compute_perspective_intrinsics(640, 480, fov_deg=75.0, focal_px=400.0)

    def test_non_positive_focal_is_rejected(self) -> None:
        """A degenerate focal length must not reach the mapper."""
        from sphereforge.stages.stage02_cubemap.perspective import (
            compute_perspective_intrinsics,
        )

        with pytest.raises(ValueError):
            compute_perspective_intrinsics(640, 480, focal_px=-10.0)


class TestPerspectiveManifest:
    """Later stages detect a perspective dataset from its marker."""

    def test_round_trip(self, tmp_path) -> None:
        """A written manifest is readable and reports its intrinsics."""
        from sphereforge.stages.stage02_cubemap.perspective import (
            compute_perspective_intrinsics,
            intrinsics_from_manifest,
            load_perspective_manifest,
            write_perspective_manifest,
        )

        intr = compute_perspective_intrinsics(640, 480, fov_deg=75.0)
        write_perspective_manifest(tmp_path, intr, ["a.png", "b.png"])

        manifest = load_perspective_manifest(tmp_path)
        assert manifest is not None
        assert manifest["projection_layout"] == "perspective"

        restored = intrinsics_from_manifest(manifest)
        assert restored is not None
        assert restored["params"] == pytest.approx(intr["params"])

    def test_panorama_rig_dataset_has_no_perspective_manifest(self, tmp_path) -> None:
        """A rig dataset must not be mistaken for a perspective one."""
        from sphereforge.stages.stage02_cubemap.perspective import (
            load_perspective_manifest,
        )

        (tmp_path / "panorama_rig.json").write_text(
            json.dumps({"projection_layout": "panorama_rig"}), encoding="utf-8"
        )

        assert load_perspective_manifest(tmp_path) is None

    def test_malformed_manifest_is_ignored(self, tmp_path) -> None:
        """An unreadable marker must not crash a later stage."""
        from sphereforge.stages.stage02_cubemap.perspective import (
            load_perspective_manifest,
        )

        (tmp_path / "perspective_dataset.json").write_text("{not json", encoding="utf-8")

        assert load_perspective_manifest(tmp_path) is None


class TestProjectTo3DPinhole:
    """Pinhole unprojection must invert the pinhole projection exactly."""

    def test_round_trips_known_points(self) -> None:
        """A 3D point projected into the image unprojects back to itself."""
        from sphereforge.stages.stage05_seeding.projection import project_to_3d_pinhole

        width, height = 64, 48
        fx = fy = 40.0
        cx, cy = width / 2.0, height / 2.0
        intrinsics = {"params": [fx, fy, cx, cy]}

        # Build a constant planar depth, then check the recovered geometry.
        depth = np.full((height, width), 2.0, dtype=np.float32)
        image = np.zeros((height, width, 3), dtype=np.uint8)

        positions, _colors = project_to_3d_pinhole(image, depth, intrinsics, stride=1)

        # z is the planar depth everywhere.
        assert np.allclose(positions[:, 2], 2.0)
        # Re-projecting must land back on the pixel grid.
        u = fx * positions[:, 0] / positions[:, 2] + cx
        v = fy * positions[:, 1] / positions[:, 2] + cy
        assert u.min() >= 0.0 and u.max() < width
        assert v.min() >= 0.0 and v.max() < height

    def test_centre_pixel_maps_to_optical_axis(self) -> None:
        """The principal point unprojects onto the +Z axis."""
        from sphereforge.stages.stage05_seeding.projection import project_to_3d_pinhole

        intrinsics = {"params": [50.0, 50.0, 10.0, 10.0]}
        depth = np.zeros((21, 21), dtype=np.float32)
        depth[10, 10] = 3.0
        image = np.zeros((21, 21, 3), dtype=np.uint8)

        positions, _ = project_to_3d_pinhole(image, depth, intrinsics, stride=1)

        assert positions.shape == (1, 3)
        assert np.allclose(positions[0], [0.0, 0.0, 3.0], atol=1e-5)

    def test_zero_depth_is_dropped(self) -> None:
        """Invalid depth must not produce points."""
        from sphereforge.stages.stage05_seeding.projection import project_to_3d_pinhole

        intrinsics = {"params": [50.0, 50.0, 8.0, 8.0]}
        depth = np.zeros((16, 16), dtype=np.float32)
        image = np.zeros((16, 16, 3), dtype=np.uint8)

        positions, _ = project_to_3d_pinhole(image, depth, intrinsics, stride=1)

        assert positions.shape[0] == 0

    def test_rejects_bad_intrinsics(self) -> None:
        """A non-PINHOLE param list is a configuration error."""
        from sphereforge.stages.stage05_seeding.projection import project_to_3d_pinhole

        depth = np.ones((8, 8), dtype=np.float32)
        image = np.zeros((8, 8, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="PINHOLE"):
            project_to_3d_pinhole(image, depth, {"params": [1.0, 2.0]}, stride=1)


class TestFrameToWorldPose:
    """Stage 5 needs frame-to-world, but COLMAP stores world-to-camera."""

    def test_fallback_pose_is_inverted(self) -> None:
        """The fallback must return the inverse of the stored world-to-camera.

        Applying the stored pose to camera-space points instead placed 0% of a
        frame's points inside the true room; the inverted form placed 97.7%.
        """
        from sphereforge.stages.stage05_seeding.pipeline import _frame_pano_pose

        # A camera looking down +Z from (1, 2, 3): world->camera is identity
        # rotation with translation (-1, -2, -3).
        sparse_model = {
            "images": {
                1: {
                    "name": "images/frame_000001.png",
                    "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0,
                    "tx": -1.0, "ty": -2.0, "tz": -3.0,
                    "camera_id": 1,
                    "point3D_ids": [],
                }
            }
        }

        pose = _frame_pano_pose(sparse_model, Path("frame_000001.png"), None)

        assert pose is not None
        # Camera-space origin must map to the camera's world position.
        origin = pose @ np.array([0.0, 0.0, 0.0, 1.0])
        assert np.allclose(origin[:3], [1.0, 2.0, 3.0], atol=1e-6)

    def test_missing_image_returns_none(self) -> None:
        """An unregistered frame has no pose."""
        from sphereforge.stages.stage05_seeding.pipeline import _frame_pano_pose

        sparse_model = {"images": {1: {"name": "images/other.png", "qw": 1.0, "qx": 0.0,
                                       "qy": 0.0, "qz": 0.0, "tx": 0.0, "ty": 0.0,
                                       "tz": 0.0, "camera_id": 1, "point3D_ids": []}}}

        assert _frame_pano_pose(sparse_model, Path("frame_000001.png"), None) is None


class TestFusionDoesNotRetransform:
    """Fusion must not apply a second pose to already-world positions."""

    def test_world_positions_pass_through(self) -> None:
        """With positions_are_world, the cluster input is unchanged in position."""
        from sphereforge.stages.stage05_seeding.fusion import fuse_multiview

        sparse_model = {
            "images": {
                1: {"name": "a.png", "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0,
                    "tx": 5.0, "ty": 0.0, "tz": 0.0, "camera_id": 1,
                    "point3D_ids": []}
            }
        }
        rng = np.random.default_rng(0)
        positions = [rng.normal(size=(200, 3)).astype(np.float32)]
        colors = [np.zeros((200, 3), dtype=np.uint8)]

        fused, _, _ = fuse_multiview(
            positions, colors, sparse_model, positions_are_world=True
        )

        # The stored pose would shift everything by -5 in x; it must not.
        assert np.allclose(fused.mean(axis=0), positions[0].mean(axis=0), atol=1e-3)


class TestPerspectiveDepthModelResolution:
    """An ERP-only depth backend must not be fed perspective frames."""

    def test_erp_backend_is_replaced_for_perspective(self, tmp_path) -> None:
        """A DAP (ERP) backend is swapped for the perspective one."""
        from sphereforge.config import Stage04Config
        from sphereforge.stages.stage04_depth.pipeline import _resolve_depth_model

        (tmp_path / "perspective_dataset.json").write_text(
            json.dumps({"projection_layout": "perspective"}), encoding="utf-8"
        )

        resolved = _resolve_depth_model(Stage04Config(depth_model="dap"), tmp_path)

        assert resolved == "depth_anything_v2"

    def test_erp_backend_is_kept_for_panorama_rig(self, tmp_path) -> None:
        """A rig dataset keeps the configured ERP backend."""
        from sphereforge.config import Stage04Config
        from sphereforge.stages.stage04_depth.pipeline import _resolve_depth_model

        resolved = _resolve_depth_model(Stage04Config(depth_model="dap"), tmp_path)

        assert resolved == "dap"

    def test_perspective_backend_is_kept(self, tmp_path) -> None:
        """An explicitly perspective backend is not overridden."""
        from sphereforge.config import Stage04Config
        from sphereforge.stages.stage04_depth.pipeline import _resolve_depth_model

        (tmp_path / "perspective_dataset.json").write_text(
            json.dumps({"projection_layout": "perspective"}), encoding="utf-8"
        )

        resolved = _resolve_depth_model(
            Stage04Config(depth_model="depth_anything_v2"), tmp_path
        )

        assert resolved == "depth_anything_v2"


class TestEquirectangularWarning:
    """Non-2:1 input under an ERP layout must be called out."""

    def _frame(self, tmp_path: Path, height: int, width: int) -> Path:
        import cv2

        path = tmp_path / "frame.png"
        cv2.imwrite(str(path), np.zeros((height, width, 3), dtype=np.uint8))
        return path

    def test_warns_for_perspective_shaped_input(self, tmp_path, caplog) -> None:
        """A 4:3 frame under panorama_rig warns."""
        from sphereforge.config import Stage02Config
        from sphereforge.stages.stage02_cubemap.pipeline import (
            _warn_if_not_equirectangular,
        )

        frame = self._frame(tmp_path, 480, 640)
        with caplog.at_level("WARNING"):
            _warn_if_not_equirectangular(frame, Stage02Config())

        assert "projection_layout" in caplog.text

    def test_silent_for_equirectangular_input(self, tmp_path, caplog) -> None:
        """A 2:1 frame under panorama_rig does not warn."""
        from sphereforge.config import Stage02Config
        from sphereforge.stages.stage02_cubemap.pipeline import (
            _warn_if_not_equirectangular,
        )

        frame = self._frame(tmp_path, 512, 1024)
        with caplog.at_level("WARNING"):
            _warn_if_not_equirectangular(frame, Stage02Config())

        assert caplog.text == ""

    def test_silent_for_perspective_layout(self, tmp_path, caplog) -> None:
        """A 4:3 frame under the perspective layout is exactly right."""
        from sphereforge.config import Stage02Config
        from sphereforge.stages.stage02_cubemap.pipeline import (
            _warn_if_not_equirectangular,
        )

        frame = self._frame(tmp_path, 480, 640)
        with caplog.at_level("WARNING"):
            _warn_if_not_equirectangular(
                frame, Stage02Config(projection_layout="perspective")
            )

        assert caplog.text == ""


class TestMetricDepthSkipsAlignment:
    """Metric depth must keep its metres instead of being fit to SfM units."""

    def test_metric_depth_is_not_aligned(self, tmp_path, caplog) -> None:
        """A metric backend keeps scale 1.0 and does not call the fitter."""
        from sphereforge.config import Stage04Config
        from sphereforge.stages.stage04_depth import pipeline as stage04

        class _MetricEstimator:
            outputs_metric_depth = True

            def estimate_depth(self, image):
                return np.full(image.shape[:2], 2.5, dtype=np.float32)

        import cv2

        frame = tmp_path / "frame_000001.png"
        cv2.imwrite(str(frame), np.zeros((32, 64, 3), dtype=np.uint8))

        called = {"n": 0}

        def _fail_align(**kwargs):
            called["n"] += 1
            raise AssertionError("metric depth must not be aligned")

        original = stage04.align_depth_to_colmap
        stage04.align_depth_to_colmap = _fail_align
        try:
            with caplog.at_level("INFO"):
                _depth_path, depth, scale, shift, ok = stage04._process_single_frame_stage04(
                    frame,
                    0,
                    Stage04Config(),
                    {"cameras": {}, "images": {}, "points3D": {}},
                    tmp_path,
                    tmp_path,
                    None,
                    depth_estimator=_MetricEstimator(),
                )
        finally:
            stage04.align_depth_to_colmap = original

        assert called["n"] == 0
        assert scale == 1.0
        assert shift == 0.0
        assert ok is True
        assert np.allclose(depth, 2.5)

    def test_non_bool_metric_flag_does_not_skip_alignment(self, tmp_path) -> None:
        """A truthy-but-not-True attribute must not silently skip the fit."""
        from sphereforge.config import Stage04Config
        from sphereforge.stages.stage04_depth import pipeline as stage04

        class _MockLike:
            outputs_metric_depth = "yes"  # truthy, but not True

            def estimate_depth(self, image):
                return np.full(image.shape[:2], 2.5, dtype=np.float32)

        import cv2

        frame = tmp_path / "frame_000001.png"
        cv2.imwrite(str(frame), np.zeros((32, 64, 3), dtype=np.uint8))

        seen = {"n": 0}

        def _align(**kwargs):
            seen["n"] += 1
            return kwargs["depth_map"], 1.0, 0.0

        original = stage04.align_depth_to_colmap
        stage04.align_depth_to_colmap = _align
        try:
            stage04._process_single_frame_stage04(
                frame,
                0,
                Stage04Config(),
                {"cameras": {}, "images": {}, "points3D": {}},
                tmp_path,
                tmp_path,
                None,
                depth_estimator=_MockLike(),
            )
        finally:
            stage04.align_depth_to_colmap = original

        assert seen["n"] == 1

class TestStage03UsesStage2Intrinsics:
    """SfM must use Stage 2's calibrated camera, not guess one per image."""

    def test_reads_camera_from_manifest(self, tmp_path) -> None:
        """The manifest's PINHOLE intrinsics are returned for the extractor."""
        from sphereforge.stages.stage02_cubemap.perspective import (
            compute_perspective_intrinsics,
            write_perspective_manifest,
        )
        from sphereforge.stages.stage03_sfm.pipeline import _load_perspective_camera

        intr = compute_perspective_intrinsics(640, 480, fov_deg=90.0)
        write_perspective_manifest(tmp_path, intr, ["a.png"])

        camera = _load_perspective_camera(tmp_path)

        assert camera is not None
        assert camera["model"] == "PINHOLE"
        assert camera["params"] == pytest.approx(intr["params"])

    def test_finds_manifest_from_image_subdirectory(self, tmp_path) -> None:
        """Stage 3 is handed the images dir, which sits inside the Stage 2 dir."""
        from sphereforge.stages.stage02_cubemap.perspective import (
            compute_perspective_intrinsics,
            write_perspective_manifest,
        )
        from sphereforge.stages.stage03_sfm.pipeline import _load_perspective_camera

        intr = compute_perspective_intrinsics(640, 480, fov_deg=90.0)
        write_perspective_manifest(tmp_path, intr, ["a.png"])
        images = tmp_path / "images"
        images.mkdir()

        camera = _load_perspective_camera(images)

        assert camera is not None
        assert camera["model"] == "PINHOLE"

    def test_returns_none_for_panorama_rig(self, tmp_path) -> None:
        """A 360 dataset keeps pycolmap's own camera handling."""
        from sphereforge.stages.stage03_sfm.pipeline import _load_perspective_camera

        assert _load_perspective_camera(tmp_path) is None

    def test_returns_none_for_unusable_camera_block(self, tmp_path) -> None:
        """A manifest without usable params falls back rather than crashing."""
        from sphereforge.stages.stage03_sfm.pipeline import _load_perspective_camera

        (tmp_path / "perspective_dataset.json").write_text(
            json.dumps({"projection_layout": "perspective", "camera": {}}),
            encoding="utf-8",
        )

        assert _load_perspective_camera(tmp_path) is None
