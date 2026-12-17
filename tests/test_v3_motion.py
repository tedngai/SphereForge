"""Training-only motion filtering and calibrated video enrichment."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest
import torch

from sphereforge.common.io import write_image
from sphereforge.config import Stage01Config, V3Config, VideoSamplingConfig
from sphereforge.stages.stage06_optimization.erp_loss import erp_weighted_loss
from sphereforge.v3 import sampling
from sphereforge.v3.motion import apply_training_masks, motion_outliers
from sphereforge.v3.scene import build_scene, sparse_seeds
from tests.test_v3 import _dataset

if TYPE_CHECKING:
    from pathlib import Path


def test_mask_blocks_target_and_gradient_in_ssim_window() -> None:
    """Masked pixels must not affect neighboring SSIM gradients or the L1 normalization."""
    mask = torch.ones(18, 18, dtype=torch.bool)
    mask[3:10, 4:12] = False
    pred = torch.full((18, 18, 3), 0.45, requires_grad=True)
    truth = torch.full_like(pred, 0.25)

    def score(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return erp_weighted_loss(x, y, torch.zeros(()), valid_mask=mask)

    loss = score(pred, truth)
    loss.backward()
    assert torch.isfinite(pred.grad).all() and not pred.grad[~mask].any()
    assert pred.grad[mask].abs().sum() > 0
    truth[~mask] = 99
    with torch.no_grad():
        pred[~mask] = 13
    torch.testing.assert_close(score(pred, truth), loss)
    l1 = erp_weighted_loss(
        pred, truth, torch.zeros(()), l1_weight=1, ssim_weight=0, valid_mask=mask
    )
    torch.testing.assert_close(l1, torch.tensor(0.2))


def test_camera_motion_and_unreliable_flow_are_exempt() -> None:
    """Pure sideways translation admits horizontal flow of any size at all depths."""
    a = {"viewmat": np.eye(4), "K": np.diag([20.0, 20.0, 1.0])}
    b = {"viewmat": np.eye(4), "K": a["K"]}
    b["viewmat"][0, 3] = 1
    flow = np.zeros((20, 20, 2), np.float32)
    flow[..., 0] = 3
    assert not motion_outliers(a, b, flow, -flow, 1).any()
    flow[..., 1] = 4
    assert motion_outliers(a, b, flow, -flow, 1)[5, 5]
    assert not motion_outliers(a, b, flow, np.zeros_like(flow), 1).any()
    assert not motion_outliers(a, a, flow, -flow, 1).any()


def test_stage2_mask_omits_training_color_votes_only(tmp_path: Path) -> None:
    """An invalid Stage 2 observation cannot contribute to sparse seed support."""
    cfg = V3Config(max_width=32, holdout_frames=["f1.png"], use_masks=True)
    model = _dataset(tmp_path)
    train, test, scene = build_scene(cfg, tmp_path, model)
    assert scene["train_views"] == 4
    for v in train:
        mask = np.zeros((16, 32), np.uint8)
        if v["frame"] == "f0.png":
            mask[3, 1] = 255
        write_image(tmp_path / "cubemaps/masks" / v["name"], mask)
    stats = apply_training_masks(cfg, tmp_path, train)
    assert stats["excluded_pixels"] == 2
    seeds = sparse_seeds(cfg, model, train, 20)
    assert seeds["positions"][:, 0].tolist() == [1, 2, 3, 4]
    assert all("valid_mask" not in v for v in test)
    with pytest.raises(ValueError, match="training views"):
        apply_training_masks(cfg, tmp_path, test)
    write_image(tmp_path / "cubemaps/masks" / train[0]["name"], np.full((16, 32), 255, np.uint8))
    with pytest.raises(ValueError, match="all pixels"):
        apply_training_masks(cfg, tmp_path, train)


def test_sampling_protects_reserved_and_registered_frames() -> None:
    """Only the long spatial gap is split. Both kinds of evaluation timestamp stay out."""
    cfg = VideoSamplingConfig(
        video="sample.mp4", max_frames=3, spacing_ratio=0.15, reserve_indices=[7]
    )
    path = {0: np.zeros(3), 4: np.full(3, 0.01), 12: np.ones(3)}
    chosen = sampling.gap_samples(cfg, path, {8})
    assert len(chosen) == 3
    assert not {0, 4, 7, 8, 12} & chosen.keys()
    assert set(chosen.values()) == {(4, 12)}


def test_pose_refinement_recovers_shared_center_and_rejects_one_sensor() -> None:
    """The solver must agree across sensors despite some bad tracks."""
    rng = np.random.default_rng(44)
    projections = []
    points = []
    pixels = []
    center = np.array([0.025, 0.04, -0.03])
    delta = cv2.Rodrigues(np.array([0.02, -0.03, 0.01]))[0]
    k = np.array([[100.0, 0, 90], [0, 100.0, 90], [0, 0, 1]])
    for yaw in [-0.7, 0.0, 0.7]:
        rotation = cv2.Rodrigues(np.array([0, yaw, 0]))[0]
        projections.append(k @ rotation)
        local = rng.uniform([-1, -1, 2], [1, 1, 6], size=(120, 3))
        points.append(local @ rotation @ delta + center)
        uv = local @ k.T
        pixels.append(uv[:, :2] / uv[:, 2:])
    ids = np.repeat(np.arange(3), 120)
    xy = np.concatenate(pixels)
    xy[:10] += 30
    args = (np.stack(projections), np.concatenate(points), xy)
    fit = sampling.refine_pose(*args, ids, np.zeros(3), 0.5, 60)
    assert fit is not None and fit[2]["inliers"] == 350
    np.testing.assert_allclose(fit[0], center, atol=0.004)
    np.testing.assert_allclose(fit[1], delta, atol=0.002)
    assert (
        sampling.refine_pose(args[0], args[1][:120], xy[:120], ids[:120], np.zeros(3), 0.5, 30)
        is None
    )
    assert sampling.refine_pose(*args, ids, np.zeros(3), 0.01, 60) is None


def test_verify_frame_phase_and_reject_unrelated_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Match zero-based video indices to one-based Stage 1 frame names using image data."""

    class Source:
        def __init__(self, path: str) -> None:
            self.index = 0

        def get(self, prop: int) -> int:
            return 12 if prop == cv2.CAP_PROP_FPS else 20

        def isOpened(self) -> bool:  # noqa: N802 - OpenCV name
            return True

        def grab(self) -> bool:
            self.index += 1
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            self.index += 1
            return True, np.full((8, 16, 3), (self.index - 1) * 10, np.uint8)

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Source)
    names = ["frame_000001.png", "frame_000002.png"]
    for name, idx in zip(names, [1, 6], strict=True):
        write_image(tmp_path / name, np.full((8, 16, 3), 10 * idx, np.uint8))
    args = (tmp_path / "video", tmp_path, names, Stage01Config(input_fps=3))
    assert sampling.match_timeline(*args) == {names[0]: 1, names[1]: 6}
    write_image(tmp_path / names[0], np.full((8, 16, 3), 230, np.uint8))
    with pytest.raises(ValueError, match="uniquely match"):
        sampling.match_timeline(*args)


def test_validation_checks_camera_identity_and_video_overlap() -> None:
    """Reject comparisons that use fitted source indices or different calibration."""
    from sphereforge.v3.validate import check_split

    reference = dict(views=[dict(name="first")], targets_sha256="abc")
    run = dict(views=[dict(name="first"), dict(source_index=2)], targets_sha256="abc")
    check_split(reference, run, [3])
    with pytest.raises(ValueError, match="already used"):
        check_split(reference, run, [2])
    with pytest.raises(ValueError, match="original calibrated"):
        check_split(reference, {**run, "targets_sha256": "different"}, [3])


def test_prepared_motion_only_settings_are_optional() -> None:
    """Old checkpoints keep both sampling and motion off."""
    cfg = V3Config()
    assert cfg.video_sampling is None and not cfg.use_masks and cfg.motion_threshold_px == 0


def test_yolo_receives_bgr_and_vehicle_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the optional model input convention without a detector download."""
    import sys
    from types import SimpleNamespace

    from sphereforge.stages.stage02_cubemap.masking import generate_yolo_masks

    class Boxes:
        cls = torch.tensor([0])
        conf = torch.tensor([1.0])
        xyxy = torch.tensor([[0, 0, 2, 2]])

        def __len__(self) -> int:
            return len(self.cls)

    class Detector:
        def __init__(self) -> None:
            self.names = {0: "car"}

        def __call__(self, image: np.ndarray, verbose: bool) -> list:
            np.testing.assert_array_equal(image[0, 0], [0, 0, 255])
            return [SimpleNamespace(boxes=Boxes(), masks=None)]

    module = SimpleNamespace(YOLO=lambda name: Detector())
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    rgb = np.zeros((4, 4, 3), np.uint8)
    rgb[..., 0] = 255
    mask = generate_yolo_masks([rgb], classes=["vehicle"])[0]
    assert mask[0, 0] == 255 and mask[3, 3] == 0


def test_sampling_reproduces_stage2_color_and_geometry() -> None:
    """Decoded BGR frames must reproduce the original registered RGB crops."""
    from sphereforge.stages.stage02_cubemap.cubemap import extract_perspective_view

    rgb = np.random.default_rng(0).integers(0, 256, size=(80, 160, 3), dtype=np.uint8)
    camera = {"name": "pano", "yaw_deg": 35, "pitch_deg": -20}
    rig = {"cameras": [camera], "fov": 90, "overlap": 15, "crop_resolution": 64}
    view = {"pano": {"width": 32, "height": 32}}
    maps = {}
    for image in (rgb, 255 - rgb):
        target = extract_perspective_view(image, 35, -20, 105)
        target = cv2.resize(cv2.resize(target, (64, 64)), (32, 32), interpolation=cv2.INTER_AREA)
        crop = sampling.project_frame(rig, view, image[..., ::-1], maps)
        np.testing.assert_array_equal(crop["pano"], target)


def test_validation_report_has_export_identity_and_safe_local_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two exports can share a checkpoint. Preserve exact PLY identity in the report."""
    import json

    from sphereforge.config import SphereForgeConfig
    from sphereforge.v3 import validate

    paths = [tmp_path / "original", tmp_path / "filtered"]
    for path in paths:
        (path / "export").mkdir(parents=True)
        (path / "export/final.ply").write_bytes(path.name.encode())
        scene = {"run_id": "shared", "targets_sha256": "same", "views": []}
        (path / "scene.json").write_text(json.dumps(scene))
    sampling_config = VideoSamplingConfig(video="clip.mp4", reserve_indices=[3])
    cfg = SphereForgeConfig(v3=V3Config(video_sampling=sampling_config))
    monkeypatch.setattr(validate, "_video_views", lambda *_: ([], [{"source_index": 3}]))
    monkeypatch.setattr(
        validate,
        "evaluate",
        lambda *_, **kw: dict(mean_psnr_db=23.0, views=[{"name": "</script>"}]),
    )
    out = tmp_path / "compare"
    out.mkdir()
    report = validate.validate_exports(cfg, paths[0], (paths[1],), out)
    a, b = report["runs"].values()
    assert a["run_id"] == b["run_id"] and a["ply_sha256"] != b["ply_sha256"]
    page = (out / "review.html").read_text(encoding="utf-8")
    assert "__REPORT__" not in page and r"\u003c/script>" in page
    assert json.loads((out / "validation.json").read_text()) == report
    with pytest.raises(ValueError, match="empty validation"):
        validate.validate_exports(cfg, paths[0], (paths[1],), out)


def test_midpoint_pose_uses_camera_center_and_geodesic_rotation() -> None:
    """Translating a rotating camera requires interpolating its world center."""
    from sphereforge.v3.validate import _interpolate

    right = np.eye(4)
    right[:3, :3] = cv2.Rodrigues(np.array([0, np.pi / 2, 0]))[0]
    right[:3, 3] = -right[:3, :3] @ [2, 0, 0]
    a = dict(viewmat=np.eye(4), center=[0, 0, 0])
    b = dict(viewmat=right, center=[2, 0, 0])
    mid = _interpolate(a, b, 0.5).numpy()
    np.testing.assert_allclose(np.linalg.inv(mid)[:3, 3], [1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(mid[:3, :3], cv2.Rodrigues(np.array([0, np.pi / 4, 0]))[0])
