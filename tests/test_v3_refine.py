"""Training-only source recropping, rig alignment and warm-start recovery."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest
import torch

from sphereforge.config import Stage06Config
from sphereforge.stages.stage06_optimization import training_loop
from sphereforge.v3 import pose, refine
from sphereforge.v3.prepare import fingerprint

if TYPE_CHECKING:
    from pathlib import Path


def _view(idx: int = 0) -> dict:
    return dict(
        frame="a.png",
        name=f"pano{idx}/a.png",
        width=32,
        height=32,
        K=torch.tensor([[18.0, 0.0, 15.0], [0.0, 18.0, 17.0], [0.0, 0.0, 1.0]]),
        scale=[1, 1],
        viewmat=torch.eye(4),
        center=[0, 0, 0],
        fov=90,
        split="train",
        rig=True,
        target_image=torch.zeros(3, 32, 32, dtype=torch.uint8),
    )


def test_high_resolution_uses_source_and_leaves_original_intrinsics_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The larger targets contain real source texture absent from the small crops."""
    rng = np.random.default_rng(3)
    bgr = rng.integers(0, 256, size=(128, 256, 3), dtype=np.uint8)
    requested = []

    def decode(video: Path, indices: list[int]) -> list:
        requested.extend(indices)
        return [(idx, bgr) for idx in sorted(indices)]

    monkeypatch.setattr(refine, "decode_indices", decode)
    rig = dict(
        crop_resolution=32, fov=90, overlap=15, cameras=[dict(name="pano0", yaw_deg=0, pitch_deg=0)]
    )
    train = [_view(), {**_view(), "frame": "b.png", "source_index": 12}]
    original = train[0]["K"]
    digest = refine.recrop_training(tmp_path, rig, {"a.png": 10, "test.png": 11}, train, 64)
    assert requested == [10, 12] and len(digest) == 64
    assert train[0]["target_image"].shape == (3, 64, 64)
    assert train[0]["target_image"].float().std() > 1
    assert original[0, 2] == 15
    assert train[0]["K"].tolist() == [[36, 0, 30], [0, 36, 34], [0, 0, 1]]
    assert rig["crop_resolution"] == 32 and train[1]["scale"] == [2, 2]
    with pytest.raises(ValueError, match="larger"):
        refine.recrop_training(tmp_path, rig, {}, train, 64)
    with pytest.raises(ValueError, match="training"):
        refine.recrop_training(tmp_path, rig, {}, [{**_view(), "split": "test"}], 64)


def test_replayed_correction_preserves_rig_and_split() -> None:
    """A single shared world-space transform cannot change relative rotations."""
    a, b = _view(), _view(1)
    rot = cv2.Rodrigues(np.array([0.0, 1.2, 0.0]))[0]
    b["viewmat"][:3, :3] = torch.tensor(rot)
    delta = cv2.Rodrigues(np.array([0.01, 0.0, -0.002]))[0]
    center = [0.02, 0.01, 0.0]
    changes = {"a.png": dict(center=center, rotation=delta.tolist())}
    pose.adjust_training_rig([a, b], {}, cached=changes)
    x, y = (v["viewmat"].numpy() for v in [a, b])
    np.testing.assert_allclose(y[:3, :3] @ x[:3, :3].T, rot, atol=1e-6)
    for p in [x, y]:
        np.testing.assert_allclose(np.linalg.inv(p)[:3, 3], center, atol=1e-7)
    with pytest.raises(ValueError, match="nontraining"):
        pose.adjust_training_rig([a], {}, cached={"test.png": {}})
    with pytest.raises(ValueError, match="training"):
        pose.adjust_training_rig([{**b, "split": "test"}], {}, cached={})


def test_pose_fit_checks_separate_sensors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject an otherwise supported change if independent rig views get worse."""
    group = [_view(i) for i in range(12)]
    observed = set()
    errors = [0.1] * 4

    def render(model: dict, v: dict, matrix: torch.Tensor) -> tuple:
        value = 0.2 if matrix[0, 3] == 0 else errors.pop(0)
        return torch.full((3, 32, 32), value), None, None

    def track(view: dict, *args: object) -> tuple:
        observed.add(view["name"])
        return np.ones((50, 3)), np.ones((50, 2))

    monkeypatch.setattr(pose, "_render", render)
    monkeypatch.setattr(pose, "_tracks", track)
    monkeypatch.setattr(pose, "refine_pose", lambda *_: (np.array([0.001, 0, 0]), np.eye(3), {}))
    model = dict(means=torch.tensor(0))
    change = pose._fit(model, group, 1)
    assert change and change["guard_before"] > change["guard_after"]
    assert observed == {v["name"] for i, v in enumerate(group) if i % 3 != 2}
    errors.extend([0.0, 0.21, 0.21, 0.21])
    assert pose._fit(model, group, 1) is None


def test_parent_requires_completed_unchanged_run(tmp_path: Path) -> None:
    """The checkpoint and input reconstruction must match the same original scene."""
    model = tmp_path / "sparse"
    model.mkdir()
    source = model / "images.bin"
    source.write_bytes(b"geometry")
    scene = dict(
        model=str(model),
        views=[1],
        targets_sha256="x",
        sampling={"added": []},
        settings=dict(video_sampling={}),
        training=dict(iterations=10),
    )
    run_id = fingerprint([source], scene)
    (tmp_path / "scene.json").write_text(json.dumps(dict(scene, run_id=run_id)))
    checkpoint = tmp_path / "optimized/checkpoints/latest.pt"
    checkpoint.parent.mkdir(parents=True)
    params = dict(positions=torch.ones(4, 3), colors=torch.ones(4, 4, 3))
    cfg = Stage06Config(sh_degree=1)
    saved = dict(params=params, version=3, run_id=run_id, next_step=9)
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match="completed"):
        refine._parent_state(tmp_path, scene, cfg)
    torch.save(dict(saved, next_step=10), checkpoint)
    loaded, meta = refine._parent_state(tmp_path, scene, cfg)
    assert meta["parent_step"] == 10 and loaded["positions"].shape == (4, 3)
    with pytest.raises(ValueError, match="views"):
        refine._parent_state(tmp_path, dict(scene, views=[2]), cfg)
    with pytest.raises(ValueError, match="max_gaussians"):
        refine._parent_state(tmp_path, scene, Stage06Config(max_gaussians=3))
    source.write_bytes(b"other geometry")
    with pytest.raises(ValueError, match="manifest"):
        refine._parent_state(tmp_path, scene, cfg)


def test_refinement_shuffled_epoch_and_checkpoint_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupt mid-epoch and compare exactly against an uninterrupted CPU render."""
    monkeypatch.setattr(training_loop, "_HAS_GSPLAT", True)
    seen = []

    def render(**kw: object) -> tuple:
        seen.append(int(kw["viewmat"][0, 3]))
        return kw["colors"].mean().expand(3, 32, 32), None, None, {}

    def loss(im: torch.Tensor, gt: torch.Tensor, *args: object, **kw: object) -> torch.Tensor:
        return (im - gt).square().mean()

    monkeypatch.setattr(training_loop, "render_gaussians", render)
    monkeypatch.setattr(training_loop, "erp_weighted_loss", loss)
    train = [_view(i) for i in range(5)]
    for i, view in enumerate(train):
        view["viewmat"][0, 3] = i
        view["target_image"].fill_(i * 20)
    cfg = Stage06Config(
        iterations=10,
        densify_until_iter=0,
        sh_degree=0,
        checkpoint_every=3,
        prune_every=0,
        depth_reg_weight=0,
        d_normal_weight=0,
    )

    def fit(resume: bool) -> dict:
        params = dict(
            positions=torch.ones(4, 3),
            colors=torch.full((4, 1, 3), 0.2),
            opacities=torch.zeros(4),
            scales=torch.zeros(4, 3),
            rotations=torch.ones(4, 4),
        )
        return training_loop.train_gaussians(
            params, train, cfg, "cpu", tmp_path, run_id="test", resume=resume, refinement_lr=0.35
        )

    torch.manual_seed(13)
    save = torch.save

    def capture(state: dict, file: Path) -> None:
        if state["next_step"] == 3:
            save(state, tmp_path / "third.pt")
        save(state, file)

    monkeypatch.setattr(torch, "save", capture)
    expected = fit(False)
    assert sorted(seen[:5]) == sorted(seen[5:]) == list(range(5))
    suffix = seen[3:]
    seen.clear()
    (tmp_path / "third.pt").replace(tmp_path / "latest.pt")
    torch.manual_seed(19)
    result = fit(True)
    assert seen == suffix
    assert float(result["colors"].mean()) > 0.18
    for key, value in expected.items():
        torch.testing.assert_close(value, result[key], rtol=0, atol=0)


def test_validation_grid_uses_identical_high_resolution_for_all_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Project at the explicit evaluation size without changing the reference calibration."""
    from sphereforge.config import SphereForgeConfig, V3Config, VideoSamplingConfig
    from sphereforge.v3 import validate

    rig = dict(
        crop_resolution=32, fov=90, overlap=15, cameras=[dict(name="pano0", yaw_deg=0, pitch_deg=0)]
    )
    (tmp_path / "cubemaps").mkdir()
    (tmp_path / "cubemaps/panorama_rig.json").write_text(json.dumps(rig))
    a = _view()
    b = {**a, "frame": "b.png", "name": "pano0/b.png", "center": [0.02, 0, 0]}
    monkeypatch.setattr(validate, "match_timeline", lambda *_: {"a.png": 0, "b.png": 2})
    monkeypatch.setattr(
        validate, "decode_indices", lambda *_: [(1, np.zeros((64, 128, 3), dtype=np.uint8))]
    )
    sample = VideoSamplingConfig(video="test.mp4", reserve_indices=[1])
    cfg = SphereForgeConfig(v3=V3Config(video_sampling=sample))
    views, _ = validate._video_views(cfg, tmp_path, dict(views=[a, b]), 64)
    assert a["width"] == 32 and views[0]["target_image"].shape == (3, 64, 64)
    torch.testing.assert_close(views[0]["K"][:2], a["K"][:2] * 2)
    assert views[0]["viewmat"][0, 3].item() == pytest.approx(-0.01)
    sample.reserve_indices = [2]
    with pytest.raises(ValueError, match="reconstructed timestamp"):
        validate._video_views(cfg, tmp_path, dict(views=[a, b]), 64)


def test_structural_similarity_reports_exact_and_blurred_renders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frame scores measure the actual render against the unmasked target."""
    from sphereforge.v3 import pipeline

    data = dict(
        positions=np.ones((1, 3)),
        rotations=np.ones((1, 4)),
        opacities=np.ones(1),
        scales=np.ones((1, 3)),
        sh_coeffs=None,
        colors=np.ones((1, 3)),
    )
    monkeypatch.setattr(pipeline, "read_ply", lambda _: data)
    v = _view()
    v["target_image"][:, ::2, ::2] = 255
    render = v["target_image"].float() / 255

    def fake(**kw: object) -> tuple:
        return render, None, torch.ones(32, 32)

    monkeypatch.setattr(pipeline, "render_gaussians", fake)
    exact = pipeline.evaluate(tmp_path, [v], exported=True, device="cpu")
    assert exact["mean_ssim"] == pytest.approx(1.0)
    render = torch.full_like(render, 0.25)
    wrong = pipeline.evaluate(tmp_path, [v], exported=True, device="cpu")
    assert wrong["views"][0]["ssim"] < 0.1
