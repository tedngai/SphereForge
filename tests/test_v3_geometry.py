"""Regression tests for training-only V3.3 geometry and trajectory diagnostics."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from sphereforge.config import GeometryConfig
from sphereforge.stages.stage06_optimization.training_loop import track_depth_loss
from sphereforge.v3 import geometry, triangulation, validate, visibility, walkthrough


def _view(i=0, rotation=0.0, x=0.0):
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_euler("y", rotation, degrees=True).as_matrix()
    mat[:3, 3] = -mat[:3, 0] * x
    return dict(
        frame=f"{i}.png",
        name=f"cam/{i}.png",
        split="train",
        rig=True,
        width=12,
        height=12,
        K=torch.tensor([[10.0, 0, 6], [0, 10.0, 6], [0, 0, 1.0]]),
        viewmat=mat,
        center=[x, 0, 0],
        scale=[1, 1],
    )


def _params(n):
    return dict(
        positions=torch.ones(n, 3),
        colors=torch.zeros(n, 4, 3),
        scales=torch.zeros(n, 3),
        rotations=torch.zeros(n, 4),
        opacities=torch.zeros(n),
    )


def test_rotations_drive_sampling_without_breaking_holdouts_or_cuts():
    cfg = GeometryConfig(extra_frames=10, reserve_indices=[2])
    original = {0: _view(), 5: _view(5, 20), 9: _view(9, 40)}
    found = geometry.coverage_samples(cfg, original, original, {1, 4}, {7})
    assert found == {3: (0, 5)}
    assert not geometry.coverage_samples(cfg, original, {0: _view(), 5: _view(5, 1)}, set(), set())


def test_three_ray_intersection_and_bad_track_rejection():
    cameras = [(np.diag([150.0, 150.0, 1.0]), np.array([x, 0.0, 0.0])) for x in (-0.2, 0.0, 0.2)]
    xyz = np.array([[0.2, 0.3, 4.0], [0.0, 0.0, -4.0], [0.0, 0.0, 4.0], [0.0, 0.0, 80.0]])
    uvz = np.stack([(xyz - center) @ proj.T for proj, center in cameras])
    uv = uvz[:, :, :2] / uvz[:, :, 2:]
    uv[2, 2, 1] += 9.0
    valid, found, z = triangulation.triangulate(cameras, uv, 20)
    assert valid.tolist() == [True, False, False, False]
    np.testing.assert_allclose(xyz[0], found[0], atol=1e-6)
    assert z[0] == pytest.approx(4)
    with pytest.raises(ValueError, match="three"):
        triangulation.triangulate(cameras[:2], uv[:2], 1)


def test_tracks_exclude_evaluation_cameras():
    with pytest.raises(ValueError, match="training"):
        triangulation.collect_tracks([{**_view(), "split": "validation"}])


def test_seed_limits_existing_coverage_and_sh_convention():
    p = _params(1)
    xyz = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [2.0, 2.0, 2.0]])
    seeded = triangulation.seed_surface(p, xyz, np.ones_like(xyz) * 255, np.full(3, 0.01), 20)
    assert seeded["positions"].shape == (2, 3)
    assert seeded["colors"][1, 0, 0] == pytest.approx(0.5 / 0.28209479)
    assert torch.count_nonzero(seeded["colors"][1, 1:]) == 0
    assert seeded["rotations"][1].tolist() == [1, 0, 0, 0]
    assert p["positions"].shape == (1, 3)
    assert triangulation.seed_surface(p, xyz, xyz, np.ones(3), 0) is p


def test_depth_gradients_ignore_uncovered_and_invalid_samples():
    z = torch.tensor([1.0, 3.0, 0.0, float("nan"), 4.0], requires_grad=True)
    loss = track_depth_loss(
        z, torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0]), (torch.arange(5), torch.full((5,), 2.0))
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert z.grad[0] < 0 and z.grad[1] > 0
    assert z.grad[2:].tolist() == [0, 0, 0]
    assert track_depth_loss(z, torch.zeros(5), (torch.arange(5), z.detach())) == 0


def test_support_overrides_free_space_and_sensors_share_one_vote():
    views = [{**_view(i), "tracks": (torch.tensor([78]), torch.tensor([4.0]))} for i in range(3)]
    xyz = np.array([[0, 0, 1.0], [0, 0, 4.0], [0, 0, -1.0]])
    assert visibility.free_space_votes(xyz, np.zeros(3), views * 2).tolist() == [3, 0, 0]
    views.append({**_view(4), "tracks": (torch.tensor([78]), torch.tensor([1.0]))})
    assert not visibility.free_space_votes(xyz, np.zeros(3), views).any()
    with pytest.raises(ValueError, match="training"):
        visibility.free_space_votes(xyz, np.zeros(3), [{**_view(), "split": "test"}])


def test_unsafe_pruning_retries_and_rolls_back(monkeypatch):
    views = [_view(0, x=-1.0), _view(1, x=1.0)]
    p = _params(100)
    p["positions"][:, 1:] = 0
    monkeypatch.setattr(visibility, "free_space_votes", lambda *args: np.array([3, 6] + [0] * 98))
    scores = iter([24.0, 23.0, 23.96])
    monkeypatch.setattr(visibility, "_fixed_psnr", lambda *args: next(scores))
    kept, report = visibility.filter_floaters(p, views)
    assert report["proposed"] == 2 and report["removed"] == 1
    assert len(kept["positions"]) == 99
    scores = iter([24.0, 23.0, 23.0])
    assert visibility.filter_floaters(p, views)[0] is p


def test_clear_before_training_requires_a_small_removal():
    train = [_view(0, x=-1.0), _view(1, x=1.0)]
    p = _params(100)
    p["positions"][0] = 0.0
    assert len(geometry.clear_training_path(p, train, 0.05)["positions"]) == 99
    p["positions"][:5] = 0.0
    with pytest.raises(ValueError, match="3%"):
        geometry.clear_training_path(p, train, 0.05)


def test_path_uses_only_verified_training_poses_and_monotone_progress():
    ids = {"0.png": 0, "1.png": 1, "5.png": 5, "6.png": 6}
    views = [
        _view(0, 0),
        _view(1, 4),
        {**_view(5, 40), "split": "test"},
        {**_view(4, 9), "source_index": 4},
        _view(6, 10),
    ]
    scene = dict(sampling=dict(original_indices=ids), views=views)
    path = validate.training_path(scene, ids, 24)
    assert sorted(path) == [0, 1, 4, 6]
    assert path[0]["cam"]["K"][0, 0] == 20
    fractions = [validate.motion_fraction(path, sorted(path), 2, t) for t in np.linspace(0, 1, 100)]
    assert fractions[0] == 0 and fractions[-1] == 1 and min(np.diff(fractions)) >= 0
    assert fractions[50] > 0.5
    assert torch.allclose(
        walkthrough._pose(path, sorted(path), 1, "cam"), torch.tensor(views[1]["viewmat"]).float()
    )
    with pytest.raises(ValueError, match="timestamps"):
        validate.training_path(scene, {}, 24)


def test_sideways_depth_and_temporal_metrics():
    depth = torch.ones(3, 4)
    data = walkthrough.depth_agreement(depth, depth, depth, depth, 1.0)
    assert data["overlap"] == pytest.approx(0.75)
    assert data["disagreement_10pct"] == 0
    bad = walkthrough.depth_agreement(depth, depth, depth * 2, depth, 1.0)
    assert bad["disagreement_10pct"] == 1
    assert "median_relative_error" not in walkthrough.depth_agreement(
        depth, depth * 0, depth, depth, 0.0
    )
    assert walkthrough.temporal_error(np.array([255]), np.array([-255])) == 510


def test_legacy_rasterizer_converts_accumulated_depth(monkeypatch):
    from sphereforge.stages.stage06_optimization import training_loop

    def rasterize(**kw):
        if kw["render_mode"] == "RGB+ED":
            raise ValueError("old build")
        colors = torch.ones(1, 3, 3, 4)
        return colors, torch.full((1, 3, 3, 1), 0.25), {}

    monkeypatch.setattr(training_loop, "_gsplat_rasterization", rasterize)
    _, depth, _ = training_loop.render_gaussians(
        means=torch.zeros(1, 3),
        quats=torch.ones(1, 4),
        scales=torch.ones(1, 3),
        opacities=torch.ones(1),
        colors=torch.ones(1, 4, 3),
        viewmat=torch.eye(4),
        K=torch.eye(3),
        image_width=3,
        image_height=3,
        fov=90,
        sh_degree=1,
    )
    assert torch.all(depth == 4.0)


def test_pose_diagnostic_rejects_overlap_before_decoding(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    rig = tmp_path / "cubemaps"
    rig.mkdir()
    (rig / "panorama_rig.json").write_text(json.dumps({}), encoding="utf-8")
    original = dict(views=[_view(0), _view(2)])
    ids = {"0.png": 0, "2.png": 2}
    path = dict(
        sampling=dict(original_indices=ids),
        views=[*original["views"], {**_view(1), "source_index": 1}],
    )
    config = SimpleNamespace(
        stage01=None,
        v3=SimpleNamespace(video_sampling=SimpleNamespace(video="sample", reserve_indices=[1])),
    )
    monkeypatch.setattr(validate, "match_timeline", lambda *args: ids)
    with pytest.raises(ValueError, match="overlaps"):
        validate._video_views(config, tmp_path, original, 384, path)
