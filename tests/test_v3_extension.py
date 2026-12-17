"""Synthetic checks for the V3.4 training-only registration and transfer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from sphereforge.v3 import extension, sampling
from sphereforge.v3.alignment import Similarity, align_rigs


def _view(x: float, degrees: float = 0.0, sensor: str = "cam") -> dict:
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", degrees, degrees=True).as_matrix()
    pose[:3, 3] = -pose[:3, :3] @ np.array([x, 0, 0])
    return dict(
        center=[x, 0, 0],
        viewmat=pose.tolist(),
        name=f"{sensor}/a.png",
        frame="a.png",
        id=1,
        K=np.eye(3).tolist(),
        scale=[1, 1],
        fov=90,
        width=32,
        height=32,
        split="train",
    )


def _similarity() -> Similarity:
    return Similarity(
        2.3, Rotation.from_rotvec([0.2, -0.4, 0.1]).as_matrix(), np.array([1, -2, 0.5])
    )


def test_alignment_on_straight_path_rejects_a_bad_pose():
    local = {i: {"cam": _view(i, 10 * i)} for i in range(9)}
    expected = _similarity()
    ref = {i: {"cam": expected.camera(v["cam"])} for i, v in local.items()}
    ref[4]["cam"] = _view(4, 66)
    sim, report = align_rigs(ref, local, 0.02)
    assert report["inliers"] == 8
    assert report["residuals"][4]["accepted"] is False
    assert sim.scale == pytest.approx(expected.scale)
    np.testing.assert_allclose(sim.rotation, expected.rotation, atol=1e-7)
    np.testing.assert_allclose(sim.offset, expected.offset, atol=1e-7)


def test_similarity_preserves_calibrated_pixels():
    sim = _similarity()
    v = _view(1, 20)
    p = np.array([[1.5, 0.3, 3.0], [0.5, -0.2, 4.0]])

    def project(row, xyz):
        cam = (xyz - np.asarray(row["center"])) @ np.array(row["viewmat"])[:3, :3].T
        return cam[:, :2] / cam[:, 2:]

    np.testing.assert_allclose(project(v, p), project(sim.camera(v), sim.points(p)), atol=1e-7)


def test_alignment_rejects_degeneracy_holdouts_and_wrong_rig():
    local = {i: {"cam": _view(i)} for i in range(5)}
    same = {i: {"cam": _view(0)} for i in range(5)}
    with pytest.raises(ValueError, match="translation"):
        align_rigs(same, local, 0.02)
    same[0]["cam"]["split"] = "test"
    with pytest.raises(ValueError, match="training"):
        align_rigs(same, local, 0.02)
    other = {i: {"cam": _view(i, 20 * i)} for i in range(5)}
    with pytest.raises(ValueError, match="Unreliable"):
        align_rigs(other, local, 0.02)
    local[0]["right"] = _view(0, 90)
    other[0]["right"] = _view(0, 82)
    with pytest.raises(ValueError, match="sensor"):
        align_rigs(other, local, 0.02)


def test_extension_blocks_all_split_types():
    ids = {f"{i}.png": i for i in range(5)}
    parent = {
        "sampling": {"original_indices": ids},
        "excluded": [],
        "settings": {"refinement": {"geometry": {"reserve_indices": [6]}}},
        "views": [dict(frame="4.png", split="test"), dict(source_index=7, split="train")],
    }
    ext = SimpleNamespace(indices=[0, 1, 2, 3, 9], reserve_indices=[8])
    cfg = SimpleNamespace(
        v3=SimpleNamespace(
            refinement=SimpleNamespace(extension=ext),
            video_sampling=SimpleNamespace(reserve_indices=[5]),
        )
    )
    assert extension.extension_indices(cfg, parent) == [0, 1, 2, 3, 9]
    with pytest.raises(ValueError, match="geometry run"):
        extension.extension_indices(cfg, {**parent, "settings": {}})
    later = {**parent, "sampling": {"original_indices": {k: i + 10 for k, i in ids.items()}}}
    with pytest.raises(ValueError, match="original shot"):
        extension.extension_indices(cfg, later)
    for bad in (4, 5, 6, 8):
        ext.indices = [0, 1, 2, 3, bad, 9]
        with pytest.raises(ValueError, match="protected"):
            extension.extension_indices(cfg, parent)
    ext.indices = [0, 1, 2, 9, 10]
    with pytest.raises(ValueError, match="anchors"):
        extension.extension_indices(cfg, parent)


def test_turn_samples_use_only_new_intervals_and_protect_validation():
    path = {i: {"cam": _view(0, degrees)} for i, degrees in [(0, -40), (4, 0), (10, 50), (16, 51)]}
    found = extension.turn_samples(path, 4, {5, 7}, 4)
    assert found and set(found) <= {6, 8, 9}
    assert all(pair == (4, 10) for pair in found.values())


def test_add_cameras_keeps_original_and_deduplicates_extra():
    first = _view(0)
    scene = {
        "sampling": {"original_indices": {"a.png": 0}},
        "views": [first, {**_view(1), "source_index": 1, "id": 2}],
    }
    path = {i: {"cam": _view(i)} for i in range(3)}
    extra, updated = extension._add_cameras(scene, path, _similarity(), True)
    assert [v["source_index"] for v in extra] == [2] and updated == [1]
    assert len(scene["views"]) == 3 and first == _view(0)
    assert extra[0]["id"] == 3 and "src000000002" in extra[0]["frame"]


def test_seeds_scale_and_dc_and_near_duplicate_rejection():
    params = dict(
        positions=torch.zeros(1, 3),
        scales=torch.zeros(1, 3),
        opacities=torch.zeros(1),
        rotations=torch.zeros(1, 4),
        colors=torch.zeros(1, 4, 3),
    )
    seeds = dict(
        positions=torch.tensor([[0.0, 0, 0], [2, 0, 0]]),
        scales=torch.zeros(2, 3),
        colors=torch.ones(2, 3),
        opacities=torch.zeros(2),
    )
    merged = extension.merge_seeds(params, seeds, Similarity(2.0, np.eye(3), np.zeros(3)), 0.3)
    assert merged["positions"].tolist() == [[0.0, 0, 0], [4.0, 0, 0]]
    assert float(merged["scales"][1, 0].exp()) == pytest.approx(0.3)
    assert torch.count_nonzero(merged["colors"][1, 1:]) == 0
    assert float(merged["colors"][1, 0, 0]) == pytest.approx(0.5 / 0.28209479)


def test_retry_initialization_keeps_inlier_gate(monkeypatch):
    anchor = {i: {"cam": _view(i, d)} for i, d in [(0, 0), (2, 12), (6, 20), (8, 21)]}
    calls = []

    def fit(left, right, t, images, model, minimum):
        calls.append((t, minimum))
        return None

    monkeypatch.setattr(sampling, "decode_indices", lambda *args: [(4, None)])
    monkeypatch.setattr(sampling, "project_frame", lambda *args: {})
    monkeypatch.setattr(sampling, "_fit_frame", fit)
    opt = SimpleNamespace(video=None, min_inliers=80)
    with pytest.raises(ValueError, match="No additional pose"):
        sampling.append_samples(
            opt,
            {},
            {"images": {1: {}}},
            [],
            {"views": [_view(0)]},
            anchor,
            {4: (2, 6)},
            retry_turns=True,
        )
    assert calls[0] == (0.5, 80) and len(calls) == 2
    assert 0.5 < calls[1][0] < 1 and calls[1][1] == 80


def test_independent_anchor_check_does_not_fit_free_frames():
    from sphereforge.v3.alignment import check_anchors

    local = {i: {"cam": _view(i)} for i in range(6)}
    old = {i: {"cam": _view(i)} for i in range(6)}
    fixed = {0, 1, 2, 5}
    old[4]["cam"] = _view(4.05, 0.4)
    result = check_anchors(old, local, fixed, 0.02)
    assert result["center_rms"] == pytest.approx(0.05 / np.sqrt(2))
    assert result["median_rotation_deg"] == pytest.approx(0.2)
    old[4]["cam"] = _view(4.5, 2.0)
    with pytest.raises(ValueError, match="Anchor deviations"):
        check_anchors(old, local, fixed, 0.02)


def test_bundle_initialization_uses_rig_orientation_not_curvature():
    from sphereforge.v3.bundle import initial_transform

    sim = _similarity()
    xyz = np.array([[i, 0, 0] for i in range(6)])
    rotations = np.repeat(sim.rotation[None], len(xyz), axis=0)
    t = initial_transform(xyz, sim.points(xyz), rotations)
    np.testing.assert_allclose(t[:, :3], sim.scale * sim.rotation)
    np.testing.assert_allclose(t[:, 3], sim.offset)
    with pytest.raises(ValueError, match="translation"):
        initial_transform(xyz * 0, sim.points(xyz), rotations)


def test_validation_rejects_frames_only_used_by_earlier_rounds():
    from sphereforge.v3.validate import check_split

    original = {"views": [_view(0)], "targets_sha256": "sample"}
    scene = {
        **original,
        "refinement": {"extension": {"registered": [10, 15], "inherited_indices": [11]}},
    }
    for frame in [10, 11]:
        with pytest.raises(ValueError, match="already used"):
            check_split(original, scene, [frame])
    check_split(original, scene, [12])


def test_continuation_requires_same_base_and_disjoint_test_split():
    ext = SimpleNamespace(indices=[10, 12, 16, 18, 20], reserve_indices=[17])
    cfg = SimpleNamespace(
        v3=SimpleNamespace(
            refinement=SimpleNamespace(extension=ext, crop_width=640),
            video_sampling=SimpleNamespace(reserve_indices=[4]),
        )
    )
    previous = dict(
        views=[dict(source_index=13)],
        refinement=dict(
            parent_run_id="abc", train_width=640, extension=dict(registered=ext.indices)
        ),
    )
    extension.check_continuation(cfg, previous, "abc")
    with pytest.raises(ValueError, match="exact base"):
        extension.check_continuation(cfg, previous, "def")
    previous["views"].append(dict(source_index=17))
    with pytest.raises(ValueError, match="protected"):
        extension.check_continuation(cfg, previous, "abc")


def test_new_centers_keep_the_original_tube_size():
    first = [{**_view(i), "frame": str(i)} for i in range(4)]
    extended = [*first, {**_view(10), "frame": "4"}]
    assert extension.path_radius(first) == pytest.approx(1.5)
    assert extension.path_radius(extended) == pytest.approx(6.8)


def test_inspect_snapshot_rejects_wrong_run_and_nonfinite_state():
    from sphereforge.v3.snapshot import check_checkpoint

    scene = dict(run_id="a", training={"iterations": 40})
    state = dict(
        version=3,
        run_id="a",
        next_step=12,
        params={
            k: torch.ones(4) for k in ("positions", "colors", "opacities", "rotations", "scales")
        },
    )
    check_checkpoint(scene, state)
    with pytest.raises(ValueError, match="belong"):
        check_checkpoint(scene, {**state, "run_id": "b"})
    with pytest.raises(ValueError, match="step"):
        check_checkpoint(scene, {**state, "next_step": 41})
    state["params"]["positions"][0] = float("nan")
    with pytest.raises(ValueError, match="invalid splats"):
        check_checkpoint(scene, state)


def test_track_check_requires_independent_timestamps():
    from sphereforge.v3.track_check import supported_tracks

    points = {1: dict(x=0, y=1, z=5), 2: dict(x=0, y=1, z=2)}
    images = {
        i: dict(name=f"{i}/frame_{t}.png", point3D_ids=[1, 2] if t != 3 else [1, -1])
        for i, t in enumerate([1, 1, 2, 3])
    }
    assert supported_tracks(images, points) == {1: [0, 1, 5]}


def test_track_check_uses_optical_depth_and_filters_unreliable_pixels():
    from sphereforge.v3.track_check import depth_ratios

    image = dict(
        point3D_ids=[1, 2, 3, 4, 5, 6], xy=[[1.5, 1.5], [2, 2], [0, 0], [0, 0], [3, 0], [0, 0]]
    )
    points = {1: [4, 3, 2], 2: [5, 4, 2], 3: [1, 0, -2], 4: [7, 8, 1], 5: [4, 0, 1]}
    depth = np.ones((3, 3))
    alpha = np.ones_like(depth)
    alpha[2, 2] = 0.5
    assert depth_ratios(_view(1), image, points, depth, alpha).tolist() == [0.5]
    assert not len(depth_ratios(_view(1), image, {}, depth, alpha))
