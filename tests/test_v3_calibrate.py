"""V3.8 calibration, evaluation on denser paths and held-out motion checks."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest
import torch

from sphereforge.v3 import calibrate, parallax, seed_rig, validate, walkthrough


def _camera(t, sensor="cam"):
    mat = np.eye(4)
    mat[0, 3] = -t
    return dict(
        name=f"{sensor}/source_{t}.png",
        frame=f"source_{t}.png",
        source_index=t,
        width=64,
        height=64,
        scale=[1, 1],
        split="train",
        viewmat=mat.tolist(),
        center=[t, 0, 0],
        K=[[32, 0, 32], [0, 32, 32], [0, 0, 1]],
    )


def test_supplementary_poses_use_immediate_neighbors_only():
    assert calibrate.sample_gaps([1, 5, 7], [6, 3, 2], {4}) == {2: (1, 5), 3: (1, 5), 6: (5, 7)}


@pytest.mark.parametrize("requested", [[1], [2, 2], [4], [0], [8]])
def test_reject_registered_duplicate_reserved_or_extrapolated_times(requested):
    with pytest.raises(ValueError):
        calibrate.sample_gaps([1, 5, 7], requested, {4})


def test_new_brackets_recorded_without_changing_evaluation_pixels():
    scene = dict(views=[_camera(2), _camera(5), _camera(8)], sampling=dict(original_indices={}))
    v = dict(_camera(4), target_image=torch.ones(3, 64, 64))
    old = [dict(source_index=4, source_left=2, source_right=8, fraction=1 / 3)]
    with pytest.raises(ValueError, match="brackets"):
        validate.calibrated_views([v], old, scene, {}, 64)
    out, pairs = validate.calibrated_views([v], old, scene, {}, 64, resampled=True)
    assert pairs == [dict(source_index=4, source_left=2, source_right=5, fraction=2 / 3)]
    assert old[0]["source_right"] == 8
    assert out[0]["target_image"] is v["target_image"]
    assert out[0]["center"] == pytest.approx([4, 0, 0])
    assert out[0]["viewmat"][0, 3].item() == pytest.approx(-4)
    scene["views"].append(_camera(4))
    with pytest.raises(ValueError, match="unseen"):
        validate.calibrated_views([v], old, scene, {}, 64, resampled=True)


def test_walkthrough_needs_identical_span_and_all_intrinsics():
    old = {t: {"cam": _camera(t)} for t in [1, 7]}
    new = {t: {"cam": _camera(t)} for t in [1, 3, 7]}
    out = walkthrough.paired_paths(old, new, "cam", True, resampled=True)
    assert list(out[0]) == [1, 7] and list(out[1]) == [1, 3, 7]
    with pytest.raises(ValueError, match="endpoints"):
        walkthrough.paired_paths(old, {3: new[3], 7: new[7]}, "cam", True, resampled=True)
    new[3]["cam"]["K"][0][0] += 5
    with pytest.raises(ValueError, match="intrinsics"):
        walkthrough.paired_paths(old, new, "cam", True, resampled=True)


def test_projection_distinguishes_pose_from_depth():
    # One unit camera shift, focal 32 and z=4 give eight pixels of flow.
    a = np.array([[16.5, 32.5], [40.5, 50.5], [32.5, 48.5]])
    b = a - [8, 0]
    b[2, 1] += 2
    px, epi = parallax.motion_errors(_camera(0), _camera(1), a, b, np.array([4, 8, 4]))
    np.testing.assert_allclose(px, [0, 4, 2], atol=1e-6)
    np.testing.assert_allclose(epi, [0, 0, 2], atol=1e-6)
    _, epi = parallax.motion_errors(_camera(0), _camera(0), a, b, np.full(3, 4))
    assert np.isnan(epi).all()


def test_shared_coverage_keeps_failed_predictions(monkeypatch):
    a = np.column_stack([np.arange(30, 42), np.full(12, 30)]) + 0.5
    monkeypatch.setattr(parallax, "correspondences", lambda *_: (a, a - [8, 0]))
    views = [
        dict(_camera(i), target_image=torch.zeros(3, 64, 64, dtype=torch.uint8)) for i in (0, 1)
    ]
    check = parallax.MotionCheck(views)
    lookup = {v["name"]: v for v in views}
    for i, name in enumerate(["first", "second"]):
        alpha = torch.ones(64, 64)
        alpha[30, 30 + i] = 0
        check.observe(name, lookup, views[0], torch.full((64, 64), 4.0 + 4 * i), alpha)
    out = check.report(["first", "second"])
    assert out["shared"] == 10 and out["tracked"] == 12
    assert out["runs"]["first"]["fraction_within_3px"] == 1
    assert out["runs"]["second"]["fraction_within_3px"] == 0
    row = out["pairs"][0]
    assert row["tracked"] == 12 and row["shared"] == 10
    assert row["runs"]["first"]["within_3px"] == 10
    assert row["runs"]["second"]["within_3px"] == 0
    json.dumps(out, allow_nan=False)


def test_flow_on_synthetic_translation_and_empty_frames():
    a = np.random.default_rng(3).integers(0, 255, (256, 256), dtype=np.uint8)
    x, y = parallax.correspondences(a, np.roll(a, 4, axis=1))
    assert len(x) >= 30
    np.testing.assert_allclose(np.median(y - x, axis=0), [4, 0], atol=0.2)
    blank = np.zeros_like(a)
    assert not len(parallax.correspondences(blank, blank)[0])
    with pytest.raises(ValueError, match="No reliable"):
        parallax.MotionCheck([_camera(2), _camera(20)])


def test_seed_pose_interpolates_in_world_coordinates():
    path = {i: {"cam": _camera(i)} for i in [2, 6]}
    path[6]["cam"]["viewmat"][:2] = [[0, -1, 0, 0], [1, 0, 0, -6]]
    poses = seed_rig.initial_poses(path, [2, 4, 6], "cam")
    for i, p in poses.items():
        np.testing.assert_allclose(-p[:, :3].T @ p[:, 3], [i, 0, 0], atol=1e-6)
    assert poses[4][0, 0] == pytest.approx(np.sqrt(0.5))
    with pytest.raises(ValueError, match="entire"):
        seed_rig.initial_poses(path, [1], "cam")
    with pytest.raises(ValueError, match="sensor"):
        seed_rig.initial_poses(path, [5], "absent")


def test_feature_copy_checks_identity_before_reading_database(tmp_path):
    src, dest = tmp_path / "source", tmp_path / "dest"
    for folder in [src, dest]:
        (folder / "colmap").mkdir(parents=True)
    stamp = dict(width=512, parent="base", source="hash", indices=[1, 4])
    (src / "timeline.json").write_text(json.dumps(stamp))
    for key in stamp:
        with pytest.raises(ValueError, match="different"):
            seed_rig.reuse_matches(src, dest, {**stamp, key: None})
    with pytest.raises(ValueError, match="outside"):
        seed_rig.reuse_matches(src, src, stamp)
    db = src / "colmap/database.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE two_view_geometries (rows INTEGER)")
        with pytest.raises(ValueError, match="verified"):
            seed_rig.reuse_matches(src, dest, stamp)
        conn.execute("INSERT INTO two_view_geometries VALUES (25)")
        conn.commit()
    (src / "cubemaps").mkdir()
    (src / "cubemaps/test").write_bytes(b"frame")
    seed_rig.reuse_matches(src, dest, stamp)
    assert (dest / "cubemaps/test").read_bytes() == b"frame"
    with closing(sqlite3.connect(dest / "colmap/database.db")) as conn:
        assert conn.execute("SELECT * FROM two_view_geometries").fetchall() == [(25,)]


def test_prior_must_match_base_video_and_reservations(tmp_path, monkeypatch):
    video = tmp_path / "input"
    video.write_bytes(b"frames")
    scene = dict(
        run_id="prior",
        refinement=dict(base_run_id="base"),
        sampling=dict(original_indices={}),
        views=[_camera(2), _camera(4)],
    )
    meta = dict(inherited_indices=[1])
    monkeypatch.setattr(seed_rig, "calibration", lambda _: (scene, {}, meta, video))
    monkeypatch.setattr(seed_rig, "selection", lambda *_: [2, 4])
    stamp = dict(parent="base", indices=[2, 3, 4])
    stamp["source"] = seed_rig.fingerprint([video], stamp)
    path, prior_id = seed_rig.verified_path(tmp_path, stamp, {5})
    assert sorted(path) == [2, 4] and prior_id == "prior"
    for index in (1, 2, 3):
        with pytest.raises(ValueError, match="protected"):
            seed_rig.verified_path(tmp_path, stamp, {index})
    with pytest.raises(ValueError, match="base"):
        seed_rig.verified_path(tmp_path, dict(stamp, parent="other"), set())
    video.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="video"):
        seed_rig.verified_path(tmp_path, stamp, set())


def test_rig_comparison_separates_absolute_rotation_from_local_change():
    a = {i: {"cam": _camera(i)} for i in [2, 4, 6]}
    b = {i: {"cam": _camera(i)} for i in [2, 4, 6]}
    for i in (4, 6):
        b[i]["cam"]["viewmat"][:2] = [[0, -1, 0, 0], [1, 0, 0, -i]]
    b[6]["cam"]["center"][1] = 1
    b[6]["cam"]["viewmat"][0][3] = 1
    rows = calibrate.pose_differences(a, b, [2, 4, 6])
    assert rows[0]["rotation_deg"] == 0
    assert rows[1]["relative_rotation_deg"] == pytest.approx(90)
    assert rows[2]["rotation_deg"] == pytest.approx(90)
    assert rows[2]["relative_rotation_deg"] == pytest.approx(0)
    assert rows[2]["center_shift"] == 1
    b[4]["other"] = _camera(4, "other")
    with pytest.raises(ValueError, match="coverage"):
        calibrate.pose_differences(a, b, [2, 4, 6])
    with pytest.raises(ValueError, match="ordered"):
        calibrate.pose_differences(a, b, [6, 4])
