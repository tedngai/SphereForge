"""V3.7 camera correction, held-out matches and comparisons after recalibration."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from sphereforge.v3 import drift, local, validate, walkthrough
from sphereforge.v3.extension import rig_folder


def camera(t=0, name="pano_camera01"):
    m = np.eye(4)
    m[0, 3] = -t
    return dict(
        name=f"{name}/{t}.png",
        frame=f"{t}.png",
        source_index=t,
        center=[t, 0, 0],
        K=np.eye(3).tolist(),
        viewmat=m.tolist(),
        split="train",
        width=32,
        height=32,
        scale=[1, 1],
    )


def test_transport_rigid_with_slerp_and_no_changes_to_original_or_fixed_views():
    left = camera(2)
    original = camera(0)
    del original["source_index"]
    test = dict(camera(4), split="test")
    a, b = camera(3), camera(3, "pano_camera02")
    end = camera(4)
    relative = Rotation.from_euler("y", 45, degrees=True).as_matrix()
    b["viewmat"] = (homogeneous(relative) @ np.asarray(a["viewmat"])).tolist()
    untouched = copy.deepcopy([left, original, test])
    drift.transport(
        [original, left, test, a, b, end],
        {
            2: (np.eye(3), np.zeros(3)),
            4: (relative @ relative, np.array([0, 2, 0])),
        },
    )
    assert [left, original, test] == untouched
    assert a["center"] == b["center"] == [3, 1, 0]
    assert end["center"] == [4, 2, 0]
    np.testing.assert_allclose(np.array(a["viewmat"])[:3, :3], relative.T, atol=1e-7)
    np.testing.assert_allclose(np.array(b["viewmat"])[:3, :3], np.eye(3), atol=1e-7)
    for view in (a, b, end):
        np.testing.assert_allclose(
            np.array(view["viewmat"])[:3] @ [*view["center"], 1], 0, atol=1e-7
        )
    with pytest.raises(ValueError, match="extrapolate"):
        drift.transport([camera(5)], {t: (np.eye(3), np.zeros(3)) for t in (2, 4)})


def homogeneous(rotation):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    return pose


def test_only_shared_distinct_times_count_and_reserved_tracks_never_anchor():
    a, b = "pano_camera01", "pano_camera03"
    cameras = {t: {a: camera(), b: camera()} for t in (1, 2, 3)}
    ids = list(range(1, 62))
    xyz = np.tile([0, 0, 1.0], (len(ids), 1))
    base = [(t, a, [0.0, 0.0]) for t in (1, 2, 3)]
    old = [list(base) for _ in ids]
    new = [list(base) for _ in ids]
    new[0][-1] = (3, b, [0, 0])
    old[1][0] = (1, b, [0, 0])
    new[2][1] = new[2][0]  # Two samples from just one anchor.
    new[3][0] = (1, a, [22, 20])  # Wrong repeated opening.
    new[5] = new[5][:-1]  # Only appears before the correction.
    pairs = [(j, j) for j in range(len(ids))]
    locked, checks = drift.constraints(cameras, [1, 2], pairs, ids, xyz, xyz, old, new)
    assert set(locked) == {p for p in ids if p > 6 and p % 5}
    assert len(checks[3, a, "track"]) == 12
    assert len(checks[3, b, "sensor"]) == 1
    with pytest.raises(ValueError, match="Insufficient"):
        drift.constraints(cameras, [1, 2], pairs[:10], ids, xyz, xyz, old, new)


def test_failed_projections_stay_in_the_denominator():
    row = drift.score({1: {"x": camera()}}, {(1, "x", "track"): [([0, 0, -1], [0, 0], 1)]})[0]
    assert row["before"]["within_3px"] == row["after"]["behind"] == row["observations"] == 1
    assert row["after"]["median_px"] is None
    json.dumps(row, allow_nan=False)


def test_corrected_folder_changes_the_calibration_hash(tmp_path):
    ext = dict(dataset=str(tmp_path), refit_tracks=True)
    scene = dict(model=str(tmp_path), settings=dict(refinement=dict(extension=ext)))
    prior = local.calibration_id(scene)
    assert rig_folder(scene) == tmp_path / "refitted"
    scene["correction"] = dict(folder=str(tmp_path / "new"))
    assert rig_folder(scene) == tmp_path / "new"
    assert local.calibration_id(scene) != prior


def test_recalibrated_validation_preserves_pixels_and_rejects_changed_brackets():
    scene = dict(views=[camera(2), camera(6)], sampling=dict(original_indices={}))
    target = dict(
        camera(),
        name="pano_camera01/source_4.png",
        frame="source_4.png",
        target_image=torch.zeros(3, 32, 32),
    )
    pairs = [dict(source_index=4, source_left=2, source_right=6)]
    views, result = validate.calibrated_views([target], pairs, scene, {}, 32)
    assert result[0]["fraction"] == 0.5
    assert views[0]["target_image"] is target["target_image"]
    assert views[0]["viewmat"][0, 3] == -4
    scene["views"].append(camera(3))
    with pytest.raises(ValueError, match="brackets"):
        validate.calibrated_views([target], pairs, scene, {}, 32)
    scene["views"].append(camera(4))
    with pytest.raises(ValueError, match="unseen"):
        validate.calibrated_views([target], pairs, scene, {}, 32)


def test_walkthrough_own_paths_requires_consistent_calibration():
    old = {2: {"cam": camera()}}
    new = {2: {"cam": camera(1)}}
    assert walkthrough.paired_paths(old, new, "cam", True) == (old, new)
    assert walkthrough.paired_paths({}, new, "cam", False) == (new, new)
    new[2]["cam"]["K"][0][0] *= 2
    with pytest.raises(ValueError, match="intrinsics"):
        walkthrough.paired_paths(old, new, "cam", True)


def test_calibration_checks_corrected_bytes_and_source_video(tmp_path):
    folder = tmp_path / "corrected"
    folder.mkdir()
    original = tmp_path / "original"
    original.mkdir()
    video = tmp_path / "input.mp4"
    video.write_bytes(b"video")
    stamp = dict(indices=[1, 2])
    stamp["source"] = local.fingerprint([video], stamp)
    (folder / "fit.json").write_text(json.dumps(dict(source=stamp)), encoding="utf8")
    model = folder / "points3D.bin"
    model.write_bytes(b"model")
    ext = dict(dataset=str(original), refit_tracks=True, fixed_anchors=[1], indices=[1, 2])
    scene = dict(
        model=str(original),
        correction=dict(folder=str(folder)),
        settings=dict(refinement=dict(extension=ext), video_sampling=dict(video=str(video))),
        refinement=dict(
            extension=dict(model_sha256=local.fingerprint(local.model_files(folder), stamp))
        ),
    )
    scene["run_id"] = local.calibration_id(scene)
    (tmp_path / "scene.json").write_text(json.dumps(scene), encoding="utf8")
    assert local.calibration(tmp_path)[0] == scene
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="calibration or source video changed"):
        local.calibration(tmp_path)
    model.write_bytes(b"model")
    video.write_bytes(b"changed")
    with pytest.raises(ValueError, match="calibration or source video changed"):
        local.calibration(tmp_path)


def test_recalibrated_validation_rejects_new_intrinsics():
    scene = dict(views=[camera(2), camera(6)], sampling=dict(original_indices={}))
    target = dict(camera(), name="pano_camera01/source_4.png", frame="source_4.png")
    target["K"][0][0] = 5
    pairs = [dict(source_index=4, source_left=2, source_right=6)]
    with pytest.raises(ValueError, match="intrinsics"):
        validate.calibrated_views([target], pairs, scene, {}, 32)
