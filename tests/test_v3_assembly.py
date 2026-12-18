"""Checks for the V3.6 multi-section renderer and geometric compatibility tests."""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest
import torch

from sphereforge.v3 import assemble, carve, crosscheck, route, viewer
from sphereforge.v3.prepare import fingerprint


def _positions():
    return np.array([[-1.0, 0, 0], [0.0, 0, 0], [0.0, 0, 0]]), np.array([[2.0, 0, 0], [3.0, 0, 0]])


def test_weight_preserves_each_section_and_is_continuous():
    a, b = _positions()
    positions = np.linspace(-1, 3, 401)
    weights = [route.section_weight(np.array([x, 0, 0]), a, b) for x in positions]
    assert weights[0] == 0 and weights[-1] == 1
    assert weights[200] == pytest.approx(0.5)
    assert np.all(np.diff(weights) >= 0) and max(np.diff(weights)) < 0.02
    assert route.distance(np.array([-0.5, 0, 1]), a) == pytest.approx(1)
    assert route.section_weight(np.array([2, 0.1, 0]), a, b) == 1


def test_expected_depth_accounts_for_zero_coverage():
    rgb = torch.ones(3, 2, 2)
    z = torch.ones(2, 2)
    c, d, a = route.combine((rgb, z * 3, z), (rgb * 0, z * 100, z * 0), 0.5)
    assert torch.all(c == 0.5) and torch.all(d == 3) and torch.all(a == 0.5)
    assert torch.all(route.combine((rgb, z, z * 0), (rgb, z, z * 0), 0.5)[1] == 0)


def test_export_uses_position_not_view_direction_or_timeline(monkeypatch):
    calls = []

    def render(**kwargs):
        calls.append(kwargs["value"])
        x = torch.full((1,), float(kwargs["value"]))
        return x, x, torch.ones_like(x)

    monkeypatch.setattr(route, "render_gaussians", render)

    def at(x, reverse=False):
        pose = torch.eye(4)
        if reverse:
            pose[0, 0] = pose[2, 2] = -1
        pose[0, 3] = -x * pose[0, 0]
        return route.render_export(
            viewmat=pose, sections=[dict(value=1), dict(value=3)], lines=_positions()
        )[0]

    assert at(-0.3) == 1 and at(-0.3, True) == 1 and calls == [1, 1]
    assert at(2.2) == 3 and calls[-1] == 3
    assert at(1) == 2 and calls[-2:] == [1, 3]


def _anchors():
    return dict(
        frames=[
            dict(
                source_index=i, pose=dict(supported=True, delta_deg=0.1), matches=100, within_3px=95
            )
            for i in range(10)
        ]
    )


def test_requires_well_verified_shared_training_poses():
    info = _anchors()
    assert assemble.transition(list(range(10)), info) == (5, 9)
    assert assemble.transition(list(range(10)), info, full_overlap=True) == (0, 9)
    info["frames"][1]["matches"] = 0
    assert assemble.transition(list(range(10)), info) == (5, 9)
    with pytest.raises(ValueError, match="support"):
        assemble.transition(list(range(10)), info, full_overlap=True)
    with pytest.raises(ValueError, match="four"):
        assemble.transition([1, 2, 3], info)
    for change in (
        dict(matches=10),
        dict(within_3px=50),
        dict(pose=None),
        dict(pose=dict(supported=True, delta_deg=2)),
    ):
        bad = _anchors()
        bad["frames"][6].update(change)
        with pytest.raises(ValueError, match="support"):
            assemble.transition(list(range(10)), bad)


def test_cross_projection_ignores_negative_depth():
    view = dict(viewmat=np.eye(4), K=np.eye(3), center=np.array([3, 0, 0]))
    error = crosscheck.project_error(
        view, np.array([[5, 4, 2], [4, 2, -2]]), np.array([[1, 2], [1, 1]])
    )
    assert error[0] == 0 and np.isinf(error[1])


def test_match_catalog_uses_original_feature_offsets_and_training_times(tmp_path):
    images = {}
    db = sqlite3.connect(tmp_path / "database.db")
    db.executescript("""
    CREATE TABLE images(image_id INTEGER,name TEXT);
    CREATE TABLE descriptors(image_id INTEGER,rows INTEGER,cols INTEGER,data BLOB);
    CREATE TABLE keypoints(image_id INTEGER,cols INTEGER,data BLOB);
    """)
    descriptor = np.eye(3, 128, dtype=np.uint8)
    coords = np.array([[0, 1], [3, 3], [8, 1]], np.float32)
    times = {}
    for k in range(1, 5):
        name = f"cam/{k}.png"
        images[k] = dict(
            name=name, point3D_ids=[11, 12], xy=coords[[0, 2]], point2D_indices=np.array([0, 2])
        )
        if k == 4:
            continue
        times[f"{k}.png"] = k
        db.execute("INSERT INTO images VALUES(?,?)", (k, name))
        db.execute("INSERT INTO descriptors VALUES(?,3,128,?)", (k, descriptor.tobytes()))
        db.execute("INSERT INTO keypoints VALUES(?,2,?)", (k, coords.tobytes()))
    db.commit()
    db.close()
    model = dict(images=images, points3D={i: dict(x=i, y=2, z=3, error=1.0) for i in (11, 12)})
    desc, xyz, t = crosscheck.catalog(tmp_path, model, times)
    assert np.allclose(desc, descriptor[[0, 2]]) and len(t[0]) == 3 and xyz[1, 0] == 12
    assert crosscheck.mutual_matches(desc, desc[::-1].copy()) == [(0, 1), (1, 0)]
    images[1]["xy"][0, 0] += 1
    with pytest.raises(ValueError, match="keypoints"):
        crosscheck.catalog(tmp_path, model, times)


def test_foreground_votes_never_carve_unsupported_directions():
    p = np.array([[0, 0, 1], [0, 0, 4], [1, 0, 0], [0, 0, 5], [0, 0, 1]], float)
    bad, good = carve.ray_votes(
        p, np.array([0, 0, 0, 0, 3]), np.array([[0, 0, 4], [0, 0, 12]]), np.zeros(3)
    )
    assert bad.tolist() == [True, False, False, False, False]
    assert good[1] and not good[2]


def test_carve_excludes_reserved_track_ids_and_duplicate_timestamps():
    images = {
        i: dict(name=f"sensor/{i}.png", point3D_ids=[1, 2, 5] if i < 3 else [1, 5])
        for i in range(1, 5)
    }
    images[6] = dict(name="other/2.png", point3D_ids=[1, 2, 5])
    tracks = {i: dict(x=i, y=0, z=1, error=0.1) for i in (1, 2, 5)}
    model = dict(images=images, points3D=tracks)
    result = carve.training_surfaces(model, {f"{i}.png": i for i in range(1, 4)})
    assert set(result) == {1, 2, 3}
    assert all(x.tolist() == [[1.0, 0.0, 1.0]] for x in result.values())


def test_assembly_rejects_mixed_or_changed_exports(tmp_path):
    folder = tmp_path / "export"
    folder.mkdir()
    ply = folder / "final.ply"
    ply.write_bytes(b"x")
    spec = {"assembly": {"format": "static", "sha256": route.sha256(ply)}}
    spec["run_id"] = fingerprint([], spec)
    (tmp_path / "scene.json").write_text(json.dumps(spec))
    assert route.export_path(tmp_path) == ply
    ply.write_bytes(b"y")
    with pytest.raises(ValueError, match="geometry"):
        route.export_path(tmp_path)
    (folder / "route.json").write_text("{}")
    with pytest.raises(ValueError, match="one scene"):
        route.export_path(tmp_path)


def test_tampering_fails_before_loading_splats(tmp_path):
    (tmp_path / "early.ply").write_bytes(b"new")
    path = tmp_path / "route.json"
    path.write_text(json.dumps(dict(format="sphereforge-route-1", early=dict(sha256="old"))))
    with pytest.raises(ValueError, match="early PLY"):
        route.load_route(path, "cpu")


def test_look_preserves_camera_center_and_offset():
    pose = torch.eye(4)
    pose[:3, 3] = torch.tensor([-1.0, -2.0, -3.0])
    assert torch.allclose(viewer.adjust_view(pose, (0, 0), np.zeros(3)), pose)
    moved = viewer.adjust_view(pose, (30, -10), np.array([0.5, 0, 0]))
    center = -moved[:3, :3].T @ moved[:3, 3]
    assert torch.allclose(center, torch.tensor([1.5, 2.0, 3.0]))
    assert torch.allclose(moved[:3, :3].det(), torch.tensor(1.0))
