"""V3.5 local fitting, view isolation and shared depth evaluation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sphereforge.v3 import local, support
from sphereforge.v3.paired import paired_errors


def _camera(t: int, sensor: str = "cam") -> dict:
    return dict(
        source_index=t,
        name=f"{sensor}/{t}.png",
        frame=f"{t}.png",
        split="train",
        K=torch.eye(3),
        viewmat=torch.eye(4),
        width=16,
        height=16,
    )


def _fixture() -> tuple[dict, dict, dict]:
    scene = dict(
        views=[_camera(t) for t in (1, 2, 3, 4)],
        sampling=dict(original_indices={"old.png": 5}),
        settings=dict(video_sampling=dict(reserve_indices=[7])),
    )
    ext = dict(indices=[2, 4], reserve_indices=[6])
    meta = dict(registered=[2, 4], tracking=dict(added=[dict(source_index=3)]))
    return scene, ext, meta


def test_local_excludes_other_training_views():
    scene, ext, meta = _fixture()
    assert local.selection(scene, ext, meta) == [2, 3, 4]
    scene["views"].append(_camera(3, "side"))
    with pytest.raises(ValueError, match="Incomplete"):
        local.selection(scene, ext, meta)


@pytest.mark.parametrize("forbidden", [5, 6, 7, 8])
def test_no_holdouts_or_missing_local_views(forbidden):
    scene, ext, meta = _fixture()
    scene["views"].append(dict(frame="old.png", split="test", name="cam/old.png"))
    scene["views"].extend([_camera(6), _camera(7)])
    meta["tracking"]["added"].append(dict(source_index=forbidden))
    with pytest.raises(ValueError, match="protected"):
        local.selection(scene, ext, meta)


def test_local_requires_original_registration_schedule():
    scene, ext, meta = _fixture()
    meta["registered"].pop()
    with pytest.raises(ValueError, match="timestamps"):
        local.selection(scene, ext, meta)


def test_joint_validates_earlier_cameras_and_never_hides_missing_local_cameras():
    scene, ext, meta = _fixture()
    assert local.selection(scene, ext, meta, joint=True) == [1, 2, 3, 4]
    scene["views"].append(_camera(7))
    with pytest.raises(ValueError, match="protected"):
        local.selection(scene, ext, meta, joint=True)
    scene["views"].pop()
    scene["views"].pop()
    with pytest.raises(ValueError, match="Missing"):
        local.selection(scene, ext, meta, joint=True)


def test_validation_rejects_fit_timestamps_even_without_supplementary_pose():
    from sphereforge.v3.validate import check_split

    reference = dict(views=[], targets_sha256="original")
    run = dict(**reference, local=dict(fit_indices=[9]))
    check_split(reference, run, [8])
    with pytest.raises(ValueError, match="already used"):
        check_split(reference, run, [9])


def test_turn_clip_preserves_interpolation_endpoints_and_rejects_extrapolation():
    from sphereforge.v3.walkthrough import frame_interval

    path = [1, 3, 7]
    assert frame_interval(path, None) == list(range(1, 8))
    assert frame_interval(path, (2, 5)) == [2, 3, 4, 5]
    assert path == [1, 3, 7]
    for bounds in [(2, 1), (0, 7), (1, 8)]:
        with pytest.raises(ValueError, match="calibrated path"):
            frame_interval(path, bounds)


def test_reprojection_scales_pixels_and_prefers_near_surface():
    view = _camera(10)
    view["K"] *= 2
    view["K"][2, 2] = 1
    image = dict(
        point3D_ids=[0, 1, 2, 3, 4, 5, -1],
        xy=[[1, 1], [1, 1], [2, 2], [3, 3], [0, 0], [8, 8], [2, 3]],
    )
    points = {0: [2, 2, 2], 1: [1, 1, 1], 2: [1, 1, -1], 3: [12, 12, 1], 4: [0, 0, 4], 5: [8, 8, 1]}
    pixels, depths = support.training_depths(view, image, points, 2)
    assert pixels.tolist() == [0, 34]
    assert depths.tolist() == [4, 1]
    empty = support.training_depths(view, image, {}, 2)
    assert empty[0].dtype == torch.long and len(empty[1]) == 0


def test_depth_supervision_requires_three_times_and_reserves_ids():
    ids = list(range(1, 13))
    model = dict(
        points3D={i: dict(x=i, y=1, z=1) for i in ids}, images={}, cameras={1: dict(width=16)}
    )
    for t in (1, 2, 3):
        visible = ids if t != 3 else ids[:-1]
        model["images"][t] = dict(
            name=f"cam/frame_{t:06d}.png",
            camera_id=1,
            point3D_ids=visible,
            xy=[[i, 1] for i in visible],
        )
    train = [_camera(1), _camera(8)]
    assert support.add_support(model, train, {}, 0.1) == 9
    assert train[0]["tracks"][0].tolist() == [16 + i for i in ids if i not in {5, 10, 12}]
    assert "tracks" not in train[1]
    with pytest.raises(ValueError, match="training cameras"):
        support.add_support(model, [dict(split="test")], {}, 0.1)


def test_merge_rejects_oversized_cloud_and_preserves_raw_attributes():
    def cloud(x):
        return dict(
            positions=torch.tensor([[v, 0.0, 0.0] for v in x]),
            scales=torch.zeros(len(x), 3),
            colors=torch.tensor([[v, v, v] for v in x]),
        )

    late, early = cloud([0.0]), cloud([0.1, 0.7])
    with pytest.raises(ValueError, match="budget"):
        support.merge_clouds(late, early, 1)
    merged = support.merge_clouds(late, early, 2)
    assert merged["colors"][:, 0].tolist() == pytest.approx([0.0, 0.7])
    assert len(early["positions"]) == 2


def test_same_pixel_support_and_no_silent_empty_result():
    data = paired_errors(dict(before=np.array([0.6, np.nan, 1.1]), after=np.array([1.0, 1.4, 0.0])))
    assert data["shared"] == 1 and data["eligible"] == 3
    assert data["runs"]["before"]["near"] == 1.0
    assert data["runs"]["after"]["median_error"] == 0.0
    assert data["runs"]["after"]["covered"] == 2
    with pytest.raises(ValueError, match="shared"):
        paired_errors(dict(a=np.array([np.nan]), b=np.array([1.0])))


def test_local_snapshot_does_not_clear_the_unused_early_path():
    from sphereforge.v3.snapshot import snapshot_views

    scene, _, _ = _fixture()
    scene.update(local=dict(fit_indices=[3, 4]), train_views=2)
    assert [v["source_index"] for v in snapshot_views(scene)] == [3, 4]
    scene["train_views"] = 3
    with pytest.raises(ValueError, match="manifest"):
        snapshot_views(scene)


def test_parent_rejects_changed_fit_indices_partial_and_edited_runs():
    parent = dict(
        local=dict(calibration_run_id="id", fit_indices=[2, 3, 4], joint=True),
        training={"iterations": 10},
    )
    parent["run_id"] = local.fingerprint([], parent)
    local.check_parent(parent, "id", [2, 3, 4], True)
    for candidate, source, indices, joint in [
        (parent, "bad", [2, 3, 4], True),
        (parent, "id", [2, 3], True),
        (parent, "id", [2, 3, 4], False),
        ({**parent, "snapshot": {}}, "id", [2, 3, 4], True),
        ({**parent, "training": {}}, "id", [2, 3, 4], True),
    ]:
        with pytest.raises(ValueError):
            local.check_parent(candidate, source, indices, joint)
