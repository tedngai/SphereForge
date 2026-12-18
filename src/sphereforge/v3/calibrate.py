"""Create a training-ready camera manifest without running the legacy Gaussian fit."""

from __future__ import annotations

import bisect
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from sphereforge.v3.alignment import Similarity, check_anchors
from sphereforge.v3.extension import (
    _add_cameras,
    _load_rig,
    _tensors,
    extension_indices,
    path_radius,
)
from sphereforge.v3.local import calibration, calibration_id, model_files, selection
from sphereforge.v3.prepare import fingerprint, write_json
from sphereforge.v3.sampling import append_samples
from sphereforge.v3.validate import training_path

if TYPE_CHECKING:
    from sphereforge.config import SphereForgeConfig

logger = logging.getLogger("sphereforge.stage03.calibration")


def sample_gaps(
    indices: list[int], requested: list[int], blocked: set[int]
) -> dict[int, tuple[int, int]]:
    """Return immediate registered neighbors for each explicitly allowed tracking time."""
    if len(set(requested)) != len(requested) or set(requested) & (blocked | set(indices)):
        raise ValueError("Extra samples must be unique, unregistered training times")
    result = {}
    for t in sorted(requested):
        k = bisect.bisect_left(indices, t)
        if k == 0 or k == len(indices):
            raise ValueError("Cannot fit a supplementary camera outside the registered path")
        result[t] = indices[k - 1], indices[k]
    return result


def calibrate(config: SphereForgeConfig, output: Path, samples: list[int]) -> dict:
    """Verify the fixed rig and re-estimate extra poses from its own high-resolution tracks."""
    v3 = config.v3
    if not v3 or not v3.refinement or not v3.refinement.extension or not v3.video_sampling:
        raise ValueError("Supply a sampled rig extension preset")
    ref, sampling = v3.refinement, v3.video_sampling
    ext = ref.extension
    if not ext.refit_tracks or not ext.fixed_anchors or ext.continue_from or ext.extra_frames:
        raise ValueError("Use a fresh refitted rig and explicit samples only")
    if output.exists():
        raise ValueError("Choose a new calibration folder")
    scene = json.loads((ref.parent / "scene.json").read_text(encoding="utf8"))
    if calibration_id(scene) != scene["run_id"]:
        raise ValueError("Base scene or calibration changed")
    indices = extension_indices(config, scene)
    ids = scene["sampling"]["original_indices"]
    base = training_path(scene, ids, None)
    if not ext.update_overlap and set(base).intersection(indices) - set(ids.values()):
        raise ValueError("Enable update_overlap when re-registering a supplemental parent camera")
    if indices[-1] <= max(base):
        raise ValueError("The new rig must extend beyond the parent")
    blocked = (
        set(ids.values()) | set(base) | set(ext.reserve_indices) | set(sampling.reserve_indices)
    )
    blocked.update(scene["settings"]["refinement"]["geometry"]["reserve_indices"])
    gaps = sample_gaps(indices, samples, blocked)
    stamp = dict(indices=indices, parent=scene["run_id"], width=ext.registration_width)
    stamp["source"] = fingerprint([sampling.video], stamp)
    dataset = ext.dataset
    folder = dataset / "refitted"
    fit = json.loads((folder / "fit.json").read_text(encoding="utf8"))
    if (
        fit["source"] != stamp
        or fit["fixed"] != sorted(set(ext.fixed_anchors))
        or json.loads((dataset / "ready.json").read_text(encoding="utf8")) != stamp
    ):
        raise ValueError("Rig does not match the video, base run or registration settings")
    rig = json.loads((dataset / "cubemaps/panorama_rig.json").read_text(encoding="utf8"))
    sensors = set(base[min(base)])
    if (
        rig["crop_resolution"] != ext.registration_width
        or {c["name"] for c in rig["cameras"]} != sensors
    ):
        raise ValueError("Rig sensor coverage or registration width changed")
    model, path, sparse = _load_rig(dataset, indices, sensors, "refitted")
    original = {t: rows for t, rows in base.items() if t in ids.values()}
    info = check_anchors(original, path, set(ext.fixed_anchors), ext.max_alignment_ratio)
    tracking = dict(added=[], rejected=[])
    if gaps:
        anchor = defaultdict(dict)
        for row in sparse:
            t = int(Path(row["frame"]).stem.removeprefix("frame_"))
            anchor[t][Path(row["name"]).parent.name] = _tensors(row)
        extra = []
        tracking = append_samples(
            sampling, rig, model, extra, {"views": list(sparse)}, anchor, gaps, retry_turns=True
        )
        for view in extra:
            path[view["source_index"]][Path(view["name"]).parent.name] = view
    old_radius = path_radius(scene["views"])
    extra, updates = _add_cameras(
        scene, path, Similarity(1.0, np.eye(3), np.zeros(3)), ext.update_overlap
    )
    meta = dict(
        alignment=info,
        registered=indices,
        added=sorted({r["source_index"] for r in extra}),
        tracking=tracking,
        updated=updates,
        clearance_scale=old_radius / path_radius(scene["views"]),
        model_sha256=fingerprint(model_files(folder), stamp),
    )
    scene.update(
        settings=v3.model_dump(mode="json"),
        refinement=dict(base_run_id=scene["run_id"], extension=meta),
        train_views=sum(v["split"] == "train" for v in scene["views"]),
        calibration_only=True,
    )
    for key in ("seed_count", "training", "run_id"):
        scene.pop(key)
    chosen = selection(scene, scene["settings"]["refinement"]["extension"], meta)
    scene["run_id"] = calibration_id(scene)
    logger.info(
        "Verified %d registered and %d supplementary times",
        len(indices),
        len(chosen) - len(indices),
    )
    output.mkdir(parents=True)
    write_json(output / "scene.json", scene)
    return meta


def pose_differences(left: dict, right: dict, common: list[int]) -> list[dict]:
    """Measure absolute pose differences and the change between consecutive shared poses."""
    from scipy.spatial.transform import Rotation

    if len(common) < 2 or common != sorted(set(common)):
        raise ValueError("Need at least two distinct ordered timestamps")
    sensors = set(left[common[0]])
    if not sensors:
        raise ValueError("No calibrated sensors")
    sensor = min(sensors)
    previous = None
    rows = []
    for t in common:
        if any(t not in path or path[t].keys() != sensors for path in (left, right)):
            raise ValueError("Different sensor coverage on the two paths")
        a, b = left[t][sensor], right[t][sensor]
        ra, rb = [np.asarray(v["viewmat"])[:3, :3] for v in (a, b)]
        # Map camera A's world axes into B's. A constant global rotation cancels
        # when taking the difference between successive orientation offsets.
        delta = Rotation.from_matrix(rb.T @ ra)
        distance = np.linalg.norm(np.asarray(a["center"]) - b["center"])
        row = dict(
            source_index=t,
            rotation_deg=float(np.degrees(delta.magnitude())),
            center_shift=float(distance),
        )
        if previous is not None:
            change = delta * previous.inv()
            row["relative_rotation_deg"] = float(np.degrees(change.magnitude()))
        rows.append(row)
        previous = delta
    return rows


def compare_rigs(reference: Path, candidate: Path, output: Path) -> dict:
    """Compare verified camera fits in one anchored coordinate system before training."""
    if output.exists():
        raise ValueError("Choose a fresh camera comparison file")
    a, ea, ma, video_a = calibration(reference)
    b, eb, mb, video_b = calibration(candidate)
    if (
        a["refinement"].get("base_run_id") != b["refinement"].get("base_run_id")
        or video_a.resolve() != video_b.resolve()
        or set(ea["fixed_anchors"]) != set(eb["fixed_anchors"])
    ):
        raise ValueError("Use the same source video, parent and fixed anchors")
    ids = a["sampling"]["original_indices"]
    first, second = set(selection(a, ea, ma)), set(selection(b, eb, mb))
    rows = pose_differences(
        training_path(a, ids, None), training_path(b, ids, None), sorted(first & second)
    )
    report = dict(
        reference_run_id=a["run_id"],
        candidate_run_id=b["run_id"],
        only_reference=sorted(first - second),
        only_candidate=sorted(second - first),
        fixed=sorted(ea["fixed_anchors"]),
        frames=rows,
        method="Shared training poses in the parent world. Absolute angles and changes "
        "in rotation offset are in degrees. Center shifts are in scene units. "
        "Disagreement measures sensitivity to the fit, not ground truth accuracy.",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report
