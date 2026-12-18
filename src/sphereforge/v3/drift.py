"""Re-anchor a refitted 360 rig using reciprocal, multi-time training tracks."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from sphereforge.v3.crosscheck import correspondences, mutual_matches, project_error
from sphereforge.v3.extension import path_radius
from sphereforge.v3.local import calibration_id, model_files, selection
from sphereforge.v3.prepare import fingerprint, write_json
from sphereforge.v3.validate import training_path

logger = logging.getLogger("sphereforge.stage03.drift")
# Exclude whole tracks touching either sensor in either map from cross-map constraints.
CHECK_SENSORS = {"pano_camera00", "pano_camera03"}


def constraints(
    cameras: dict,
    shared: list[int],
    matches: list,
    ids: list,
    x: np.ndarray,
    y: np.ndarray,
    old: list,
    new: list,
) -> tuple[dict, dict]:
    """Require agreement in distinct shared frames before trusting repeated features."""
    locked, checks = {}, defaultdict(list)
    by_image = defaultdict(list)
    for i, j in matches:
        for t, sensor, xy in new[j]:
            by_image[t, sensor].append((i, j, xy))
    agrees, later = defaultdict(set), defaultdict(list)
    boundary = max(shared)
    for (t, sensor), rows in by_image.items():
        i, j, xy = zip(*rows, strict=True)
        local = project_error(cameras[t][sensor], y[list(j)], np.array(xy))
        early = project_error(cameras[t][sensor], x[list(i)], np.array(xy))
        for k, (a, b, pixel) in enumerate(rows):
            if not local[k] < 2:
                continue
            if t in shared and early[k] < 2.5:
                agrees[b].add(t)
            if t > boundary:
                later[b].append((t, sensor, pixel, x[a], early[k]))
    for i, j in matches:
        if not later[j]:
            continue
        reserved = any(n in CHECK_SENSORS for _, n, _ in old[i] + new[j])
        if reserved or ids[j] % 5 == 0:
            for t, sensor, xy, xyz, before in later[j]:
                if sensor in CHECK_SENSORS:
                    checks[t, sensor, "sensor"].append((xyz, xy, before))
                elif ids[j] % 5 == 0:
                    checks[t, sensor, "track"].append((xyz, xy, before))
        elif len(agrees[j]) >= 2:
            locked[ids[j]] = x[i]
    if len(locked) < 30 or {k[2] for k in checks} != {"sensor", "track"}:
        raise ValueError("Insufficient independent checks or reliable cross-map landmarks")
    return locked, checks


def adjust(model, locked: dict, boundary: int, scale: float, max_error: float) -> dict:
    """Keep the common poses, sensor calibration and accepted landmarks constant."""
    import pycolmap as pc

    rules = pc.BundleAdjustmentConfig()
    fixed = set()
    for key in model.reg_image_ids():
        image = model.image(key)
        rules.add_image(key)
        if int(Path(image.name).stem.removeprefix("frame_")) <= boundary:
            fixed.add(image.frame_id)
    for frame in fixed:
        rules.set_constant_rig_from_world_pose(frame)
    for pid, xyz in locked.items():
        model.point3D(pid).xyz = xyz
        rules.add_constant_point(pid)
    opts = pc.BundleAdjustmentOptions()
    opts.refine_focal_length = False
    opts.refine_extra_params = False
    opts.refine_principal_point = False
    opts.refine_sensor_from_rig = False
    opts.ceres.loss_function_type = pc.LossFunctionType.CAUCHY
    opts.ceres.loss_function_scale = scale
    opts.ceres.solver_options.max_num_iterations = 100
    opts.ceres.solver_options.num_threads = 6
    opts.ceres.solver_options.function_tolerance = 1e-6
    opts.ceres.max_num_images_direct_dense_cpu_solver = 900

    def solve(config):
        result = pc.create_default_bundle_adjuster(opts, config, model).solve()
        if (
            not result.is_solution_usable()
            or result.termination_type != pc.BundleAdjustmentTerminationType.CONVERGENCE
            or not model.is_valid()
        ):
            raise ValueError("Cross-map bundle adjustment did not converge")
        model.update_point_3d_errors()
        return str(result.termination_type)

    first = solve(rules)
    # Refit positions without a hard depth prior. A false correspondence must not
    # become a fixed training depth simply because it passed the overlap check.
    polish = pc.BundleAdjustmentConfig()
    centers = []
    for key in model.reg_image_ids():
        polish.add_image(key)
        image = model.image(key)
        polish.set_constant_rig_from_world_pose(image.frame_id)
        centers.append(image.projection_center())
    opts.ceres.loss_function_scale = 1.5
    second = solve(polish)
    origin = np.mean(centers, axis=0)
    radius = np.linalg.norm(np.asarray(centers) - origin, axis=1).max()
    reject = [
        k
        for k, point in model.points3D.items()
        if not 0 <= point.error <= max_error or not np.linalg.norm(point.xyz - origin) < 20 * radius
    ]
    if len(reject) > 0.05 * model.num_points3D():
        raise ValueError("Correction invalidated too many sparse points")
    for key in reject:
        model.delete_point3D(key)
    if not model.is_valid():
        raise ValueError("Invalid sparse model after point filtering")
    return dict(
        termination=first,
        polish=second,
        fixed_frames=len(fixed),
        removed=len(reject),
        scale_px=scale,
    )


def transport(views: list[dict], poses: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
    """Apply one rigid change per panorama, interpolating only between solved poses."""
    times = sorted(poses)
    rotation = Slerp(times, Rotation.from_matrix(np.stack([poses[t][0] for t in times])))
    offsets = np.stack([poses[t][1] for t in times])
    for view in views:
        t = view.get("source_index")
        if t is None or t <= times[0] or view["split"] != "train":
            continue
        if t > times[-1]:
            raise ValueError("Cannot extrapolate the corrected rig")
        delta = rotation(t).as_matrix()
        offset = np.array([np.interp(t, times, a) for a in offsets.T])
        center = np.asarray(view["center"]) + offset
        pose = np.array(view["viewmat"], dtype=float)
        pose[:3, :3] = pose[:3, :3] @ delta.T
        pose[:3, 3] = -pose[:3, :3] @ center
        view.update(center=center.tolist(), viewmat=pose.tolist())


def update_path(scene: dict, model, cameras: dict, indices: list[int], boundary: int) -> list:
    """Preserve the original path and transfer the solved motion to supplementary cameras."""
    changes = {boundary: (np.eye(3), np.zeros(3))}
    rows = []
    for t in indices:
        if t <= boundary:
            continue
        name = min(cameras[t])
        image = model.find_image_with_name(f"{name}/frame_{t:06d}.png")
        old = cameras[t][name]
        delta = image.cam_from_world().rotation.matrix().T @ np.array(old["viewmat"])[:3, :3]
        shift = image.projection_center() - old["center"]
        changes[t] = delta, shift
        rows.append(
            dict(
                source_index=t,
                translation=float(np.linalg.norm(shift)),
                degrees=float(np.degrees(Rotation.from_matrix(delta).magnitude())),
            )
        )
    transport(scene["views"], changes)
    return rows


def score(cameras: dict, checks: dict) -> list:
    """Evaluate identical observations before and after, including failed projections."""
    groups = defaultdict(list)
    for (t, name, split), rows in checks.items():
        xyz, xy, before = zip(*rows, strict=True)
        after = project_error(cameras[t][name], np.array(xyz), np.array(xy))
        groups[t, split].extend(zip(before, after, strict=True))
    result = []
    for (t, split), pairs in sorted(groups.items()):
        row = dict(source_index=t, split=split, observations=len(pairs))
        for key, values in zip(("before", "after"), np.asarray(pairs).T, strict=True):
            median = float(np.median(values))
            row[key] = dict(
                within_3px=int((values < 3).sum()),
                behind=int(np.isinf(values).sum()),
                median_px=median if np.isfinite(median) else None,
            )
        result.append(row)
    return result


def correct_rig(
    source: Path, output: Path, *, freeze_through: int | None = None, scale: float = 4.0
) -> dict:
    """Write a new calibration only. No existing poses, models or RGB files are modified."""
    import pycolmap as pc

    if not 0 < scale <= 10:
        raise ValueError("Choose a positive loss scale up to 10 pixels")
    if output.exists():
        raise ValueError("Choose a new calibration directory")
    ids = []
    scene, cameras, a, b, x, y, old, new = correspondences(source, late_ids=ids)
    if "correction" in scene:
        raise ValueError("Start from the original refit")
    meta = scene["refinement"]["extension"]
    ext = scene["settings"]["refinement"]["extension"]
    selection(scene, ext, meta)
    shared = meta["alignment"]["anchors"]
    boundary = max(shared)
    if boundary != max(scene["sampling"]["original_indices"].values()):
        raise ValueError("The overlap must include the last original timestamp")
    if freeze_through is not None:
        if freeze_through not in ext["indices"] or not boundary <= freeze_through < max(
            ext["indices"]
        ):
            raise ValueError(
                "Freeze through a registered timestamp after overlap and before the end"
            )
        boundary = freeze_through
    pairs = mutual_matches(a, b)
    locked, checks = constraints(cameras, shared, pairs, ids, x, y, old, new)
    if freeze_through is not None:
        active = {ids[j] for _, j in pairs if any(t > boundary for t, _, _ in new[j])}
        locked = {pid: xyz for pid, xyz in locked.items() if pid in active}
        if len(locked) < 30:
            raise ValueError("Insufficient landmarks in the adjustable segment")
    logger.info("Locking %d landmarks from %d reciprocal matches", len(locked), len(pairs))
    original = Path(ext["dataset"]) / "refitted"
    model = pc.Reconstruction(str(original))
    before = model.compute_mean_reprojection_error()
    stats = adjust(model, locked, boundary, scale, scene["settings"]["max_track_error"])
    after = model.compute_mean_reprojection_error()
    if not np.isfinite(after) or after > 1.1 * before:
        raise ValueError("Excessive reprojection error after correction")
    radius = path_radius(scene["views"])
    motion = update_path(scene, model, cameras, ext["indices"], boundary)
    meta["clearance_scale"] *= radius / path_radius(scene["views"])
    corrected = training_path(
        scene, scene["sampling"]["original_indices"], ext["registration_width"]
    )
    report = dict(
        source_run_id=scene["run_id"],
        shared=shared,
        freeze_through=boundary,
        locked=len(locked),
        reciprocal=len(pairs),
        check_sensors=sorted(CHECK_SENSORS),
        mean_px_before=before,
        mean_px_after=after,
        motion=motion,
        checks=score(corrected, checks),
        **stats,
    )
    dest = output / "refitted"
    dest.mkdir(parents=True)
    model.write_binary(str(dest))
    fit = json.loads((original / "fit.json").read_text(encoding="utf8"))
    write_json(dest / "fit.json", dict(source=fit["source"], correction=report))
    meta["model_sha256"] = fingerprint(model_files(dest), fit["source"])
    scene["correction"] = dict(folder=str(dest), source_run_id=scene["run_id"])
    scene["run_id"] = calibration_id(scene)
    write_json(output / "scene.json", scene)
    write_json(output / "correction.json", dict(calibration_run_id=scene["run_id"], **report))
    return report
