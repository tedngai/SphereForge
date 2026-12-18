"""Constrain a new local COLMAP model using fixed poses in the parent world."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from sphereforge.v3.extension import extension_indices
from sphereforge.v3.prepare import fingerprint, write_json

if TYPE_CHECKING:
    from sphereforge.config import SphereForgeConfig

logger = logging.getLogger("sphereforge.stage03.bundle")


def initial_transform(
    local: np.ndarray, reference: np.ndarray, rotations: np.ndarray
) -> np.ndarray:
    """Find a positive scale with orientation constraints on the chosen anchors."""
    r = Rotation.from_matrix(rotations).mean().as_matrix()
    x = local @ r.T
    u = x - x.mean(0)
    v = reference - reference.mean(0)
    if np.sum(u * u) < 1e-10:
        raise ValueError("Insufficient translation in the fixed anchors")
    scale = np.sum(u * v) / np.sum(u * u)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid anchor scale")
    return np.column_stack((r * scale, reference.mean(0) - scale * x.mean(0)))


def lock_anchors(config: SphereForgeConfig) -> None:
    """Optimize all remaining rig poses and 3D points with locked sensor calibration."""
    import pycolmap as pc

    v3 = config.v3
    if not v3 or not v3.refinement or not v3.refinement.extension or not v3.video_sampling:
        raise ValueError("Provide a V3 extension")
    ext = v3.refinement.extension
    parent = json.loads((v3.refinement.parent / "scene.json").read_text(encoding="utf-8"))
    indices = extension_indices(config, parent)
    root = ext.dataset
    ready = dict(indices=indices, parent=parent["run_id"], width=ext.registration_width)
    ready["source"] = fingerprint([v3.video_sampling.video], ready)
    if json.loads((root / "ready.json").read_text(encoding="utf-8")) != ready:
        raise ValueError("Reconstruction does not match the active source")
    out = root / ("refitted" if ext.refit_tracks else "anchored")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a fresh anchored output")
    model = pc.Reconstruction(str(root / "colmap/sparse/0"))
    ids = parent["sampling"]["original_indices"]
    reference = {}
    for row in parent["views"]:
        if "source_index" not in row and row["split"] == "train":
            index = ids[row["frame"]]
            reference.setdefault(index, row)
    fixed = sorted(set(ext.fixed_anchors))
    common = set(reference) & set(indices)
    if len(fixed) < 4 or not set(fixed) <= common or len(common - set(fixed)) < 2:
        raise ValueError(
            "Use at least four fixed training timestamps and leave two free for comparison"
        )
    frames = []
    x, y, r = [], [], []
    for i in fixed:
        view = reference[i]
        name = Path(view["name"]).parent.name
        img = model.find_image_with_name(f"{name}/frame_{i:06d}.png")
        if img is None:
            raise ValueError(f"Missing anchor {i}")
        old = img.cam_from_world().matrix()
        desired = np.asarray(view["viewmat"])[:3, :]
        x.append(-old[:, :3].T @ old[:, 3])
        y.append(view["center"])
        r.append(desired[:, :3].T @ old[:, :3])
        frames.append((img.frame_id, img.camera_id, desired))
    model.transform(pc.Sim3d(initial_transform(np.stack(x), np.stack(y), np.stack(r))))
    rules = pc.BundleAdjustmentConfig()
    for key in model.reg_image_ids():
        rules.add_image(key)
    for frame, camera, pose in frames:
        model.frame(frame).set_cam_from_world(camera, pc.Rigid3d(pose))
        rules.set_constant_rig_from_world_pose(frame)
    # Remove ill-conditioned points seen only by coincident cameras, or effectively at infinity.
    image_frames = {key: img.frame_id for key, img in model.images.items()}
    centers = np.array([img.projection_center() for img in model.images.values()])
    radius = float(np.linalg.norm(centers - centers.mean(0), axis=1).max())
    bad = []
    origin = centers.mean(0)
    for key, point in model.points3D.items():
        if (
            len({image_frames[e.image_id] for e in point.track.elements}) < 2
            or np.linalg.norm(point.xyz - origin) > radius * 20
        ):
            bad.append(key)
    for key in bad:
        model.delete_point3D(key)
    opts = pc.BundleAdjustmentOptions()
    opts.refine_focal_length = False
    opts.refine_extra_params = False
    opts.refine_principal_point = False
    opts.refine_sensor_from_rig = False
    opts.ceres.loss_function_type = pc.LossFunctionType.CAUCHY
    opts.ceres.loss_function_scale = 1.5
    opts.ceres.solver_options.max_num_iterations = 35
    opts.ceres.solver_options.num_threads = 6
    # Ceres selects the solver by image count, but a fixed panoramic rig has
    # only one pose per timestamp. Keep the dense solve for small rig systems.
    opts.ceres.max_num_images_direct_dense_cpu_solver = 900
    if model.num_reg_frames() <= 100:
        opts.ceres.max_num_images_direct_dense_cpu_solver = max(900, model.num_reg_images())
    logger.info(
        "Adjusting %d frames with %d anchors, removing %d degenerate points",
        model.num_reg_frames(),
        len(frames),
        len(bad),
    )
    result = pc.create_default_bundle_adjuster(opts, rules, model).solve()
    if not result.is_solution_usable() or not model.is_valid():
        raise ValueError("Anchored bundle adjustment did not produce a usable solution")
    model.update_point_3d_errors()
    passes = []
    if ext.refit_tracks:
        for step in range(2):
            # COLMAP assigns very large sentinel errors to points behind a camera.
            reject = [
                key
                for key, pt in model.points3D.items()
                if not 0 <= pt.error <= v3.max_track_error
                or not np.linalg.norm(pt.xyz - origin) < 20 * radius
            ]
            for key in reject:
                model.delete_point3D(key)
            passes.append(len(reject))
            if step == 0:
                opts.ceres.solver_options.max_num_iterations = 90
                opts.ceres.solver_options.function_tolerance = 1e-6
                result = pc.create_default_bundle_adjuster(opts, rules, model).solve()
                if (
                    not result.is_solution_usable()
                    or result.termination_type != pc.BundleAdjustmentTerminationType.CONVERGENCE
                    or not model.is_valid()
                ):
                    raise ValueError("The second pass over retained tracks failed to converge")
                model.update_point_3d_errors()
        if not 0 <= model.compute_mean_reprojection_error() <= v3.max_track_error:
            raise ValueError("Invalid reprojection error after track filtering")
    out.mkdir(parents=True, exist_ok=True)
    model.write_binary(str(out))
    write_json(
        out / "fit.json",
        dict(
            source=ready,
            fixed=fixed,
            removed=len(bad),
            rejected_tracks=passes,
            termination=str(result.termination_type),
            free=sorted(common - set(fixed)),
            mean_error=model.compute_mean_reprojection_error(),
        ),
    )
