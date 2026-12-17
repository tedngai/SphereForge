"""Stage 5 pipeline: Initial Gaussian Seeding.

Orchestrates projection, fusion, deduplication, filtering, attribute
assignment, and PLY writing to produce the initial Gaussian point cloud.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from sphereforge.common.colmap_helpers import quat_to_rotation_matrix
from sphereforge.common.io import read_depth, read_image, write_ply
from sphereforge.stages.stage02_cubemap.perspective import (
    intrinsics_from_manifest,
    load_perspective_manifest,
)

from .attribute_assignment import assign_initial_attributes
from .confidence_filter import compute_depth_confidence
from .deduplication import deduplicate_gaussians
from .edge_clipping import clip_grazing_angles
from .fusion import fuse_multiview
from .outlier_pruning import prune_outliers
from .projection import project_to_3d, project_to_3d_pinhole
from .sky_removal import remove_sky
from .sparse_pruning import prune_sparse_regions
from .stride_assignment import assign_stride

if TYPE_CHECKING:
    from sphereforge.config import Stage05Config

logger = logging.getLogger("sphereforge.stage05.pipeline")


def _load_panorama_rig_manifest(cubemap_dir: Path | None) -> dict | None:
    """Load the Stage 2 panorama-rig manifest when present."""
    if cubemap_dir is None:
        return None
    manifest_path = Path(cubemap_dir) / "panorama_rig.json"
    if not manifest_path.exists():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Could not read panorama-rig manifest %s: %s", manifest_path, exc)
        return None


def _frame_pano_pose(
    sparse_model: dict,
    frame_path: Path,
    panorama_rig_manifest: dict | None,
) -> np.ndarray | None:
    """Return the frame-to-world 4x4 pose for a frame, if known.

    ``project_to_3d`` and ``project_to_3d_pinhole`` both produce points in the
    capturing frame's own coordinates, so Stage 5 needs the transform that takes
    those points *into* the COLMAP world frame.

    For panorama-rig datasets the pose is recovered from the registered virtual
    cameras exactly as Stage 4 does it. Otherwise the frame is its own COLMAP
    image, whose stored pose is world-to-camera, so it is inverted here.

    Args:
        sparse_model: Parsed COLMAP sparse model.
        frame_path: Path to the frame image.
        panorama_rig_manifest: Stage 2 rig manifest, or ``None``.

    Returns:
        A 4x4 frame-to-world matrix, or ``None`` when the pose is unknown.
    """
    from sphereforge.stages.stage04_depth.depth_alignment import (
        _build_camera_pose,
        _build_panorama_pose_from_rig_image,
        _find_image_entry,
        _find_panorama_rig_frame_entries,
    )

    images = sparse_model.get("images", {})
    if not images:
        return None

    if panorama_rig_manifest is not None:
        entries = _find_panorama_rig_frame_entries(images, frame_path.name, panorama_rig_manifest)
        if entries:
            best_entry = max(entries, key=lambda e: len(e.get("point3D_ids", [])))
            # Stage 4 maps world points into the panorama. Seeding needs the inverse.
            world_to_pano = _build_panorama_pose_from_rig_image(best_entry, panorama_rig_manifest)
            return np.linalg.inv(world_to_pano)

    entry = _find_image_entry(images, frame_path.name)
    if entry is not None:
        # COLMAP stores world-to-camera; Stage 5 applies this pose to
        # camera-space points, so it has to be inverted. Measured on the
        # synthetic room: applying it uninverted put 0% of a frame's points
        # inside the true room, the inverted form put 97.7% inside.
        return np.linalg.inv(_build_camera_pose(entry))
    return None


def _process_single_frame_stage05(
    frame_path: Path,
    depth_path: Path,
    config: Stage05Config,
    intrinsics: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Process a single frame: confidence → stride → project to 3D.

    Args:
        frame_path: Path to the frame image.
        depth_path: Path to the frame's depth map.
        config: Stage 5 configuration.
        intrinsics: PINHOLE camera dict. When given, the frame is unprojected
            as a perspective image; otherwise it is unprojected as ERP.

    Returns:
        (positions, colors, per_point_depth)
    """
    image = read_image(frame_path)
    depth_map = read_depth(depth_path)

    if config.cross_validate_depth:
        secondary_depth_path = depth_path.parent / (
            depth_path.stem + "_rpg360" + depth_path.suffix
        )
        if secondary_depth_path.exists():
            depth_secondary = read_depth(secondary_depth_path)
            confidence_map = compute_depth_confidence(
                depth_map, depth_secondary, ncc_threshold=config.ncc_confidence_threshold
            )
        else:
            confidence_map = _compute_depth_confidence_heuristic(depth_map)
    else:
        confidence_map = np.ones(depth_map.shape, dtype=np.float32)

    stride_map = assign_stride(
        confidence_map,
        stride_high=config.stride,
        stride_low=config.stride_low_confidence,
        threshold=config.ncc_confidence_threshold,
    )

    if intrinsics is not None:
        positions, colors = project_to_3d_pinhole(
            image, depth_map, intrinsics, stride_map=stride_map
        )
    else:
        positions, colors = project_to_3d(image, depth_map, stride_map=stride_map)

    h, w = depth_map.shape
    row_idx = np.arange(h)[:, None]
    col_idx = np.arange(w)[None, :]
    sample_mask = (row_idx % stride_map == 0) & (col_idx % stride_map == 0)
    v_idx, u_idx = np.where(sample_mask)
    per_point_depth = depth_map[v_idx, u_idx].astype(np.float32)
    valid_flat = per_point_depth > 0
    per_point_depth = per_point_depth[valid_flat]

    return positions, colors, per_point_depth


def _process_single_frame_stage05_worker(
    args: tuple[Path, Path, Stage05Config, dict | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Picklable wrapper for ``_process_single_frame_stage05``."""
    frame_path, depth_path, config, intrinsics = args
    return _process_single_frame_stage05(frame_path, depth_path, config, intrinsics)


def run_stage05(
    config: Stage05Config,
    frame_paths: list[Path],
    depth_paths: list[Path],
    sparse_model: dict,
    scene_params: dict,
    output_dir: Path,
    num_workers: int = 1,
    cubemap_dir: Path | None = None,
) -> Path:
    """Run Stage 5: Initial Gaussian Seeding.

    Orchestrates the full pipeline:
    1. For each frame: compute confidence → assign stride → project to 3D.
    2. Fuse multiview point clouds into world coordinates.
    3. Deduplicate nearby Gaussians.
    4. Apply filters: edge clipping → sky removal → outlier pruning →
       sparse pruning.
    5. Assign initial attributes (opacity, scale, rotation).
    6. Write PLY.

    Args:
        config: Stage 5 configuration.
        frame_paths: List of paths to ERP frame images.
        depth_paths: List of paths to primary depth maps (.npy).
        sparse_model: COLMAP sparse model dict with ``"images"`` key.
        scene_params: Scene parameters dict from
            :func:`analyze_depth_scene`, containing ``sky_depth``,
            ``orbit_radius``, etc.
        output_dir: Directory for output files.

    Returns:
        Path to the output PLY file.

    Raises:
        ValueError: If inputs are invalid or inconsistent.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if cubemap_dir is None and (output_dir.parent / "cubemaps").is_dir():
        cubemap_dir = output_dir.parent / "cubemaps"
    if len(frame_paths) != len(depth_paths):
        raise ValueError(
            f"frame_paths and depth_paths must have the same length, "
            f"got {len(frame_paths)} vs {len(depth_paths)}"
        )

    n_frames = len(frame_paths)
    logger.info(
        "Stage 5: Initial Gaussian Seeding — %d frames, workers=%d",
        n_frames,
        num_workers,
    )

    # ------------------------------------------------------------------
    # Step 1: Per-frame projection
    # ------------------------------------------------------------------
    # A perspective dataset unprojects along pinhole rays with planar depth; an
    # ERP dataset unprojects along spherical rays with radial depth.
    perspective_manifest = load_perspective_manifest(cubemap_dir)
    perspective_intrinsics = (
        intrinsics_from_manifest(perspective_manifest) if perspective_manifest else None
    )
    if perspective_intrinsics is not None and sparse_model.get("cameras"):
        cameras = list(sparse_model["cameras"].values())
        if len(cameras) != 1 or cameras[0]["model"] != "PINHOLE":
            raise ValueError("Perspective seeding needs one shared registered PINHOLE camera")
        perspective_intrinsics = cameras[0]
    if perspective_intrinsics is not None:
        logger.info(
            "Perspective dataset: unprojecting with pinhole intrinsics %s",
            [round(float(p), 2) for p in perspective_intrinsics["params"]],
        )

    all_positions: list[np.ndarray] = []
    all_colors: list[np.ndarray] = []
    all_depths: list[np.ndarray] = []  # per-point depth values

    if num_workers > 1:
        logger.info("Using %d parallel workers for projection", num_workers)
        args = [
            (fp, dp, config, perspective_intrinsics)
            for fp, dp in zip(frame_paths, depth_paths, strict=True)
        ]
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            results = list(executor.map(_process_single_frame_stage05_worker, args))
    else:
        results = []
        for fp, dp in zip(frame_paths, depth_paths, strict=True):
            results.append(
                _process_single_frame_stage05(fp, dp, config, perspective_intrinsics)
            )

    for positions, colors, per_point_depth in results:
        all_positions.append(positions)
        all_colors.append(colors)
        all_depths.append(per_point_depth)

    # ------------------------------------------------------------------
    # Step 1b: Panorama frame -> COLMAP world frame
    # ------------------------------------------------------------------
    # ``project_to_3d`` returns points in each panorama's own frame. Without
    # this transform every frame's cloud sits at the world origin and fusion
    # averages unrelated surfaces together.
    panorama_rig_manifest = _load_panorama_rig_manifest(cubemap_dir)
    world_positions: list[np.ndarray] = []
    poses_found = 0
    first_pose = None
    # In the legacy cubemap layout a front face carries the frame's yaw.
    # Factor its original Stage 2 rotation out of the registered camera.
    front_poses = {}
    if (cubemap_dir is not None and not panorama_rig_manifest and not perspective_manifest
            and (cubemap_dir / "images.txt").is_file()):
        from sphereforge.common.colmap_helpers import parse_images_txt
        from sphereforge.stages.stage04_depth.depth_alignment import _build_camera_pose

        reference = parse_images_txt(cubemap_dir / "images.txt")
        registered = {
            Path(entry["name"]).name: entry for entry in sparse_model.get("images", {}).values()
        }
        for entry in reference.values():
            name = Path(entry["name"]).name
            if name.endswith("_front.png") and name in registered:
                front_poses[name.removesuffix("_front.png")] = (
                    np.linalg.inv(_build_camera_pose(registered[name])) @ _build_camera_pose(entry)
                )
    posed_colors = []
    for frame_path, positions, colors in zip(frame_paths, all_positions, all_colors, strict=True):
        pose = _frame_pano_pose(sparse_model, frame_path, panorama_rig_manifest)
        if pose is None:
            pose = front_poses.get(frame_path.stem)
        if pose is None:
            if sparse_model.get("images"):
                logger.warning("Skipping unregistered frame %s", frame_path.name)
                continue
            world_positions.append(positions)
            posed_colors.append(colors)
            continue
        posed_colors.append(colors)
        if first_pose is None:
            first_pose = pose
        poses_found += 1
        homogeneous = np.hstack(
            [positions.astype(np.float64), np.ones((positions.shape[0], 1), dtype=np.float64)]
        )
        world_positions.append((pose @ homogeneous.T).T[:, :3].astype(np.float32))
    if not world_positions:
        raise ValueError("None of the input frames match the registered camera poses")
    if poses_found:
        logger.info(
            "Transformed %d/%d frames into the COLMAP world frame",
            poses_found,
            len(frame_paths),
        )
    else:
        logger.warning(
            "No frame poses recovered; fusing in panorama space (single-frame scenes only)"
        )

    # ------------------------------------------------------------------
    # Step 2: Multi-view fusion
    # ------------------------------------------------------------------
    # Positions are already in world coordinates (Step 1b matched each frame to
    # its pose by name), so fusion must not apply a pose of its own.
    fused_positions, fused_colors, fused_confidence = fuse_multiview(
        world_positions, posed_colors, sparse_model, positions_are_world=True
    )

    # ------------------------------------------------------------------
    # Step 3: Deduplication
    # ------------------------------------------------------------------
    deduped_positions, deduped_colors, deduped_confidence = deduplicate_gaussians(
        fused_positions, fused_colors, fused_confidence, config.dedup_distance
    )
    # Depth is measured from the panorama, so express positions in panorama
    # space for sky removal and grazing-angle clipping.
    if first_pose is not None:
        rotation_inv = first_pose[:3, :3].T
        translation = first_pose[:3, 3]
        pano_positions = (
            (deduped_positions.astype(np.float64) - translation) @ rotation_inv.T
        ).astype(np.float32)
    else:
        pano_positions = deduped_positions

    if perspective_intrinsics is not None:
        # Perspective depth is planar (along the optical axis), so use z rather
        # than the ray length; the sky threshold is expressed in the same units.
        deduped_depth = np.maximum(pano_positions[:, 2], 0.0).astype(np.float32)
    else:
        deduped_depth = np.linalg.norm(pano_positions, axis=1).astype(np.float32)

    # ------------------------------------------------------------------
    # Step 4: Filtering
    # ------------------------------------------------------------------
    mask = np.ones(deduped_positions.shape[0], dtype=bool)

    is_perspective = perspective_intrinsics is not None

    # 4a. Edge clipping (grazing angle)
    if is_perspective:
        # Every frame is a real camera position, so test each point against all
        # of them: a point seen head-on by any camera is not a grazing
        # observation. Measuring all points from a single camera would discard
        # surfaces that camera simply was not facing.
        camera_origins = _extract_camera_origins(sparse_model)
        if camera_origins.shape[0] > 0:
            edge_mask = clip_grazing_angles(
                deduped_positions, camera_origins, config.grazing_angle
            )
            mask &= edge_mask
    elif poses_found:
        # ERP rays all originate at the panorama origin.
        pano_origins = np.zeros((1, 3), dtype=np.float32)
        edge_mask = clip_grazing_angles(pano_positions, pano_origins, config.grazing_angle)
        mask &= edge_mask
    else:
        camera_origins = _extract_camera_origins(sparse_model)
        if camera_origins.shape[0] > 0:
            edge_mask = clip_grazing_angles(
                deduped_positions, camera_origins, config.grazing_angle
            )
            mask &= edge_mask

    # 4b. Sky removal
    sky_thresh = config.sky_threshold
    if is_perspective and sky_thresh == "auto":
        # "auto" derives the threshold from one frame's 95th-percentile depth
        # and then measures every fused point against the *first* camera's
        # frame. For a camera moving through a scene that has no global
        # meaning: on an indoor walkthrough it deleted 19,040 of 24,056 points,
        # i.e. the far walls. Only an explicit numeric threshold is applied.
        logger.info(
            "Perspective dataset: skipping automatic sky removal "
            "(set stage05.sky_threshold to a depth in metres to enable it)"
        )
    else:
        if sky_thresh == "auto" and scene_params.get("sky_depth") is not None:
            sky_thresh = scene_params["sky_depth"]
        sky_mask = remove_sky(pano_positions, deduped_depth, sky_thresh)
        mask &= sky_mask

    # 4c. Outlier pruning
    if config.outlier_pruning > 0:
        outlier_mask = prune_outliers(deduped_positions, config.outlier_pruning)
        mask &= outlier_mask

    # 4d. Sparse pruning
    if config.sparse_pruning > 0:
        sparse_mask = prune_sparse_regions(deduped_positions, config.sparse_pruning)
        mask &= sparse_mask

    # Apply mask
    filtered_positions = deduped_positions[mask]
    filtered_colors = deduped_colors[mask]
    filtered_confidence = deduped_confidence[mask]
    filtered_depth = deduped_depth[mask]

    logger.info(
        "After filtering: %d points remaining (removed %d)",
        filtered_positions.shape[0],
        int(np.sum(~mask)),
    )

    # ------------------------------------------------------------------
    # Step 5: Attribute assignment
    # ------------------------------------------------------------------
    attributes = assign_initial_attributes(
        filtered_positions,
        filtered_colors,
        filtered_confidence,
        filtered_depth,
    )

    # ------------------------------------------------------------------
    # Step 6: Write PLY
    # ------------------------------------------------------------------
    output_path = output_dir / "initial_gaussians.ply"
    write_ply(
        path=output_path,
        positions=attributes["positions"],
        colors=attributes["colors"],
        opacities=attributes["opacities"],
        scales=attributes["scales"],
        rotations=attributes["rotations"],
    )

    logger.info(
        "Stage 5 complete: %d Gaussians written to %s",
        attributes["positions"].shape[0],
        output_path,
    )

    return output_path


def _compute_depth_confidence_heuristic(depth_map: np.ndarray) -> np.ndarray:
    """Compute a per-pixel confidence map from a single depth map.

    Uses the inverse of local gradient magnitude as a proxy for
    confidence: flat regions receive high confidence, edges and
    discontinuities receive low confidence.

    Args:
        depth_map: Depth map of shape (H, W), dtype float32.

    Returns:
        Confidence map of shape (H, W), dtype float32, values in [0, 1].
    """
    from scipy.ndimage import sobel

    # Compute Sobel gradients
    grad_x = sobel(depth_map, axis=1)
    grad_y = sobel(depth_map, axis=0)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

    # Normalise by the 95th percentile of non-zero gradients
    nonzero = grad_mag[grad_mag > 0]
    max_grad = float(np.percentile(nonzero, 95)) if nonzero.size > 0 else 1.0
    max_grad = max(max_grad, 1e-8)

    confidence = 1.0 - np.clip(grad_mag / max_grad, 0.0, 1.0)
    return confidence.astype(np.float32)


def _extract_camera_origins(sparse_model: dict) -> np.ndarray:
    """Extract camera world-space origins from COLMAP sparse model.

    For each image the camera origin in world coordinates is::

        C = -R^T @ t

    where R is the rotation matrix from the quaternion and t is the
    translation vector.

    Args:
        sparse_model: Dict with ``"images"`` key mapping image_id to
            extrinsics data.

    Returns:
        (M, 3) float32 array of camera origins.
    """
    images = sparse_model.get("images", {})
    if not images:
        return np.empty((0, 3), dtype=np.float32)

    origins = []
    for img_id in sorted(images.keys()):
        img = images[img_id]
        qw, qx, qy, qz = img["qw"], img["qx"], img["qy"], img["qz"]
        t = np.array([img["tx"], img["ty"], img["tz"]], dtype=np.float64)

        r_mat = quat_to_rotation_matrix(qw, qx, qy, qz)
        cam_center = -r_mat.T @ t
        origins.append(cam_center.astype(np.float32))

    return np.stack(origins, axis=0) if origins else np.empty((0, 3), dtype=np.float32)
