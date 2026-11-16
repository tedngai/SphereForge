"""Keep Stage 7 additions out of sight of the real training cameras.

Occlusion recovery is meant to add content where no photograph saw the scene.
ShareGS and GS-Diff place Gaussians from *novel* viewpoints only, so some of
them land in front of (or on) surfaces the training cameras observed. Those
Gaussians repaint the captured views: on the synthetic room an unguarded fill
took train-view PSNR from 30.8 dB to 21.7 dB.

This guard renders the Stage 6 Gaussians from every training camera, then
drops any Stage 7 Gaussian that would be visible in at least one of them,
i.e. that projects into the frame and is not clearly behind the observed
surface. Gaussians that stay hidden from every training view are kept.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from sphereforge.common.gaussian_parameters import opacities_to_activated, scales_to_activated

logger = logging.getLogger("sphereforge.stage07.training_view_guard")


def load_training_cameras(colmap_dir: Path) -> list[dict]:
    """Load the registered training cameras from a COLMAP sparse model.

    Looks in ``colmap_dir/0`` first, then ``colmap_dir``, and reads text or
    binary models, mirroring Stage 6.

    Args:
        colmap_dir: COLMAP sparse directory (usually ``data/colmap/sparse``).

    Returns:
        List of camera dicts with ``viewmat`` (4x4 world-to-camera, +Z
        forward), ``K`` (3x3), ``width`` and ``height``. Empty when no model
        is found or a camera model is unsupported.
    """
    from sphereforge.common.colmap_helpers import (
        parse_cameras_txt,
        parse_images_txt,
        quat_to_rotation_matrix,
        read_colmap_binary,
    )
    from sphereforge.stages.stage06_optimization.pipeline import _camera_to_intrinsics_matrix

    colmap_dir = Path(colmap_dir)
    model_dir = None
    for candidate in (colmap_dir / "0", colmap_dir):
        if (candidate / "cameras.txt").exists() or (candidate / "cameras.bin").exists():
            model_dir = candidate
            break
    if model_dir is None:
        return []

    if (model_dir / "cameras.txt").exists():
        cameras = parse_cameras_txt(model_dir / "cameras.txt")
    else:
        cameras = read_colmap_binary(model_dir / "cameras.bin")
    if (model_dir / "images.txt").exists():
        images = parse_images_txt(model_dir / "images.txt")
    elif (model_dir / "images.bin").exists():
        images = read_colmap_binary(model_dir / "images.bin")
    else:
        return []

    views: list[dict] = []
    for _image_id, image in sorted(images.items()):
        cam = cameras.get(image["camera_id"])
        if cam is None:
            continue
        try:
            K = _camera_to_intrinsics_matrix(cam).numpy().astype(np.float64)
        except ValueError as exc:
            logger.warning("Skipping training view %s: %s", image.get("name"), exc)
            continue
        viewmat = np.eye(4)
        viewmat[:3, :3] = quat_to_rotation_matrix(
            image["qw"], image["qx"], image["qy"], image["qz"]
        )
        viewmat[:3, 3] = [image["tx"], image["ty"], image["tz"]]
        views.append(
            {
                "viewmat": viewmat,
                "K": K,
                "width": int(cam["width"]),
                "height": int(cam["height"]),
            }
        )
    return views


def _render_surface(gaussians: dict, n_protected: int, views: list[dict]) -> list[tuple]:
    """Render expected depth and alpha of the protected Gaussians per view."""
    import torch

    from sphereforge.stages.stage06_optimization import training_loop
    from sphereforge.stages.stage06_optimization.training_loop import render_gaussians

    # Without gsplat, render_gaussians returns placeholder tensors; a guard
    # driven by those would drop or keep Gaussians at random.
    if not training_loop._HAS_GSPLAT:
        raise RuntimeError("gsplat rasterizer unavailable")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sl = slice(0, n_protected)
    means = torch.from_numpy(np.ascontiguousarray(gaussians["positions"][sl], np.float32)).to(device)
    quats = torch.from_numpy(np.ascontiguousarray(gaussians["rotations"][sl], np.float32)).to(device)
    quats = quats / quats.norm(dim=1, keepdim=True).clamp(min=1e-8)
    scales = torch.from_numpy(scales_to_activated(gaussians["scales"][sl])).to(device)
    opacities = torch.from_numpy(opacities_to_activated(gaussians["opacities"][sl])).to(device)
    colors = torch.zeros((n_protected, 1, 3), dtype=torch.float32, device=device)

    surfaces = []
    with torch.no_grad():
        for view in views:
            _rgb, depth, alpha = render_gaussians(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmat=torch.from_numpy(view["viewmat"].astype(np.float32)).to(device),
                K=torch.from_numpy(view["K"].astype(np.float32)).to(device),
                fov=90.0,
                image_height=view["height"],
                image_width=view["width"],
                sh_degree=0,
            )
            depth_np = depth.detach().float().cpu().numpy().reshape(view["height"], view["width"])
            alpha_np = alpha.detach().float().cpu().numpy().reshape(view["height"], view["width"])
            surfaces.append((depth_np, alpha_np))
    return surfaces


def visible_in_views(
    positions: np.ndarray,
    radii: np.ndarray,
    views: list[dict],
    surfaces: list[tuple[np.ndarray, np.ndarray]],
    depth_tolerance: float = 0.05,
    min_alpha: float = 0.5,
) -> np.ndarray:
    """Flag Gaussians that at least one training view would see.

    A Gaussian counts as visible in a view when its centre projects inside the
    frame in front of the camera and either the view saw nothing there
    (rendered alpha below ``min_alpha``) or the Gaussian is not clearly behind
    the observed surface: ``z - radius < surface * (1 + depth_tolerance)``.

    Args:
        positions: (M, 3) candidate Gaussian centres in world space.
        radii: (M,) conservative world-space extent of each Gaussian.
        views: Training cameras from :func:`load_training_cameras`.
        surfaces: Per-view ``(expected_depth, alpha)`` maps, each (H, W).
        depth_tolerance: Relative margin behind the surface that still counts
            as hidden.
        min_alpha: Rendered alpha below which a pixel is treated as empty.

    Returns:
        (M,) boolean mask, True where the Gaussian is visible in some view.
    """
    positions = np.asarray(positions, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    visible = np.zeros(positions.shape[0], dtype=bool)
    if positions.shape[0] == 0:
        return visible
    homogeneous = np.concatenate([positions, np.ones((positions.shape[0], 1))], axis=1)

    for view, (depth_map, alpha_map) in zip(views, surfaces, strict=True):
        cam = homogeneous @ view["viewmat"].T
        z = cam[:, 2]
        in_front = z > 1e-6
        if not np.any(in_front):
            continue
        K = view["K"]
        h, w = depth_map.shape
        safe_z = np.where(in_front, z, 1.0)
        u = K[0, 0] * cam[:, 0] / safe_z + K[0, 2]
        v = K[1, 1] * cam[:, 1] / safe_z + K[1, 2]
        in_frame = in_front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if not np.any(in_frame):
            continue
        idx = np.flatnonzero(in_frame)
        px = np.clip(u[idx].astype(np.int64), 0, w - 1)
        py = np.clip(v[idx].astype(np.int64), 0, h - 1)
        surface = depth_map[py, px]
        empty = alpha_map[py, px] < min_alpha
        not_behind = (z[idx] - radii[idx]) < surface * (1.0 + depth_tolerance)
        visible[idx[empty | not_behind]] = True
    return visible


def drop_additions_visible_in_training_views(
    gaussians: dict,
    n_protected: int,
    colmap_dir: Path,
    depth_tolerance: float = 0.05,
) -> tuple[dict, int]:
    """Remove Stage 7 Gaussians that a training camera would see.

    Gaussians ``[0, n_protected)`` came from Stage 6 and are never touched.

    Args:
        gaussians: Gaussians dict after hole filling.
        n_protected: Number of leading Gaussians produced by Stage 6.
        colmap_dir: COLMAP sparse directory with the training cameras.
        depth_tolerance: Relative margin behind the observed surface.

    Returns:
        Tuple of (filtered gaussians dict, number of Gaussians dropped). The
        input is returned unchanged when there is nothing to check or the
        check cannot run.
    """
    n_total = int(gaussians["positions"].shape[0])
    if n_total <= n_protected:
        return gaussians, 0

    views = load_training_cameras(colmap_dir)
    if not views:
        logger.warning(
            "No training cameras found under %s; cannot check Stage 7 additions "
            "against the captured views",
            colmap_dir,
        )
        return gaussians, 0

    try:
        surfaces = _render_surface(gaussians, n_protected, views)
    except Exception as exc:  # rasterizer missing or failed
        logger.warning(
            "Could not render training views to check Stage 7 additions (%s); keeping them",
            exc,
        )
        return gaussians, 0

    new = slice(n_protected, None)
    # 3 sigma of the largest axis covers the visible footprint of a Gaussian.
    radii = 3.0 * np.max(scales_to_activated(gaussians["scales"][new]), axis=1)
    visible = visible_in_views(
        gaussians["positions"][new], radii, views, surfaces, depth_tolerance=depth_tolerance
    )
    keep = np.concatenate([np.ones(n_protected, dtype=bool), ~visible])
    n_dropped = int(visible.sum())
    filtered = {
        key: (np.asarray(value)[keep] if value is not None and np.ndim(value) > 0 else value)
        for key, value in gaussians.items()
        if not key.startswith("_")
    }
    logger.info(
        "Training-view guard: dropped %d of %d Stage 7 Gaussians visible from %d "
        "training cameras (kept %d hidden ones)",
        n_dropped,
        n_total - n_protected,
        len(views),
        n_total - n_protected - n_dropped,
    )
    return filtered, n_dropped
