"""ShareGS scene patch reuse for gap filling.

Copies Gaussians from visible viewpoints that observe the same 3-D
region and transforms them into the hole location using camera poses.
This is effective for gaps caused by occlusion from a specific viewpoint
when the geometry is visible from other angles.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.ndimage import distance_transform_edt, grey_dilation, label

from sphereforge.common.gaussian_parameters import attenuate_opacities, inflate_scales
from sphereforge.stages.stage07_occlusion.projection import (
    front_most_index_map,
    world_to_camera_with_positive_depth,
)

logger = logging.getLogger("sphereforge.stage07.sharegs_reuse")


def reuse_patches(
    gaussians: dict,
    hole_mask: np.ndarray,
    target_view: dict,
    source_views: list[dict],
    colmap_model: dict,
    max_new_gaussians: int | None = None,
    surface_depth: np.ndarray | None = None,
    background_percentile: float = 75.0,
    occlusion_tolerance: float = 0.2,
) -> dict:
    """Fill holes by reusing Gaussians from other viewpoints.

    For gaps that match visible patches from other viewpoints, this
    function copies the contributing Gaussians and transforms them into
    the hole's coordinate frame using camera poses.

    With ``surface_depth`` (the rendered depth of the target view) each hole
    is filled at its *background* depth: a high percentile of the rendered
    depth on the hole's rim. A hole next to a depth edge is what a nearer
    surface used to hide, so the surface that continues behind it is the far
    rim, not the occluder on the near rim. The copied Gaussian is the
    front-most one a source view shows at that 3-D point, taken only from a
    source view that is not itself blocked in front of the point. Without
    ``surface_depth`` the legacy placement is used: the source Gaussian at the
    same pixel coordinates, at its own depth in the target view.

    Args:
        gaussians: Dictionary with keys ``positions`` (N,3), ``colors``
            (N,3), ``opacities`` (N,), ``scales`` (N,3), ``rotations`` (N,4),
            and optionally ``sh_coeffs`` (N,45).
        hole_mask: Boolean mask of shape (H, W). ``True`` = hole pixel.
        target_view: Dict for the camera currently being filled. Must contain
            ``viewmat`` plus ``fov``, ``height``, and ``width``.
        source_views: List of dicts, each with ``viewmat`` (4,4), ``fov``,
            ``height``, ``width``. These are the views where the geometry
            *is* visible. An optional ``surface_depth`` (H, W) rendered
            depth makes the occlusion check per fill point exact.
        colmap_model: COLMAP sparse model dict with ``cameras`` and
            ``images`` keys providing extrinsics and intrinsics for
            coordinate-frame alignment.
        max_new_gaussians: Optional hard cap for the number of reused
            Gaussians added in this call.
        surface_depth: Optional rendered depth ``(H, W)`` of the target view,
            ``0`` where empty, in the Stage 7 pixel layout.
        background_percentile: Percentile of the rim depths used as the
            background depth of a hole.
        occlusion_tolerance: A source view whose visible surface at the fill
            point is nearer than ``1 - occlusion_tolerance`` times the point's
            depth cannot see the point and is not used for it.

    Returns:
        Updated gaussians dict with reused Gaussians added to fill holes.
    """
    hole_mask = np.asarray(hole_mask, dtype=bool)
    positions = np.asarray(gaussians["positions"], dtype=np.float32)
    colors = np.asarray(gaussians["colors"], dtype=np.float32)
    opacities = np.asarray(gaussians["opacities"], dtype=np.float32)
    scales = np.asarray(gaussians["scales"], dtype=np.float32)
    rotations = np.asarray(gaussians["rotations"], dtype=np.float32)
    sh_coeffs = gaussians.get("sh_coeffs")
    if sh_coeffs is not None:
        sh_coeffs = np.asarray(sh_coeffs, dtype=np.float32)

    H, W = hole_mask.shape
    n_holes = int(np.sum(hole_mask))

    if n_holes == 0:
        logger.debug("No holes to fill via patch reuse")
        return gaussians

    if not source_views:
        logger.warning("No source views provided for patch reuse")
        return gaussians

    target_viewmat = np.asarray(target_view["viewmat"], dtype=np.float64)
    target_fov = float(target_view.get("fov", 90.0))
    target_fx = (W / 2.0) / np.tan(np.radians(target_fov) / 2.0)
    target_fy = target_fx
    target_cx = W / 2.0
    target_cy = H / 2.0
    target_cam_to_world = np.linalg.inv(target_viewmat)
    _, target_depth, target_forward_sign = world_to_camera_with_positive_depth(
        positions, target_viewmat, target_view.get("forward_sign")
    )

    reused_positions = []
    reused_colors = []
    reused_opacities = []
    reused_scales = []
    reused_rotations = []
    reused_sh = [] if sh_coeffs is not None else None
    source_assignments: list[dict] = []

    for sv in source_views:
        viewmat = np.asarray(sv["viewmat"], dtype=np.float64)
        sv_H = sv.get("height", H)
        sv_W = sv.get("width", W)
        fov = sv.get("fov", 90.0)

        # Compute intrinsics from fov
        fx = (sv_W / 2.0) / np.tan(np.radians(fov) / 2.0)
        fy = fx  # square pixels
        cx = sv_W / 2.0
        cy = sv_H / 2.0

        # Project existing Gaussians into this source view
        cam_pos, depth, forward_sign = world_to_camera_with_positive_depth(
            positions, viewmat, sv.get("forward_sign")
        )
        visible = depth > 1e-6

        if not np.any(visible):
            continue

        vis_cam = cam_pos[visible]
        vis_depth = depth[visible]
        vis_idx = np.where(visible)[0]

        px = (vis_cam[:, 0] / vis_depth) * fx + cx
        py = (vis_cam[:, 1] / vis_depth) * fy + cy

        # Check which projected Gaussians fall within the image
        in_image = (px >= 0) & (px < sv_W) & (py >= 0) & (py < sv_H)

        if not np.any(in_image):
            continue

        in_view_idx = vis_idx[in_image]
        in_view_px = np.clip(np.round(px[in_image]).astype(int), 0, sv_W - 1)
        in_view_py = np.clip(np.round(py[in_image]).astype(int), 0, sv_H - 1)

        gauss_idx_map = front_most_index_map(
            in_view_idx, in_view_px, in_view_py, vis_depth[in_image], sv_H, sv_W
        )
        seed_mask = gauss_idx_map >= 0
        if not np.any(seed_mask):
            continue

        seed_dist, nearest_seed_yx = distance_transform_edt(~seed_mask, return_indices=True)
        nearest_gauss_idx = gauss_idx_map[nearest_seed_yx[0], nearest_seed_yx[1]]
        source_assignments.append(
            {
                "nearest": nearest_gauss_idx,
                "dist": seed_dist.astype(np.float32),
                "height": sv_H,
                "width": sv_W,
                "viewmat": viewmat,
                "forward_sign": forward_sign,
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "depth": depth,
                "surface": _source_surface(sv, sv_H, sv_W),
            }
        )

    if not source_assignments:
        logger.warning("No Gaussians reused from source views")
        return gaussians

    hole_budget = max(64, n_holes // 256)
    effective_budget = hole_budget
    if max_new_gaussians is not None:
        effective_budget = min(effective_budget, max_new_gaussians)

    if effective_budget <= 0:
        logger.info("Patch reuse skipped: no remaining Gaussian budget")
        return gaussians

    hole_ys, hole_xs = np.where(hole_mask)
    if hole_ys.size == 0:
        return gaussians

    step = max(1, hole_ys.size // effective_budget)
    sampled_ys = hole_ys[::step][:effective_budget]
    sampled_xs = hole_xs[::step][:effective_budget]

    m = len(sampled_ys)
    fill_depth = np.zeros(m, dtype=np.float64)
    if surface_depth is not None:
        surface = np.asarray(surface_depth, dtype=np.float32)
        if surface.shape != (H, W):
            raise ValueError(f"surface_depth shape {surface.shape} != hole mask {(H, W)}")
        background = hole_background_depth(hole_mask, surface, background_percentile)
        fill_depth = background[sampled_ys, sampled_xs].astype(np.float64)
    placed = fill_depth > 1e-6

    # World-space fill points for the holes with a background depth.
    pts_cam = np.stack(
        [
            (sampled_xs - target_cx) / target_fx * fill_depth,
            (sampled_ys - target_cy) / target_fy * fill_depth,
            fill_depth * target_forward_sign,
            np.ones(m),
        ],
        axis=1,
    )
    pts_world = (pts_cam @ target_cam_to_world.T)[:, :3]

    best_gi = np.full(m, -1, dtype=np.int64)
    best_dist = np.full(m, np.inf, dtype=np.float32)
    for src in source_assignments:
        sv_H, sv_W = src["height"], src["width"]
        # Legacy lookup: the same pixel coordinates in the source view.
        sy = np.minimum(np.round(sampled_ys * (sv_H / max(H, 1))).astype(np.int64), sv_H - 1)
        sx = np.minimum(np.round(sampled_xs * (sv_W / max(W, 1))).astype(np.int64), sv_W - 1)
        usable = ~placed
        if np.any(placed):
            # Look up where the fill point itself lands in the source view.
            p_cam, p_depth, _ = world_to_camera_with_positive_depth(
                pts_world[placed], src["viewmat"], src["forward_sign"]
            )
            safe = np.maximum(p_depth, 1e-6)
            u = np.round(p_cam[:, 0] / safe * src["fx"] + src["cx"]).astype(np.int64)
            v = np.round(p_cam[:, 1] / safe * src["fy"] + src["cy"]).astype(np.int64)
            ok = (p_depth > 1e-6) & (u >= 0) & (u < sv_W) & (v >= 0) & (v < sv_H)
            u = np.clip(u, 0, sv_W - 1)
            v = np.clip(v, 0, sv_H - 1)
            if src["surface"] is not None:
                # Rendered depth accounts for splat extents; Gaussian centres
                # leave gaps that let a hidden surface pose as visible.
                seen_depth = src["surface"][v, u]
                seen_depth = np.where(seen_depth > 1e-6, seen_depth, np.inf)
            else:
                seen_depth = src["depth"][np.maximum(src["nearest"][v, u], 0)]
            # A source surface well in front of the point hides it from that view.
            ok &= seen_depth >= (1.0 - occlusion_tolerance) * p_depth
            sx[placed] = u
            sy[placed] = v
            usable[placed] = ok
        gi = src["nearest"][sy, sx].astype(np.int64)
        dist = src["dist"][sy, sx]
        better = usable & (gi >= 0) & (dist < best_dist)
        best_gi[better] = gi[better]
        best_dist[better] = dist[better]

    for k in range(m):
        gi = int(best_gi[k])
        if gi < 0:
            continue
        if placed[k]:
            pt_world = pts_world[k]
        else:
            target_point_depth = float(target_depth[gi])
            if target_point_depth <= 1e-6:
                continue
            x_cam = (sampled_xs[k] - target_cx) / target_fx * target_point_depth
            y_cam = (sampled_ys[k] - target_cy) / target_fy * target_point_depth
            pt_cam = np.array([x_cam, y_cam, target_point_depth * target_forward_sign, 1.0])
            pt_world = (target_cam_to_world @ pt_cam)[:3]

        reused_positions.append(np.asarray(pt_world, dtype=np.float32))
        reused_colors.append(colors[gi])
        reused_opacities.append(
            attenuate_opacities(np.asarray([opacities[gi]], dtype=np.float32), 0.95)[0]
        )
        reused_scales.append(
            inflate_scales(np.asarray([scales[gi]], dtype=np.float32), 1.1)[0]
        )
        reused_rotations.append(rotations[gi])
        if reused_sh is not None:
            reused_sh.append(sh_coeffs[gi])

    if not reused_positions:
        logger.warning("No Gaussians reused from source views")
        return gaussians

    reused_positions = np.array(reused_positions, dtype=np.float32)
    reused_colors = np.array(reused_colors, dtype=np.float32)
    reused_opacities = np.array(reused_opacities, dtype=np.float32)
    reused_scales = np.array(reused_scales, dtype=np.float32)
    reused_rotations = np.array(reused_rotations, dtype=np.float32)

    result = {
        "positions": np.concatenate([positions, reused_positions], axis=0),
        "colors": np.concatenate([colors, reused_colors], axis=0),
        "opacities": np.concatenate([opacities, reused_opacities], axis=0),
        "scales": np.concatenate([scales, reused_scales], axis=0),
        "rotations": np.concatenate([rotations, reused_rotations], axis=0),
    }

    if sh_coeffs is not None and reused_sh is not None:
        reused_sh_arr = np.array(reused_sh, dtype=np.float32)
        result["sh_coeffs"] = np.concatenate([sh_coeffs, reused_sh_arr], axis=0)
    elif sh_coeffs is not None:
        n_new = reused_positions.shape[0]
        result["sh_coeffs"] = np.concatenate(
            [sh_coeffs, np.zeros((n_new, sh_coeffs.shape[1]), dtype=np.float32)],
            axis=0,
        )

    logger.info(
        "Patch reuse added %d Gaussians from %d source views (total: %d)",
        reused_positions.shape[0],
        len(source_views),
        result["positions"].shape[0],
    )
    return result


def _source_surface(view: dict, height: int, width: int) -> np.ndarray | None:
    """Return the view's rendered depth map if it carries one of the right shape."""
    surface = view.get("surface_depth")
    if surface is None:
        return None
    surface = np.asarray(surface, dtype=np.float32)
    return surface if surface.shape == (height, width) else None


def hole_background_depth(
    hole_mask: np.ndarray, surface_depth: np.ndarray, percentile: float = 75.0
) -> np.ndarray:
    """Background depth for each hole, from the rendered depth on its rim.

    Args:
        hole_mask: Boolean ``(H, W)`` hole mask.
        surface_depth: Rendered depth ``(H, W)``, ``0`` where empty.
        percentile: Percentile of the rim depths taken as the background; a
            high value picks the far side of a hole that borders an occluder.

    Returns:
        Float32 ``(H, W)`` map with each hole pixel set to its hole's
        background depth, and ``0`` elsewhere or where the rim has no depth.
    """
    hole_mask = np.asarray(hole_mask, dtype=bool)
    surface_depth = np.asarray(surface_depth, dtype=np.float32)
    labels, n_labels = label(hole_mask)
    result = np.zeros(hole_mask.shape, dtype=np.float32)
    if n_labels == 0:
        return result
    # Grow each hole's label two pixels outward onto its rim.
    grown = grey_dilation(labels, size=(5, 5))
    rim = (~hole_mask) & (grown > 0) & (surface_depth > 1e-6)
    rim_labels = grown[rim]
    rim_depths = surface_depth[rim]
    order = np.lexsort((rim_depths, rim_labels))
    rim_labels = rim_labels[order]
    rim_depths = rim_depths[order]
    ids = np.arange(1, n_labels + 1)
    starts = np.searchsorted(rim_labels, ids, side="left")
    counts = np.searchsorted(rim_labels, ids, side="right") - starts
    has_rim = counts > 0
    pick = starts + np.floor(np.maximum(counts - 1, 0) * percentile / 100.0).astype(np.int64)
    per_label = np.zeros(n_labels + 1, dtype=np.float32)
    per_label[ids[has_rim]] = rim_depths[pick[has_rim]]
    result[hole_mask] = per_label[labels[hole_mask]]
    return result
