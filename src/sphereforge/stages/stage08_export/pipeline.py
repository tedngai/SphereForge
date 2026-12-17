"""SphereForge Stage 8: Post-Processing & Export pipeline orchestration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from sphereforge.common.gaussian_parameters import to_standard_3dgs_encoding
from sphereforge.common.io import read_ply, write_ply

if TYPE_CHECKING:
    from sphereforge.config import Stage08Config

logger = logging.getLogger(__name__)


# Scene-relative cap on Gaussian scale used when ``max_scale`` is "auto".
# Typical Gaussians are a sizeable fraction of the scene extent (measured p50
# 1.1 m against a 6.8 m extent), so a small ratio such as 0.1 rejects every
# Gaussian and empties the export. 0.5 acts as an outlier filter only.
AUTO_MAX_SCALE_RATIO = 0.5


def _resolve_max_scale_ratio(max_scale: str) -> float:
    """Resolve Stage 8 max-scale config to a scene-relative ratio.

    Args:
        max_scale: Config value. ``"auto"`` resolves to
            :data:`AUTO_MAX_SCALE_RATIO`. Numeric strings are interpreted
            directly as ratios.

    Returns:
        Positive scale ratio relative to scene extent.

    Raises:
        ValueError: If the config value is unsupported or non-positive.
    """
    if max_scale == "auto":
        return AUTO_MAX_SCALE_RATIO

    try:
        ratio = float(max_scale)
    except ValueError as exc:
        raise ValueError(
            f"Invalid stage08.max_scale value {max_scale!r}; expected 'auto' or a positive ratio"
        ) from exc

    if ratio <= 0:
        raise ValueError(
            f"stage08.max_scale must resolve to a positive ratio, got {max_scale!r}"
        )

    return ratio


def camera_path_mask(positions: np.ndarray, path: np.ndarray, radius: float) -> np.ndarray:
    """Keep points outside a tube around the ordered training camera centers.

    Args:
        positions: Gaussian centers in the sparse model coordinate system.
        path: One camera center per training timestamp, in temporal order.
        radius: Clearance around each segment, in model units.

    Returns:
        A boolean keep mask aligned with the Gaussian rows.
    """
    from itertools import pairwise

    from scipy.spatial import cKDTree

    if len(path) < 2 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Camera clearance needs a positive radius and at least two timestamps")
    tree = cKDTree(positions)
    keep = np.ones(len(positions), dtype=bool)
    for a, b in pairwise(path):
        delta = b - a
        length2 = float(delta @ delta)
        # A conservative bounding ball limits exact point-to-segment distance
        # calculations to candidates near this part of the path.
        nearby = tree.query_ball_point((a + b) / 2, radius + np.sqrt(length2) / 2)
        if not nearby:
            continue
        offsets = positions[nearby] - a
        if length2 > 0:
            fraction = np.clip((offsets @ delta) / length2, 0, 1)
            offsets = offsets - fraction[:, None] * delta
        keep[np.asarray(nearby)[np.linalg.norm(offsets, axis=1) < radius]] = False
    return keep


def run_stage08(
    config: Stage08Config,
    refined_ply_path: Path,
    output_dir: Path,
    *,
    viewer_pose: dict | None = None,
    camera_path: np.ndarray | None = None,
    clearance_ratio: float = 0.0,
) -> dict:
    """Run Stage 8: Post-Processing & Export.

    Applies final pruning, compact box culling, then exports in requested formats.

    Args:
        config: Stage 8 configuration.
        refined_ply_path: Path to refined .ply from Stage 7.
        output_dir: Destination directory for all exports.
        viewer_pose: Optional initial camera vectors for the HTML viewer.
        camera_path: Training centers ordered by timestamp, in scene units.
        clearance_ratio: Optional fraction of the camera path radius to keep clear.

    Returns:
        Dict with: output_paths (format -> path), stats (pruning/culling stats).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load refined Gaussians
    logger.info("Loading refined Gaussians from %s", refined_ply_path)
    data = read_ply(refined_ply_path)
    positions = data["positions"]
    colors = data["colors"]
    opacities = data["opacities"]
    scales = data["scales"]
    rotations = data["rotations"]
    sh_coeffs = data.get("sh_coeffs", None)

    n_before = positions.shape[0]
    stats = {"n_before": n_before}

    # ---- Final RAP pruning ----
    if config.rap_final_pass:
        from sphereforge.stages.stage08_export.final_pruning import final_rap_prune

        max_scale_ratio = _resolve_max_scale_ratio(config.max_scale)

        gaussians = {
            "positions": positions,
            "colors": colors,
            "opacities": opacities,
            "scales": scales,
            "rotations": rotations,
        }
        if sh_coeffs is not None:
            gaussians["sh_coeffs"] = sh_coeffs

        gaussians, prune_stats = final_rap_prune(
            gaussians,
            min_opacity=config.min_opacity,
            max_scale_ratio=max_scale_ratio,
        )
        stats.update(prune_stats)
        positions = gaussians["positions"]
        colors = gaussians["colors"]
        opacities = gaussians["opacities"]
        scales = gaussians["scales"]
        rotations = gaussians["rotations"]
        sh_coeffs = gaussians.get("sh_coeffs", None)

        logger.info(
            "RAP pruning: %d → %d Gaussians (max_scale_ratio=%.4f)",
            n_before,
            positions.shape[0],
            max_scale_ratio,
        )

    # ---- Compact box culling ----
    if config.compact_box_culling:
        from sphereforge.stages.stage08_export.compact_culling import compact_box_cull

        keep_mask = compact_box_cull(
            positions, scales, rotations,
            sigma=config.compact_box_sigma,
        )
        n_before_cull = positions.shape[0]
        positions = positions[keep_mask]
        colors = colors[keep_mask]
        opacities = opacities[keep_mask]
        scales = scales[keep_mask]
        rotations = rotations[keep_mask]
        if sh_coeffs is not None:
            sh_coeffs = sh_coeffs[keep_mask]

        n_culled = n_before_cull - positions.shape[0]
        stats["n_culled_compact_box"] = int(n_culled)
        logger.info("Compact box culling: removed %d Gaussians", n_culled)

    if clearance_ratio:
        if camera_path is None:
            raise ValueError("Missing training camera path for export clearance")
        path_radius = np.linalg.norm(camera_path - camera_path.mean(axis=0), axis=1).max()
        radius = float(path_radius * clearance_ratio)
        keep = camera_path_mask(positions, camera_path, radius)
        if keep.any():
            positions, colors, opacities, scales, rotations = (
                values[keep] for values in (positions, colors, opacities, scales, rotations)
            )
            if sh_coeffs is not None:
                sh_coeffs = sh_coeffs[keep]
            stats["clearance_radius"] = radius
            stats["removed_near_path"] = int((~keep).sum())
            logger.info("Camera clearance %.4g removed %d splats", radius, (~keep).sum())
        else:
            logger.warning("Ignoring camera clearance that would empty the scene")
    stats["n_after"] = positions.shape[0]

    # 3DGS PLY files store unit quaternions. Optimisation drifts them off the
    # unit sphere (measured norms 0.58-1.62), which is not what the format
    # specifies and which some viewers do not correct for. Normalise here so the
    # exported file is standards-compliant.
    if rotations is not None and len(rotations):
        norms = np.linalg.norm(rotations, axis=1, keepdims=True)
        degenerate = norms[:, 0] < 1e-8
        if degenerate.any():
            logger.warning(
                "Normalising %d degenerate rotation quaternion(s) to identity",
                int(degenerate.sum()),
            )
            rotations = np.array(rotations, dtype=np.float32, copy=True)
            rotations[degenerate] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            norms = np.linalg.norm(rotations, axis=1, keepdims=True)
        rotations = (rotations / np.maximum(norms, 1e-12)).astype(np.float32)

    # ---- Write final PLY (always) ----
    # Viewers expect the reference 3DGS encoding (logit opacity, log scale).
    # Writing SphereForge's internal activated values made every viewer
    # inflate each splat to exp(scale) >= 1 scene unit.
    opacity_logits, log_scales = to_standard_3dgs_encoding(opacities, scales)
    stats["ply_encoding"] = "3dgs_logit_log"
    final_ply = output_dir / "final.ply"
    write_ply(
        final_ply,
        positions=positions,
        colors=colors,
        opacities=opacity_logits,
        scales=log_scales,
        rotations=rotations,
        # read_ply's sh_coeffs is DC + f_rest; write_ply takes only f_rest.
        sh_coeffs=sh_coeffs[:, 3:] if sh_coeffs is not None and sh_coeffs.shape[-1] > 3 else None,
    )
    output_paths: dict[str, Path] = {"ply": final_ply}
    logger.info("Final PLY: %s (%d Gaussians)", final_ply, positions.shape[0])

    # ---- Export in requested formats ----
    for fmt in config.export_format:
        if fmt == "ply":
            continue  # Already done

        if fmt == "sog":
            from sphereforge.stages.stage08_export.sog_export import export_sog
            sog_path = export_sog(final_ply, output_dir / "final.sog")
            output_paths["sog"] = sog_path

        elif fmt == "spz":
            from sphereforge.stages.stage08_export.spz_export import export_spz
            spz_path = export_spz(final_ply, output_dir / "final.spz")
            output_paths["spz"] = spz_path

        elif fmt == "html":
            from sphereforge.stages.stage08_export.html_viewer import generate_html_viewer
            html_path = generate_html_viewer(final_ply, output_dir / "viewer.html", **(viewer_pose or {}))
            output_paths["html"] = html_path

        else:
            logger.warning("Unknown export format: %s", fmt)

    # ---- Optional mesh extraction ----
    if config.extract_mesh:
        from sphereforge.stages.stage08_export.mesh_extraction import extract_navigation_mesh
        mesh_path = extract_navigation_mesh(positions, output_dir / "navigation_mesh.obj")
        output_paths["mesh"] = mesh_path

    logger.info(
        "Stage 8 complete: %d Gaussians, %d export formats: %s",
        positions.shape[0],
        len(output_paths),
        list(output_paths.keys()),
    )

    return {
        "output_paths": output_paths,
        "stats": stats,
    }
