"""Experimental single-PLY merge using radial free-space evidence at training cameras."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from sphereforge.common.io import read_ply, write_ply
from sphereforge.stages.stage03_sfm.model_reader import read_sparse_model
from sphereforge.stages.stage08_export.pipeline import camera_path_mask
from sphereforge.v3.extension import rig_folder
from sphereforge.v3.validate import training_path


def training_surfaces(model: dict, frames: dict[str, int]) -> dict[int, np.ndarray]:
    """Use one ray per sparse landmark and timestamp, reserving every fifth ID."""
    seen = defaultdict(set)
    for row in model["images"].values():
        frame = Path(row["name"].replace("\\", "/")).name
        if frame in frames:
            for pid in row["point3D_ids"]:
                if pid % 5:
                    seen[pid].add(frames[frame])
    surfaces = defaultdict(list)
    for pid, times in seen.items():
        point = model["points3D"].get(pid)
        if len(times) >= 3 and point and 0 <= point["error"] <= 1.5:
            xyz = [point[k] for k in "xyz"]
            if np.isfinite(xyz).all():
                for i in times:
                    surfaces[i].append(xyz)
    return {i: np.array(rows, dtype=np.float32) for i, rows in surfaces.items()}


def _rays(points: np.ndarray, center: np.ndarray) -> tuple:
    x, y, z = (points - center).T
    h = np.hypot(x, z)
    u = np.floor((np.arctan2(x, z) / np.pi + 1) * 256).astype(int) % 512
    v = np.floor((np.arctan2(y, h) / np.pi + 0.5) * 256).astype(int).clip(0, 255)
    return v, u, np.hypot(y, h)


def ray_votes(
    points: np.ndarray, extent: np.ndarray, measured: np.ndarray, center: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compare radial distances in a small cone, favoring the closest measured surface."""
    row, col, depth = _rays(measured, center)
    grid = np.full((256, 512), np.inf, np.float32)
    np.minimum.at(grid, (row, col), depth)
    padded = np.pad(grid, ((0, 0), (1, 1)), mode="wrap")
    grid = cv2.erode(padded, np.ones((3, 3), np.uint8))[:, 1:-1]
    row, col, depth = _rays(points, center)
    observed = grid[row, col]
    visible = np.isfinite(observed) & (observed < 1e30)
    bad = visible & (depth + extent < 0.75 * observed)
    good = visible & (np.abs(depth - observed) < 0.1 * observed + extent)
    return bad, good


def static_merge(scene: dict, base: dict, files: list[Path], export: Path) -> dict:
    """Carve repeated foreign foreground, remove duplicates and retain all PLY attributes."""
    ids = base["sampling"]["original_indices"]
    early = {
        v["frame"]: ids[v["frame"]]
        for v in base["views"]
        if v["split"] == "train" and "source_index" not in v
    }
    ext = scene["settings"]["refinement"]["extension"]
    later = {f"frame_{i:06d}.png": i for i in ext["indices"]}
    original = training_surfaces(read_sparse_model(Path(base["model"])), early)
    added = training_surfaces(read_sparse_model(rig_folder(scene)), later)
    rigs = training_path(scene, ids, None)
    poses = {i: np.array(next(iter(rigs[i].values()))["center"], np.float32) for i in sorted(rigs)}
    if min(len(original), len(added)) < 4 or not (set(original) | set(added)) <= poses.keys():
        raise ValueError("Insufficient training-only support for static merge")
    parts = [read_ply(path) for path in files]
    if any(d["sh_coeffs"] is None for d in parts) or (
        parts[0]["sh_coeffs"].shape[1] != parts[1]["sh_coeffs"].shape[1]
    ):
        raise ValueError("Need matching spherical harmonic exports")
    xyz = np.concatenate([d["positions"] for d in parts])
    n = len(parts[0]["positions"])
    extent = 2 * np.exp(np.concatenate([d["scales"] for d in parts])).max(1)
    conflicts = np.zeros(len(xyz), np.int32)
    supports = np.zeros_like(conflicts)
    rows = []
    for surfaces, own, other in [
        (original, slice(None, n), slice(n, None)),
        (added, slice(n, None), slice(None, n)),
    ]:
        for i, cloud in sorted(surfaces.items()):
            bad, good = ray_votes(xyz, extent, cloud, poses[i])
            conflicts[other] += bad[other]
            supports[own] += good[own]
            rows.append(
                dict(source_index=i, measured=len(cloud), foreign_conflicts=int(bad[other].sum()))
            )
    radius = (
        scene["settings"]["export_clearance_ratio"]
        * scene["refinement"]["extension"]["clearance_scale"]
    )
    path = np.stack(list(poses.values())).astype(float)
    radius *= np.linalg.norm(path - path.mean(0), axis=1).max()
    clear = camera_path_mask(xyz, path, radius) if radius > 0 else np.ones(len(xyz), bool)
    keep = clear & ~((conflicts >= 3) & (supports < 2))
    src = np.flatnonzero(keep[:n])
    if not len(src):
        raise ValueError("No early geometry remaining")
    distance, index = cKDTree(xyz[src]).query(xyz[n:])
    duplicate = distance < 0.125 * np.minimum(extent[n:], extent[src[index]])
    keep[n:] &= ~duplicate
    if not keep[n:].any():
        raise ValueError("No late geometry remaining")

    def field(key: str) -> np.ndarray:
        return np.concatenate([d[key] for d in parts])[keep]

    write_ply(
        export / "final.ply",
        positions=xyz[keep],
        colors=field("colors"),
        opacities=field("opacities"),
        scales=field("scales"),
        rotations=field("rotations"),
        sh_coeffs=field("sh_coeffs")[:, 3:],
    )
    return dict(
        input_counts=[n, len(xyz) - n],
        output_counts=[int(keep[:n].sum()), int(keep[n:].sum())],
        repeated_conflicts=[int((conflicts[:n] >= 3).sum()), int((conflicts[n:] >= 3).sum())],
        protected=int(((conflicts >= 3) & (supports >= 2) & clear).sum()),
        near_path=int((~clear).sum()),
        duplicates=int(duplicate.sum()),
        frames=rows,
    )
