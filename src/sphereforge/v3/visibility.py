"""Flag near-path splats that repeatedly occupy observed free space."""

from __future__ import annotations

import math
from collections import defaultdict

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from sphereforge.stages.stage06_optimization.training_loop import _fixed_psnr
from sphereforge.v3.triangulation import _camera


def free_space_votes(points: np.ndarray, extent: np.ndarray, train: list[dict]) -> np.ndarray:
    """Require independent timestamps and veto removal near a measured surface."""
    groups = defaultdict(list)
    for view in train:
        if view["split"] != "train":
            raise ValueError("Only training observations can vote on pruning")
        if "tracks" in view:
            groups[view["frame"]].append(view)
    votes = np.zeros(len(points), dtype=np.int32)
    supported = np.zeros_like(votes, dtype=bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for group in groups.values():
        conflict = np.zeros_like(supported)
        for view in group:
            h, w = view["height"], view["width"]
            indices, depths = view["tracks"]
            # Nearest observed depth in a four-pixel disk. At edges the foreground wins.
            grid = np.full((h, w), np.inf, dtype=np.float32)
            grid.flat[indices.cpu().numpy()] = depths.cpu().numpy()
            grid = cv2.erode(grid, kernel, borderType=cv2.BORDER_REPLICATE)
            projection, center = _camera(view)
            uvz = (points - center) @ projection.T
            x, y, z = uvz.T
            take = np.flatnonzero((z > 0) & (x >= 0) & (x < w * z) & (y >= 0) & (y < h * z))
            u, v = (uvz[take, :2] / z[take, None]).astype(int).T
            d = grid[v, u]
            ok = np.isfinite(d)
            take, d = take[ok], d[ok]
            conflict[take] |= z[take] + extent[take] < 0.72 * d
            supported[take] |= np.abs(z[take] - d) <= 0.15 * d + extent[take]
        votes += conflict
    return np.where(supported, 0, votes)


@torch.no_grad()
def filter_floaters(params: dict, train: list[dict]) -> tuple[dict, dict]:
    """Keep the raw checkpoint. Discard a risky prune using a training-only guard."""
    centers = np.array([view["center"] for view in train])
    radius = np.linalg.norm(centers - centers.mean(0), axis=1).max()
    points = params["positions"].cpu().numpy()
    near = cKDTree(centers).query(points)[0] < 0.45 * radius
    extent = params["scales"].exp().amax(dim=1).cpu().numpy() * 2
    votes = np.zeros(len(points), dtype=np.int32)
    votes[near] = free_space_votes(points[near], extent[near], train)
    stats = dict(
        near_path=int(near.sum()), proposed=int((votes >= 3).sum()), removed=0, attempts=[]
    )
    views = sorted(train, key=lambda v: v["name"])
    sample = [views[i] for i in np.linspace(0, len(views) - 1, min(36, len(views)), dtype=int)]
    degree = math.isqrt(params["colors"].shape[1]) - 1

    def score(data: dict) -> float:
        keys = ("positions", "scales", "rotations", "opacities", "colors")
        return _fixed_psnr(tuple(data[k] for k in keys), sample, degree)

    baseline = score(params)
    for required in (3, 6, 12, 24):
        remove = votes >= required
        if not remove.any():
            break
        trial = dict(required=required, count=int(remove.sum()))
        stats["attempts"].append(trial)
        if remove.mean() > 0.03:
            trial["rejected"] = "over safety limit"
            continue
        keep = torch.as_tensor(~remove, device=params["positions"].device)
        trimmed = {k: value[keep] for k, value in params.items()}
        drop = baseline - score(trimmed)
        if math.isfinite(drop):
            trial["training_drop_db"] = drop
            if drop <= 0.1:
                stats.update(removed=int(remove.sum()), training_drop_db=drop)
                return trimmed, stats
        trial["rejected"] = "training quality guard"
    return params, stats
