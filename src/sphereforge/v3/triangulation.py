"""Triangulate static corners in three calibrated training panoramas."""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from sphereforge.config import GeometryConfig

logger = logging.getLogger("sphereforge.stage05.triangulation")


def _camera(view: dict) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(view["K"], dtype=float)
    return k @ np.asarray(view["viewmat"], dtype=float)[:3, :3], np.asarray(view["center"])


def triangulate(
    cameras: list[tuple[np.ndarray, np.ndarray]],
    pixels: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use intersecting rays and reject weak parallax, negative depths and poor reprojection.

    Args:
        cameras: Pairs of K times R and world-space camera center.
        pixels: Observations in COLMAP pixel coordinates, shape (views, points, 2).
        radius: Training trajectory radius in the same units as the camera centers.
    """
    if len(cameras) < 3 or len(cameras) != len(pixels):
        raise ValueError("Need matching observations in three or more cameras")
    rays = []
    for (projection, _), xy in zip(cameras, pixels, strict=True):
        ray = np.column_stack([xy, np.ones(len(xy))]) @ np.linalg.inv(projection).T
        rays.append(ray / np.linalg.norm(ray, axis=1, keepdims=True))
    rays = np.stack(rays)
    centers = np.stack([c for _, c in cameras])
    normal = np.eye(3) - rays[..., None] * rays[..., None, :]
    rhs = np.einsum("vnij,vj->ni", normal, centers)
    system = normal.sum(0)
    # Degenerate systems are excluded by the parallax test below.
    xyz = np.linalg.solve(system + np.eye(3) * 1e-10, rhs[..., None])[..., 0]
    angle = np.linalg.norm(np.cross(rays[0], rays[1:]), axis=-1).max(0)
    valid = angle > np.sin(np.deg2rad(1.0))
    for (projection, center), xy in zip(cameras, pixels, strict=True):
        uvz = (xyz - center) @ projection.T
        uv = uvz[:, :2] / np.maximum(uvz[:, 2:], 1e-8)
        valid &= (uvz[:, 2] > 0.025 * radius) & (uvz[:, 2] < 8 * radius)
        valid &= np.linalg.norm(uv - xy, axis=1) < 1.25
    proj, origin = cameras[0]
    return valid, xyz, ((xyz - origin) @ proj[2]).astype(np.float32)


def _neighbors(centers: np.ndarray, idx: int, radius: float) -> list[int]:
    """Select two nearby frames with useful translation, allowing one-sided ends."""
    distances = np.linalg.norm(centers - centers[idx], axis=1)
    candidates = [
        i
        for i, d in enumerate(distances)
        if 0.008 * radius < d < 0.105 * radius and abs(i - idx) <= 10
    ]
    if len(candidates) < 2:
        return []
    a = min(candidates, key=lambda i: abs(distances[i] - 0.031 * radius))
    rest = [i for i in candidates if np.linalg.norm(centers[i] - centers[a]) > 0.009 * radius]
    if not rest:
        return []
    b = min(rest, key=lambda i: ((a - idx) * (i - idx) > 0, abs(distances[i] - 0.045 * radius)))
    return [a, b]


def _matches(views: list[dict], gray: list[np.ndarray], radius: float) -> tuple | None:
    corners = cv2.goodFeaturesToTrack(gray[0], 650, 0.005, 7, blockSize=5)
    if corners is None:
        return None
    source = corners.reshape(-1, 2)
    cams = [_camera(view) for view in views]
    rays = np.column_stack([source + 0.5, np.ones(len(source))]) @ np.linalg.inv(cams[0][0]).T
    points = [source]
    ok = np.ones(len(source), bool)
    bounds = np.array(gray[0].shape[::-1]) - 6
    opts = dict(winSize=(17, 17), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    for (projection, _), other in zip(cams[1:], gray[1:], strict=True):
        xyz = rays @ projection.T
        guess = (xyz[:, :2] / xyz[:, 2:].clip(0.1) - 0.5).astype(np.float32)
        dest, fwd, err = cv2.calcOpticalFlowPyrLK(gray[0], other, source, guess, **opts)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(other, gray[0], dest, source.copy(), **opts)
        ok &= (fwd.ravel() > 0) & (rev.ravel() > 0) & (err.ravel() < 14)
        ok &= np.linalg.norm(back - source, axis=1) < 0.7
        ok &= ((dest >= 6) & (dest < bounds)).all(axis=1)
        points.append(dest)
    if not ok.any():
        return None
    pixels = np.stack(points)[:, ok]
    good, xyz, z = triangulate(cams, pixels + 0.5, radius)
    if not good.any():
        return None
    rgb = []
    for view, uv in zip(views, pixels[:, good], strict=True):
        x, y = uv.round().astype(int).T
        rgb.append(view["target_image"].numpy()[:, y, x].T.astype(float))
    colors = np.stack(rgb)
    stable = np.ptp(colors, axis=0).mean(axis=1) < 35
    if not stable.any():
        return None
    return (
        pixels[0, good][stable].astype(int),
        xyz[good][stable],
        z[good][stable],
        np.median(colors[:, stable], axis=0),
    )


def collect_tracks(train: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Collect source-pixel depths, colors and world points from training views only."""
    groups = defaultdict(list)
    for view in train:
        if view["split"] != "train" or not view.get("rig"):
            raise ValueError("Triangulation requires training rig views only")
        groups[Path(view["name"]).parent.name].append(view)
    locations, colors, scales = [], [], []
    digest = hashlib.sha256()
    for group in groups.values():
        group.sort(key=lambda v: v["frame"])
        centers = np.asarray([v["center"] for v in group])
        radius = np.linalg.norm(centers - centers.mean(0), axis=1).max()
        gray = [
            cv2.cvtColor(v["target_image"].permute(1, 2, 0).numpy(), cv2.COLOR_RGB2GRAY)
            for v in group
        ]
        for i, view in enumerate(group):
            others = _neighbors(centers, i, radius)
            if len(others) != 2:
                continue
            ids = [i, *others]
            found = _matches([group[j] for j in ids], [gray[j] for j in ids], radius)
            if found is None:
                continue
            uv, xyz, depth, rgb = found
            indices = (uv[:, 1] * view["width"] + uv[:, 0]).astype(np.int64)
            digest.update(view["name"].encode())
            for array in (indices, xyz, depth, rgb):
                digest.update(array.tobytes())
            view["tracks"] = torch.from_numpy(indices), torch.from_numpy(depth)
            locations.append(xyz)
            colors.append(rgb)
            scales.append(depth / float(view["K"][0, 0]))
    if not locations:
        raise ValueError("No consistent training tracks found for geometry")
    return (
        np.concatenate(locations),
        np.concatenate(colors),
        np.concatenate(scales),
        dict(
            supported_views=len(locations),
            observations=sum(map(len, locations)),
            tracks_sha256=digest.hexdigest(),
        ),
    )


def seed_surface(
    params: dict,
    xyz: np.ndarray,
    rgb: np.ndarray,
    pixel: np.ndarray,
    limit: int,
) -> dict:
    """Fill uncovered static regions with small, faint SH splats at measured depths."""
    if limit <= 0 or not len(xyz):
        return params
    support = params["opacities"].view(-1).sigmoid().numpy() > 0.05
    distances, _ = cKDTree(params["positions"].numpy()[support]).query(xyz)
    footprint = np.maximum(pixel, 1e-6)
    selected = np.flatnonzero(distances > 1.25 * footprint)
    if not len(selected):
        return params
    # Avoid seeding multiple nearby observations of the same detail.
    grid = np.floor(xyz[selected] / np.median(footprint)).astype(np.int64)
    _, unique = np.unique(grid, axis=0, return_index=True)
    rows = selected[unique]
    if len(rows) > limit:
        rows = np.random.default_rng(42).choice(rows, limit, replace=False)
    n = len(rows)
    seeds = {k: v.new_zeros((n, *v.shape[1:])) for k, v in params.items()}
    seeds["positions"][:] = torch.as_tensor(xyz[rows])
    seeds["colors"][:, 0] = torch.as_tensor((rgb[rows] / 255 - 0.5) / 0.28209479177387814)
    seeds["rotations"][:, 0] = 1
    seeds["opacities"].fill_(-2.75)
    seeds["scales"][:] = torch.as_tensor(np.log(1.25 * footprint[rows]))[:, None]
    return {key: torch.cat([value, seeds[key]]) for key, value in params.items()}


def add_geometry(
    cfg: GeometryConfig, train: list[dict], params: dict, budget: int, report: dict
) -> dict:
    """Attach geometrically verified depth observations and add optional surface seeds."""
    xyz, rgb, pixel, stats = collect_tracks(train)
    start = len(params["positions"])
    params = seed_surface(params, xyz, rgb, pixel, min(cfg.depth_seeds, budget - start))
    report.update(**stats, new_seeds=len(params["positions"]) - start)
    if cfg.depth_weight:
        for view in train:
            if "tracks" in view:
                view["track_weight"] = cfg.depth_weight
    logger.info(
        "Verified %d depths on %d views and added %d seeds",
        stats["observations"],
        stats["supported_views"],
        report["new_seeds"],
    )
    return params
