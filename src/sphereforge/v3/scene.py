"""One camera contract for training, sparse initialization, viewing and scoring."""

from __future__ import annotations

import hashlib
import itertools
import logging
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from sphereforge.common.colmap_helpers import quat_to_rotation_matrix
from sphereforge.common.io import read_image
from sphereforge.stages.stage06_optimization.pipeline import (
    _camera_to_intrinsics_matrix,
    load_view_depth,
)

if TYPE_CHECKING:
    from sphereforge.config import V3Config

logger = logging.getLogger("sphereforge.stage05.sparse")


def isolated_jumps(centers: np.ndarray, factor: float) -> set[int]:
    """Flag short excursions that immediately return to the camera path."""
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    typical = np.median(steps) if len(steps) else 0.0
    if typical <= 1e-8:
        return set()
    jumps = np.flatnonzero(steps > factor * typical)
    bad = set()
    for left, right in itertools.pairwise(jumps):
        if (
            left not in bad
            and right - left <= 3
            and np.linalg.norm(centers[left] - centers[right + 1]) < factor * typical
        ):
            bad.update(range(left + 1, right + 1))
    return bad


def _camera(image: dict, cam: dict, width_limit: int) -> dict:
    name = image["name"].replace("\\", "/").removeprefix("images/")
    if Path(name).anchor or ".." in Path(name).parts or not name:
        raise ValueError(f"Invalid registered image name {name}")
    if cam["model"] not in {"PINHOLE", "SIMPLE_PINHOLE"}:
        raise ValueError(f"Undistort {name} before V3 training (got {cam['model']})")
    k = _camera_to_intrinsics_matrix(cam).numpy()
    w, h = cam["width"], cam["height"]
    fx, fy = k[0, 0], k[1, 1]
    if (
        not np.isfinite(k).all()
        or min(w, h, fx, fy) <= 0
        or max(fx, fy) > 2 * min(fx, fy)
        or not 0 <= k[0, 2] <= w
        or not 0 <= k[1, 2] <= h
    ):
        raise ValueError(f"Invalid calibration for {name}")
    width = min(w, width_limit)
    height = max(1, round(h * width / w))
    scale = [width / w, height / h]
    k[:2] *= np.array(scale)[:, None]
    q = np.array([image[a] for a in ("qw", "qx", "qy", "qz")])
    pose = np.eye(4)
    pose[:3, 3] = [image[a] for a in ("tx", "ty", "tz")]
    if not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(q), 1, atol=1e-4):
        raise ValueError(f"Invalid pose for {name}")
    pose[:3, :3] = quat_to_rotation_matrix(*(q / np.linalg.norm(q)))
    return dict(
        name=name,
        frame=Path(name).name,
        width=width,
        height=height,
        scale=scale,
        K=k.tolist(),
        viewmat=pose.tolist(),
        center=(-pose[:3, :3].T @ pose[:3, 3]).tolist(),
        fov=float(np.degrees(2 * np.arctan(width / (2 * k[0, 0])))),
    )


def build_scene(config: V3Config, root: Path, model: dict) -> tuple[list, list, dict]:
    """Split whole timestamps, validate targets and keep resized RGB on the CPU."""
    rig = (root / "cubemaps/panorama_rig.json").is_file()
    records = []
    centers = defaultdict(list)
    for idx, image in sorted(model["images"].items(), key=lambda p: p[1]["name"]):
        cam = model["cameras"][image["camera_id"]]
        record = _camera(image, cam, config.max_width)
        record["id"] = idx
        records.append(record)
        centers[record["frame"]].append(record["center"])
    frames = sorted(centers)
    if len(frames) < 3:
        raise ValueError("Need at least three registered timestamps")
    trajectory = np.array([np.median(centers[f], axis=0) for f in frames])
    if rig:
        spread = max(
            np.linalg.norm(np.asarray(centers[name]) - center, axis=1).max()
            for name, center in zip(frames, trajectory, strict=True)
        )
        extent = np.linalg.norm(np.ptp(trajectory, axis=0))
        if spread > max(1e-5, 1e-4 * extent):
            raise ValueError(f"Rig cameras disagree about frame centers (spread {spread:.4g})")
    if np.linalg.norm(np.ptp(trajectory, axis=0)) < 1e-8:
        raise ValueError("No camera translation across registered frames")
    jumps = {frames[i] for i in isolated_jumps(trajectory, config.jump_factor)}
    excluded = jumps | set(config.exclude_frames)
    requested = set(config.holdout_frames)
    unknown = (excluded | requested) - set(frames)
    if unknown or excluded & requested:
        raise ValueError(
            f"Unknown or conflicting frame selection: {unknown | (excluded & requested)}"
        )
    usable = [f for f in frames if f not in excluded]
    if len(usable) < 3:
        raise ValueError("Too few timestamps after excluding poses")
    test = requested or (set(frames[config.holdout_every - 1 :: config.holdout_every]) - excluded)
    test = test or {usable[len(usable) // 2]}
    if len(usable) - len(test) < config.min_track_frames:
        raise ValueError("Too few training frames after holdout")
    train, holdout = [], []
    digest = hashlib.sha256()
    for record in records:
        name, frame = record["name"], record["frame"]
        if frame in excluded:
            record["split"] = "excluded"
            continue
        record["split"] = "test" if frame in test else "train"
        cam = model["cameras"][model["images"][record["id"]]["camera_id"]]
        rgb = read_image(root / "cubemaps/images" / name)
        if rgb.shape != (cam["height"], cam["width"], 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Image and registered camera disagree for {name}")
        size = (record["width"], record["height"])
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        digest.update(rgb.tobytes())
        view = {
            **record,
            "rig": rig,
            "viewmat": torch.Tensor(record["viewmat"]),
            "K": torch.Tensor(record["K"]),
            "target_image": torch.from_numpy(rgb).permute(2, 0, 1),
        }
        if config.depth_weight and frame not in test:
            z = load_view_depth(name, root / "depth", root / "cubemaps", cam)
            depth = cv2.resize(z.numpy(), size, interpolation=cv2.INTER_NEAREST)
            if not (depth > 0).any():
                raise ValueError(f"No usable depth after resizing {name}")
            digest.update(depth.tobytes())
            view["target_depth"] = torch.from_numpy(depth)
        (holdout if frame in test else train).append(view)
    logger.info(
        "%d training views, %d evaluation views, excluded %s",
        len(train),
        len(holdout),
        sorted(excluded),
    )
    return (
        train,
        holdout,
        dict(
            version=3,
            model=model["_source_dir"],
            views=records,
            targets_sha256=digest.hexdigest(),
            excluded=sorted(excluded),
            isolated_jumps=sorted(jumps),
            holdout=sorted(test),
            train_views=len(train),
            test_views=len(holdout),
        ),
    )


def sparse_seeds(config: V3Config, model: dict, train: list[dict], budget: int) -> dict:
    """Seed reliable tracks using one median color vote per training timestamp."""
    samples = defaultdict(lambda: defaultdict(list))
    for view in train:
        if view["split"] != "train":
            raise ValueError("Only training views may initialize colors")
        if "source_index" in view:
            continue  # Only original COLMAP observations may seed geometry.
        image = model["images"][view["id"]]
        xy = np.asarray(image["xy"]).reshape(-1, 2) * view["scale"]
        valid = ((xy >= 0) & (xy < [view["width"], view["height"]])).all(axis=1)
        x, y = xy[valid].astype(np.int64).T
        values = view["target_image"].permute(1, 2, 0).numpy()[y, x]
        ids = np.asarray(image["point3D_ids"])[valid]
        if "valid_mask" in view:
            keep = view["valid_mask"].numpy()[y, x]
            ids, values = ids[keep], values[keep]
        for pid, color in zip(ids, values, strict=True):
            samples[pid][view["frame"]].append(color)
    points, colors = [], []
    for pid, point in model["points3D"].items():
        track = samples.get(pid, {})
        if (
            len(track) < config.min_track_frames
            or not 0 <= point["error"] <= config.max_track_error
        ):
            continue
        xyz = [point[a] for a in ("x", "y", "z")]
        if not np.isfinite(xyz).all():
            continue
        points.append(xyz)
        votes = [c[0] if len(c) == 1 else np.median(c, axis=0) for c in track.values()]
        colors.append(np.median(votes, axis=0))
    n = min(len(points), config.seed_limit, budget)
    if n < 4:
        raise ValueError(f"Only {n} usable sparse points. Check calibration and track support.")
    rows = np.arange(n)
    if n < len(points):
        rows = np.sort(np.random.default_rng(config.seed).choice(len(points), n, replace=False))
    xyz = np.asarray(points)[rows]
    distances = cKDTree(xyz).query(xyz, k=4)[0][:, 1:]
    scales = np.sqrt(np.mean(distances**2, axis=1)).clip(0.002, config.max_seed_scale)
    logger.info("Using %d of %d supported sparse tracks", n, len(points))
    return dict(
        positions=torch.as_tensor(xyz, dtype=torch.float32),
        colors=torch.as_tensor(np.array(colors)[rows], dtype=torch.float32) / 255,
        opacities=torch.full((n,), -2.1972246),
        scales=torch.tensor(np.log(scales), dtype=torch.float32)[:, None].repeat(1, 3),
        rotations=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, 1),
    )
