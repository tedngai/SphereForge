"""Use training images and calibrated camera motion to flag inconsistent pixels."""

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

from sphereforge.common.io import read_image

if TYPE_CHECKING:
    from sphereforge.config import V3Config

logger = logging.getLogger("sphereforge.stage06.motion")


def motion_outliers(
    a: dict, b: dict, flow: np.ndarray, reverse: np.ndarray, threshold: float
) -> np.ndarray:
    """Find reliable flow tracks inconsistent with the static scene's epipolar lines.

    Args:
        a: Source view with world-to-camera pose and intrinsics.
        b: Destination view in the same coordinate system.
        flow: Forward displacement in training pixels.
        reverse: Backward displacement sampled on the destination grid.
        threshold: Minimum perpendicular displacement from the epipolar line.
    """
    h, w = flow.shape[:2]
    relative = np.asarray(b["viewmat"], dtype=np.float64) @ np.linalg.inv(
        np.asarray(a["viewmat"], dtype=np.float64)
    )
    t = relative[:3, 3]
    if np.linalg.norm(t) < 1e-7:
        return np.zeros((h, w), bool)
    x, y, z = t / np.linalg.norm(t)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    ka, kb = (np.linalg.inv(np.asarray(v["K"], dtype=np.float64)) for v in (a, b))
    fundamental = kb.T @ cross @ relative[:3, :3] @ ka
    yy, xx = np.indices((h, w), dtype=np.float32)
    # COLMAP coordinates put the first pixel center at (0.5, 0.5).
    lines = np.stack([xx + 0.5, yy + 0.5, np.ones_like(xx)], axis=-1) @ fundamental.T
    u, v = xx + flow[..., 0], yy + flow[..., 1]
    norm = np.hypot(lines[..., 0], lines[..., 1])
    deviation = np.abs(lines[..., 0] * (u + 0.5) + lines[..., 1] * (v + 0.5) + lines[..., 2])
    back = cv2.remap(reverse, u, v, cv2.INTER_LINEAR)
    valid = (u >= 0) & (v >= 0) & (u < w - 1) & (v < h - 1) & (norm > 1e-8)
    valid &= ((flow + back) ** 2).sum(axis=-1) < 1.5**2
    return valid & (deviation > threshold * norm)


def _motion_masks(train: list[dict], threshold: float) -> dict[str, np.ndarray]:
    sensors = defaultdict(list)
    for view in train:
        sensors[Path(view["name"]).parent].append(view)
    masks = {}
    kernel = np.ones((3, 3), np.uint8)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for sequence in sensors.values():
        sequence.sort(key=lambda v: v["frame"])
        gray = [
            cv2.cvtColor(v["target_image"].permute(1, 2, 0).numpy(), cv2.COLOR_RGB2GRAY)
            for v in sequence
        ]
        for i, (a, b) in enumerate(itertools.pairwise(sequence)):
            if gray[i].shape != gray[i + 1].shape or min(gray[i].shape) < 16:
                continue
            fwd = flow.calc(gray[i], gray[i + 1], None)
            rev = flow.calc(gray[i + 1], gray[i], None)
            for src, dst, uv, vu in ((a, b, fwd, rev), (b, a, rev, fwd)):
                bad = motion_outliers(src, dst, uv, vu, threshold)
                # Reject isolated matches, and discard pairs dominated by bad registration.
                solid = cv2.morphologyEx(bad.astype(np.uint8), cv2.MORPH_OPEN, kernel)
                bad = cv2.dilate(solid, kernel, iterations=2).astype(bool)
                if bad.any() and bad.mean() < 0.15:
                    name = src["name"]
                    masks[name] = masks.get(name, False) | bad
    return masks


def apply_training_masks(config: V3Config, root: Path, train: list[dict]) -> dict:
    """Attach validity masks to training crops and fingerprint the effective exclusions.

    Stage 2 stores nonzero invalid pixels. Training uses True for valid pixels.
    Only adjacent training views from the same sensor supply flow.
    """
    if any(v["split"] != "train" for v in train):
        raise ValueError("Mask estimation requires training views only")
    motion = _motion_masks(train, config.motion_threshold_px) if config.motion_threshold_px else {}
    counts = {}
    digest = hashlib.sha256()
    total = 0
    for v in train:
        name = v["name"]
        h, w = v["height"], v["width"]
        total += h * w
        excluded = np.zeros((h, w), bool)
        if config.use_masks:
            mask = read_image(root / "cubemaps/masks" / name)
            original_size = (round(w / v["scale"][0]), round(h / v["scale"][1]))
            if mask.shape[:2] != original_size[::-1]:
                raise ValueError(f"Mask dimensions do not match {name}")
            excluded = cv2.resize(mask.max(axis=2), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if name in motion:
            excluded |= motion[name]
        if excluded.all():
            raise ValueError(f"Mask excludes all pixels of {name}")
        if excluded.any():
            counts[name] = int(excluded.sum())
            v["valid_mask"] = torch.from_numpy(~excluded)
            digest.update(name.encode())
            digest.update(excluded.tobytes())
    excluded_count = sum(counts.values())
    logger.info(
        "Masks excluded %d/%d training pixels across %d crops", excluded_count, total, len(counts)
    )
    return dict(
        excluded_pixels=excluded_count,
        total_pixels=total,
        per_view=counts,
        sha256=digest.hexdigest(),
    )
