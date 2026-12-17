"""Small shared pose corrections measured against a frozen training scene."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from sphereforge.stages.stage06_optimization.training_loop import render_gaussians
from sphereforge.v3.sampling import refine_pose

logger = logging.getLogger("sphereforge.stage06.pose")


def corrected_camera(view: dict, center: np.ndarray, delta: np.ndarray) -> torch.Tensor:
    """Rotate the rig in world coordinates, keeping all its sensors at one center."""
    result = np.eye(4)
    result[:3, :3] = np.asarray(view["viewmat"])[:3, :3] @ delta
    result[:3, 3] = -result[:3, :3] @ center
    return torch.tensor(result, dtype=torch.float32)


def _render(model: dict, view: dict, pose: torch.Tensor) -> tuple:
    image, z, alpha = render_gaussians(
        **model,
        viewmat=pose,
        K=view["K"],
        fov=view["fov"],
        image_height=view["height"],
        image_width=view["width"],
    )
    return image.clamp(0, 1), z, alpha


def _tracks(
    view: dict, rgb: torch.Tensor, depth: torch.Tensor, alpha: torch.Tensor
) -> tuple[np.ndarray, np.ndarray] | None:
    """Trace reliably visible model corners into a real training image and unproject them."""
    rendered = (rgb.permute(1, 2, 0) * 255).round().byte().cpu().numpy()
    gray = cv2.cvtColor(rendered, cv2.COLOR_RGB2GRAY)
    target = cv2.cvtColor(view["target_image"].permute(1, 2, 0).numpy(), cv2.COLOR_RGB2GRAY)
    support = (alpha > 0.95) & torch.isfinite(depth) & (depth > 0.01)
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=450,
        qualityLevel=0.01,
        minDistance=6,
        mask=support.byte().cpu().numpy(),
    )
    if corners is None:
        return None
    points = corners.reshape(-1, 2)
    options = dict(winSize=(13, 13), maxLevel=1)
    dest, ok, err = cv2.calcOpticalFlowPyrLK(gray, target, points, None, **options)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(target, gray, dest, None, **options)
    keep = (
        (ok.ravel() > 0)
        & (rev.ravel() > 0)
        & (err.ravel() < 18)
        & (np.linalg.norm(back - points, axis=1) < 0.6)
        & (np.linalg.norm(dest - points, axis=1) < 5)
        & ((dest >= 4) & (dest < np.array(gray.shape[::-1]) - 4)).all(axis=1)
    )
    if not keep.any():
        return None
    xy = points[keep]
    x, y = xy.astype(int).T
    z = depth.cpu().numpy()[y, x]
    # LK pixel centers are integers. COLMAP and gsplat use half-integers.
    rays = np.column_stack([xy + 0.5, np.ones(len(x))]) @ np.linalg.inv(view["K"].numpy()).T
    xyz = (rays * z[:, None]) @ view["viewmat"].numpy()[:3, :3] + view["center"]
    return xyz, dest[keep] + 0.5


def _fit(model: dict, group: list[dict], radius: float) -> dict | None:
    """Reserve every third sensor to independently check each shared correction."""
    fit = [view for i, view in enumerate(group) if i % 3 != 2]
    check = group[2::3]
    if len(fit) < 3 or len(check) < 2:
        return None
    projections, points, target, sensors = [], [], [], []
    for view in fit:
        result = _tracks(view, *_render(model, view, view["viewmat"]))
        if result is None:
            continue
        xyz, uv = result
        sensors.append(np.full(len(xyz), len(projections), dtype=int))
        projections.append(view["K"].numpy() @ view["viewmat"].numpy()[:3, :3])
        points.append(xyz)
        target.append(uv)
    if len(projections) < 3:
        return None
    origin = np.array(group[0]["center"])
    # refine_pose limits translation to 40% of the supplied baseline.
    result = refine_pose(
        np.stack(projections),
        np.concatenate(points),
        np.concatenate(target),
        np.concatenate(sensors),
        origin,
        radius * 0.02,
        100,
    )
    if result is None:
        return None
    center, delta, stats = result
    angle = float(np.linalg.norm(cv2.Rodrigues(delta)[0]))
    if angle > math.radians(1):
        return None
    center, delta = center.round(9), delta.round(9)
    errors = []
    for view in check:
        truth = view["target_image"].to(model["means"].device).float() / 255
        old = _render(model, view, view["viewmat"])[0]
        new = _render(model, view, corrected_camera(view, center, delta))[0]
        errors.append(torch.stack([(old - truth).abs().mean(), (new - truth).abs().mean()]))
    values = torch.stack(errors).cpu().numpy()
    old_loss, new_loss = values.mean(axis=0)
    if not np.isfinite(values).all() or new_loss >= old_loss * 0.999:
        return None
    if np.count_nonzero(values[:, 1] < values[:, 0]) <= len(check) / 2:
        return None
    return dict(
        **stats,
        center=center.tolist(),
        rotation=delta.tolist(),
        translation=float(np.linalg.norm(center - origin)),
        angle_deg=math.degrees(angle),
        guard_before=float(old_loss),
        guard_after=float(new_loss),
    )


@torch.no_grad()
def adjust_training_rig(
    train: list[dict], params: dict, cached: dict | None = None, device: str = "cuda"
) -> dict:
    """Fit bounded pose corrections or replay the exact ones stored before optimization.

    Args:
        train: Calibrated views from training timestamps only.
        params: Frozen, unactivated Gaussian parameters from the parent checkpoint.
        cached: On resume, previously accepted world-space corrections.
        device: Rasterizer device.
    """
    groups = defaultdict(list)
    for view in train:
        if view["split"] != "train" or not view.get("rig"):
            raise ValueError("Only training rig views may be aligned")
        groups[view["frame"]].append(view)
    if cached is None:
        positions = np.array([group[0]["center"] for group in groups.values()])
        radius = float(np.linalg.norm(positions - positions.mean(axis=0), axis=1).max())
        model = dict(
            means=params["positions"].to(device),
            scales=params["scales"].to(device).exp().clamp(max=10),
            quats=params["rotations"].to(device),
            opacities=params["opacities"].to(device).sigmoid(),
            colors=params["colors"].to(device),
            sh_degree=math.isqrt(params["colors"].shape[1]) - 1,
        )
        cached = {}
        for frame, group in groups.items():
            ordered = sorted(group, key=lambda v: Path(v["name"]).parent.name)
            correction = _fit(model, ordered, radius)
            if correction is not None:
                cached[frame] = correction
    if cached.keys() - groups.keys():
        raise ValueError("Pose correction references a nontraining frame")
    for frame, change in cached.items():
        center = np.asarray(change["center"])
        rotation = np.asarray(change["rotation"])
        for view in groups[frame]:
            view["viewmat"] = corrected_camera(view, center, rotation)
            view["center"] = center.tolist()
    logger.info("Accepted shared corrections for %d/%d training poses", len(cached), len(groups))
    return cached
