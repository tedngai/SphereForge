"""Robust similarity registration from overlapping, calibrated rig poses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Similarity:
    """Map extension world coordinates onto the parent reconstruction."""

    scale: float
    rotation: np.ndarray
    offset: np.ndarray

    def points(self, xyz: np.ndarray) -> np.ndarray:
        """Transform 3D world coordinates in row-major order."""
        return self.scale * (np.asarray(xyz) @ self.rotation.T) + self.offset

    def camera(self, view: dict) -> dict:
        """Keep the pinhole projection invariant under a change of world frame."""
        matrix = np.eye(4)
        center = self.points(view["center"])
        matrix[:3, :3] = np.asarray(view["viewmat"])[:3, :3] @ self.rotation.T
        matrix[:3, 3] = -matrix[:3, :3] @ center
        return {**view, "viewmat": matrix.tolist(), "center": center.tolist()}


def _rot(view: dict) -> np.ndarray:
    return np.asarray(view["viewmat"])[:3, :3]


def align_rigs(reference: dict, local: dict, max_ratio: float) -> tuple[Similarity, dict]:
    """Use one vote per training timestamp, including in near-straight trajectories.

    The known camera orientations determine rotation even when the centers are
    nearly collinear. Long baselines determine scale. Isolated pose outliers do
    not get to vote in the final least-squares fit.
    """
    common = sorted(reference.keys() & local.keys())
    if len(common) < 4:
        raise ValueError("Need at least four shared training anchors")
    src, dst, rotations = [], [], []
    for index in common:
        a, b = reference[index], local[index]
        names = sorted(a.keys() & b.keys())
        if not names or any(view["split"] != "train" for view in [*a.values(), *b.values()]):
            raise ValueError("Alignment requires matching training cameras")
        src.append(np.median([b[k]["center"] for k in names], axis=0))
        dst.append(np.median([a[k]["center"] for k in names], axis=0))
        relations = Rotation.from_matrix(np.stack([_rot(a[k]).T @ _rot(b[k]) for k in names]))
        mean = relations.mean()
        if np.max((relations * mean.inv()).magnitude()) > np.deg2rad(0.1):
            raise ValueError("Incompatible sensor orientations within a rig")
        rotations.append(mean.as_matrix())
    x, y = np.array(src), np.array(dst)
    i, j = np.triu_indices(len(common), 1)
    dx = np.linalg.norm(x[i] - x[j], axis=1)
    dy = np.linalg.norm(y[i] - y[j], axis=1)
    span = float(np.quantile(dy, 0.9))
    long = (dy >= 0.3 * span) & (dx > 1e-8)
    if not long.any() or span < 1e-6:
        raise ValueError("Shared camera path lacks translation for alignment")
    scale = float(np.median(dy[long] / dx[long]))
    rotations = Rotation.from_matrix(np.stack(rotations))
    # Select the orientation with the smallest median angular difference.
    errors = np.stack([(rotations * rot.inv()).magnitude() for rot in rotations])
    rotation = rotations[np.argmin(np.median(errors, axis=1))]
    offset = np.median(y - scale * rotation.apply(x), axis=0)
    for _ in range(3):
        dist = np.linalg.norm(y - (scale * rotation.apply(x) + offset), axis=1)
        angles = np.degrees((rotations * rotation.inv()).magnitude())
        keep = (dist <= max_ratio * span) & (angles <= 1.0)
        if keep.sum() < max(4, 0.75 * len(common)):
            raise ValueError(
                f"Unreliable rig alignment: only {keep.sum()}/{len(common)} anchors agree"
            )
        rotation = rotations[keep].mean()
        q = rotation.apply(x[keep])
        q0, r0 = q.mean(0), y[keep].mean(0)
        centered = q - q0
        denom = np.sum(centered**2)
        if denom < 1e-12:
            raise ValueError("Degenerate inlier baseline")
        scale = float(np.sum(centered * (y[keep] - r0)) / denom)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid similarity scale")
        offset = r0 - scale * q0
    sim = Similarity(scale, rotation.as_matrix(), offset)
    dist = np.linalg.norm(y - sim.points(x), axis=1)
    angles = np.degrees((rotations * rotation.inv()).magnitude())
    if np.max(dist[keep]) > max_ratio * span or np.max(angles[keep]) > 1.0:
        raise ValueError("Refitted pose alignment exceeds tolerance")
    report = dict(
        scale=scale,
        rotation=sim.rotation.tolist(),
        offset=offset.tolist(),
        span=span,
        anchors=common,
        inliers=int(keep.sum()),
        center_rms=float(np.mean(dist[keep] ** 2) ** 0.5),
        median_rotation_deg=float(np.median(angles[keep])),
        residuals=[
            dict(index=idx, distance=float(d), degrees=float(a), accepted=bool(ok))
            for idx, d, a, ok in zip(common, dist, angles, keep, strict=True)
        ],
    )
    return sim, report


def check_anchors(reference: dict, local: dict, fixed: set[int], max_ratio: float) -> dict:
    """Test unused training anchors in world coordinates without fitting to them."""
    common = sorted(reference.keys() & local.keys())
    if len(fixed) < 4 or not fixed.issubset(common) or len(common) - len(fixed) < 2:
        raise ValueError("Need fixed anchors and independent training pose checks")
    centers = []
    rows = []
    for i in common:
        names = sorted(reference[i].keys() & local[i].keys())
        if not names or any(
            v["split"] != "train" for v in [*reference[i].values(), *local[i].values()]
        ):
            raise ValueError("Only matching training poses may verify registration")
        old, new = reference[i][names[0]], local[i][names[0]]
        centers.append(old["center"])
        distance = float(np.linalg.norm(np.subtract(old["center"], new["center"])))
        angle = float(np.degrees(Rotation.from_matrix(_rot(old).T @ _rot(new)).magnitude()))
        rows.append(dict(index=i, fixed=i in fixed, distance=distance, degrees=angle))
    span = float(np.linalg.norm(np.ptp(centers, axis=0)))
    free = [r for r in rows if not r["fixed"]]
    if span < 1e-6 or any(
        not (r["distance"] <= max_ratio * span and r["degrees"] <= 1.0) for r in rows
    ):
        raise ValueError(f"Anchor deviations too large for a safe merge (span={span}): {rows}")
    return dict(
        anchors=common,
        inliers=len(rows),
        span=span,
        residuals=rows,
        center_rms=float(np.mean([r["distance"] ** 2 for r in free]) ** 0.5),
        median_rotation_deg=float(np.median([r["degrees"] for r in free])),
    )
