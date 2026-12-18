"""Test held-out camera motion and rendered depth on shared video features."""

from __future__ import annotations

import itertools
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    import torch


def correspondences(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select moving corners by bidirectional optical flow, independent of both models."""
    empty = np.empty((0, 2))
    points = cv2.goodFeaturesToTrack(left, maxCorners=500, qualityLevel=0.01, minDistance=8)
    if points is None:
        return empty, empty
    options = dict(winSize=(21, 21), maxLevel=3)
    q, ok, error = cv2.calcOpticalFlowPyrLK(left, right, points, None, **options)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(right, left, q, None, **options)
    a, b, c = (x.reshape(-1, 2) for x in (points, q, back))
    valid = (ok.ravel() > 0) & (rev.ravel() > 0) & (error.ravel() < 15)
    valid &= np.linalg.norm(a - c, axis=1) < 0.75
    for xy in (a, b):
        valid &= ((xy >= 4) & (xy < np.array(left.shape[::-1]) - 4)).all(1)
    valid &= np.linalg.norm(a - b, axis=1) >= 2
    # OpenCV locations are pixel indices. COLMAP puts the first center at (0.5, 0.5).
    return a[valid] + 0.5, b[valid] + 0.5


def motion_errors(
    source: dict, target: dict, a: np.ndarray, b: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return prediction error from optical depth and point-to-epipolar-line distance."""
    left = np.asarray(source["viewmat"], dtype=float)
    right = np.asarray(target["viewmat"], dtype=float)
    r = right[:3, :3] @ left[:3, :3].T
    t = right[:3, 3] - r @ left[:3, 3]
    ka = np.asarray(source["K"], dtype=float)
    kb = np.asarray(target["K"], dtype=float)
    rays = np.column_stack((a, np.ones(len(a)))) @ np.linalg.inv(ka).T @ r.T
    p = (rays * z[:, None] + t) @ kb.T
    xy = p[:, :2] / np.maximum(1e-8, p[:, 2:])
    pixel = np.linalg.norm(xy - b, axis=1)
    # Invalid predicted visibility stays in the denominator for the 3 px test.
    pixel[(p[:, 2] <= 0) | ~np.isfinite(pixel)] = np.inf
    lines = np.cross(t, rays) @ np.linalg.inv(kb)
    norm = np.linalg.norm(lines[:, :2], axis=1)
    distance = np.abs((b * lines[:, :2]).sum(1) + lines[:, 2])
    epipolar = np.divide(distance, norm, out=np.full(len(b), np.nan), where=norm > 1e-10)
    return pixel, epipolar


def _index(v: dict) -> int:
    return int(Path(v["frame"]).stem.removeprefix("source_"))


def _gray(v: dict) -> np.ndarray:
    pixels = v["target_image"].permute(1, 2, 0).numpy()
    return cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)


def _median(x: np.ndarray) -> float | None:
    if x.size:
        value = float(np.median(x))
        if np.isfinite(value):
            return value
    return None


class MotionCheck:
    """Reuse identical target correspondences across all exports without storing depth maps."""

    def __init__(self, views: list[dict], max_gap: int = 10) -> None:
        groups = defaultdict(list)
        for v in views:
            groups[Path(v["name"]).parent.name].append(v)
        self.matches = {}
        self.scores = defaultdict(dict)
        for _sensor, rows in groups.items():
            rows.sort(key=_index)
            for first, second in itertools.pairwise(rows):
                if not 0 < _index(second) - _index(first) <= max_gap:
                    continue
                a, b = correspondences(_gray(first), _gray(second))
                if len(a) >= 10:
                    self.matches[first["name"]] = (second["name"], a, b)
        if not self.matches:
            raise ValueError("No reliable held-out motion pairs within ten source frames")

    def observe(
        self, run: str, cameras: dict, view: dict, depth: torch.Tensor, alpha: torch.Tensor
    ) -> None:
        """Collect errors at the selected source pixels on a single rendered view."""
        key = view["name"]
        if key not in self.matches:
            return
        other, a, b = self.matches[key]
        u, v = a.astype(np.int64).T
        z, coverage = [image[v, u].detach().cpu().numpy() for image in (depth, alpha)]
        pixel, epi = motion_errors(view, cameras[other], a, b, z)
        valid = (coverage >= 0.9) & np.isfinite(z) & (z > 0)
        self.scores[key][run] = valid, pixel, epi

    def report(self, names: list[str]) -> dict:
        """Use a common source visibility mask and count failures in the hit rate."""
        rows = []
        for key, (other, a, _) in self.matches.items():
            data = self.scores[key]
            visible = np.logical_and.reduce([data[name][0] for name in names])
            runs = {}
            for name in names:
                valid, pixel, epi = data[name]
                runs[name] = dict(
                    covered=int(valid.sum()),
                    within_3px=int((pixel[visible] < 3).sum()),
                    median_px=_median(pixel[visible]),
                    epipolar_px=_median(epi[np.isfinite(epi)]),
                )
            rows.append(
                dict(source=key, target=other, tracked=len(a), shared=int(visible.sum()), runs=runs)
            )
        shared = sum(row["shared"] for row in rows)
        summary = {}
        for name in names:
            hits = sum(row["runs"][name]["within_3px"] for row in rows)
            summary[name] = dict(
                covered=sum(row["runs"][name]["covered"] for row in rows),
                within_3px=hits,
                fraction_within_3px=hits / shared if shared else None,
            )
        return dict(
            pairs=rows,
            tracked=sum(row["tracked"] for row in rows),
            shared=shared,
            runs=summary,
            method="Moving corners on adjacent test images up to ten frames apart. "
            "Depth projections use shared source alpha >= 0.9. Epipolar distances use all "
            "nondegenerate matches. Flow, object motion and occlusion can introduce errors.",
        )
