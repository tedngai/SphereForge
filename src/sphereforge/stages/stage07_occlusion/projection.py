"""Projection helpers for Stage 7 occlusion recovery.

Stage 7 mixes novel cameras generated in an OpenGL-style convention
(-Z forward) with simpler pinhole projection code that expects +Z forward.
These helpers normalize depth handling so both conventions project
consistently.
"""

from __future__ import annotations

import numpy as np


def world_to_camera_with_positive_depth(
    positions: np.ndarray,
    viewmat: np.ndarray,
    forward_sign: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Transform world points to camera space with a positive forward depth.

    Args:
        positions: World-space points of shape ``(N, 3)``.
        viewmat: 4x4 world-to-camera matrix.
        forward_sign: ``1.0`` for a +Z-forward camera, ``-1.0`` for -Z
            forward. When ``None`` the sign is guessed from which side of the
            camera most points lie on. That guess suits cameras looking at the
            scene from outside, but is a coin flip for a camera inside it, so
            pass the sign whenever it is known (novel cameras carry it as
            ``cam["forward_sign"]``).

    Returns:
        Tuple ``(camera_points, positive_depth, forward_sign)`` where:

        - ``camera_points`` is the raw transformed ``(N, 3)`` array.
        - ``positive_depth`` is a depth array where points in front of the
          camera are positive regardless of whether the camera uses +Z or -Z
          as its forward axis.
        - ``forward_sign`` is ``1.0`` for +Z-forward cameras and ``-1.0`` for
          -Z-forward cameras.
    """
    positions = np.asarray(positions, dtype=np.float32)
    viewmat = np.asarray(viewmat, dtype=np.float64)

    R = viewmat[:3, :3]
    t = viewmat[:3, 3]
    camera_points = (R @ positions.T + t[:, None]).T.astype(np.float32)

    if forward_sign is None:
        positive = int(np.count_nonzero(camera_points[:, 2] > 1e-6))
        negative = int(np.count_nonzero(camera_points[:, 2] < -1e-6))
        forward_sign = -1.0 if negative > positive else 1.0
    else:
        forward_sign = -1.0 if float(forward_sign) < 0 else 1.0
    positive_depth = camera_points[:, 2] * forward_sign
    return camera_points, positive_depth, forward_sign


def front_most_index_map(
    indices: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    depth: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """Map each pixel to the nearest point projecting into it.

    A plain ``index_map[py, px] = indices`` keeps whichever point numpy writes
    last, which is often one hidden behind the visible surface. ShareGS then
    clones an occluded Gaussian at its occluded depth.

    Args:
        indices: Point indices of shape ``(M,)``.
        px: Integer pixel columns, inside ``[0, width)``.
        py: Integer pixel rows, inside ``[0, height)``.
        depth: Positive depth of each point.
        height: Image height.
        width: Image width.

    Returns:
        Int32 array ``(height, width)`` holding the index of the front-most
        point per pixel, or ``-1`` where no point lands.
    """
    index_map = np.full(height * width, -1, dtype=np.int32)
    if len(indices) == 0:
        return index_map.reshape(height, width)
    linear = np.asarray(py, dtype=np.int64) * width + np.asarray(px, dtype=np.int64)
    order = np.lexsort((np.asarray(depth), linear))
    linear_sorted = linear[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = linear_sorted[1:] != linear_sorted[:-1]
    index_map[linear_sorted[first]] = np.asarray(indices)[order[first]]
    return index_map.reshape(height, width)
