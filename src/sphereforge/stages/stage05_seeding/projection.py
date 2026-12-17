"""Spherical projection from ERP frame + depth to 3D point cloud.

Projects equirectangular pixels along their spherical ray directions,
scaled by per-pixel depth, to produce 3D positions and corresponding colours.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger("sphereforge.stage05.projection")


def project_to_3d(
    image: np.ndarray,
    depth_map: np.ndarray,
    stride: int = 1,
    stride_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project an equirectangular image and depth map to 3D point positions.

    For each pixel at (v, u) sampled with *stride*, the ERP spherical
    coordinates are computed as::

        phi   = pi * v / H        (latitude, 0 at top row)
        theta = 2 * pi * u / W    (longitude, 0 at left column)

    The ray direction (y-up convention) is::

        d = (-sin(phi)*sin(theta), cos(phi), sin(phi)*cos(theta))

    and the 3-D position is ``depth[v, u] * d``.

    When *stride_map* is provided, it overrides the uniform *stride*.
    Each pixel is sampled if both its row and column indices are
    divisible by the per-pixel stride value in the map.  This allows
    dense seeding (stride=1) in high-confidence regions and sparse
    seeding (stride>1) in low-confidence regions.

    Args:
        image: ERP image of shape (H, W, 3) with dtype uint8.
        depth_map: Depth map of shape (H, W) with dtype float32.
        stride: Sampling stride — only every *stride*-th pixel in both
            dimensions is projected.  A stride of 1 produces a point per
            pixel; stride > 1 subsamples for faster processing.
        stride_map: Optional per-pixel stride map of shape (H, W) with
            dtype int.  If given, takes precedence over *stride*.

    Returns:
        A tuple ``(positions, colors)`` where:
            - positions is an (N, 3) float32 array of 3-D coordinates.
            - colors is an (N, 3) uint8 array of per-point RGB colours.

    Raises:
        ValueError: If shapes are inconsistent or stride < 1.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must be (H, W, 3), got shape {image.shape}")
    if depth_map.ndim != 2:
        raise ValueError(f"depth_map must be (H, W), got shape {depth_map.shape}")
    if image.shape[:2] != depth_map.shape:
        raise ValueError(
            f"image and depth_map spatial dims must match: "
            f"{image.shape[:2]} vs {depth_map.shape}"
        )
    if stride_map is not None and stride_map.shape != depth_map.shape:
        raise ValueError(
            f"stride_map shape must match depth_map shape: "
            f"{stride_map.shape} vs {depth_map.shape}"
        )

    h, w = depth_map.shape

    if stride_map is not None:
        # Per-pixel stride: sample pixel (v, u) iff v % stride_map[v,u] == 0
        # and u % stride_map[v,u] == 0.  Vectorised via broadcasting.
        row_idx = np.arange(h)[:, None]
        col_idx = np.arange(w)[None, :]
        sample_mask = (row_idx % stride_map == 0) & (col_idx % stride_map == 0)
        v_idx, u_idx = np.where(sample_mask)

        # Spherical coordinates for sampled pixels
        phi = np.pi * v_idx / h  # latitude [0, pi]
        theta = 2.0 * np.pi * u_idx / w  # longitude [0, 2*pi)

        # Sample depth and image
        depth_samples = depth_map[v_idx, u_idx]
        image_samples = image[v_idx, u_idx]

        n_sampled = int(v_idx.shape[0])
    else:
        # Uniform stride — direct slicing is faster than np.ix_()
        v_idx = np.arange(0, h, stride, dtype=np.float64)
        u_idx = np.arange(0, w, stride, dtype=np.float64)
        uu, vv = np.meshgrid(u_idx, v_idx)  # (rows, cols)

        # Spherical coordinates
        phi = np.pi * vv / h  # latitude [0, pi]
        theta = 2.0 * np.pi * uu / w  # longitude [0, 2*pi)

        # Sample depth and image via direct stride slicing
        depth_samples = depth_map[::stride, ::stride]  # (rows, cols)
        image_samples = image[::stride, ::stride]  # (rows, cols, 3)

        n_sampled = depth_samples.size

    # Inverse of Stage 2 longitude atan2(x, -z), with y up.
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    dx = -sin_phi * sin_theta
    dy = cos_phi
    dz = sin_phi * cos_theta

    # Valid mask: depth > 0
    valid = depth_samples > 0

    # 3-D positions: depth * direction
    pos_x = depth_samples * dx
    pos_y = depth_samples * dy
    pos_z = depth_samples * dz

    # Stack and filter
    positions = np.stack([pos_x, pos_y, pos_z], axis=-1)
    colors_raw = image_samples

    # Flatten and filter by valid depth
    positions_flat = positions.reshape(-1, 3)
    colors_flat = colors_raw.reshape(-1, 3)
    valid_flat = valid.reshape(-1)

    positions_out = positions_flat[valid_flat].astype(np.float32)
    colors_out = colors_flat[valid_flat].astype(np.uint8)

    logger.debug(
        "project_to_3d: %d/%d valid points from %dx%d image "
        "(stride=%s, stride_map=%s)",
        positions_out.shape[0],
        n_sampled,
        h,
        w,
        stride if stride_map is None else "map",
        "yes" if stride_map is not None else "no",
    )

    return positions_out, colors_out


def project_to_3d_pinhole(
    image: np.ndarray,
    depth_map: np.ndarray,
    intrinsics: dict,
    stride: int = 1,
    stride_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a perspective image and its planar depth to 3D points.

    The pinhole counterpart of :func:`project_to_3d`. Depth Anything V2
    estimates *planar* depth (distance along the optical axis), which is also
    what :func:`~sphereforge.stages.stage04_depth.depth_alignment.align_depth_median_ratio`
    fits against, so unprojection uses ``z`` directly rather than converting
    to a ray length.

    Points come back in COLMAP camera coordinates (x right, y down, z forward),
    so the caller's world-to-camera pose applies to them unchanged.

    Args:
        image: Perspective image of shape (H, W, 3), dtype uint8.
        depth_map: Planar depth of shape (H, W), dtype float32.
        intrinsics: COLMAP PINHOLE camera dict with ``width``, ``height`` and
            ``params`` (``[fx, fy, cx, cy]``).
        stride: Uniform sampling stride.
        stride_map: Optional per-pixel stride map of shape (H, W).

    Returns:
        ``(positions, colors)`` — an (N, 3) float32 array of camera-space
        points and an (N, 3) uint8 array of colours.

    Raises:
        ValueError: If shapes are inconsistent, the stride is invalid, or the
            intrinsics do not describe the given image.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must be (H, W, 3), got shape {image.shape}")
    if depth_map.ndim != 2:
        raise ValueError(f"depth_map must be (H, W), got shape {depth_map.shape}")
    if image.shape[:2] != depth_map.shape:
        raise ValueError(
            f"image and depth_map spatial dims must match: "
            f"{image.shape[:2]} vs {depth_map.shape}"
        )
    if stride_map is not None and stride_map.shape != depth_map.shape:
        raise ValueError(
            f"stride_map shape must match depth_map shape: "
            f"{stride_map.shape} vs {depth_map.shape}"
        )

    h, w = depth_map.shape
    params = intrinsics.get("params") or []
    if len(params) != 4:
        raise ValueError(
            f"Expected PINHOLE params [fx, fy, cx, cy], got {intrinsics.get('params')!r}"
        )
    fx, fy, cx, cy = (float(p) for p in params)
    if fx <= 0 or fy <= 0:
        raise ValueError(f"Focal lengths must be positive, got fx={fx}, fy={fy}")

    if stride_map is not None:
        row_idx = np.arange(h)[:, None]
        col_idx = np.arange(w)[None, :]
        sample_mask = (row_idx % stride_map == 0) & (col_idx % stride_map == 0)
        v_idx, u_idx = np.where(sample_mask)
        depth_samples = depth_map[v_idx, u_idx]
        image_samples = image[v_idx, u_idx]
    else:
        v_idx = np.arange(0, h, stride, dtype=np.int64)
        u_idx = np.arange(0, w, stride, dtype=np.int64)
        uu, vv = np.meshgrid(u_idx, v_idx)
        v_idx = vv.reshape(-1)
        u_idx = uu.reshape(-1)
        depth_samples = depth_map[::stride, ::stride].reshape(-1)
        image_samples = image[::stride, ::stride].reshape(-1, 3)

    valid = depth_samples > 0
    z = depth_samples[valid].astype(np.float64)
    u_valid = u_idx[valid].astype(np.float64)
    v_valid = v_idx[valid].astype(np.float64)

    x_cam = (u_valid - cx) / fx * z
    y_cam = (v_valid - cy) / fy * z

    positions = np.stack([x_cam, y_cam, z], axis=-1).astype(np.float32)
    colors = image_samples[valid].astype(np.uint8)

    logger.debug(
        "project_to_3d_pinhole: %d/%d valid points from %dx%d image (fx=%.1f, fy=%.1f)",
        positions.shape[0],
        int(depth_samples.shape[0]),
        h,
        w,
        fx,
        fy,
    )

    return positions, colors
