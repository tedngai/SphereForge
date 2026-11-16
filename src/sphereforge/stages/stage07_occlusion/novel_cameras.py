"""Novel camera generation for occlusion-recovery rendering.

Two placements are available:

* :func:`generate_interior_cameras` (preferred) places cameras near the
  registered training camera path and looks outward in several directions.
  They see the captured surfaces from slightly shifted viewpoints, so the
  holes they find are real disocclusions next to what the photos covered.
* :func:`generate_novel_cameras` (fallback when there is no sparse model)
  orbits the scene centre at 0.5x/1.0x/1.5x ``scene_radius`` and looks
  inward. For an indoor capture this radius is roughly the wall distance, so
  most of these cameras end up on or outside the walls.

Every camera uses the same world-to-camera convention: rows ``[right; up;
-forward]``, i.e. the camera looks down its local -Z axis, and the dict
carries ``forward_sign = -1.0`` so the Stage 7 projection helpers do not have
to guess the forward axis.
"""

from __future__ import annotations

import logging
import math

import numpy as np

logger = logging.getLogger("sphereforge.stage07.novel_cameras")

#: Forward axis sign of every viewmat built here (the camera looks along -Z).
NOVEL_CAMERA_FORWARD_SIGN = -1.0


def look_at_viewmat(
    cam_pos: np.ndarray,
    forward: np.ndarray,
    world_up: np.ndarray | None = None,
) -> np.ndarray:
    """Build a Stage 7 world-to-camera matrix looking along ``forward``.

    Args:
        cam_pos: (3,) camera centre in world space.
        forward: (3,) viewing direction in world space (need not be unit).
        world_up: (3,) approximate up direction. Defaults to +Y. When it is
            nearly parallel to ``forward`` another axis is used instead.

    Returns:
        (4, 4) float64 matrix with rows ``[right; up; -forward]`` and the
        matching translation, so a point straight ahead has negative camera Z.
    """
    cam_pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    forward = np.asarray(forward, dtype=np.float64).reshape(3)
    forward = forward / (np.linalg.norm(forward) + 1e-12)
    up_hint = (
        np.array([0.0, 1.0, 0.0])
        if world_up is None
        else np.asarray(world_up, dtype=np.float64).reshape(3)
    )
    up_hint = up_hint / (np.linalg.norm(up_hint) + 1e-12)
    if abs(float(np.dot(forward, up_hint))) > 0.999:
        # Pick the world axis least aligned with forward.
        up_hint = np.eye(3)[int(np.argmin(np.abs(forward)))]

    right = np.cross(up_hint, forward)
    right = right / (np.linalg.norm(right) + 1e-12)
    up = np.cross(forward, right)
    up = up / (np.linalg.norm(up) + 1e-12)

    viewmat = np.eye(4, dtype=np.float64)
    viewmat[0, :3] = right
    viewmat[1, :3] = up
    viewmat[2, :3] = -forward
    viewmat[0, 3] = -np.dot(right, cam_pos)
    viewmat[1, 3] = -np.dot(up, cam_pos)
    viewmat[2, 3] = np.dot(forward, cam_pos)
    return viewmat


def _camera_dict(viewmat: np.ndarray) -> dict:
    return {
        "viewmat": viewmat.astype(np.float32),
        "fov": 90.0,
        "height": 1024,
        "width": 1024,
        "forward_sign": NOVEL_CAMERA_FORWARD_SIGN,
    }


def _append_extra_views(cameras: list[dict], extra_views: list[dict] | None) -> list[dict]:
    if extra_views:
        for ev in extra_views:
            if "viewmat" not in ev:
                logger.warning("Skipping extra view without 'viewmat' key")
                continue
            cameras.append(ev)
        logger.info("Added %d extra views, total cameras: %d", len(extra_views), len(cameras))
    return cameras


def camera_centers_from_viewmats(viewmats: list[np.ndarray] | np.ndarray) -> np.ndarray:
    """Return the optical centres ``C = -R^T t`` of world-to-camera matrices.

    Args:
        viewmats: Sequence of (4, 4) (or (3, 4)) world-to-camera matrices.

    Returns:
        (N, 3) float64 array of camera centres in world space.
    """
    mats = np.asarray(viewmats, dtype=np.float64)
    if mats.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    R = mats[:, :3, :3]
    t = mats[:, :3, 3]
    return -np.einsum("nji,nj->ni", R, t)


def estimate_up_vector(viewmats: list[np.ndarray] | np.ndarray) -> np.ndarray | None:
    """Estimate the world up direction from COLMAP-style training cameras.

    COLMAP cameras are +Z forward, +Y down, so each camera's world-space up is
    ``-R[1, :]``. Averaging over a rig with pitched views cancels the pitch.

    Args:
        viewmats: Sequence of (4, 4) world-to-camera matrices (+Z forward).

    Returns:
        (3,) unit vector, or ``None`` when the cameras disagree too much to
        give a usable direction.
    """
    mats = np.asarray(viewmats, dtype=np.float64)
    if mats.size == 0:
        return None
    ups = -mats[:, 1, :3]
    mean_up = ups.mean(axis=0)
    norm = float(np.linalg.norm(mean_up))
    if norm < 0.3:
        return None
    return mean_up / norm


def _unique_centers(centers: np.ndarray, tolerance: float) -> np.ndarray:
    """Collapse camera centres closer than ``tolerance`` (rig views share one)."""
    unique: list[np.ndarray] = []
    for c in centers:
        if not unique or np.min(np.linalg.norm(np.asarray(unique) - c, axis=1)) > tolerance:
            unique.append(c)
    return np.asarray(unique, dtype=np.float64)


def _order_along_path(points: np.ndarray) -> np.ndarray:
    """Order camera centres into a chain by greedy nearest neighbour.

    COLMAP image ids do not follow capture order (pycolmap numbers images by
    rig sensor, then in matching order), so consecutive ids can sit on opposite
    sides of the room. The chain starts at the centre farthest from the mean,
    which is an end of the path for a walk-through capture.
    """
    if len(points) <= 2:
        return points
    remaining = list(range(len(points)))
    current = int(np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1)))
    order = [current]
    remaining.remove(current)
    while remaining:
        dists = np.linalg.norm(points[remaining] - points[current], axis=1)
        current = remaining.pop(int(np.argmin(dists)))
        order.append(current)
    return points[order]


def _horizontal_basis(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal vectors spanning the plane perpendicular to ``up``."""
    seed = np.eye(3)[int(np.argmin(np.abs(up)))]
    a = np.cross(up, seed)
    a = a / np.linalg.norm(a)
    b = np.cross(up, a)
    return a, b / np.linalg.norm(b)


def generate_interior_cameras(
    training_viewmats: list[np.ndarray] | np.ndarray,
    n_cameras: int = 12,
    n_look_directions: int = 4,
    jitter_fraction: float = 0.25,
    min_offset: float = 0.0,
    seed: int = 0,
    extra_views: list[dict] | None = None,
) -> list[dict]:
    """Place novel cameras near the training camera path, looking outward.

    Positions are spread by arc length along the training path (distinct
    centres chained by nearest neighbour) and jittered by up to ``jitter_fraction`` of the path extent, so
    every camera stays inside the captured volume. Each position gets
    ``n_look_directions`` horizontal viewing directions spread evenly around
    the estimated up axis, staggered between positions so the set as a whole
    looks in many directions.

    Args:
        training_viewmats: World-to-camera (+Z forward) matrices of the
            registered training cameras, e.g. from
            :func:`~sphereforge.stages.stage07_occlusion.training_view_guard.load_training_cameras`.
        n_cameras: Total number of novel cameras to return.
        n_look_directions: Viewing directions per position (4 covers the
            horizon at 90 degree FOV).
        jitter_fraction: Maximum offset from the path, as a fraction of the
            path extent (bounding-box diagonal of the training centres).
        min_offset: Lower bound for the offset scale, in world units. Use it
            when the capture barely moved (a static 360 camera), where the
            path extent is close to zero.
        seed: Seed of the deterministic jitter.
        extra_views: Optional additional view dicts to append (each needs a
            ``viewmat``).

    Returns:
        List of camera dicts with ``viewmat`` (4x4 float32, -Z forward),
        ``fov`` (90), ``height``/``width`` (1024) and ``forward_sign`` (-1).
        Empty when ``training_viewmats`` is empty or ``n_cameras`` <= 0.
    """
    mats = np.asarray(training_viewmats, dtype=np.float64)
    if mats.size == 0 or n_cameras <= 0:
        return _append_extra_views([], extra_views)

    centers = camera_centers_from_viewmats(mats)
    lo, hi = centers.min(axis=0), centers.max(axis=0)
    extent = float(np.linalg.norm(hi - lo))
    offset_scale = max(jitter_fraction * extent, float(min_offset))
    anchors = _order_along_path(_unique_centers(centers, tolerance=max(1e-3 * extent, 1e-9)))

    up = estimate_up_vector(mats)
    if up is None:
        up = np.array([0.0, 1.0, 0.0])
    h_a, h_b = _horizontal_basis(up)

    n_look = max(1, min(int(n_look_directions), n_cameras))
    n_positions = math.ceil(n_cameras / n_look)
    rng = np.random.default_rng(seed)

    # Spread positions evenly by arc length along the chained path.
    if len(anchors) == 1:
        path_points = np.repeat(anchors, n_positions, axis=0)
    else:
        seg = np.linalg.norm(np.diff(anchors, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        targets = (np.arange(n_positions) + 0.5) / n_positions * cum[-1]
        path_points = np.stack(
            [np.interp(targets, cum, anchors[:, k]) for k in range(3)], axis=1
        )

    cameras: list[dict] = []
    for p_idx, base in enumerate(path_points):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction) + 1e-12
        # At least half the offset scale, so each camera actually sees around
        # what the nearest training view saw.
        cam_pos = base + offset_scale * float(rng.uniform(0.5, 1.0)) * direction
        stagger = 2.0 * math.pi * p_idx / (n_positions * n_look)
        for d_idx in range(n_look):
            if len(cameras) >= n_cameras:
                break
            azimuth = stagger + 2.0 * math.pi * d_idx / n_look
            forward = math.cos(azimuth) * h_a + math.sin(azimuth) * h_b
            cameras.append(_camera_dict(look_at_viewmat(cam_pos, forward, up)))

    logger.info(
        "Generated %d interior novel cameras at %d positions along the training path "
        "(%d training views, %d distinct centres, path extent %.3f, offset <= %.3f)",
        len(cameras),
        n_positions,
        len(mats),
        len(anchors),
        extent,
        offset_scale,
    )
    return _append_extra_views(cameras, extra_views)


def generate_novel_cameras(
    scene_center: np.ndarray,
    scene_radius: float,
    n_directions: int = 12,
    n_distances: int = 3,
    extra_views: list[dict] | None = None,
) -> list[dict]:
    """Generate novel camera positions orbiting the scene centre.

    Fallback for when no training cameras are available; prefer
    :func:`generate_interior_cameras`. Cameras are placed at *n_directions*
    equally-spaced azimuth angles, each at *n_distances* radial distances
    (0.5x, 1.0x, 1.5x scene_radius). Every camera looks at ``scene_center``
    with a world-up of +Y.

    Args:
        scene_center: 3-element array — the centre of the scene (x, y, z).
        scene_radius: Scalar radius bounding the scene geometry.
        n_directions: Number of equally-spaced azimuth directions (default 12).
        n_distances: Number of distance rings (default 3). The multipliers are
            fixed at [0.5, 1.0, 1.5]; fewer rings take the first ones.
        extra_views: Optional list of additional view dicts to append. Each
            dict must contain a ``viewmat`` key with a 4x4 numpy array.

    Returns:
        List of dicts, each with keys:
        - ``viewmat`` (np.ndarray): 4x4 world-to-camera matrix (-Z forward).
        - ``fov`` (float): Horizontal field of view in degrees (90).
        - ``height`` (int): Render height in pixels (1024).
        - ``width`` (int): Render width in pixels (1024).
        - ``forward_sign`` (float): -1.0, the camera-space forward axis sign.
    """
    scene_center = np.asarray(scene_center, dtype=np.float64).reshape(3)
    distance_multipliers = [0.5, 1.0, 1.5][:n_distances]

    cameras: list[dict] = []
    for d_mult in distance_multipliers:
        distance = d_mult * scene_radius
        for a_idx in range(n_directions):
            azimuth = 2.0 * math.pi * a_idx / n_directions
            cam_pos = np.array(
                [
                    scene_center[0] + distance * math.cos(azimuth),
                    scene_center[1],
                    scene_center[2] + distance * math.sin(azimuth),
                ],
                dtype=np.float64,
            )
            viewmat = look_at_viewmat(cam_pos, scene_center - cam_pos, np.array([0.0, 1.0, 0.0]))
            cameras.append(_camera_dict(viewmat))

    logger.info(
        "Generated %d orbit novel cameras (%d directions x %d distances)",
        len(cameras),
        n_directions,
        len(distance_multipliers),
    )
    return _append_extra_views(cameras, extra_views)
