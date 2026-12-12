"""Render a synthetic *perspective* (pinhole) walkthrough of the box room.

Companion to ``make_synthetic_360_video.py``: same room, same textures, same
camera path, but rendered through an ordinary pinhole camera instead of an
equirectangular one. This exists to check whether the pipeline handles normal
perspective footage, which is a different input from the 360 video the pipeline
is built around.

The camera looks along its direction of travel with a slow yaw sweep so the
views overlap the way a handheld walkthrough would.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from make_synthetic_360_video import ROOM_MAX, ROOM_MIN, _checker, _texture_noise

_BOXES = [
    (np.array([-1.4, -1.5, -1.2]), np.array([-0.6, -0.6, -0.4]), np.array([220, 60, 60])),
    (np.array([0.6, -1.5, -1.4]), np.array([1.5, -0.2, -0.5]), np.array([60, 200, 80])),
    (np.array([-0.8, -1.5, 0.9]), np.array([0.2, -0.9, 1.8]), np.array([70, 90, 230])),
    (np.array([1.2, -0.4, 1.0]), np.array([2.2, 0.9, 2.1]), np.array([230, 200, 60])),
]


def _pinhole_rays(
    height: int, width: int, fov_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Camera-space rays for a pinhole camera looking down +Z.

    Returns the ray directions (H*W, 3) in camera space and the camera-space
    z of each pixel (used to convert ray distance into planar depth).
    """
    f = 0.5 * width / math.tan(math.radians(fov_deg) / 2.0)
    xs = (np.arange(width) + 0.5) - width / 2.0
    ys = (np.arange(height) + 0.5) - height / 2.0
    gx, gy = np.meshgrid(xs, ys)
    dirs = np.stack([gx, gy, np.full_like(gx, f)], axis=-1)
    return dirs.reshape(-1, 3), dirs[..., 2].reshape(-1)


def _look_at(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Camera-to-world rotation: yaw about +Y, then pitch about camera X."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    forward = np.array(
        [math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)]
    )
    right = np.cross(np.array([0.0, 1.0, 0.0]), forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    return np.stack([right, -up, forward], axis=1)


def render_perspective(
    camera_pos: np.ndarray,
    height: int,
    width: int,
    fov_deg: float,
    yaw_deg: float,
    pitch_deg: float = 0.0,
) -> np.ndarray:
    """Ray-cast the box room through a pinhole camera at *camera_pos*."""
    cam_dirs, _cam_z = _pinhole_rays(height, width, fov_deg)
    rotation = _look_at(yaw_deg, pitch_deg)
    d = cam_dirs @ rotation.T
    d /= np.linalg.norm(d, axis=1, keepdims=True)

    with np.errstate(divide="ignore", invalid="ignore"):
        t_max = np.where(d > 1e-9, (ROOM_MAX - camera_pos) / d, np.inf)
        t_min = np.where(d < -1e-9, (ROOM_MIN - camera_pos) / d, np.inf)
    t_hi = np.minimum(t_max, t_min)
    t_hit = np.min(t_hi, axis=1)
    axis = np.argmin(t_hi, axis=1)
    hit = camera_pos + d * t_hit[:, None]

    u = np.take_along_axis(hit, ((axis + 1) % 3)[:, None], axis=1)[:, 0]
    v = np.take_along_axis(hit, ((axis + 2) % 3)[:, None], axis=1)[:, 0]
    colour = _checker(u, v, 1.5) * 0.6 + _texture_noise(u, v, 7) * 0.4

    for bmin, bmax, bcol in _BOXES:
        with np.errstate(divide="ignore", invalid="ignore"):
            tb_max = np.where(d > 1e-9, (bmax - camera_pos) / d, np.inf)
            tb_min = np.where(d < -1e-9, (bmin - camera_pos) / d, np.inf)
        t_near = np.maximum(tb_max, tb_min).max(axis=1)
        t_far = np.minimum(tb_max, tb_min).min(axis=1)
        hit_box = (t_near <= t_far) & (t_near > 0) & (t_near < t_hit)
        if np.any(hit_box):
            colour[hit_box] = bcol
            t_hit[hit_box] = t_near[hit_box]

    shade = np.clip(1.0 - 0.12 * t_hit, 0.55, 1.0)[:, None]
    img = np.clip(colour * shade, 0, 255).astype(np.uint8)
    return img.reshape(height, width, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("data/raw/synthetic_perspective.mp4")
    )
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fov", type=float, default=75.0, help="Horizontal FOV (degrees)")
    parser.add_argument(
        "--path-scale",
        type=float,
        default=1.6,
        help=(
            "Scale on the camera path. The default is larger than the 360 "
            "generator's because a short, nearly planar path gives SfM too "
            "little baseline to triangulate from."
        ),
    )
    parser.add_argument(
        "--yaw-sweep",
        type=float,
        default=20.0,
        help=(
            "Half-width of the yaw sweep in degrees. Kept small so consecutive "
            "views overlap the way a handheld walkthrough does."
        ),
    )
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    poses: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for i in range(args.frames):
            frac = i / max(1, args.frames - 1)
            # A walkthrough that changes height and heading as it goes, so the
            # baseline is not confined to one plane.
            pos = np.array(
                [
                    (-0.9 + 1.8 * frac) * args.path_scale,
                    (-0.35 + 0.45 * math.sin(frac * 2.0 * math.pi)) * args.path_scale,
                    (-0.8 + 1.6 * frac) * args.path_scale,
                ]
            )
            yaw = 45.0 + args.yaw_sweep * math.sin(frac * 2.0 * math.pi)
            pitch = 8.0 * math.sin(frac * 4.0 * math.pi)
            img = render_perspective(
                pos, args.height, args.width, args.fov, yaw, pitch
            )
            cv2.imwrite(str(tmp_dir / f"frame_{i:04d}.png"), img[:, :, ::-1])
            poses.append(
                {
                    "frame": f"frame_{i:04d}.png",
                    "position": [float(v) for v in pos],
                    "yaw_deg": float(yaw),
                    "pitch_deg": float(pitch),
                }
            )
            print(f"rendered frame {i + 1}/{args.frames}", flush=True)

        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(args.fps),
                "-i", str(tmp_dir / "frame_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                str(args.out),
            ],
            check=True,
        )

    # Ground-truth poses, so geometry can be checked without re-deriving the
    # trajectory from the generator source.
    poses_path = args.out.with_suffix(".poses.json")
    poses_path.write_text(
        json.dumps(
            {
                "fov_deg": args.fov,
                "width": args.width,
                "height": args.height,
                "room_min": [float(v) for v in ROOM_MIN],
                "room_max": [float(v) for v in ROOM_MAX],
                "frames": poses,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"wrote {args.out} ({args.frames} frames, "
        f"{args.width}x{args.height} perspective, fov {args.fov}) "
        f"and {poses_path}"
    )


if __name__ == "__main__":
    main()
