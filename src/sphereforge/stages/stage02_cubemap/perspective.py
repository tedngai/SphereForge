"""Native perspective (pinhole) dataset preparation.

The cubemap and panorama-rig layouts both reproject an *equirectangular* frame
into perspective views. Ordinary camera footage is already perspective, so it
needs no reprojection: each frame is its own pinhole image and its intrinsics
come from the camera's field of view.

This module builds those intrinsics and writes the small manifest later stages
use to tell a perspective dataset apart from a panorama rig. Stages that assume
ERP geometry read :data:`MANIFEST_NAME` and take a pinhole code path when it is
present, instead of silently treating perspective frames as panoramas.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

logger = logging.getLogger("sphereforge.stage02.perspective")

#: Marker written next to ``cameras.txt``/``images.txt`` for perspective datasets.
MANIFEST_NAME = "perspective_dataset.json"


def compute_perspective_intrinsics(
    width: int,
    height: int,
    fov_deg: float | None = None,
    focal_px: float | None = None,
) -> dict:
    """Build COLMAP PINHOLE intrinsics for a native perspective frame.

    Exactly one of *fov_deg* or *focal_px* must be given. With a field of view
    the focal length is derived for the *horizontal* extent, which is what
    camera manufacturers quote.

    Args:
        width: Frame width in pixels.
        height: Frame height in pixels.
        fov_deg: Horizontal field of view in degrees.
        focal_px: Explicit focal length in pixels (overrides *fov_deg*).

    Returns:
        Dict with ``camera_id``, ``model``, ``width``, ``height`` and
        ``params`` (``[fx, fy, cx, cy]`` in COLMAP PINHOLE convention).

    Raises:
        ValueError: If neither or both focal specifications are supplied, or
            the resulting focal length is not positive.
    """
    if (fov_deg is None) == (focal_px is None):
        raise ValueError("Provide exactly one of fov_deg or focal_px")

    if focal_px is not None:
        fx = float(focal_px)
    else:
        if not 0.0 < float(fov_deg) < 180.0:
            raise ValueError(f"fov_deg must be in (0, 180), got {fov_deg}")
        fx = 0.5 * width / math.tan(math.radians(float(fov_deg)) / 2.0)

    if not math.isfinite(fx) or fx <= 0:
        raise ValueError(f"Focal length must be positive and finite, got {fx}")

    result = {
        "camera_id": 1,
        "model": "PINHOLE",
        "width": int(width),
        "height": int(height),
        "params": [fx, fx, width / 2.0, height / 2.0],
    }
    logger.info(
        "Perspective intrinsics: fx=fy=%.2f, cx=%.1f, cy=%.1f (%dx%d)",
        fx,
        result["params"][2],
        result["params"][3],
        width,
        height,
    )
    return result


def write_perspective_manifest(
    output_dir: Path,
    intrinsics: dict,
    frame_names: list[str],
) -> Path:
    """Persist the perspective-dataset marker consumed by later stages.

    Args:
        output_dir: Stage 2 output directory.
        intrinsics: Camera dict from :func:`compute_perspective_intrinsics`.
        frame_names: File names of the passthrough frames, in order.

    Returns:
        Path to the written manifest.
    """
    manifest_path = Path(output_dir) / MANIFEST_NAME
    payload = {
        "projection_layout": "perspective",
        "camera": {
            "model": intrinsics["model"],
            "width": intrinsics["width"],
            "height": intrinsics["height"],
            "params": list(intrinsics["params"]),
        },
        "frames": list(frame_names),
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path


def load_perspective_manifest(dataset_dir: Path | None) -> dict | None:
    """Load the perspective marker from *dataset_dir*, if the dataset is one.

    Args:
        dataset_dir: Stage 2 output directory, or ``None``.

    Returns:
        The parsed manifest, or ``None`` for panorama-rig/cubemap datasets and
        for unreadable or malformed manifests.
    """
    if dataset_dir is None:
        return None
    manifest_path = Path(dataset_dir) / MANIFEST_NAME
    if not manifest_path.exists():
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Could not read perspective manifest %s: %s", manifest_path, exc)
        return None
    if not isinstance(payload, dict) or payload.get("projection_layout") != "perspective":
        logger.warning("Ignoring malformed perspective manifest %s", manifest_path)
        return None
    return payload


def intrinsics_from_manifest(manifest: dict) -> dict | None:
    """Return a COLMAP-style camera dict from a perspective manifest.

    Args:
        manifest: Parsed perspective manifest.

    Returns:
        Camera dict with ``model``, ``width``, ``height`` and ``params``, or
        ``None`` when the manifest carries no usable camera block.
    """
    camera = manifest.get("camera")
    if not isinstance(camera, dict):
        return None
    params = camera.get("params")
    if not isinstance(params, list) or len(params) != 4:
        return None
    return {
        "camera_id": 1,
        "model": str(camera.get("model", "PINHOLE")),
        "width": int(camera["width"]),
        "height": int(camera["height"]),
        "params": [float(p) for p in params],
    }
