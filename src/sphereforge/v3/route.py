"""Spatial selection between calibrated Gaussian scenes on a common path."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import numpy as np
import torch

from sphereforge.stages.stage06_optimization.training_loop import render_gaussians
from sphereforge.v3.prepare import fingerprint

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor


def sha256(path: Path) -> str:
    """Digest an export without buffering the file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_path(run: Path) -> Path:
    """Return a PLY or a self-contained route manifest, rejecting ambiguous outputs."""
    export = run / "export"
    choices = [p for p in (export / "route.json", export / "final.ply") if p.is_file()]
    if len(choices) != 1:
        raise ValueError(f"Expected one scene export in {export}")
    manifest = run / "scene.json"
    if manifest.is_file():
        scene = json.loads(manifest.read_text(encoding="utf8"))
        spec = scene.get("assembly")
        if spec:
            if (
                fingerprint([], {k: v for k, v in scene.items() if k != "run_id"})
                != scene["run_id"]
            ):
                raise ValueError("Assembly metadata changed")
            if spec["format"] == "static":
                if choices[0].name != "final.ply" or sha256(choices[0]) != spec["sha256"]:
                    raise ValueError("Static geometry changed")
            elif (
                choices[0].name != "route.json"
                or json.loads(choices[0].read_text(encoding="utf8")) != spec
            ):
                raise ValueError("Route does not match the assembly")
    return choices[0]


def distance(center: np.ndarray, line: np.ndarray) -> float:
    """Minimum distance to a camera polyline including stationary segments."""
    delta = line[1:] - line[:-1]
    vectors = center - line[:-1]
    t = (vectors * delta).sum(1) / (delta**2).sum(1).clip(1e-12)
    return float(np.linalg.norm(vectors - delta * t.clip(0, 1)[:, None], axis=1).min())


def section_weight(center: np.ndarray, early: np.ndarray, late: np.ndarray) -> float:
    """Compute one smooth spatial weight for every ray in a panorama."""
    a, b = distance(center, early), distance(center, late)
    # Use a single section near its own path, even for small lateral offsets.
    u = np.clip((a / max(a + b, 1e-12) - 0.25) * 2, 0.0, 1.0)
    return float(u * u * (3 - 2 * u))


def load_route(path: Path, device: str) -> dict:
    """Load two authenticated standard PLYs and the training-only transition geometry."""
    from sphereforge.v3.pipeline import load_render_model

    spec = json.loads(path.read_text(encoding="utf8"))
    if spec.get("format") != "sphereforge-route-1":
        raise ValueError("Unsupported route version")
    parts, lines = [], []
    for label in ("early", "late"):
        ply = path.with_name(label + ".ply")
        if sha256(ply) != spec[label]["sha256"]:
            raise ValueError(f"Changed {label} PLY")
        line = np.asarray(spec[label]["polyline"], dtype=float)
        if line.ndim != 2 or line.shape[1] != 3 or len(line) < 2 or not np.isfinite(line).all():
            raise ValueError("Invalid route geometry")
        parts.append(load_render_model(ply, exported=True, device=device))
        lines.append(line)
    return dict(sections=parts, lines=lines)


def combine(a: tuple, b: tuple, weight: float) -> tuple:
    """Blend premultiplied color and recover expected depth from accumulated depth."""
    rgb1, z1, alpha1 = a
    rgb2, z2, alpha2 = b
    alpha = torch.lerp(alpha1, alpha2, weight)
    expected = torch.lerp(z1 * alpha1, z2 * alpha2, weight) / alpha.clamp_min(1e-8)
    return torch.lerp(rgb1, rgb2, weight), expected, alpha


def render_export(
    *, viewmat: Tensor, sections: list | None = None, lines: list | None = None, **kwargs
) -> tuple:
    """Rasterize the selected 3D geometry at the requested pose, without source images."""
    if sections is None:
        return render_gaussians(viewmat=viewmat, **kwargs)
    camera = viewmat.detach().cpu().numpy()
    center = -camera[:3, :3].T @ camera[:3, 3]
    w = section_weight(center, *lines)

    def render(i: int) -> tuple:
        return render_gaussians(**sections[i], viewmat=viewmat, **kwargs)

    if w <= 0 or w >= 1:
        return render(int(w))
    return combine(render(0), render(1), w)
