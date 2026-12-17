"""Local CUDA route viewer and reproducible still renderer."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from sphereforge.common.io import write_image
from sphereforge.v3.pipeline import load_render_model
from sphereforge.v3.route import export_path, render_export, section_weight
from sphereforge.v3.validate import training_path
from sphereforge.v3.walkthrough import _pose

if TYPE_CHECKING:
    from pathlib import Path


def adjust_view(
    pose: torch.Tensor, angles: tuple[float, float], offset: np.ndarray
) -> torch.Tensor:
    """Apply look and translation in the displayed, upright camera frame."""
    yaw, pitch = angles
    transform = Rotation.from_euler("YX", [-yaw, pitch], degrees=True).as_matrix()
    src = pose.numpy()
    r = src[:3, :3]
    center = -(r.T @ src[:3, 3]) + offset
    out = np.eye(4)
    out[:3, :3] = transform.T @ r
    out[:3, 3] = -out[:3, :3] @ center
    return torch.from_numpy(out.astype(np.float32))


@torch.no_grad()
def view_scene(run: Path, sensor: str, width: int, frame: int | None, output: Path | None) -> None:
    """Open the interactive route, or save an unannotated still in headless mode."""
    if output and (output.exists() or output.suffix.lower() != ".png"):
        raise ValueError("Choose a fresh PNG output")
    scene = json.loads((run / "scene.json").read_text(encoding="utf8"))
    path = training_path(scene, scene["sampling"]["original_indices"], width)
    ordered = sorted(path)
    first, last = ordered[0], ordered[-1]
    if any(sensor not in path[i] for i in ordered):
        raise ValueError("Choose a sensor present throughout the route")
    frame = first if frame is None else frame
    if not first <= frame <= last:
        raise ValueError(f"Choose a frame between {first} and {last}")
    camera = path[first][sensor]
    params = load_render_model(export_path(run), exported=True)
    centers = np.array([path[i][sensor]["center"] for i in ordered])
    step = float(np.linalg.norm(centers - centers.mean(0), axis=1).max()) * 0.006

    def draw(pose: torch.Tensor) -> np.ndarray:
        rgb, _, _ = render_export(
            **params,
            viewmat=pose,
            K=camera["K"],
            image_width=width,
            image_height=width,
            fov=camera["fov"],
        )
        return (rgb.clamp(0, 1).flip((1, 2)).permute(1, 2, 0) * 255).round().byte().cpu().numpy()

    if output:
        write_image(output, draw(_pose(path, ordered, frame, sensor)))
        return
    title = "SphereForge 3.6   |   Route viewer"
    angles = np.zeros(2)
    offset = np.zeros(3)
    drag = None
    playing = False
    dirty = True
    show_help = True

    def mouse(event: int, x: int, y: int, flags: int, _: object) -> None:
        nonlocal drag, dirty
        if event == cv2.EVENT_LBUTTONDOWN:
            drag = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            drag = None
        elif event == cv2.EVENT_MOUSEMOVE and drag is not None:
            angles[:] += (np.array([x, y]) - drag) * 0.2
            angles[1] = np.clip(angles[1], -85, 85)
            drag = x, y
            dirty = True

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setMouseCallback(title, mouse)
        while True:
            start = time.monotonic()
            if dirty:
                pose = adjust_view(_pose(path, ordered, frame, sensor), tuple(angles), offset)
                img = cv2.cvtColor(draw(pose), cv2.COLOR_RGB2BGR)
                center = -pose[:3, :3].T @ pose[:3, 3]
                if show_help:
                    text = f"FRAME  {frame}    /    {sensor}"
                    if "lines" in params:
                        w = section_weight(center.numpy(), *params["lines"])
                        text += f"    /    EARLY  {1 - w:.0%}   LATE  {w:.0%}"
                    cv2.rectangle(img, (0, 0), (width, 36), (29, 22, 16), -1)
                    cv2.rectangle(img, (0, width - 52), (width, width), (29, 22, 16), -1)
                    for label, y in [
                        (text, 24),
                        ("Space  play/pause     [ ]  step     J L  skip     R  reset", width - 31),
                        (
                            "Drag  look     WASD  move     Q E  down/up     H  hide     Esc  exit",
                            width - 11,
                        ),
                    ]:
                        cv2.putText(
                            img,
                            label,
                            (11, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            min(0.5, width / 1210),
                            (223, 238, 232),
                            1,
                            cv2.LINE_AA,
                        )
                    end = int((width - 1) * (frame - first) / max(last - first, 1))
                    cv2.line(img, (0, width - 53), (end, width - 53), (186, 216, 99), 3)
                cv2.imshow(title, img)
                dirty = False
            key = (
                cv2.waitKey(
                    max(1, round(40 - (time.monotonic() - start) * 1000)) if playing else 20
                )
                & 255
            )
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            ch = chr(key).lower()
            if ch == " ":
                playing = not playing
            elif ch in "[]jl":
                frame = max(first, min(last, frame + {"[": -1, "]": 1, "j": -25, "l": 25}[ch]))
                playing = False
                dirty = True
            elif ch in "wasdqe":
                axes = {"w": 2, "s": 2, "a": 0, "d": 0, "q": 1, "e": 1}
                offset += pose[axes[ch], :3].numpy() * step * (1 if ch in "wae" else -1)
                dirty = True
            elif ch == "r":
                offset[:] = 0
                angles[:] = 0
                dirty = True
            elif ch == "h":
                show_help = not show_help
                dirty = True
            if playing:
                frame = frame + 1 if frame < last else first
                dirty = True
    finally:
        cv2.destroyWindow(title)
