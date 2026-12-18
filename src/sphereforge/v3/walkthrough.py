"""Render a synchronized source comparison and a sideways novel-view stress test."""

from __future__ import annotations

import bisect
import json
import subprocess
from collections import defaultdict
from contextlib import contextmanager
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch

from sphereforge.v3.pipeline import load_render_model
from sphereforge.v3.prepare import write_json
from sphereforge.v3.route import export_path, render_export
from sphereforge.v3.sampling import decode_indices, match_timeline, project_frame
from sphereforge.v3.validate import _interpolate, check_split, motion_fraction, training_path

if TYPE_CHECKING:
    from pathlib import Path

    from sphereforge.config import SphereForgeConfig


def depth_agreement(
    z: torch.Tensor,
    alpha: torch.Tensor,
    side_z: torch.Tensor,
    side_alpha: torch.Tensor,
    disparity: float,
) -> dict:
    """Reproject optical-axis depths to a laterally translated pinhole camera.

    Occlusions are included in the discrepancy. Coverage is measured independently.
    """
    h, w = z.shape
    y, x = torch.meshgrid(
        torch.arange(h, device=z.device), torch.arange(w, device=z.device), indexing="ij"
    )
    u = (x - disparity / z.clamp_min(1e-6)).round().long()
    valid = (z > 0) & (alpha >= 0.9) & (u >= 0) & (u < w) & torch.isfinite(z)
    u = u.clamp(0, w - 1)
    other = side_z[y, u]
    valid &= (side_alpha[y, u] >= 0.9) & (other > 0) & torch.isfinite(other)
    result = dict(
        side_coverage=float((side_alpha >= 0.9).float().mean()), overlap=float(valid.float().mean())
    )
    if valid.any():
        delta = (other[valid] - z[valid]).abs() / z[valid]
        result.update(
            median_relative_error=float(delta.median()),
            disagreement_10pct=float((delta > 0.10).float().mean()),
        )
    return result


def temporal_error(last: np.ndarray, residual: np.ndarray) -> float:
    """Mean absolute frame-to-frame change of the signed render error, in RGB levels."""
    return float(np.abs(residual.astype(np.int16) - last.astype(np.int16)).mean())


@contextmanager
def _encoder(path: Path, width: int, height: int, fps: float):
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "16",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        yield proc.stdin
    if proc.returncode:
        raise RuntimeError(f"Could not encode {path}")


def _panels(images: list, labels: list, caption: str, progress: float) -> np.ndarray:
    w = images[0].shape[1]
    out = np.full((w + 96, w * len(images), 3), (16, 24, 34), dtype=np.uint8)
    accent = (108, 222, 205)
    for i, (label, image) in enumerate(zip(labels, images, strict=True)):
        left = i * w
        out[54 : w + 54, left : left + w] = image[::-1, ::-1]
        cv2.putText(
            out,
            label,
            (left + 18, 35),
            cv2.FONT_HERSHEY_DUPLEX,
            0.78,
            accent if i == len(images) - 1 else (236, 241, 247),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        out, caption, (18, w + 81), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (200, 215, 231), 1, cv2.LINE_AA
    )
    out[-3:, : round(progress * out.shape[1])] = accent
    return out


def _pose(path: dict, ordered: list[int], index: int, sensor: str) -> torch.Tensor:
    if index in path:
        return torch.tensor(path[index][sensor]["viewmat"], dtype=torch.float32)
    slot = bisect.bisect_left(ordered, index)
    a, b = ordered[slot - 1], ordered[slot]
    t = motion_fraction(path, ordered, slot, (index - a) / (b - a))
    return _interpolate(path[a][sensor], path[b][sensor], t)


def frame_interval(ordered: list[int], frames: tuple[int, int] | None) -> list[int]:
    """Limit playback to an inclusive interval without changing the interpolation path."""
    first, last = frames if frames is not None else (ordered[0], ordered[-1])
    if not ordered[0] <= first <= last <= ordered[-1]:
        raise ValueError("Choose increasing source frames inside the calibrated path")
    return list(range(first, last + 1))


def paired_paths(
    old: dict, new: dict, sensor: str, own_paths: bool, *, resampled: bool = False
) -> tuple[dict, dict]:
    """For recalibrations compare the same timestamps and pixels on each fitted path."""
    if resampled:
        if not old or not new or (min(old), max(old)) != (min(new), max(new)):
            raise ValueError("Resampled paths need common timeline endpoints")
        if sensor not in new[min(new)]:
            raise ValueError("Missing requested camera")
        k = new[min(new)][sensor]["K"]
        for path in (old, new):
            if any(
                sensor not in row or not np.allclose(row[sensor]["K"], k) for row in path.values()
            ):
                raise ValueError("Resampled cameras must have the same intrinsics")
        return old, new
    if not own_paths:
        return new, new
    if old.keys() != new.keys() or any(
        sensor not in old[i]
        or sensor not in new[i]
        or not np.allclose(old[i][sensor]["K"], new[i][sensor]["K"])
        for i in new
    ):
        raise ValueError("Paired paths must share camera intrinsics and training timestamps")
    return old, new


@torch.no_grad()
def walkthrough(
    config: SphereForgeConfig,
    reference: Path,
    base: Path,
    candidate: Path,
    output: Path,
    sensor: str,
    width: int,
    frames: tuple[int, int] | None = None,
    *,
    own_paths: bool = False,
    resampled: bool = False,
) -> dict:
    """Use shared intrinsics and optionally compare each export on its own calibration."""
    own_paths = own_paths or resampled
    if not config.v3 or not config.v3.video_sampling or width % 2 or width < 384:
        raise ValueError("Choose a video preset and an even sensor width of at least 384")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory")
    if base.name == candidate.name:
        raise ValueError("Choose distinct run names")
    video = config.v3.video_sampling.video
    paths = [base, candidate]
    original, old, new = [
        json.loads((p / "scene.json").read_text(encoding="utf-8")) for p in [reference, *paths]
    ]
    for scene in [old, new]:
        check_split(original, scene, config.v3.video_sampling.reserve_indices)
    names = sorted({v["frame"] for v in original["views"]})
    ids = match_timeline(video, reference / "frames", names, config.stage01)
    if set(ids.values()).intersection(config.v3.video_sampling.reserve_indices):
        raise ValueError("A reserved index is an original reconstructed timestamp")
    path = training_path(new, ids, width)
    ordered = sorted(path)
    if not ordered or any(sensor not in path[i] for i in ordered):
        raise ValueError("Missing camera on the requested trajectory")
    indices = frame_interval(ordered, frames)
    camera = path[ordered[0]][sensor]
    paths_by_run = paired_paths(
        training_path(old, ids, width) if own_paths else path,
        path,
        sensor,
        own_paths,
        resampled=resampled,
    )
    schedules = [sorted(track) for track in paths_by_run]
    centers = np.asarray([paths_by_run[0][i][sensor]["center"] for i in schedules[0]])
    offset = float(0.03 * np.linalg.norm(centers - centers.mean(0), axis=1).max())
    rig = json.loads((reference / "cubemaps/panorama_rig.json").read_text(encoding="utf-8"))
    rig["crop_resolution"] = width
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    models = {p.name: load_render_model(export_path(p), exported=True) for p in paths}
    labels = [p.name.removeprefix("indoor_").replace("_", " ").title() for p in paths]
    labels = [f"Baseline  /  {labels[0]}", f"Candidate  /  {labels[1]}"]
    last, maps = {}, {}
    rows = defaultdict(list)
    output.mkdir(parents=True, exist_ok=True)
    with (
        _encoder(output / "walkthrough.mp4", width * 3, width + 96, fps) as comparison,
        _encoder(output / "sideways.mp4", width * 2, width + 96, fps) as shifted,
    ):
        for i, bgr in decode_indices(video, indices):
            ref = project_frame(rig, {sensor: camera}, bgr, maps)[sensor]
            images, novel = [ref], []
            for (name, model), track, times in zip(
                models.items(), paths_by_run, schedules, strict=True
            ):
                pose = _pose(track, times, i, sensor)
                side = pose.clone()
                side[0, 3] -= offset
                args = dict(
                    **model, K=camera["K"], image_height=width, image_width=width, fov=camera["fov"]
                )
                rgb, z, alpha = render_export(**args, viewmat=pose)
                other, side_z, side_alpha = render_export(**args, viewmat=side)
                for target, t in [(images, rgb), (novel, other)]:
                    target.append(
                        (t.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
                    )
                row = depth_agreement(
                    z, alpha, side_z, side_alpha, offset * float(camera["K"][0, 0])
                )
                residual = images[-1].astype(np.int16) - ref
                if name in last:
                    row["temporal_mae"] = temporal_error(last[name], residual)
                last[name] = residual
                rows[name].append(dict(source_index=i, **row))
            t = (i - indices[0] + 1) / len(indices)
            info = f"{sensor}    /    frame {i}    /    {i / fps:.2f} s"
            comparison.write(_panels(images, ["Source video", *labels], info, t).tobytes())
            shifted.write(
                _panels(
                    novel, labels, info + "    /    lateral shift 3% of reference path radius", t
                ).tobytes()
            )
    means = {}
    for name, values in rows.items():
        keys = set().union(*(row.keys() for row in values)) - {"source_index"}
        means[name] = {
            key: float(np.mean([row[key] for row in values if key in row])) for key in sorted(keys)
        }
    report = dict(
        sensor=sensor,
        width=width,
        fps=fps,
        frames=len(indices),
        source_range=[indices[0], indices[-1]],
        offset=offset,
        trajectory_run_id=None if own_paths else new["run_id"],
        own_paths=own_paths,
        resampled=resampled,
        trajectory_ids={
            base.name: (old if own_paths else new)["run_id"],
            candidate.name: new["run_id"],
        },
        run_ids={base.name: old["run_id"], candidate.name: new["run_id"]},
        method=(
            "Training and interpolated views. Temporal MAE is the change in signed RGB error "
            "in 8-bit levels. Side depth disagreement includes occlusions. No off-path ground truth."
        ),
        means=means,
        frames_by_run=rows,
    )
    write_json(output / "stability.json", report)
    return report
