"""Select a continuous shot and reconstruct it in a fresh run directory."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import TYPE_CHECKING

import cv2

from sphereforge.common.io import read_image
from sphereforge.stages.stage01_frames.pipeline import run_stage01
from sphereforge.stages.stage02_cubemap.pipeline import run_stage02
from sphereforge.stages.stage03_sfm.pipeline import run_stage03

if TYPE_CHECKING:
    from pathlib import Path

    from sphereforge.config import SphereForgeConfig, V3Config

logger = logging.getLogger("sphereforge.stage01.shots")
IMAGE_TYPES = {".png", ".jpg", ".jpeg"}


def write_json(path: Path, payload: dict) -> None:
    """Replace metadata only when its complete contents have been written."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def fingerprint(files: list[Path], metadata: dict) -> str:
    """Hash input identity and content to prevent stale resumes."""
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    for path in sorted(set(files)):
        digest.update(str(path.resolve()).encode())
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def select_shot(config: V3Config, paths: list[Path], output: Path) -> list[Path]:
    """Split on large thumbnail changes and choose a one-based shot or the longest."""
    if not paths:
        raise ValueError("No input frames")
    shots: list[list[Path]] = [[]]
    last = None
    for path in paths:
        if config.cut_threshold:
            thumb = cv2.resize(read_image(path), (128, 64), interpolation=cv2.INTER_AREA)
            if last is not None and cv2.absdiff(thumb, last).mean() > config.cut_threshold:
                shots.append([])
            last = thumb
        shots[-1].append(path)
    chosen = config.shot or (max(range(len(shots)), key=lambda i: len(shots[i])) + 1)
    write_json(
        output / "shots.json",
        {
            "selected": chosen,
            "shots": [[p.name for p in shot] for shot in shots],
        },
    )
    if chosen > len(shots):
        raise ValueError(f"Shot {chosen} requested but only {len(shots)} shots found")
    if len(shots) > 1:
        logger.warning("Detected %d shots. Processing shot %d. See shots.json.", len(shots), chosen)
    if len(shots[chosen - 1]) < 3:
        raise ValueError("A V3 shot needs at least three distinct input frames")
    return shots[chosen - 1]


def prepare(config: SphereForgeConfig, source: Path, output: Path, resume: bool) -> Path:
    """Accept a read-only data root, a frame directory or a video.

    Returns:
        The data root holding cubemaps and the sparse reconstruction.
    """
    assert config.v3 is not None
    if (source / "colmap/sparse").is_dir():
        if not (source / "cubemaps/images").is_dir():
            raise ValueError("A prepared dataset needs cubemaps/images")
        return source
    frames = (
        sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
        if source.is_dir()
        else []
    )
    key = fingerprint(
        frames if source.is_dir() else [source],
        {
            "source": str(source.resolve()),
            "stage01": config.stage01.model_dump(),
            "stage02": config.stage02.model_dump(),
            "stage03": config.stage03.model_dump(),
            "shot": config.v3.shot,
            "cut": config.v3.cut_threshold,
        },
    )
    stamp = output / "prepared.json"
    if resume and stamp.is_file():
        if json.loads(stamp.read_text(encoding="utf-8"))["key"] != key:
            raise ValueError("Inputs or preparation settings changed. Use a new output directory.")
        return output
    if any((output / d).exists() for d in ("frames", "cubemaps", "colmap")):
        raise ValueError("Incomplete preparation. Choose a new output directory.")
    if source.is_file():
        frames = run_stage01(config.stage01, source, output / "frames")
    selected = select_shot(config.v3, frames, output)
    run_stage02(config.stage02, selected, output / "cubemaps", num_workers=config.num_workers)
    rig = config.stage02.projection_layout == "panorama_rig"
    sfm = config.stage03.model_copy(
        update={"force_rig_backend": rig, "dense_reconstruction": False}
    )
    run_stage03(sfm, output / "cubemaps", output / "colmap")
    write_json(stamp, {"key": key})
    return output
