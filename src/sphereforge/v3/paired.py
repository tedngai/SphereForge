"""Compare exported depths on the same training features across all models."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from sphereforge.v3.extension import _load_rig, rig_folder
from sphereforge.v3.local import calibration
from sphereforge.v3.pipeline import load_render_model
from sphereforge.v3.prepare import write_json
from sphereforge.v3.route import export_path, render_export
from sphereforge.v3.support import training_depths
from sphereforge.v3.track_check import supported_tracks
from sphereforge.v3.validate import training_path


def paired_errors(values: dict[str, np.ndarray]) -> dict:
    """Use only features with valid depth and coverage in every compared model."""
    matrix = np.stack(list(values.values()))
    valid = np.isfinite(matrix) & (matrix > 0)
    shared = valid.all(axis=0)
    if not shared.any():
        raise ValueError("No shared depth samples on this panorama")
    stats = {}
    for name, row, visible in zip(values, matrix, valid, strict=True):
        ratio = row[shared]
        stats[name] = dict(
            covered=int(visible.sum()),
            median_error=float(np.median(np.abs(ratio - 1))),
            near=float((ratio < 0.8).mean()),
            far=float((ratio > 1.2).mean()),
        )
    return dict(eligible=len(shared), shared=int(shared.sum()), runs=stats)


@torch.no_grad()
def compare_depth(source: Path, runs: tuple[Path, ...], output: Path) -> dict:
    """Check calibration identity and compare only feature IDs excluded from depth loss."""
    paths = [source, *runs]
    if not runs or len({p.name for p in paths}) != len(paths) or output.exists():
        raise ValueError("Choose distinct models and a fresh output file")
    scene, ext, _, _ = calibration(source)
    if "correction" in scene or scene.get("calibration_only"):
        # Calibration-only sources have no PLY. Its source PLY would be in the old frame.
        if len(runs) < 2:
            raise ValueError("Provide two exports for a calibration-only source")
        paths = list(runs)
    width = ext["registration_width"]
    cameras = training_path(scene, scene["sampling"]["original_indices"], width)
    sensors = set(cameras[ext["indices"][0]])
    model, _, train = _load_rig(Path(ext["dataset"]), ext["indices"], sensors, rig_folder(scene))
    points = supported_tracks(model["images"], model["points3D"])
    points = {key: v for key, v in points.items() if key % 5 == 0}
    params, hashes = {}, {}
    for path in paths:
        if path != source:
            candidate = json.loads((path / "scene.json").read_text(encoding="utf8"))
            if (
                candidate.get("assembly",candidate.get("local", {})).get("calibration_run_id") != scene["run_id"]
                or candidate["views"] != scene["views"]
            ):
                raise ValueError("All models must share the original refitted calibration")
        ply = export_path(path)
        with ply.open("rb") as stream:
            hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        params[path.name] = load_render_model(ply, exported=True)
    samples = defaultdict(lambda: defaultdict(list))
    for row in train:
        index = int(Path(row["frame"]).stem.removeprefix("frame_"))
        view = cameras[index][Path(row["name"]).parent.name]
        pixels, truth = training_depths(view, model["images"][row["id"]], points, 1.0)
        if not len(pixels):
            continue
        pose = torch.tensor(view["viewmat"], device="cuda", dtype=torch.float32)
        for name, args in params.items():
            _, depth, alpha = render_export(
                **args,
                viewmat=pose,
                K=view["K"],
                image_width=width,
                image_height=width,
                fov=view["fov"],
            )
            ratio = depth.flatten()[pixels].cpu() / truth
            ratio[alpha.flatten()[pixels].cpu() < 0.9] = torch.nan
            samples[index][name].append(ratio.numpy())
    frames = []
    for i in ext["indices"]:
        values = {
            name: np.concatenate(samples[i][name]) if samples[i][name] else np.empty(0)
            for name in params
        }
        frames.append(dict(source_index=i, **paired_errors(values)))
    report = dict(
        calibration_run_id=scene["run_id"],
        ply_sha256=hashes,
        frames=frames,
        method="Same visible features in all exports. Track ID divisible by five, at least three timestamps, reprojection within 1.5 px, alpha at least 0.9. Excluded from depth loss, included in sparse seeding. Not ground truth.",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report
