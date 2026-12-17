"""Compare an extension export to registered training photos and sparse feature depths."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from sphereforge.v3.extension import _load_rig
from sphereforge.v3.pipeline import load_render_model
from sphereforge.v3.prepare import fingerprint, write_json
from sphereforge.v3.route import export_path, render_export
from sphereforge.v3.validate import training_path


def supported_tracks(images: dict, points: dict) -> dict:
    """Require a feature to be observed at three distinct source timestamps."""
    seen = defaultdict(set)
    for image in images.values():
        frame = Path(image["name"].replace("\\", "/")).name
        for key in image["point3D_ids"]:
            if key in points:
                seen[key].add(frame)
    return {
        k: [point[d] for d in ("x", "y", "z")] for k, point in points.items() if len(seen[k]) >= 3
    }


def depth_ratios(
    view: dict, image: dict, points: dict, depth: np.ndarray, alpha: np.ndarray
) -> np.ndarray:
    """Compare expected optical-axis depth to nearby well-reprojected observations."""
    keep = [i for i, k in enumerate(image["point3D_ids"]) if k in points]
    if not keep:
        return np.empty(0)
    xyz = np.asarray([points[image["point3D_ids"][i]] for i in keep])
    uv = np.asarray(image["xy"]).reshape(-1, 2)[keep]
    pose = np.asarray(view["viewmat"])
    projected = (xyz @ pose[:3, :3].T + pose[:3, 3]) @ np.asarray(view["K"]).T
    z = projected[:, 2]
    h, w = depth.shape
    valid = (z > 0) & (uv >= 0).all(axis=1) & (uv < [w, h]).all(axis=1)
    diff = projected[:, :2] / np.maximum(z[:, None], 1e-8) - uv
    valid &= np.linalg.norm(diff, axis=1) <= 1.5
    u, v = uv[valid].astype(int).T
    measured = depth[v, u]
    good = (alpha[v, u] >= 0.9) & np.isfinite(measured) & (measured > 0)
    return measured[good] / z[valid][good]


@torch.no_grad()
def check_extension(run: Path, output: Path) -> dict:
    """Report training image error and depth consistency without camera interpolation."""
    scene = json.loads((run / "scene.json").read_text(encoding="utf8"))
    settings = scene["settings"].get("refinement", {}).get("extension", {})
    if not settings.get("fixed_anchors"):
        raise ValueError("Use a completed anchored extension run")
    if output.exists():
        raise ValueError("Choose a fresh JSON path")
    dataset = Path(settings["dataset"])
    folder = "refitted" if settings.get("refit_tracks") else "anchored"
    directory = dataset / folder
    stamp = json.loads((directory / "fit.json").read_text(encoding="utf8"))["source"]
    files = [p for p in directory.iterdir() if p.suffix in {".bin", ".txt", ".json"}]
    if fingerprint(files, stamp) != scene["refinement"]["extension"]["model_sha256"]:
        raise ValueError("Extension calibration differs from the training model")
    ids = scene["sampling"]["original_indices"]
    width = settings["registration_width"]
    path = training_path(scene, ids, width)
    indices = settings["indices"]
    if not set(indices).issubset(path):
        raise ValueError("Some registered frames are absent from the training path")
    sensors = set(path[indices[0]])
    model, _, train = _load_rig(dataset, indices, sensors, folder)
    points = supported_tracks(model["images"], model["points3D"])
    ply = export_path(run)
    with ply.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    args = load_render_model(ply, exported=True)
    values, ratios = defaultdict(list), defaultdict(list)
    for row in train:
        index = int(Path(row["frame"]).stem.split("_")[-1])
        name = Path(row["name"]).parent.name
        view = path[index][name]
        rgb, depth, alpha = render_export(
            **args,
            viewmat=torch.tensor(view["viewmat"], device="cuda", dtype=torch.float32),
            K=view["K"],
            image_width=width,
            image_height=width,
            fov=view["fov"],
        )
        truth = row["target_image"].to("cuda").float() / 255
        mse = (rgb.clamp(0, 1) - truth).square().mean()
        values[index].append(float(-10 * torch.log10(mse.clamp_min(1e-10))))
        ratios[index].append(
            depth_ratios(
                view, model["images"][row["id"]], points, depth.cpu().numpy(), alpha.cpu().numpy()
            )
        )
    rows = []
    for i in indices:
        ratio = np.concatenate(ratios[i])
        result = dict(
            source_index=i,
            views=len(values[i]),
            mean_psnr_db=float(np.mean(values[i])),
            observations=len(ratio),
        )
        if len(ratio):
            result.update(
                median_relative_error=float(np.median(np.abs(ratio - 1))),
                near_fraction=float(np.mean(ratio < 0.8)),
                far_fraction=float(np.mean(ratio > 1.2)),
            )
        rows.append(result)
    report = dict(
        run_id=scene["run_id"],
        ply_sha256=digest,
        width=width,
        frames=rows,
        method="Registered training images only. Expected depth vs sparse tracks spanning at least three timestamps, within 1.5 px reprojection error at alpha >= 0.9. Near and far count deviations exceeding 20%. Includes occlusions. No independent depth reference.",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report
