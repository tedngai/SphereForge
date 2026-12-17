"""Extend a fixed V3.2 rig with real observations and triangulated geometry."""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from sphereforge.v3.refine import _parent_state, recrop_training
from sphereforge.v3.sampling import append_samples, match_timeline

if TYPE_CHECKING:
    from sphereforge.config import GeometryConfig, SphereForgeConfig, Stage06Config


def coverage_samples(
    cfg: GeometryConfig,
    anchor: dict,
    existing: dict,
    blocked: set[int],
    excluded: set[int],
) -> dict[int, tuple[int, int]]:
    """Rank empty intervals by both angular displacement and camera translation.

    Keep the original SfM anchors for tracking. Additional training poses are used
    only to estimate the remaining gaps. Never select a holdout or cross a cut.
    """
    indices = sorted(existing)
    centers = np.asarray([existing[i]["center"] for i in indices])
    radius = max(1e-8, float(np.linalg.norm(centers - centers.mean(0), axis=1).max()))
    candidates = []
    for a, b in itertools.pairwise(sorted(anchor)):
        if any(a < i < b for i in excluded):
            continue
        inside = [i for i in indices if a <= i <= b]
        for left, right in itertools.pairwise(inside):
            x, y = existing[left], existing[right]
            if Path(x["name"]).parent != Path(y["name"]).parent:
                continue
            r1, r2 = [np.asarray(p["viewmat"])[:3, :3] for p in (x, y)]
            degrees = np.degrees(Rotation.from_matrix(r2 @ r1.T).magnitude())
            step = np.linalg.norm(np.subtract(x["center"], y["center"]))
            score = max(degrees / cfg.angular_gap_deg, step / (cfg.baseline_ratio * radius))
            if score <= 1:
                continue
            for idx in range(left + 1, right):
                if idx not in blocked and idx not in existing and idx not in cfg.reserve_indices:
                    candidates.append((float(score), -abs(2 * idx - left - right), idx, a, b))
    return {i: (a, b) for _, _, i, a, b in sorted(candidates, reverse=True)[: cfg.extra_frames]}


def clear_training_path(params: dict, train: list[dict], ratio: float) -> dict:
    """Clear the export tube before refinement so neighboring surfaces can recover."""
    from sphereforge.stages.stage08_export.pipeline import camera_path_mask

    if any(v["split"] != "train" for v in train):
        raise ValueError("Use training centers only for path clearance")
    centers = {view["frame"]: view["center"] for view in train}
    path = np.array([centers[key] for key in sorted(centers)])
    radius = np.linalg.norm(path - path.mean(0), axis=1).max()
    keep = camera_path_mask(params["positions"].numpy(), path, radius * ratio)
    if keep.mean() < 0.97:
        raise ValueError("Training clearance would remove more than 3% of the model")
    return {k: value[keep] for k, value in params.items()}


def geometry_pass(
    config: SphereForgeConfig,
    settings: Stage06Config,
    root: Path,
    scene: dict,
    train: list[dict],
    model: dict,
) -> dict:
    """Verify the original training split and rebuild the parent's source crops."""
    v3 = config.v3
    assert v3 and v3.refinement and v3.video_sampling and v3.refinement.geometry
    opt, sampling = v3.refinement, v3.video_sampling
    cfg = opt.geometry
    parent = json.loads((opt.parent / "scene.json").read_text(encoding="utf-8"))
    prior = parent.get("refinement", {})
    if (
        not opt.crop_width
        or opt.crop_width != prior.get("train_width")
        or "poses" in prior
        or "geometry" in prior
        or opt.refine_poses
    ):
        raise ValueError("Geometry requires a matching fixed-pose V3.2 refinement")
    original = [row for row in parent["views"] if "source_index" not in row]
    if scene["views"] != original:
        raise ValueError("Parent camera calibration or holdouts changed")
    records = [row for row in parent["views"] if "source_index" in row]
    if any(v["split"] != "train" for v in records):
        raise ValueError("Unexpected nontraining extra camera")
    scene["views"].extend(records)
    scene["sampling"] = parent["sampling"]
    params, metadata = _parent_state(opt.parent, scene, settings, refined=True)
    ids = scene["sampling"]["original_indices"]
    if match_timeline(sampling.video, root / "frames", sorted(ids), config.stage01) != ids:
        raise ValueError("Original timestamps no longer match the video")
    rig = json.loads((root / "cubemaps/panorama_rig.json").read_text(encoding="utf-8"))
    anchor = defaultdict(dict)
    for view in train:
        anchor[ids[view["frame"]]][Path(view["name"]).parent.name] = view
    for row in records:
        train.append(
            {
                **row,
                "rig": True,
                "viewmat": torch.tensor(row["viewmat"]),
                "K": torch.tensor(row["K"]),
            }
        )
    existing = {}
    for view in sorted(train, key=lambda x: x["name"]):
        idx = view.get("source_index", ids.get(view["frame"]))
        existing.setdefault(idx, view)
    reserved = set(sampling.reserve_indices) | set(cfg.reserve_indices)
    if reserved.intersection(set(existing) | set(ids.values())):
        raise ValueError("A protected timestamp was already used by the parent")
    samples = coverage_samples(
        cfg, anchor, existing, set(ids.values()) | reserved, {ids[n] for n in scene["excluded"]}
    )
    count = len(train)
    new = append_samples(
        sampling, rig, model, train, scene, anchor, samples, retry_turns=cfg.retry_turns
    )
    digest = recrop_training(sampling.video, rig, ids, train[:count], opt.crop_width)
    if digest != prior.get("rgb_sha256"):
        raise ValueError("High resolution parent training images changed")
    if len(train) > count:
        new["rgb_sha256"] = recrop_training(sampling.video, rig, ids, train[count:], opt.crop_width)
    metadata.update(train_width=opt.crop_width, rgb_sha256=digest, geometry=new)
    scene["refinement"] = metadata
    if cfg.depth_seeds or cfg.depth_weight:
        from sphereforge.v3.triangulation import add_geometry

        params = add_geometry(cfg, train, params, settings.max_gaussians, new)
    elif cfg.filter_floaters:
        from sphereforge.v3.triangulation import collect_tracks

        collect_tracks(train)
    if cfg.training_clearance_ratio:
        n = len(params["positions"])
        params = clear_training_path(params, train, cfg.training_clearance_ratio)
        new["cleared_before_training"] = n - len(params["positions"])
    return params
