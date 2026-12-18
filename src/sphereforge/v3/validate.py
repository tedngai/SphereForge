"""Shared video holdouts for comparing V3 exports after adding training cameras."""

from __future__ import annotations

import bisect
import hashlib
import json
import logging
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from sphereforge.v3.parallax import MotionCheck
from sphereforge.v3.pipeline import evaluate
from sphereforge.v3.prepare import write_json
from sphereforge.v3.refine import rescale_view
from sphereforge.v3.route import export_path
from sphereforge.v3.sampling import decode_indices, match_timeline, motion_fraction, project_frame

if TYPE_CHECKING:
    from sphereforge.config import SphereForgeConfig

logger = logging.getLogger("sphereforge.stage06.validation")


def check_split(reference: dict, scene: dict, indices: list[int]) -> None:
    """Require identical original cameras and disallow source frames already used in fitting."""
    original = [v for v in scene["views"] if "source_index" not in v]
    if original != reference["views"] or scene["targets_sha256"] != reference["targets_sha256"]:
        raise ValueError("Runs must use the same original calibrated views and splits")
    overlap = set(indices) & {v["source_index"] for v in scene["views"] if "source_index" in v}
    prior = scene.get("refinement", {}).get("extension", {})
    overlap.update(set(indices).intersection(prior.get("registered", [])))
    overlap.update(set(indices).intersection(prior.get("inherited_indices", [])))
    overlap.update(set(indices).intersection(scene.get("local", {}).get("fit_indices", [])))
    if overlap:
        raise ValueError(f"Evaluation frames already used for training: {sorted(overlap)}")


def _interpolate(left: dict, right: dict, fraction: float) -> torch.Tensor:
    centers = np.asarray([left["center"], right["center"]])
    center = (1 - fraction) * centers[0] + fraction * centers[1]
    rotations = Rotation.from_matrix(np.asarray([left["viewmat"], right["viewmat"]])[:, :3, :3])
    pose = np.eye(4)
    pose[:3, :3] = Slerp([0, 1], rotations)(fraction).as_matrix()
    pose[:3, 3] = -pose[:3, :3] @ center
    return torch.tensor(pose, dtype=torch.float32)


def training_path(scene: dict, ids: dict, width: int | None) -> dict:
    """Merge original and supplementary training poses on the verified video timeline."""
    if scene["sampling"]["original_indices"] != ids:
        raise ValueError("Trajectory timestamps do not match the source")
    path = defaultdict(dict)
    for view in scene["views"]:
        if view["split"] != "train":
            continue
        i = view["source_index"] if "source_index" in view else ids[view["frame"]]
        name = Path(view["name"]).parent.name
        if name in path[i]:
            raise ValueError("Duplicate sensor in training trajectory")
        path[i][name] = rescale_view(view, width) if width is not None else view
    return path


def _video_views(
    config: SphereForgeConfig,
    root: Path,
    reference: dict,
    width: int | None = None,
    trajectory: dict | None = None,
) -> tuple[list, list]:
    assert config.v3 is not None and config.v3.video_sampling is not None
    sampling = config.v3.video_sampling
    rig = json.loads((root / "cubemaps/panorama_rig.json").read_text(encoding="utf-8"))
    if width is not None:
        rig["crop_resolution"] = width
    names = sorted({v["frame"] for v in reference["views"]})
    ids = match_timeline(sampling.video, root / "frames", names, config.stage01)
    if set(ids.values()) & set(sampling.reserve_indices):
        raise ValueError("Validation cannot use an original reconstructed timestamp")
    original = defaultdict(dict)
    for view in reference["views"]:
        camera = rescale_view(view, width) if width is not None else view
        original[ids[view["frame"]]][Path(view["name"]).parent.name] = camera
    if trajectory is not None:
        original = training_path(trajectory, ids, width)
        if set(original).intersection(sampling.reserve_indices):
            raise ValueError("Validation overlaps the supplied training trajectory")
    ordered = sorted(original)
    views, pairs, maps = [], [], {}
    for idx, bgr in decode_indices(sampling.video, sampling.reserve_indices):
        slot = bisect.bisect_left(ordered, idx)
        if slot == 0 or slot == len(ordered):
            raise ValueError(f"Source index {idx} lies outside the registered trajectory")
        l_id, r_id = ordered[slot - 1], ordered[slot]
        left, right = original[l_id], original[r_id]
        fraction = (idx - l_id) / (r_id - l_id)
        if trajectory is not None:
            fraction = motion_fraction(original, ordered, slot, fraction)
        if left.keys() != right.keys() or any(
            v["split"] != "train" for v in [*left.values(), *right.values()]
        ):
            raise ValueError(f"Index {idx} must lie between two matching original training poses")
        pairs.append(dict(source_index=idx, source_left=l_id, source_right=r_id, fraction=fraction))
        for camera, rgb in project_frame(rig, left, bgr, maps).items():
            a, b = left[camera], right[camera]
            frame = f"source_{idx}.png"
            pose = _interpolate(a, b, fraction)
            views.append(
                {
                    **a,
                    "id": len(views) + 1,
                    "frame": frame,
                    "name": f"{camera}/{frame}",
                    "rig": True,
                    "split": "validation",
                    "K": torch.as_tensor(a["K"]),
                    "viewmat": pose,
                    "center": (-(pose[:3, :3].T @ pose[:3, 3])).tolist(),
                    "source_index": idx,
                    "target_image": torch.from_numpy(rgb).permute(2, 0, 1),
                }
            )
    if len(views) != len(sampling.reserve_indices) * len(rig["cameras"]):
        raise ValueError("Need unique validation indices and all sensors at each timestamp")
    return views, pairs


def write_review(output: Path, report: dict) -> None:
    """Embed scores in a local review page alongside the comparison PNGs."""
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    # No external scripts or fetch required when opened directly from the filesystem.
    data = json.dumps(report, allow_nan=False).replace("<", r"\u003c")
    (output / "review.html").write_text(template.replace("__REPORT__", data), encoding="utf-8")


def calibrated_views(
    views: list[dict],
    pairs: list[dict],
    scene: dict,
    ids: dict,
    width: int,
    *,
    resampled: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Re-use the same RGB tensors at identical source times after recalibration."""
    path = training_path(scene, ids, width)
    ordered = sorted(path)
    revisions, result = [], []
    groups = defaultdict(list)
    for v in views:
        groups[v["frame"]].append(v)
    for pair in pairs:
        t = pair["source_index"]
        k = bisect.bisect_left(ordered, t)
        if not 0 < k < len(ordered) or ordered[k] == t:
            raise ValueError("Expected an unseen frame inside the training path")
        a, b = ordered[k - 1], ordered[k]
        if not resampled and (a, b) != (pair["source_left"], pair["source_right"]):
            raise ValueError("Calibration changed the evaluation brackets")
        fraction = motion_fraction(path, ordered, k, (t - a) / (b - a))
        revisions.append({**pair, "source_left": a, "source_right": b, "fraction": fraction})
        for v in groups[f"source_{t}.png"]:
            sensor = Path(v["name"]).parent.name
            if any(
                sensor not in path[i] or not np.allclose(v["K"], path[i][sensor]["K"])
                for i in (a, b)
            ):
                raise ValueError("Calibration changed sensor coverage or intrinsics")
            pose = _interpolate(path[a][sensor], path[b][sensor], fraction)
            center = -(pose[:3, :3].T @ pose[:3, 3])
            result.append({**v, "viewmat": pose, "center": center.tolist()})
    if len(result) != len(views) or not result:
        raise ValueError("Missing evaluation views")
    return result, revisions


def validate_exports(
    config: SphereForgeConfig,
    reference: Path,
    runs: tuple[Path, ...],
    output: Path,
    *,
    width: int | None = None,
    trajectory: Path | None = None,
    own_paths: bool = False,
    resampled: bool = False,
    parallax: bool = False,
) -> dict:
    """Score unmasked source frames on shared or recalibrated training paths.

    Args:
        config: Stage 1 timing and the video sampling preset with reserved indices.
        reference: Original prepared run with frames, rig metadata and exported PLY.
        runs: Other run directories based on the same reconstruction.
        output: Fresh destination for comparisons and metrics.
        trajectory: Optional training run supplying a denser path for a separate diagnostic.
        width: Optional shared evaluation resolution projected directly from the source.
        own_paths: Score only the named runs, each on its own path, with identical targets.
        resampled: Permit different training gaps on the same video timeline.
        parallax: Check rendered depths against correspondences on shared held-out images.
    """
    own_paths = own_paths or resampled
    if (
        not config.v3
        or not config.v3.video_sampling
        or not config.v3.video_sampling.reserve_indices
    ):
        raise ValueError("Set v3.video_sampling.video and reserve_indices for validation")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Select an empty validation directory")
    paths = [reference, *runs]
    if len({p.resolve().name for p in paths}) != len(paths):
        raise ValueError("Give each run a unique directory name")
    scenes = [json.loads((p / "scene.json").read_text(encoding="utf-8")) for p in paths]
    for scene in scenes:
        check_split(scenes[0], scene, config.v3.video_sampling.reserve_indices)
    if own_paths and (trajectory is not None or len(runs) < 2):
        raise ValueError("Use at least two named runs and omit --trajectory with --own-paths")
    poses = scenes[1] if own_paths else None
    if trajectory is not None:
        poses = json.loads((trajectory / "scene.json").read_text(encoding="utf-8"))
        check_split(scenes[0], poses, config.v3.video_sampling.reserve_indices)
    views, pairs = _video_views(config, reference, scenes[0], width, poses)
    check = MotionCheck(views) if parallax else None
    results = {}
    if own_paths:
        paths, scenes = paths[1:], scenes[1:]
    for path, scene in zip(paths, scenes, strict=True):
        key = path.resolve().name
        ply = export_path(path)
        with ply.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        targets = views
        if own_paths:
            targets, brackets = calibrated_views(
                views,
                pairs,
                scene,
                poses["sampling"]["original_indices"],
                views[0]["width"],
                resampled=resampled,
            )
        observer = None
        if check:
            observer = partial(check.observe, key, {v["name"]: v for v in targets})
        metrics = evaluate(ply, targets, exported=True, output=output / key, observe=observer)
        results[key] = dict(
            run_id=scene["run_id"],
            ply_sha256=digest,
            parent_run_id=scene.get("refinement", {}).get("parent_run_id"),
            **metrics,
        )
        if own_paths:
            results[key].update(trajectory_run_id=scene["run_id"], pairs=brackets)
        if "assembly" in scene:
            results[key]["calibration_run_id"] = scene["assembly"]["calibration_run_id"]
            results[key]["format"] = scene["assembly"]["format"]
        if "local" in scene:
            results[key]["calibration_run_id"] = scene["local"]["calibration_run_id"]
        logger.info(
            "%s: %.2f dB on %d unseen video views", key, metrics["mean_psnr_db"], len(views)
        )
    report = dict(
        video=str(config.v3.video_sampling.video),
        pairs=pairs,
        projection_width=width or (views[0]["width"] if views else None),
        method="Linear center interpolation and SLERP of original training poses. Includes pose interpolation error.",
        runs=results,
    )
    if poses is not None:
        report["method"] = (
            "Diagnostic only. Speed-adjusted interpolation of the denser training path. "
            "Includes pose error. Do not compare against the original benchmark."
        )
        report["trajectory_run_id"] = poses["run_id"]
    if own_paths:
        report.pop("trajectory_run_id")
        report["method"] = (
            "Same source pixels, training brackets and intrinsics. Each run uses its own "
            "interpolated poses. Per-run fractions are in runs. Top-level pairs describe "
            "the first named run. Includes pose error."
        )
    if resampled:
        report["resampled"] = True
        report["method"] = (
            "Identical source pixels and intrinsics. Each model interpolates independently "
            "between its own training timestamps. See each run for actual brackets. "
            "Includes pose and sampling error."
        )
    if check:
        motion = check.report(list(results))
        report["parallax"] = motion
        for name, counts in motion["runs"].items():
            logger.info(
                "%s: %d / %d shared corners within 3 px (%d tracked)",
                name,
                counts["within_3px"],
                motion["shared"],
                motion["tracked"],
            )
    write_json(output / "validation.json", report)
    write_review(output, report)
    return report
