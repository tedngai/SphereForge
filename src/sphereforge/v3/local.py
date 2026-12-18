"""Cold-start a calibrated extension using only its multiview observations."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from sphereforge.stages.stage06_optimization.pipeline import write_optimized
from sphereforge.stages.stage06_optimization.training_loop import train_gaussians
from sphereforge.stages.stage08_export.pipeline import run_stage08
from sphereforge.v3.extension import _load_rig, _tensors, path_radius, rig_folder
from sphereforge.v3.pipeline import training_settings, viewer_pose
from sphereforge.v3.prepare import fingerprint, write_json
from sphereforge.v3.refine import completed_state, recrop_training
from sphereforge.v3.scene import sparse_seeds
from sphereforge.v3.support import add_support, merge_clouds, original_seeds
from sphereforge.v3.validate import training_path

if TYPE_CHECKING:
    from sphereforge.config import SphereForgeConfig

logger = logging.getLogger("sphereforge.stage06.local")


def model_files(folder: Path) -> list[Path]:
    """Include COLMAP data and provenance in the calibration digest."""
    return [f for f in folder.iterdir() if f.suffix in {".bin", ".txt", ".json"}]


def calibration_id(scene: dict) -> str:
    """Bind a calibration to its original sparse model and full camera manifest."""
    parent = {k: v for k, v in scene.items() if k not in {"seed_count", "run_id"}}
    parent["settings"] = {
        k: v for k, v in scene["settings"].items() if k != "export_clearance_ratio"
    }
    return fingerprint(model_files(Path(scene["model"])), parent)


def calibration(source: Path) -> tuple[dict, dict, dict, Path]:
    """Verify the source run, video, refitted calibration and original camera metadata."""
    scene = json.loads((source / "scene.json").read_text(encoding="utf8"))
    ext = scene["settings"].get("refinement", {}).get("extension", {})
    if not ext.get("refit_tracks") or not ext.get("fixed_anchors") or "local" in scene:
        raise ValueError("Use the completed anchored refit as the calibration source")
    if calibration_id(scene) != scene["run_id"]:
        raise ValueError("Source scene or calibration changed")
    meta = scene["refinement"]["extension"]
    folder = rig_folder(scene)
    stamp = json.loads((folder / "fit.json").read_text(encoding="utf8"))["source"]
    video = Path(scene["settings"]["video_sampling"]["video"])
    if (
        stamp["indices"] != ext["indices"]
        or stamp["source"]
        != fingerprint([video], {k: v for k, v in stamp.items() if k != "source"})
        or fingerprint(model_files(folder), stamp) != meta["model_sha256"]
    ):
        raise ValueError("The extension calibration or source video changed")
    return scene, ext, meta, video


def selection(scene: dict, ext: dict, meta: dict, *, joint: bool = False) -> list[int]:
    """Check the entire requested training subset against the protected timestamps."""
    ids = scene["sampling"]["original_indices"]
    path = training_path(scene, ids, None)
    registered = set(ext["indices"])
    if set(meta["registered"]) != registered:
        raise ValueError("Registration timestamps changed")
    chosen = registered | {item["source_index"] for item in meta["tracking"]["added"]}
    if joint:
        chosen.update(path)
    excluded = set(ext["reserve_indices"]) | set(
        scene["settings"]["video_sampling"]["reserve_indices"]
    )
    excluded.update(
        v["source_index"] if "source_index" in v else ids[v["frame"]]
        for v in scene["views"]
        if v["split"] != "train"
    )
    if not chosen or chosen & excluded or not chosen.issubset(path):
        raise ValueError("Missing or protected local training camera")
    names = set(path[min(chosen)])
    if any(path[i].keys() != names for i in chosen):
        raise ValueError("Incomplete local panorama")
    return sorted(chosen)


def check_parent(parent: dict, source_id: str, chosen: list[int], joint: bool) -> None:
    """Only refine a complete local model with unchanged source calibration and splits."""
    options = parent.get("local", {})
    if (
        options.get("calibration_run_id") != source_id
        or options.get("fit_indices") != chosen
        or options.get("joint", False) != joint
        or "snapshot" in parent
    ):
        raise ValueError("Local parent must fit the same calibration and camera subset")
    if fingerprint([], {k: v for k, v in parent.items() if k != "run_id"}) != parent["run_id"]:
        raise ValueError("Local parent manifest changed")


def local_train(
    config: SphereForgeConfig,
    source: Path,
    output: Path,
    *,
    resume: bool = False,
    joint: bool = False,
    track_weight: float = 0.0,
) -> None:
    """Optimize an independent model in the calibrated world and retain the shared test path."""
    cfg = config.v3
    if (
        not cfg
        or cfg.depth_weight
        or cfg.video_sampling
        or cfg.use_masks
        or cfg.motion_threshold_px
    ):
        raise ValueError("Use a local RGB preset and the original refitted calibration")
    if output.resolve() == source.resolve() or (
        not resume and output.exists() and any(output.iterdir())
    ):
        raise ValueError("Choose a fresh local run destination")
    if not 0 <= track_weight <= 1 or config.stage02.projection_layout != "panorama_rig":
        raise ValueError("Choose a panorama rig and a track weight in [0,1]")
    if "ply" not in config.stage08.export_format or config.stage08.compact_box_culling:
        raise ValueError("Use PLY export without compact box culling for a local scene")
    settings = training_settings(config)
    scene, ext, meta, video = calibration(source)
    dataset = Path(ext["dataset"])
    ids = scene["sampling"]["original_indices"]
    path = training_path(scene, ids, None)
    chosen = selection(scene, ext, meta, joint=joint)
    sensors = set(path[chosen[0]])
    model, _, sparse_train = _load_rig(dataset, ext["indices"], sensors, rig_folder(scene))
    provenance = {}
    ref = cfg.refinement
    if ref:
        if (
            ref.geometry
            or ref.extension
            or ref.refine_poses
            or ref.crop_width
            or ref.parent.resolve() == output.resolve()
        ):
            raise ValueError("For local refinement use only parent and lr_scale, with a new output")
        parent = json.loads((ref.parent / "scene.json").read_text(encoding="utf8"))
        check_parent(parent, scene["run_id"], chosen, joint)
        initial, checkpoint = completed_state(ref.parent, parent, settings)
        provenance.update(joint=joint, **checkpoint)
    else:
        initial = sparse_seeds(cfg, model, sparse_train, settings.max_gaussians)
        if joint:
            earlier = original_seeds(cfg, scene, settings.max_gaussians)
            initial = merge_clouds(initial, earlier, settings.max_gaussians)
            provenance.update(joint=True, original_points=len(earlier["positions"]))
            del earlier
    del sparse_train
    train = [_tensors(path[i][name]) for i in chosen for name in sorted(sensors)]
    rig = json.loads((dataset / "cubemaps/panorama_rig.json").read_text(encoding="utf8"))
    digest = recrop_training(video, rig, ids, train, cfg.max_width)
    if track_weight:
        n = add_support(model, train, ids, track_weight)
        provenance.update(track_weight=track_weight, depth_observations=n)
        logger.info("Using %d depth observations at weight %.3f", n, track_weight)
    del model
    # Keep the physical exclusion radius used by the full-length run.
    scale = meta["clearance_scale"] * path_radius(scene["views"]) / path_radius(train)
    if ref and cfg.export_clearance_ratio:
        from sphereforge.v3.geometry import clear_training_path

        before = len(initial["positions"])
        initial = clear_training_path(initial, train, cfg.export_clearance_ratio * scale)
        provenance["cleared_before_training"] = before - len(initial["positions"])
    inherited = len(initial["positions"]) if ref else 0
    scene.pop("calibration_only", None)
    scene["local"] = dict(
        calibration_run_id=scene["run_id"],
        fit_indices=chosen,
        source_rgb_sha256=digest,
        initial_points=len(initial["positions"]),
        inherited_splats=inherited,
        options=cfg.model_dump(mode="json"),
        **provenance,
    )
    scene["settings"]["export_clearance_ratio"] = cfg.export_clearance_ratio
    scene["training"] = settings.model_dump(mode="json")
    scene["train_views"] = len(train)
    scene["refinement"] = dict(
        train_width=cfg.max_width,
        extension=dict(
            registered=ext["indices"], model_sha256=meta["model_sha256"], clearance_scale=scale
        ),
    )
    scene["seed_count"] = len(initial["positions"])
    del scene["run_id"]
    scene["run_id"] = fingerprint([], scene)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "scene.json"
    if resume and (
        not manifest.exists() or json.loads(manifest.read_text(encoding="utf8")) != scene
    ):
        raise ValueError("Local run inputs changed or no previous manifest")
    write_json(manifest, scene)
    logger.info(
        "Local reconstruction from %d poses and %d initial Gaussians",
        len(chosen),
        scene["seed_count"],
    )
    torch.manual_seed(cfg.seed)
    torch.cuda.reset_peak_memory_stats()
    dest = output / "optimized"
    params = train_gaussians(
        initial,
        train,
        settings,
        checkpoint_dir=dest / "checkpoints",
        run_id=scene["run_id"],
        resume=resume,
        refinement_lr=ref.lr_scale if ref else None,
    )
    internal = write_optimized(params, dest)
    centers = np.array([path[i][sorted(sensors)[0]]["center"] for i in chosen])
    default_sensor = "pano_camera05" if "pano_camera05" in sensors else sorted(sensors)[0]
    start = _tensors(path[chosen[len(chosen) // 2]][default_sensor])
    result = run_stage08(
        config.stage08,
        internal,
        output / "export",
        viewer_pose=viewer_pose(start),
        camera_path=centers,
        clearance_ratio=cfg.export_clearance_ratio * scale,
    )
    write_json(
        output / "local.json",
        dict(
            run_id=scene["run_id"],
            train_views=len(train),
            stats=result["stats"],
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )
