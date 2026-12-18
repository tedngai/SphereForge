"""Train a bounded 3DGS scene and validate the actual exported file."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from sphereforge.common.io import read_ply, sh_coeffs_to_gsplat, write_image
from sphereforge.config import SphereForgeConfig, Stage06Config
from sphereforge.stages.stage03_sfm.model_reader import read_sparse_model
from sphereforge.stages.stage06_optimization.erp_loss import _ssim_map
from sphereforge.stages.stage06_optimization.pipeline import write_optimized
from sphereforge.stages.stage06_optimization.training_loop import (
    render_gaussians,
    train_gaussians,
)
from sphereforge.stages.stage08_export.pipeline import run_stage08
from sphereforge.v3.motion import apply_training_masks
from sphereforge.v3.prepare import fingerprint, prepare, write_json
from sphereforge.v3.refine import prepare_refinement
from sphereforge.v3.route import load_route, render_export
from sphereforge.v3.sampling import add_video_views
from sphereforge.v3.scene import build_scene, sparse_seeds

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger("sphereforge.stage06.v3")


def training_settings(config: SphereForgeConfig) -> Stage06Config:
    """Apply V3's pinhole objective and bounded defaults to explicit settings."""
    assert config.v3 is not None
    defaults = dict(
        iterations=3500,
        sh_degree=1,
        densify_from_iter=300,
        densify_every=150,
        densify_until_iter=2200,
        prune_every=900,
        opacity_reset_every=0,
        max_gaussians=150000,
        checkpoint_every=1000,
    )
    forced = dict(
        erp_distortion_weights=False,
        erp_scale_flattening_loss=0.0,
        erp_omnidirectional_neighbors=False,
        depth_reg_weight=config.v3.depth_weight,
        d_normal_weight=0.0,
        use_intersection_depth=False,
        densification="adc",
        cdc_gs_enabled=False,
    )
    explicit = config.stage06.model_dump(exclude_unset=True)
    for name in forced.keys() & explicit.keys():
        if explicit[name] != forced[name]:
            raise ValueError(
                f"V3 sets stage06.{name} to {forced[name]}. Remove conflicting setting."
            )
    settings = Stage06Config(**(defaults | explicit | forced))
    if (
        settings.iterations < 1
        or settings.max_gaussians < 4
        or settings.densify_every < 1
        or settings.checkpoint_every < 0
        or not 0 <= settings.sh_degree <= 3
    ):
        raise ValueError("Invalid iteration count, Gaussian budget, interval or SH degree")
    return settings


def viewer_pose(view: dict) -> dict:
    """Convert a registered COLMAP camera into position, look-at and up vectors."""
    center = np.array(view["center"])
    rotation = view["viewmat"][:3, :3].numpy()
    return dict(
        initial_camera_pos=center.tolist(),
        initial_camera_lookat=(center + rotation[2]).tolist(),
        # Stage 2's spherical projection has +Y up and its virtual pinhole
        # crops are rolled 180 degrees relative to ordinary camera photos.
        camera_up=(rotation[1] if view.get("rig") else -rotation[1]).tolist(),
    )


def _initial_view(root: Path, train: list[dict]) -> dict:
    """Start from a horizontal camera near the middle of the path."""
    if train[0].get("rig"):
        manifest = json.loads((root / "cubemaps/panorama_rig.json").read_text(encoding="utf-8"))
        cameras = sorted(
            manifest["cameras"], key=lambda c: (abs(c["pitch_deg"]), abs(c["yaw_deg"]))
        )
        for camera in cameras:
            matches = [v for v in train if Path(v["name"]).parent.name == camera["name"]]
            if matches:
                return matches[len(matches) // 2]
    return train[len(train) // 2]


def load_render_model(path: Path, *, exported: bool, device: str = "cuda") -> dict:
    """Load one PLY with activation conventions shared by all V3 diagnostics."""
    if exported and path.name == "route.json":
        return load_route(path, device)
    data = read_ply(path)

    def tensor(values: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(values), dtype=torch.float32, device=device)

    sh = data["sh_coeffs"]
    colors = tensor(sh_coeffs_to_gsplat(sh) if sh is not None else data["colors"][:, None, :])
    scales, opacity = tensor(data["scales"]), tensor(data["opacities"])
    args = dict(
        means=tensor(data["positions"]),
        quats=torch.nn.functional.normalize(tensor(data["rotations"])),
        colors=colors,
        sh_degree=math.isqrt(colors.shape[1]) - 1,
        scales=scales.exp() if exported else scales,
        opacities=opacity.sigmoid() if exported else opacity,
    )
    if not len(colors) or any(
        not torch.isfinite(x).all() for x in args.values() if torch.is_tensor(x)
    ):
        raise ValueError(f"Invalid or empty splat file {path}")
    return args


@torch.no_grad()
def evaluate(
    path: Path,
    views: list[dict],
    *,
    exported: bool,
    output: Path | None = None,
    device: str = "cuda",
    observe: Callable[[dict, torch.Tensor, torch.Tensor], None] | None = None,
) -> dict:
    """Reopen an internal or standard PLY and score each held-out pinhole image."""
    args = load_render_model(path, exported=exported, device=device)
    renderer = render_export if "sections" in args else render_gaussians
    rows = []
    if output:
        output.mkdir(parents=True, exist_ok=True)
    for v in views:
        render, depth, alpha = renderer(
            **args,
            viewmat=v["viewmat"].to(device),
            K=v["K"],
            fov=v["fov"],
            image_width=v["width"],
            image_height=v["height"],
        )
        if observe is not None:
            observe(v, depth, alpha)
        render = render.clamp(0, 1)
        target = v["target_image"]
        truth = target.to(device).float() / 255
        mse = (render - truth).square().mean()
        # Exclude padded windows so the border cannot inflate structural similarity.
        similarity = _ssim_map(render.permute(1, 2, 0), truth.permute(1, 2, 0))
        if min(similarity.shape) > 10:
            similarity = similarity[5:-5, 5:-5]
        row = dict(
            name=v["name"],
            frame=v["frame"],
            psnr_db=float(-10 * torch.log10(mse.clamp_min(1e-10))),
            mean_alpha=float(alpha.mean()),
            ssim=float(similarity.mean()),
            coverage_90=float((alpha >= 0.9).float().mean()),
        )
        if not all(math.isfinite(row[k]) for k in ("psnr_db", "mean_alpha", "ssim")):
            raise ValueError(f"Non-finite render for {v['name']}")
        if output:
            predicted = (render * 255).round().byte().cpu()
            if v.get("rig"):
                target, predicted = target.flip((1, 2)), predicted.flip((1, 2))
            comparison = torch.cat([target, predicted], dim=2)
            row["comparison"] = f"view_{v['id']:06d}.png"
            write_image(output / row["comparison"], comparison.permute(1, 2, 0).numpy())
        rows.append(row)
    frame_scores = {
        frame: float(np.mean([r["psnr_db"] for r in rows if r["frame"] == frame]))
        for frame in sorted({r["frame"] for r in rows})
    }
    return dict(
        splats=sum(len(p["means"]) for p in args.get("sections", [args])),
        mean_psnr_db=float(np.mean([r["psnr_db"] for r in rows])),
        by_frame_db=frame_scores,
        mean_ssim=float(np.mean([r["ssim"] for r in rows])),
        views=rows,
    )


def run_v3(config: SphereForgeConfig, source: Path, output: Path, *, resume: bool = False) -> dict:
    """Reconstruct or reuse a calibrated dataset, train, export and measure quality."""
    v3 = config.v3
    if v3 is None:
        raise ValueError("V3 requires a v3 section in the config")
    settings = training_settings(config)
    source, output = source.resolve(), output.resolve()
    if source == output or (output.exists() and not resume and any(output.iterdir())):
        raise ValueError("Choose a fresh output directory or use --resume with the same inputs")
    if config.stage02.projection_layout == "cubemap":
        raise ValueError("V3 needs panorama_rig for 360 video, or perspective for ordinary footage")
    if not torch.cuda.is_available():
        raise RuntimeError("V3 training requires CUDA and gsplat")
    output.mkdir(parents=True, exist_ok=True)
    scene_path = output / "scene.json"
    if resume and not scene_path.exists() and not (output / "prepared.json").exists():
        raise ValueError("No V3 scene or completed preparation to resume")
    root = prepare(config, source, output, resume)
    model = read_sparse_model(root / "colmap/sparse")
    model_dir = Path(model["_source_dir"])
    train, test, scene = build_scene(v3, root, model)
    geometry = v3.refinement.geometry if v3.refinement else None
    extension = v3.refinement.extension if v3.refinement else None
    if v3.video_sampling is not None and geometry is None and extension is None:
        add_video_views(config, root, model, train, scene)
    if v3.use_masks or v3.motion_threshold_px:
        scene["masks"] = apply_training_masks(v3, root, train)
    scene["metric_scale"] = (
        json.loads((model_dir / ".metric_scale.json").read_text())
        if (model_dir / ".metric_scale.json").exists()
        else None
    )
    scene["training"] = settings.model_dump(mode="json")
    # Clearance is an export operation. It may change without retraining.
    scene["settings"] = v3.model_dump(mode="json", exclude={"export_clearance_ratio"})
    # Preserve fingerprints of V3 checkpoints created before optional sampling and masks.
    if v3.video_sampling is None:
        scene["settings"].pop("video_sampling")
    if not v3.use_masks and not v3.motion_threshold_px:
        for option in ("use_masks", "motion_threshold_px"):
            scene["settings"].pop(option)
    inputs = [p for p in model_dir.iterdir() if p.suffix in {".bin", ".txt", ".json"}]
    refinement = v3.refinement
    if refinement is None:
        scene["settings"].pop("refinement")
        initial = sparse_seeds(v3, model, train, settings.max_gaussians)
    else:
        if extension is None:
            scene["settings"]["refinement"].pop("extension")
        else:
            extension_settings = scene["settings"]["refinement"]["extension"]
            if not extension.refit_tracks:
                extension_settings.pop("refit_tracks")
            if extension.continue_from is None:
                extension_settings.pop("continue_from")
            elif extension.continue_from.resolve() == output:
                raise ValueError("Never overwrite the source of a continuation")
        if geometry is None:
            scene["settings"]["refinement"].pop("geometry")
        initial = prepare_refinement(config, settings, root, scene, train, scene_path, resume, model)
    if geometry:
        # This post-training option does not affect the optimizer or the checkpoint.
        options = scene["settings"]["refinement"]["geometry"]
        options["filter_floaters"] = False
        if not geometry.retry_turns:
            options.pop("retry_turns")
        if not geometry.training_clearance_ratio:
            options.pop("training_clearance_ratio")
    run_id = fingerprint(inputs, scene)
    if geometry:
        scene["settings"]["refinement"]["geometry"]["filter_floaters"] = geometry.filter_floaters
    if (
        resume
        and scene_path.exists()
        and json.loads(scene_path.read_text(encoding="utf-8"))["run_id"] != run_id
    ):
        raise ValueError("Scene or training settings changed. Use a fresh output directory.")
    scene["settings"]["export_clearance_ratio"] = v3.export_clearance_ratio
    scene["run_id"] = run_id
    scene["seed_count"] = len(initial["positions"])
    del model
    write_json(scene_path, scene)
    torch.manual_seed(v3.seed)
    torch.cuda.reset_peak_memory_stats()
    dest = output / "optimized"
    final = train_gaussians(
        initial, train, settings, checkpoint_dir=dest / "checkpoints", run_id=run_id,
        resume=resume, refinement_lr=refinement.lr_scale if refinement else None,
    )
    if not len(final["positions"]):
        raise RuntimeError("No finite Gaussians survived training")
    prune_report = None
    if geometry and geometry.filter_floaters:
        from sphereforge.v3.visibility import filter_floaters

        final, prune_report = filter_floaters(final, train)
    internal = write_optimized(final, dest)
    del final, initial
    train.sort(key=lambda view: view["name"])
    start = _initial_view(root, train)
    viewer = viewer_pose(start)
    by_time = {view["frame"]: view["center"] for view in train}
    path = np.array([by_time[key] for key in sorted(by_time)])
    del train
    # Extending a path must not enlarge the original physical clearance tube.
    clearance = v3.export_clearance_ratio
    if extension:
        clearance *= scene["refinement"]["extension"]["clearance_scale"]
    before = evaluate(internal, test, exported=False)
    result = run_stage08(
        config.stage08,
        internal,
        output / "export",
        viewer_pose=viewer,
        camera_path=path,
        clearance_ratio=clearance,
    )
    after = evaluate(
        result["output_paths"]["ply"], test, exported=True, output=output / "evaluation"
    )
    drop = before["mean_psnr_db"] - after["mean_psnr_db"]
    warnings = []
    if drop > v3.max_export_drop_db:
        warnings.append(f"Pruned export lost {drop:.2f} dB. Re-exported without pruning.")
        lossless = config.stage08.model_copy(
            update={"rap_final_pass": False, "compact_box_culling": False}
        )
        result = run_stage08(lossless, internal, output / "export", viewer_pose=viewer)
        after = evaluate(
            result["output_paths"]["ply"], test, exported=True, output=output / "evaluation"
        )
        drop = before["mean_psnr_db"] - after["mean_psnr_db"]
        if drop > v3.max_export_drop_db:
            warnings.append(f"Unpruned export still lost {drop:.2f} dB")
    if v3.min_psnr_db and after["mean_psnr_db"] < v3.min_psnr_db:
        warnings.append(f"Mean export PSNR below target of {v3.min_psnr_db} dB")
    if v3.min_psnr_db:
        low = [name for name, score in after["by_frame_db"].items() if score < v3.min_psnr_db]
        if low:
            warnings.append(
                f"Below target on {len(low)} of {len(after['by_frame_db'])} held-out frames"
            )
    for fmt in set(config.stage08.export_format) - result["output_paths"].keys():
        warnings.append(f"Missing requested export {fmt}")
    metrics = dict(
        run_id=run_id,
        optimized=before,
        exported=after,
        drop_db=drop,
        warnings=warnings,
        viewer_start=start["name"],
        removed_near_path=result.get("stats", {}).get("removed_near_path", 0),
        clearance_radius=result.get("stats", {}).get("clearance_radius", 0.0),
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    if prune_report:
        metrics["free_space_filter"] = prune_report
    metrics_path = output / "metrics.json"
    if resume and metrics_path.exists():
        previous = json.loads(metrics_path.read_text(encoding="utf-8"))
        if previous.get("run_id") == run_id:
            metrics["peak_allocated_mib"] = max(
                previous["peak_allocated_mib"], metrics["peak_allocated_mib"]
            )
    write_json(metrics_path, metrics)
    logger.info(
        "Held-out PSNR %.2f dB before export, %.2f dB after (%d views), peak tensors %.1f MiB",
        before["mean_psnr_db"],
        after["mean_psnr_db"],
        len(test),
        metrics["peak_allocated_mib"],
    )
    for message in warnings:
        logger.warning("%s. Inspect %s", message, output / "evaluation")
    return metrics
