"""Inspect a V3 training checkpoint without touching the active run."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import numpy as np
import torch

from sphereforge.stages.stage06_optimization.pipeline import write_optimized
from sphereforge.stages.stage08_export.pipeline import run_stage08
from sphereforge.v3.pipeline import viewer_pose
from sphereforge.v3.prepare import write_json

if TYPE_CHECKING:
    from pathlib import Path

    from sphereforge.config import SphereForgeConfig

logger = logging.getLogger("sphereforge.stage06.snapshot")


def check_checkpoint(scene: dict, state: dict) -> None:
    """Reject snapshots from the wrong run or with corrupt tensors."""
    if state.get("version") != 3 or state.get("run_id") != scene["run_id"]:
        raise ValueError("Checkpoint does not belong to this scene")
    if not 0 < state.get("next_step", 0) <= scene["training"]["iterations"]:
        raise ValueError("Invalid checkpoint step")
    params = state["params"]
    n = len(params["positions"])
    if not n or any(
        len(params[key]) != n or not torch.isfinite(params[key]).all()
        for key in ("positions", "colors", "opacities", "rotations", "scales")
    ):
        raise ValueError("Checkpoint contains invalid splats")


def snapshot_views(scene: dict) -> list[dict]:
    """Restrict clearance and the preview camera to poses fitted by this run."""
    views = [v for v in scene["views"] if v["split"] == "train"]
    if "local" in scene:
        fitted = set(scene["local"]["fit_indices"])
        ids = scene["sampling"]["original_indices"]
        views = [v for v in views if v.get("source_index", ids.get(v["frame"])) in fitted]
        if not views or len(views) != scene["train_views"]:
            raise ValueError("Local snapshot training cameras do not match its manifest")
    return views


def snapshot(config: SphereForgeConfig, run: Path, output: Path) -> None:
    """Convert the latest complete step to a standalone interim PLY and manifest."""
    if run.resolve() == output.resolve() or (output.exists() and any(output.iterdir())):
        raise ValueError("Use a fresh snapshot folder")
    scene = json.loads((run / "scene.json").read_text(encoding="utf-8"))
    state = torch.load(
        run / "optimized/checkpoints/latest.pt", map_location="cpu", weights_only=True
    )
    check_checkpoint(scene, state)
    step = state["next_step"]
    params = state["params"]
    del state
    views = snapshot_views(scene)
    by_time = {v["frame"]: v["center"] for v in views}
    path = np.asarray([by_time[k] for k in sorted(by_time)])
    scale = scene.get("refinement", {}).get("extension", {}).get("clearance_scale", 1.0)
    clearance = scene["settings"].get("export_clearance_ratio", 0.0) * scale
    start = views[len(views) // 2]
    camera = {
        **start,
        "rig": config.stage02.projection_layout == "panorama_rig",
        "viewmat": torch.as_tensor(start["viewmat"]),
    }
    internal = write_optimized(params, output / "optimized")
    run_stage08(
        config.stage08,
        internal,
        output / "export",
        viewer_pose=viewer_pose(camera),
        camera_path=path,
        clearance_ratio=clearance,
    )
    scene["snapshot"] = {"run_id": scene["run_id"], "completed_steps": step}
    scene["run_id"] = f"{scene['run_id']}-step-{step}"
    write_json(output / "scene.json", scene)
    logger.info("Exported step %d to %s", step, output)
