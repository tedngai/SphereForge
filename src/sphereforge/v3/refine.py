"""Controlled continuation of an existing V3 reconstruction at source resolution."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from sphereforge.v3.pose import adjust_training_rig
from sphereforge.v3.prepare import fingerprint
from sphereforge.v3.sampling import decode_indices, project_frame

if TYPE_CHECKING:
    from sphereforge.config import SphereForgeConfig, Stage06Config

logger = logging.getLogger("sphereforge.stage06.refine")


def _parent_state(
    path: Path, scene: dict, settings: Stage06Config, *, refined: bool = False
) -> tuple[dict, dict]:
    """Require the completed base checkpoint and exactly the original calibration and RGB."""
    parent = json.loads((path / "scene.json").read_text(encoding="utf-8"))
    if ("refinement" in parent) != refined or "sampling" not in parent:
        raise ValueError("Refinement requires a base V3 run with video sampling")
    for key in ("model", "views", "targets_sha256", "sampling", "masks", "metric_scale"):
        if scene.get(key) != parent.get(key):
            raise ValueError(f"Parent {key} differs from the active calibration or images")
    if scene["settings"]["video_sampling"] != parent["settings"]["video_sampling"]:
        raise ValueError("Use the original sampling settings and reserved indices")
    model = Path(scene["model"])
    inputs = [p for p in model.iterdir() if p.suffix in {".bin", ".txt", ".json"}]
    expected = {k: v for k, v in parent.items() if k not in {"run_id", "seed_count"}}
    expected["settings"] = {
        k: v for k, v in parent["settings"].items() if k != "export_clearance_ratio"
    }
    if fingerprint(inputs, expected) != parent["run_id"]:
        raise ValueError("Parent calibration or manifest has changed")
    return completed_state(path, parent, settings)


def completed_state(path: Path, parent: dict, settings: Stage06Config) -> tuple[dict, dict]:
    """Load parameters from a verified manifest and its final, compatible checkpoint."""
    file = path / "optimized/checkpoints/latest.pt"
    with file.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if (
        state["version"] != 3
        or state["run_id"] != parent["run_id"]
        or state["next_step"] != parent["training"]["iterations"]
    ):
        raise ValueError("Expected a completed checkpoint matching the parent run")
    params = state["params"]
    if len(params["positions"]) > settings.max_gaussians:
        raise ValueError("Increase max_gaussians to cover the parent population")
    if params["colors"].shape[1] != (settings.sh_degree + 1) ** 2:
        raise ValueError("Use the SH degree active in the parent checkpoint")
    return params, dict(
        parent_run_id=parent["run_id"], checkpoint_sha256=digest, parent_step=state["next_step"]
    )


def rescale_view(view: dict, width: int) -> dict:
    """Scale both rows of a square rig camera matrix, including the principal point."""
    if view["width"] != view["height"]:
        raise ValueError("Source recropping requires square rig images")
    ratio = width / view["width"]
    k = torch.as_tensor(view["K"], dtype=torch.float32).clone()
    k[:2] *= ratio
    return {
        **view,
        "K": k,
        "scale": [x * ratio for x in view["scale"]],
        "height": width,
        "width": width,
    }


def recrop_training(video: Path, rig: dict, indices: dict, train: list[dict], width: int) -> str:
    """Decode the original source frames and replace training targets in place."""
    by_time = defaultdict(dict)
    for view in train:
        if view["split"] != "train" or not view.get("rig"):
            raise ValueError("Recropping only accepts training rig views")
        if width <= view["width"]:
            raise ValueError("Choose a larger crop_width or omit it for native training")
        idx = view.get("source_index", indices.get(view["frame"]))
        if idx is None:
            raise ValueError("Missing source timestamp for training view")
        sensor = Path(view["name"]).parent.name
        if sensor in by_time[idx]:
            raise ValueError("Duplicate rig camera at the same timestamp")
        by_time[idx][sensor] = view
    digest = hashlib.sha256()
    maps = {}
    rig = {**rig, "crop_resolution": width}
    count = 0
    for idx, bgr in decode_indices(video, list(by_time)):
        group = by_time[idx]
        cameras = {name: rescale_view(view, width) for name, view in group.items()}
        crops = project_frame(rig, cameras, bgr, maps)
        if group.keys() != crops.keys():
            raise ValueError("Rig manifest does not cover every training sensor")
        for name, rgb in crops.items():
            digest.update(rgb.tobytes())
            group[name].update(cameras[name], target_image=torch.from_numpy(rgb).permute(2, 0, 1))
            count += 1
    if count != len(train):
        raise ValueError("Incomplete source decode")
    logger.info("Reprojected %d training views at %d px from the original video", count, width)
    return digest.hexdigest()


def prepare_refinement(
    config: SphereForgeConfig,
    settings: Stage06Config,
    root: Path,
    scene: dict,
    train: list[dict],
    scene_path: Path,
    resume: bool,
    model: dict | None = None,
) -> dict:
    """Load raw parent parameters and prepare training-only changes before fingerprinting."""
    v3 = config.v3
    assert v3 is not None and v3.refinement is not None
    options = v3.refinement
    if not v3.video_sampling or v3.depth_weight or v3.use_masks or v3.motion_threshold_px:
        raise ValueError("Refinement needs a sampled RGB rig without depth or masks")
    if options.parent.resolve() == scene_path.parent.resolve():
        raise ValueError("Use a new directory to keep the parent run intact")
    if options.extension is not None:
        from sphereforge.v3.extension import extend_training

        return extend_training(config, settings, root, scene, train)
    if options.geometry is not None:
        from sphereforge.v3.geometry import geometry_pass

        assert model is not None
        return geometry_pass(config, settings, root, scene, train, model)
    params, metadata = _parent_state(options.parent, scene, settings)
    if options.refine_poses:
        cached = None
        if resume and scene_path.is_file():
            old = json.loads(scene_path.read_text(encoding="utf-8"))
            cached = old.get("refinement", {}).get("poses")
        metadata["poses"] = adjust_training_rig(train, params, cached)
    if options.crop_width:
        rig = json.loads((root / "cubemaps/panorama_rig.json").read_text(encoding="utf-8"))
        metadata["rgb_sha256"] = recrop_training(
            v3.video_sampling.video,
            rig,
            scene["sampling"]["original_indices"],
            train,
            options.crop_width,
        )
    metadata["train_width"] = train[0]["width"]
    scene["refinement"] = metadata
    logger.info("Starting refinement from %d splats", len(params["positions"]))
    return params
