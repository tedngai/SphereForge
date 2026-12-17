"""Build depth supervision and joint initialization from training observations."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.spatial import cKDTree

from sphereforge.stages.stage03_sfm.model_reader import read_sparse_model
from sphereforge.v3.scene import build_scene, sparse_seeds
from sphereforge.v3.track_check import supported_tracks

if TYPE_CHECKING:
    from sphereforge.config import V3Config


def training_depths(
    view: dict, image: dict, points: dict, ratio: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project observed features at training resolution and keep the closest depth per pixel."""
    selected = [i for i, pid in enumerate(image["point3D_ids"]) if pid in points]
    if not selected:
        return torch.empty(0, dtype=torch.long), torch.empty(0)
    xyz = np.array([points[image["point3D_ids"][i]] for i in selected])
    xy = np.asarray(image["xy"]).reshape(-1, 2)[selected] * ratio
    mat = np.asarray(view["viewmat"])
    q = (xyz @ mat[:3, :3].T + mat[:3, 3]) @ np.asarray(view["K"]).T
    z = q[:, 2]
    projection = q[:, :2] / np.maximum(z[:, None], 1e-8)
    valid = (z > 0) & (np.linalg.norm(projection - xy, axis=1) <= 1.5 * ratio)
    valid &= (xy >= 0).all(axis=1) & (xy < [view["width"], view["height"]]).all(axis=1)
    u, v = xy[valid].astype(np.int64).T
    flat = v * view["width"] + u
    order = np.argsort(z[valid])
    pixels, first = np.unique(flat[order], return_index=True)
    depths = z[valid][order[first]].astype(np.float32)
    return torch.from_numpy(pixels), torch.from_numpy(depths)


def add_support(model: dict, train: list[dict], ids: dict, weight: float) -> int:
    """Match COLMAP tracks by timestamp and sensor, independent of per-run numeric IDs."""
    by_name = {}
    for image in model["images"].values():
        name = Path(image["name"].replace("\\", "/"))
        index = int(name.stem.removeprefix("frame_"))
        by_name[index, name.parent.name] = image
    points = supported_tracks(model["images"], model["points3D"])
    # Keep one fifth of feature IDs out of the auxiliary depth term.
    points = {pid: xyz for pid, xyz in points.items() if pid % 5 != 0}
    count = 0
    for view in train:
        if view["split"] != "train":
            raise ValueError("Only training cameras can contribute depth targets")
        index = view.get("source_index", ids.get(view["frame"]))
        image = by_name.get((index, Path(view["name"]).parent.name))
        if image is None:
            continue
        width = model["cameras"][image["camera_id"]]["width"]
        tracks = training_depths(view, image, points, view["width"] / width)
        if len(tracks[0]) >= 8:
            view.update(tracks=tracks, track_weight=weight)
            count += len(tracks[0])
    if not count:
        raise ValueError("No supported training depths")
    return count


def merge_clouds(local: dict, original: dict, budget: int) -> dict:
    """Remove near-duplicate initial points and preserve local scale and raw RGB."""
    coords = local["positions"].numpy()
    distance, indices = cKDTree(coords).query(original["positions"].numpy())
    scale = np.minimum(
        local["scales"].exp().numpy()[indices, 0], original["scales"].exp().numpy()[:, 0]
    )
    keep = distance > 0.25 * scale
    if not keep.any() or len(coords) + keep.sum() > budget:
        raise ValueError("Joint initialization needs distinct seeds within the Gaussian budget")
    return {k: torch.cat((value, original[k][keep])) for k, value in local.items()}


def original_seeds(cfg: V3Config, scene: dict, budget: int) -> dict:
    """Reseed the earlier segment using the verified original training cameras only."""
    folder = Path(scene["model"])
    root = folder.parents[2]
    model = read_sparse_model(folder)
    source = cfg.model_copy(
        update=dict(
            max_width=scene["settings"]["max_width"],
            holdout_frames=scene["holdout"],
            exclude_frames=scene["excluded"],
        )
    )
    train, _, old = build_scene(source, root, model)
    if old["targets_sha256"] != scene["targets_sha256"] or old["views"] != [
        v for v in scene["views"] if "source_index" not in v
    ]:
        raise ValueError("Original images or cameras changed")
    return sparse_seeds(source, model, train, budget)
