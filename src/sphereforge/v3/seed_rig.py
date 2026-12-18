"""Initialize a new high-resolution rig from a verified lower-resolution path."""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from sphereforge.v3.local import calibration, selection
from sphereforge.v3.prepare import fingerprint, write_json
from sphereforge.v3.validate import training_path

if TYPE_CHECKING:
    from pathlib import Path

    from sphereforge.config import Stage03Config

logger = logging.getLogger("sphereforge.stage03.seed")


def initial_poses(path: dict, indices: list[int], sensor: str) -> dict[int, np.ndarray]:
    """Use measured poses where possible and interpolate only inside the prior path."""
    times = sorted(path)
    if len(times) < 2 or not indices or min(indices) < times[0] or max(indices) > times[-1]:
        raise ValueError("The prior must cover the entire new rig")
    if any(sensor not in path[t] for t in times):
        raise ValueError("Missing reference sensor on prior path")
    rotations = np.stack([np.asarray(path[t][sensor]["viewmat"])[:3, :3] for t in times])
    centers = np.asarray([path[t][sensor]["center"] for t in times])
    rot = Slerp(times, Rotation.from_matrix(rotations))
    poses = {}
    for t in indices:
        r = rot(t).as_matrix()
        c = np.array([np.interp(t, times, axis) for axis in centers.T])
        poses[t] = np.column_stack((r, -r @ c))
    return poses


def reuse_matches(src: Path, dest: Path, stamp: dict) -> None:
    """Snapshot the completed feature database without modifying the source rig."""
    if json.loads((src / "timeline.json").read_text(encoding="utf8")) != stamp:
        raise ValueError("Feature source has a different video, timeline, resolution or parent")
    if src.resolve() == dest.resolve() or src.resolve() in dest.resolve().parents:
        raise ValueError("Keep the new reconstruction outside the feature source")
    uri = (src / "colmap/database.db").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as old:
        if not old.execute("SELECT 1 FROM two_view_geometries WHERE rows > 0 LIMIT 1").fetchone():
            raise ValueError("No verified feature matches")
        with closing(sqlite3.connect(dest / "colmap/database.db")) as new:
            old.backup(new)
    shutil.copytree(src / "cubemaps", dest / "cubemaps")


def _match(config: Stage03Config, dest: Path, rig: dict) -> None:
    import pycolmap as pc

    from sphereforge.common.colmap_helpers import parse_images_txt
    from sphereforge.stages.stage03_sfm.pipeline import (
        _build_stage03_image_list,
        _effective_panorama_temporal_window,
        _run_pycolmap_reconstruction,
        _write_panorama_rig_match_list,
    )
    from sphereforge.stages.stage03_sfm.pycolmap_probe import _annotate_database_with_panorama_rig

    images = dest / "cubemaps/images"
    folder = dest / "colmap"
    window = _effective_panorama_temporal_window(config, rig)
    pairs = _write_panorama_rig_match_list(
        images, folder, rig, window, config.panorama_pair_strategy
    )
    _run_pycolmap_reconstruction(
        image_dir=images,
        database_path=folder / "database.db",
        sparse_dir=folder / "sparse",
        image_names=_build_stage03_image_list(images, rig),
        matcher_type="rig_pairs",
        pairs=pairs,
        skip_mapping=True,
    )
    _annotate_database_with_panorama_rig(
        pc, folder / "database.db", rig, parse_images_txt(dest / "cubemaps/images.txt")
    )


def verified_path(prior: Path, stamp: dict, protected: set[int]) -> tuple[dict, str]:
    """Check the base, video and full timeline before reading the new feature data."""
    scene, ext, meta, video = calibration(prior)
    selection(scene, ext, meta)
    if scene["refinement"].get("base_run_id") != stamp["parent"]:
        raise ValueError("Use a calibration with the same base model")
    if fingerprint([video], {k: v for k, v in stamp.items() if k != "source"}) != stamp["source"]:
        raise ValueError("The prior used a different source video")
    path = training_path(scene, scene["sampling"]["original_indices"], None)
    used = set(path) | set(meta.get("inherited_indices", [])) | set(stamp["indices"])
    if protected & used:
        raise ValueError("Prior path used a protected timestamp")
    return path, scene["run_id"]


def seed_rig(
    config: Stage03Config,
    dest: Path,
    stamp: dict,
    prior: Path,
    protected: set[int],
    matches: Path | None = None,
) -> None:
    """Triangulate new feature measurements from prior training poses, never prior depths."""
    import pycolmap as pc

    path, prior_id = verified_path(prior, stamp, protected)
    indices = stamp["indices"]
    folder = dest / "colmap"
    sparse = folder / "sparse/0"
    sparse.mkdir(parents=True)
    if matches:
        reuse_matches(matches, dest, stamp)
    rig = json.loads((dest / "cubemaps/panorama_rig.json").read_text(encoding="utf8"))
    if rig["crop_resolution"] != stamp["width"]:
        raise ValueError("Rig registration resolution changed")
    sensor = rig["cameras"][0]["name"]
    poses = initial_poses(path, indices, sensor)
    if not matches:
        _match(config, dest, rig)
    database = folder / "database.db"
    with closing(pc.Database.open(database)) as db:
        cache = pc.DatabaseCache.create(
            db, pc.DatabaseCacheOptions(min_num_matches=15, load_all_images=True)
        )
    model = pc.Reconstruction()
    model.load(cache)
    del cache
    expected = {f"{cam['name']}/frame_{t:06d}.png" for cam in rig["cameras"] for t in indices}
    if (
        model.num_frames() != len(indices)
        or {img.name for img in model.images.values()} != expected
        or len(model.rigs) != 1
    ):
        raise ValueError("Incomplete or mismatched panoramic feature database")
    for t, pose in poses.items():
        img = model.find_image_with_name(f"{sensor}/frame_{t:06d}.png")
        model.frame(img.frame_id).set_cam_from_world(img.camera_id, pc.Rigid3d(pose))
        model.register_frame(img.frame_id)
    options = pc.IncrementalPipelineOptions()
    options.ba_refine_extra_params = False
    options.ba_refine_focal_length = False
    options.ba_refine_principal_point = False
    options.ba_refine_sensor_from_rig = False
    options.num_threads = 4
    options.ba_global_max_num_iterations = 20
    options.ba_global_max_refinements = 1
    options.triangulation.min_angle = 1
    options.triangulation.ignore_two_view_tracks = False
    options.triangulation.random_seed = 38
    result = pc.triangulate_points(
        model, database, dest / "cubemaps/images", sparse, options=options
    )
    if (
        not result.is_valid()
        or result.num_reg_frames() != len(indices)
        or not result.num_points3D()
    ):
        raise ValueError("Seeded triangulation did not recover the entire rig")
    write_json(
        dest / "seed.json",
        dict(
            prior_run_id=prior_id,
            interpolated=sorted(set(indices) - path.keys()),
            registered=result.num_reg_frames(),
            points=result.num_points3D(),
            matches=str(matches) if matches else None,
        ),
    )
    logger.info("Triangulated %d new points from %d poses", result.num_points3D(), len(poses))
