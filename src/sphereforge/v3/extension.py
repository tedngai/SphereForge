"""Register a contiguous extension of a trained 360 shot in the original world frame."""

from __future__ import annotations

import itertools
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from sphereforge.common.io import read_image, write_image
from sphereforge.stages.stage03_sfm.model_reader import read_sparse_model
from sphereforge.v3.alignment import Similarity, align_rigs
from sphereforge.v3.prepare import fingerprint, write_json
from sphereforge.v3.refine import _parent_state, recrop_training
from sphereforge.v3.sampling import append_samples, decode_indices, match_timeline
from sphereforge.v3.scene import _camera, sparse_seeds

if TYPE_CHECKING:
    from sphereforge.config import SphereForgeConfig, Stage06Config

logger = logging.getLogger("sphereforge.stage03.extension")


def extension_indices(config: SphereForgeConfig, parent: dict) -> list[int]:
    """Prevent training or registration on any original or additional test timestamps."""
    v3 = config.v3
    if not v3 or not v3.refinement or not v3.refinement.extension or not v3.video_sampling:
        raise ValueError("Provide a sampled V3 refinement with an extension")
    ext = v3.refinement.extension
    geometry = parent.get("settings", {}).get("refinement", {}).get("geometry")
    if not geometry or "sampling" not in parent:
        raise ValueError("Provide an original sampled geometry run as the extension parent")
    ids = parent["sampling"]["original_indices"]
    used = set(ids.values()) | {v["source_index"] for v in parent["views"] if "source_index" in v}
    protected = set(v3.video_sampling.reserve_indices)
    protected.update(geometry["reserve_indices"])
    protected.update(ext.reserve_indices)
    if protected & used:
        raise ValueError("Reserved timestamp already appears in the parent")
    protected.update(ids[v["frame"]] for v in parent["views"] if v["split"] != "train")
    protected.update(ids[f] for f in parent["excluded"])
    if protected.intersection(ext.indices):
        raise ValueError("The extension includes a protected frame")
    if not ext.indices or ext.indices != sorted(set(ext.indices)) or min(ext.indices) < 0:
        raise ValueError("Use unique, ascending video indices")
    if min(ext.indices) < min(ids.values()):
        raise ValueError("Start the extension within the original shot")
    if len(set(ext.indices) & set(ids.values())) < 4 or max(ext.indices) <= max(used):
        raise ValueError("Supply at least four original anchors and new footage")
    return ext.indices


def prepare_extension(
    config: SphereForgeConfig, *, prior: Path | None = None, matches: Path | None = None
) -> None:
    """Build a separate rigid SfM solution from only the requested training frames."""
    from sphereforge.stages.stage02_cubemap.pipeline import run_stage02
    from sphereforge.stages.stage03_sfm.pipeline import run_stage03

    v3 = config.v3
    if not v3 or not v3.refinement or not v3.refinement.extension or not v3.video_sampling:
        raise ValueError("Use a V3 extension preset")
    opt = v3.refinement.extension
    parent = json.loads((v3.refinement.parent / "scene.json").read_text(encoding="utf-8"))
    indices = extension_indices(config, parent)
    dest = opt.dataset
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Choose a fresh extension dataset directory")
    if config.stage02.projection_layout != "panorama_rig":
        raise ValueError("The extension needs a panorama rig")
    if matches and not prior:
        raise ValueError("Use a pose prior to reuse the matched images")
    video = v3.video_sampling.video
    stamp = dict(indices=indices, parent=parent["run_id"], width=opt.registration_width)
    stamp["source"] = fingerprint([video], stamp)
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "timeline.json", stamp)
    if not matches:
        frames = dest / "frames"
        frames.mkdir()
        paths = []
        for i, bgr in decode_indices(video, indices):
            path = frames / f"frame_{i:06d}.png"
            write_image(path, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            paths.append(path)
        projection = config.stage02.model_copy(update={"crop_resolution": opt.registration_width})
        run_stage02(projection, paths, dest / "cubemaps", num_workers=min(4, config.num_workers))
    settings = config.stage03.model_copy(
        update={"force_rig_backend": True, "dense_reconstruction": False}
    )
    if prior:
        from sphereforge.v3.seed_rig import seed_rig

        protected = set(opt.reserve_indices) | set(v3.video_sampling.reserve_indices)
        protected.update(parent["settings"]["refinement"]["geometry"]["reserve_indices"])
        seed_rig(settings, dest, stamp, prior, protected, matches)
    else:
        run_stage03(settings, dest / "cubemaps", dest / "colmap")
    write_json(dest / "ready.json", stamp)


def rig_folder(scene: dict) -> Path:
    """A corrected sparse model still uses the original feature database and RGB crops."""
    ext = scene["settings"]["refinement"]["extension"]
    folder = "refitted" if ext.get("refit_tracks") else "anchored"
    return Path(scene.get("correction", {}).get("folder", Path(ext["dataset"]) / folder)).resolve()


def _load_rig(
    dataset: Path, indices: list[int], sensors: set[str], model_folder: str | Path
) -> tuple[dict, dict, list]:
    """Read the local training rig without accepting unexpected timestamps."""
    model = read_sparse_model(dataset / model_folder)
    path = defaultdict(dict)
    frames = {f"frame_{i:06d}.png": i for i in indices}
    train = []
    for key, image in sorted(model["images"].items()):
        camera = model["cameras"][image["camera_id"]]
        view = _camera(image, camera, camera["width"])
        if view["frame"] not in frames:
            raise ValueError("Unexpected image in extension reconstruction")
        idx = frames[view["frame"]]
        sensor = Path(view["name"]).parent.name
        if sensor in path[idx]:
            raise ValueError("Duplicate sensor in local rig")
        view.update(split="train", rig=True, id=key)
        path[idx][sensor] = view
        rgb = read_image(dataset / "cubemaps/images" / view["name"])
        if rgb.shape != (view["height"], view["width"], 3):
            raise ValueError("Unexpected rig image size")
        train.append({**view, "target_image": torch.from_numpy(rgb).permute(2, 0, 1)})
    if set(path) != set(indices):
        raise ValueError(f"Missing rig timestamps: {sorted(set(indices) - set(path))}")
    for group in path.values():
        centers = np.array([v["center"] for v in group.values()])
        if group.keys() != sensors or np.linalg.norm(np.ptp(centers, axis=0)) > 1e-4:
            raise ValueError("An extension panorama has missing sensors or inconsistent centers")
    return model, path, train


def merge_seeds(params: dict, seeds: dict, sim: Similarity, max_scale: float) -> dict:
    """Map isotropic SfM seeds to parent units and initialize SH where support is sparse."""
    xyz = sim.points(seeds["positions"].numpy())
    scale = (seeds["scales"].exp().numpy()[:, 0] * sim.scale).clip(0.002, max_scale)
    distance = cKDTree(params["positions"].numpy()).query(xyz)[0]
    keep = distance > 0.25 * scale
    n = int(keep.sum())
    if not n:
        return params
    new = {k: value.new_zeros((n, *value.shape[1:])) for k, value in params.items()}
    new["positions"][:] = torch.as_tensor(xyz[keep])
    new["scales"][:] = torch.as_tensor(np.log(scale[keep]))[:, None]
    new["colors"][:, 0] = (seeds["colors"][keep] - 0.5) / 0.28209479177387814
    new["rotations"][:, 0] = 1
    new["opacities"][:] = seeds["opacities"][keep]
    return {key: torch.cat([value, new[key]]) for key, value in params.items()}


def turn_samples(path: dict, start: int, blocked: set[int], limit: int) -> dict:
    """Bisect fast gaps while keeping the real keyframes as tracking anchors."""
    ordered = sorted(path)
    sensor = sorted(path[ordered[0]])[0]
    centers = np.array([path[i][sensor]["center"] for i in ordered])
    radius = max(1e-8, float(np.linalg.norm(centers - centers.mean(0), axis=1).max()))
    pending = []
    for a, b in itertools.pairwise(ordered):
        if a < start:
            continue
        left, right = path[a][sensor], path[b][sensor]
        r1, r2 = (np.asarray(v["viewmat"])[:3, :3] for v in (left, right))
        angle = np.degrees(Rotation.from_matrix(r2 @ r1.T).magnitude())
        step = np.linalg.norm(np.subtract(right["center"], left["center"]))
        pending.append((max(angle / 5, step / (0.04 * radius)), a, b, a, b))
    result = {}
    while pending and len(result) < limit:
        item = max(pending)
        pending.remove(item)
        score, left, right, a, b = item
        if score <= 1:
            break
        options = [k for k in range(left + 1, right) if k not in blocked]
        if not options:
            continue
        mid = min(options, key=lambda k: abs(2 * k - left - right))
        result[mid] = (a, b)
        for i, j in [(left, mid), (mid, right)]:
            pending.append((score * (j - i) / (right - left), i, j, a, b))
    return result


def _densify_path(
    config: SphereForgeConfig, parent: dict, model: dict, path: dict, sparse_train: list
) -> dict:
    """Track additional extension panoramas without feeding them into sparse initialization."""
    v3 = config.v3
    assert v3 and v3.video_sampling and v3.refinement and v3.refinement.extension
    ext = v3.refinement.extension
    used = set(parent["sampling"]["original_indices"].values())
    used.update(row["source_index"] for row in parent["views"] if "source_index" in row)
    blocked = used | set(ext.reserve_indices) | set(v3.video_sampling.reserve_indices)
    blocked.update(parent["settings"]["refinement"]["geometry"]["reserve_indices"])
    samples = turn_samples(path, max(used), blocked, ext.extra_frames)
    if not samples:
        return {}
    rig = json.loads((ext.dataset / "cubemaps/panorama_rig.json").read_text(encoding="utf-8"))
    anchor = defaultdict(dict)
    for row in sparse_train:
        index = int(Path(row["frame"]).stem.removeprefix("frame_"))
        anchor[index][Path(row["name"]).parent.name] = _tensors(row)
    extra = []
    report = append_samples(
        v3.video_sampling,
        rig,
        model,
        extra,
        {"views": list(sparse_train)},
        anchor,
        samples,
        retry_turns=True,
    )
    for view in extra:
        name = Path(view["name"]).parent.name
        path[view["source_index"]][name] = view
    return report


def _add_cameras(scene: dict, local: dict, sim: Similarity, update: bool) -> tuple[list, list]:
    """Preserve all original camera records and avoid duplicate source views."""
    timeline = scene["sampling"]["original_indices"]
    existing = defaultdict(dict)
    template = {}
    for row in scene["views"]:
        name = Path(row["name"]).parent.name
        if "source_index" in row:
            existing[row["source_index"]][name] = row
        elif row["split"] == "train":
            template[name] = row
    next_id = max(v["id"] for v in scene["views"]) + 1
    extra, updated = [], []
    for index in sorted(local):
        if index in timeline.values():
            continue
        group = local[index]
        if index in existing:
            if update:
                if group.keys() != existing[index].keys():
                    raise ValueError("Cannot update a partial panorama")
                for name, view in group.items():
                    aligned = sim.camera(view)
                    existing[index][name].update(
                        viewmat=aligned["viewmat"], center=aligned["center"]
                    )
                updated.append(index)
            continue
        # Place intermediate frames immediately after their previous SfM anchor.
        previous = max((i, key) for key, i in timeline.items() if i < index)[1]
        frame = f"{Path(previous).stem}.src{index:09d}.png"
        for name, view in sorted(group.items()):
            aligned = sim.camera(view)
            base = template[name]
            row = {k: base[k] for k in ("K", "scale", "width", "height", "fov", "split")}
            row.update(
                name=f"{name}/{frame}",
                frame=frame,
                source_index=index,
                id=next_id,
                viewmat=aligned["viewmat"],
                center=aligned["center"],
            )
            scene["views"].append(row)
            extra.append(row)
            next_id += 1
    return extra, updated


def _tensors(row: dict) -> dict:
    return {
        **row,
        "rig": True,
        "viewmat": torch.tensor(row["viewmat"], dtype=torch.float32),
        "K": torch.tensor(row["K"], dtype=torch.float32),
    }


def path_radius(train: list[dict]) -> float:
    """Compute the physical extent with one training center per timestamp."""
    centers = {v["frame"]: v["center"] for v in train if v["split"] == "train"}
    x = np.asarray(list(centers.values()))
    radius = float(np.linalg.norm(x - x.mean(0), axis=1).max())
    if not np.isfinite(radius) or radius <= 1e-8:
        raise ValueError("Path has no translational extent")
    return radius


def check_continuation(config: SphereForgeConfig, previous: dict, base_run_id: str) -> None:
    """Do not transfer a checkpoint across base rigs, shots or protected frames."""
    v3 = config.v3
    assert v3 and v3.refinement and v3.refinement.extension and v3.video_sampling
    ext = v3.refinement.extension
    prior = previous.get("refinement", {})
    if (
        prior.get("parent_run_id") != base_run_id
        or prior.get("train_width") != v3.refinement.crop_width
    ):
        raise ValueError("The continuation must be an extension of this exact base model")
    if prior.get("extension", {}).get("registered") != ext.indices:
        raise ValueError("The continuation uses a different registration schedule")
    used = {r["source_index"] for r in previous["views"] if "source_index" in r}
    if used.intersection(set(ext.reserve_indices) | set(v3.video_sampling.reserve_indices)):
        raise ValueError("The continuation already used protected source timestamps")


def extend_training(
    config: SphereForgeConfig, settings: Stage06Config, root: Path, scene: dict, train: list[dict]
) -> dict:
    """Warm-start a V3.3 model with a matched extension and protected original cameras."""
    v3 = config.v3
    assert v3 and v3.refinement and v3.video_sampling and v3.refinement.extension
    ref = v3.refinement
    ext = ref.extension
    parent = json.loads((ref.parent / "scene.json").read_text(encoding="utf-8"))
    prior = parent.get("refinement", {})
    if (
        ref.geometry
        or ref.refine_poses
        or not ref.crop_width
        or ref.crop_width != prior.get("train_width")
        or not prior.get("geometry")
    ):
        raise ValueError("Use a fixed V3.3 parent with matching crop width and no other refinement")
    indices = extension_indices(config, parent)
    video = v3.video_sampling.video
    stamp = dict(indices=indices, parent=parent["run_id"], width=ext.registration_width)
    stamp["source"] = fingerprint([video], stamp)
    if json.loads((ext.dataset / "ready.json").read_text(encoding="utf-8")) != stamp:
        raise ValueError("Extension dataset does not match parent, source video or selected frames")
    records = [v for v in parent["views"] if "source_index" in v]
    if any(v["split"] != "train" for v in records):
        raise ValueError("Invalid extra cameras in parent")
    scene["views"].extend(records)
    scene["sampling"] = parent["sampling"]
    params, meta = _parent_state(ref.parent, scene, settings, refined=True)
    ids = scene["sampling"]["original_indices"]
    if match_timeline(video, root / "frames", sorted(ids), config.stage01) != ids:
        raise ValueError("Input video does not match original calibration")
    reference = defaultdict(dict)
    for view in train:
        reference[ids[view["frame"]]][Path(view["name"]).parent.name] = view
    sensors = set(next(iter(reference.values())))
    folder = "colmap/sparse"
    if ext.refit_tracks and not ext.fixed_anchors:
        raise ValueError("Refitting requires fixed training anchors")
    if ext.fixed_anchors:
        folder = "refitted" if ext.refit_tracks else "anchored"
        fit = json.loads((ext.dataset / folder / "fit.json").read_text(encoding="utf-8"))
        if fit["source"] != stamp or fit["fixed"] != sorted(set(ext.fixed_anchors)):
            raise ValueError("Fixed anchor timestamps or reconstruction changed")
    model, path, sparse_train = _load_rig(ext.dataset, indices, sensors, folder)
    sim, info = align_rigs(reference, path, ext.max_alignment_ratio)
    if ext.fixed_anchors:
        from sphereforge.v3.alignment import check_anchors

        # The constrained model already lives in parent coordinates.
        sim = Similarity(1.0, np.eye(3), np.zeros(3))
        info = check_anchors(reference, path, set(ext.fixed_anchors), ext.max_alignment_ratio)
    logger.info(
        "Aligned %d anchors, RMS %.5g, median angle %.4g deg",
        info["inliers"],
        info["center_rms"],
        info["median_rotation_deg"],
    )
    tracking = _densify_path(config, parent, model, path, sparse_train)
    extra, updates = _add_cameras(scene, path, sim, ext.update_overlap)
    old_added = {v["source_index"] for v in prior["geometry"]["added"]}
    train.extend(_tensors(v) for v in records if v["source_index"] not in old_added)
    later = [_tensors(v) for v in records if v["source_index"] in old_added]
    added = [_tensors(v) for v in extra]
    rig = json.loads((root / "cubemaps/panorama_rig.json").read_text(encoding="utf-8"))
    original = recrop_training(video, rig, ids, train, ref.crop_width)
    if original != prior["rgb_sha256"]:
        raise ValueError("Parent training images changed")
    if (
        later
        and recrop_training(video, rig, ids, later, ref.crop_width)
        != prior["geometry"]["rgb_sha256"]
    ):
        raise ValueError("Parent geometry images changed")
    digest = recrop_training(video, rig, ids, added, ref.crop_width)
    train.extend(later)
    old_radius = path_radius(train)
    train.extend(added)
    clearance_scale = old_radius / path_radius(train)
    scene["train_views"] = len(train)
    inherited = []
    if ext.continue_from is not None:
        previous = json.loads((ext.continue_from / "scene.json").read_text(encoding="utf-8"))
        check_continuation(config, previous, meta["parent_run_id"])
        inherited = sorted({v["source_index"] for v in previous["views"] if "source_index" in v})

        # Pose refinements may differ. The inherited original cameras must match exactly.
        def original_views(rows: list) -> list:
            return [row for row in rows if "source_index" not in row]

        if original_views(scene["views"]) != original_views(previous["views"]):
            raise ValueError("Original calibration changed during continuation")
        params, checkpoint = _parent_state(
            ext.continue_from, {**scene, "views": previous["views"]}, settings, refined=True
        )
        meta.update(base_run_id=meta["parent_run_id"], **checkpoint)
    n = len(params["positions"])
    budget = 0 if ext.continue_from else min(ext.max_seeds, settings.max_gaussians - n)
    if budget:
        seeds = sparse_seeds(v3, model, sparse_train, budget)
        params = merge_seeds(params, seeds, sim, v3.max_seed_scale)
    seeded = len(params["positions"]) - n
    if ext.training_clearance_ratio:
        from sphereforge.v3.geometry import clear_training_path

        params = clear_training_path(params, train, ext.training_clearance_ratio * clearance_scale)
    model_dir = Path(model["_source_dir"])
    files = [p for p in model_dir.iterdir() if p.suffix in {".bin", ".txt", ".json"}]
    local_hash = fingerprint(files, stamp)
    meta.update(
        train_width=ref.crop_width,
        rgb_sha256=original,
        extension=dict(
            alignment=info,
            model_sha256=local_hash,
            added=sorted({v["source_index"] for v in added}),
            updated=updates,
            registered=indices,
            tracking=tracking,
            rgb_sha256=digest,
            new_seeds=seeded,
            clearance_scale=clearance_scale,
            cleared_before_training=n + seeded - len(params["positions"]),
        ),
    )
    if inherited:
        meta["extension"]["inherited_indices"] = inherited
    scene["refinement"] = meta
    logger.info("Added %d cameras and %d sparse seeds", len(added), seeded)
    return params
