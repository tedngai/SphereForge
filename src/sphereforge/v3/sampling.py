"""Add measured video observations where a fixed frame rate undersamples the camera path."""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from sphereforge.common.io import read_image
from sphereforge.stages.stage02_cubemap.cubemap import perspective_remap

if TYPE_CHECKING:
    from collections.abc import Iterator

    from sphereforge.config import SphereForgeConfig, Stage01Config, VideoSamplingConfig

logger = logging.getLogger("sphereforge.stage03.sampling")


def _thumbnail(bgr: np.ndarray) -> np.ndarray:
    return cv2.resize(bgr, (160, 80), interpolation=cv2.INTER_AREA)


def decode_indices(video: Path, indices: list[int]) -> Iterator[tuple[int, np.ndarray]]:
    """Stream just the requested source video indices in ascending order."""
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open source video {video}")
        previous = -1
        for idx in sorted(set(indices)):
            if idx < 0:
                raise ValueError("Expected nonnegative video frame numbers")
            if idx - previous > 24:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, idx):
                    raise ValueError(f"Cannot seek to source index {idx}")
            else:
                for _ in range(previous + 1, idx):
                    if not capture.grab():
                        raise ValueError(f"Source ended before frame {idx}")
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode source frame {idx}")
            yield idx, image
            previous = idx
    finally:
        capture.release()


def match_timeline(
    video: Path, frames: Path, names: list[str], config: Stage01Config
) -> dict[str, int]:
    """Match original Stage 1 images back to the zero-based video timeline.

    The time estimate narrows the search. Image matching checks the actual phase of the
    source decoder and rejects mismatched clips or ambiguous repeated frames.
    """
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if fps <= 0 or count <= 0 or config.input_fps <= 0:
        raise ValueError(f"Invalid source timing for {video}")
    windows = {}
    for name in names:
        num = int(Path(name).stem.removeprefix("frame_"))
        nominal = round((config.start_seconds + (num - 0.5) / config.input_fps) * fps)
        windows[name] = range(max(0, nominal - 3), min(nominal + 4, count))
    indices = list(itertools.chain.from_iterable(windows.values()))
    thumbnails = {i: _thumbnail(img) for i, img in decode_indices(video, indices)}
    result = {}
    for name, window in windows.items():
        thumb = _thumbnail(cv2.cvtColor(read_image(frames / name), cv2.COLOR_RGB2BGR))
        scores = sorted((float(cv2.absdiff(thumb, thumbnails[i]).mean()), i) for i in window)
        if not scores or scores[0][0] > 3 or (len(scores) > 1 and scores[0][0] == scores[1][0]):
            raise ValueError(f"Cannot uniquely match {name} to {video}. Check Stage 1 timing.")
        result[name] = scores[0][1]
    if any(a >= b for a, b in itertools.pairwise(result.values())):
        raise ValueError("Source timestamps must be strictly increasing")
    return result


def gap_samples(
    config: VideoSamplingConfig, centers: dict[int, np.ndarray], forbidden: set[int]
) -> dict[int, tuple[int, int]]:
    """Split the largest remaining camera displacement first, respecting reserved frames."""
    ordered = sorted(centers)
    trajectory = np.stack([centers[i] for i in ordered])
    radius = np.linalg.norm(trajectory - trajectory.mean(axis=0), axis=1).max()
    if radius <= 1e-8:
        return {}
    blocked = set(ordered) | forbidden | set(config.reserve_indices)
    # Each split retains its original two measured camera anchors.
    pending = [
        (float(np.linalg.norm(centers[a] - centers[b])), a, b, a, b)
        for a, b in itertools.pairwise(ordered)
    ]
    samples = {}
    while pending and len(samples) < config.max_frames:
        distance, left, right, a, b = max(pending)
        pending.remove((distance, left, right, a, b))
        if distance <= radius * config.spacing_ratio:
            break
        candidates = [i for i in range(left + 1, right) if i not in blocked]
        if not candidates:
            continue
        middle = min(candidates, key=lambda i: abs(2 * i - left - right))
        samples[middle] = (a, b)
        for i, j in ((left, middle), (middle, right)):
            pending.append((distance * (j - i) / (right - left), i, j, a, b))
    return samples


def _tracks(
    view: dict, model: dict, gray: np.ndarray, projection: np.ndarray, center: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Track measured sparse points from an anchor using bidirectional Lucas-Kanade."""
    entry = model["images"][view["id"]]
    pixels = np.asarray(entry["xy"]).reshape(-1, 2) * view["scale"] - 0.5
    points = model["points3D"]
    # Match only observations with usable geometry.
    ids = [i for i, p in enumerate(entry["point3D_ids"]) if p in points and points[p]["error"] <= 3]
    if not ids:
        return np.empty((0, 3)), np.empty((0, 2))
    xyz = np.array([[points[entry["point3D_ids"][i]][k] for k in ("x", "y", "z")] for i in ids])
    pixels = pixels[ids]
    proj = (xyz - center) @ projection.T
    uv = proj[:, :2] / np.maximum(proj[:, 2:3], 1e-6) - 0.5
    bounds = np.array([gray.shape[1], gray.shape[0]]) - 4
    good = (proj[:, 2] > 0) & ((uv >= 3) & (uv < bounds) & (pixels >= 3) & (pixels < bounds)).all(
        axis=1
    )
    if not good.any():
        return np.empty((0, 3)), np.empty((0, 2))
    src = cv2.cvtColor(view["target_image"].permute(1, 2, 0).numpy(), cv2.COLOR_RGB2GRAY)
    start = pixels[good].astype(np.float32)
    options = dict(winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    xy, ok, err = cv2.calcOpticalFlowPyrLK(src, gray, start, uv[good].astype(np.float32), **options)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(gray, src, xy, start.copy(), **options)
    keep = (
        (ok.ravel() > 0)
        & (rev.ravel() > 0)
        & (err.ravel() < 20)
        & (np.linalg.norm(back - start, axis=1) < 1.0)
    )
    keep &= ((xy >= 3) & (xy < bounds)).all(axis=1)
    return xyz[good][keep], xy[keep] + 0.5


def refine_pose(
    projections: np.ndarray,
    points: np.ndarray,
    xy: np.ndarray,
    sensors: np.ndarray,
    center: np.ndarray,
    baseline: float,
    min_inliers: int,
) -> tuple[np.ndarray, np.ndarray, dict] | None:
    """Fit a shared rigid camera correction using robust reprojection error.

    Reject support limited to a single direction or a correction that leaves the gap.
    """
    if len(points) < min_inliers or baseline < 1e-8:
        return None

    def residual(params: np.ndarray) -> np.ndarray:
        rotated = (points - center - params[:3]) @ cv2.Rodrigues(params[3:])[0].T
        proj = np.einsum("nij,nj->ni", projections[sensors], rotated)
        return (proj[:, :2] / np.maximum(proj[:, 2:], 1e-6) - xy).ravel()

    fit = least_squares(residual, np.zeros(6), loss="soft_l1", f_scale=1.0, max_nfev=16)
    errors = np.linalg.norm(fit.fun.reshape(-1, 2), axis=1)
    inliers = errors < 2.0
    if (
        not fit.success
        or inliers.sum() < min_inliers
        or inliers.mean() < 0.55
        or np.unique(sensors[inliers]).size < 3
        or np.linalg.norm(fit.x[:3]) > 0.4 * baseline
        or np.linalg.norm(fit.x[3:]) > np.deg2rad(8)
    ):
        return None
    quality = dict(
        observations=len(errors),
        inliers=int(inliers.sum()),
        median_error_px=round(float(np.median(errors)), 4),
    )
    return center + fit.x[:3], cv2.Rodrigues(fit.x[3:])[0], quality


def _fit_frame(
    left: dict, right: dict, fraction: float, images: dict, model: dict, min_inliers: int
) -> tuple | None:
    names = sorted(set(left) & set(right) & set(images))
    if len(names) < 3:
        return None
    a, b = (np.asarray(views[names[0]]["center"]) for views in (left, right))
    center = (1 - fraction) * a + fraction * b
    rotations = {}
    matrices = []
    points, observations, sensors = [], [], []
    for i, name in enumerate(names):
        ra, rb = (views[name]["viewmat"].numpy()[:3, :3].astype(float) for views in (left, right))
        partial = cv2.Rodrigues(fraction * cv2.Rodrigues(ra.T @ rb)[0])[0]
        rotations[name] = ra @ partial
        projection = left[name]["K"].numpy() @ rotations[name]
        matrices.append(projection)
        gray = cv2.cvtColor(images[name], cv2.COLOR_RGB2GRAY)
        for anchor in (left, right):
            xyz, xy = _tracks(anchor[name], model, gray, projection, center)
            points.append(xyz)
            observations.append(xy)
            sensors.append(np.full(len(xy), i, dtype=int))
    fit = refine_pose(
        np.stack(matrices),
        np.concatenate(points),
        np.concatenate(observations),
        np.concatenate(sensors),
        center,
        float(np.linalg.norm(a - b)),
        min_inliers,
    )
    if fit is None:
        return None
    center, correction, quality = fit
    return center, {name: rot @ correction for name, rot in rotations.items()}, quality


def project_frame(rig: dict, cameras: dict, bgr: np.ndarray, maps: dict) -> dict:
    """Reproduce the original two-stage resize and sensor projection for a decoded frame."""
    if not maps:
        for sensor in rig["cameras"]:
            maps[sensor["name"]] = perspective_remap(
                bgr.shape[1],
                bgr.shape[0],
                sensor["yaw_deg"],
                sensor["pitch_deg"],
                rig["fov"] + rig["overlap"],
            )
    images = {}
    for name in sorted(cameras.keys() & maps.keys()):
        camera = cameras[name]
        crop = cv2.remap(bgr, *maps[name], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        size = rig["crop_resolution"]
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
        crop = cv2.resize(crop, (camera["width"], camera["height"]), interpolation=cv2.INTER_AREA)
        images[name] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return images


def add_video_views(
    config: SphereForgeConfig, root: Path, model: dict, train: list[dict], scene: dict
) -> None:
    """Add verified training views to a prepared Stage 2 panorama rig and update the manifest."""
    v3 = config.v3
    assert v3 is not None and v3.video_sampling is not None
    sampling = v3.video_sampling
    if not train[0].get("rig") or v3.depth_weight or v3.use_masks:
        raise ValueError(
            "Extra source views need a panorama rig without precomputed depth or masks"
        )
    if any(view["split"] != "train" for view in train):
        raise ValueError("Only training poses may anchor additional frames")
    rig = json.loads((root / "cubemaps/panorama_rig.json").read_text(encoding="utf-8"))
    names = sorted({v["frame"] for v in scene["views"]})
    ids = match_timeline(sampling.video, root / "frames", names, config.stage01)
    if set(ids.values()) & set(sampling.reserve_indices):
        raise ValueError("A reserved video index is already in the registered input")
    anchor = defaultdict(dict)
    for view in train:
        anchor[ids[view["frame"]]][Path(view["name"]).parent.name] = view
    centers = {i: np.array(next(iter(group.values()))["center"]) for i, group in anchor.items()}
    samples = gap_samples(sampling, centers, set(ids.values()))
    excluded = {ids[name] for name in scene["excluded"]}
    samples = {
        i: (left_id, right_id)
        for i, (left_id, right_id) in samples.items()
        if not any(left_id < e < right_id for e in excluded)
    }
    scene["sampling"] = dict(original_indices=ids)
    scene["sampling"].update(append_samples(sampling, rig, model, train, scene, anchor, samples))


def motion_fraction(path: dict, ordered: list[int], slot: int, fraction: float) -> float:
    """Use a monotone cubic with adjacent speeds as end derivatives for the whole rig."""
    if slot < 2 or slot + 1 >= len(ordered):
        return fraction
    indices = ordered[slot - 2 : slot + 2]
    sensor = sorted(path[indices[1]])[0]
    views = [path[i].get(sensor) for i in indices]
    if not all(views):
        return fraction
    centers = np.array([v["center"] for v in views])
    rot = Rotation.from_matrix(np.asarray([v["viewmat"] for v in views])[:, :3, :3])
    angle = (rot[1:] * rot[:-1].inv()).magnitude()
    distances = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    # During a turn favor rig rotation over noisy short baselines.
    length = angle if angle[1] > np.deg2rad(1.0) else distances
    speed = length / np.diff(indices)
    if speed[1] < 1e-8:
        return fraction
    slopes = speed[[0, 2]] / speed[1]
    a, b = slopes * min(1.0, 3.0 / max(1e-8, float(np.linalg.norm(slopes))))
    t = fraction
    return float(t * t * (3 - 2 * t) + a * t * (1 - t) ** 2 - b * t * t * (1 - t))


def append_samples(
    sampling: VideoSamplingConfig,
    rig: dict,
    model: dict,
    train: list[dict],
    scene: dict,
    anchor: dict,
    samples: dict[int, tuple[int, int]],
    *, retry_turns: bool = False,
) -> dict:
    """Fit candidate rig views using original calibrated training anchors."""
    digest = hashlib.sha256()
    added, rejected = [], []
    maps = {}
    next_id = max(max(model["images"]), max(v["id"] for v in scene["views"])) + 1
    count_before = len(train)
    logger.info("Fitting %d additional source panoramas", len(samples))
    for idx, bgr in decode_indices(sampling.video, list(samples)):
        left_id, right_id = samples[idx]
        left, right = anchor[left_id], anchor[right_id]
        common = {name: left[name] for name in left.keys() & right.keys()}
        images = project_frame(rig, common, bgr, maps)
        fit = _fit_frame(
            left, right, (idx - left_id) / (right_id - left_id), images, model, sampling.min_inliers
        )
        if fit is None and retry_turns:
            # Retry from the measured neighboring rig speeds without relaxing any gate.
            ordered = sorted(anchor)
            slot = ordered.index(right_id)
            linear = (idx - left_id) / (right_id - left_id)
            prior = motion_fraction(anchor, ordered, slot, linear)
            if abs(prior - linear) > 0.01:
                fit = _fit_frame(left, right, prior, images, model, sampling.min_inliers)
                if fit is not None:
                    fit[2]["retry_fraction"] = round(prior, 6)
        if fit is None:
            rejected.append(idx)
            continue
        center, rotations, quality = fit
        added.append(dict(source_index=idx, left=left_id, right=right_id, **quality))
        for name, rot in rotations.items():
            base = left[name]
            pose = np.eye(4)
            pose[:3, :3] = rot
            pose[:3, 3] = -rot @ center
            frame = f"{Path(base['frame']).stem}.src{idx:09d}.png"
            rgb = images[name]
            digest.update(rgb.tobytes())
            record = {k: base[k] for k in ("width", "height", "scale", "fov", "split")}
            record.update(
                id=next_id,
                frame=frame,
                name=f"{name}/{frame}",
                source_index=idx,
                K=base["K"].tolist(),
                viewmat=pose.round(7).tolist(),
                center=center.round(7).tolist(),
            )
            scene["views"].append(record)
            train.append(
                {
                    **record,
                    "rig": True,
                    "viewmat": torch.tensor(record["viewmat"], dtype=torch.float32),
                    "K": base["K"],
                    "target_image": torch.from_numpy(rgb).permute(2, 0, 1),
                }
            )
            next_id += 1
    report = dict(added=added, rejected=rejected, targets_sha256=digest.hexdigest())
    scene["train_views"] = len(train)
    logger.info(
        "Added %d training views from %d panoramas, rejected %d poses",
        len(train) - count_before,
        len(added),
        len(rejected),
    )
    if samples and not added:
        raise ValueError("No additional pose passed the geometric checks")
    return report
