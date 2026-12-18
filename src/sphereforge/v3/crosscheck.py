"""Check the common coordinate system using independent COLMAP feature matches."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from sphereforge.stages.stage03_sfm.model_reader import read_sparse_model
from sphereforge.v3.extension import rig_folder
from sphereforge.v3.local import calibration
from sphereforge.v3.prepare import write_json
from sphereforge.v3.validate import training_path


def catalog(
    folder: Path, model: dict, times: dict[str, int], *, point_ids: list[int] | None = None
) -> tuple:
    """Average SIFT observations per training track and retain their measured pixels."""
    observations = defaultdict(list)
    features = {}
    points = model["points3D"]
    uri = (folder / "database.db").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for key, img in sorted(model["images"].items()):
            name = Path(img["name"].replace("\\", "/"))
            if name.name not in times:
                continue
            t = times[name.name]
            row = db.execute(
                "SELECT name, d.rows, d.cols, d.data, k.cols, k.data FROM images "
                "JOIN descriptors d USING(image_id) JOIN keypoints k USING(image_id) "
                "WHERE image_id = ?",
                (key,),
            ).fetchone()
            ids = img["point3D_ids"]
            if not row or Path(row[0]) != name or row[2] != 128 or "point2D_indices" not in img:
                raise ValueError("SIFT database and calibrated images do not match")
            indices = img["point2D_indices"]
            descriptors = np.frombuffer(row[3], np.uint8).reshape(row[1], 128)[indices]
            coords = np.frombuffer(row[5], "<f4").reshape(row[1], row[4])[indices, :2]
            xy = np.asarray(img["xy"]).reshape(-1, 2)
            if not np.allclose(xy, coords, rtol=0, atol=0.001):
                raise ValueError("SIFT keypoints differ from model")
            for j, pid in enumerate(ids):
                if pid not in points or not 0 <= points[pid]["error"] <= 2:
                    continue
                if pid not in features:
                    features[pid] = np.zeros(128, np.float32)
                features[pid] += descriptors[j]
                observations[pid].append((t, name.parent.name, xy[j]))
    keys = [k for k in features if len({row[0] for row in observations[k]}) >= 3]
    if len(keys) < 2:
        raise ValueError("Insufficient tracks across three training times")
    if point_ids is not None:
        point_ids.extend(keys)
    x = np.stack([features[k] for k in keys])
    descriptors = np.sqrt(x / np.maximum(1, x.sum(1, keepdims=True)))
    xyz = np.array([[points[k][d] for d in "xyz"] for k in keys])
    return descriptors, xyz, [observations[k] for k in keys]


def mutual_matches(a: np.ndarray, b: np.ndarray, ratio: float = 0.8) -> list[tuple[int, int]]:
    """Require distinct and reciprocal nearest neighbours in both track catalogs."""

    def match(left: np.ndarray, right: np.ndarray) -> dict:
        tree = cv2.FlannBasedMatcher(dict(algorithm=1, trees=6), dict(checks=96))
        return {
            m.queryIdx: m.trainIdx
            for m, n in tree.knnMatch(left, right, k=2)
            if m.distance < ratio * n.distance
        }

    cv2.setRNGSeed(36)
    ab, ba = match(a, b), match(b, a)
    return [(i, j) for i, j in ab.items() if ba.get(j) == i]


def correspondences(source: Path, *, late_ids: list[int] | None = None) -> tuple:
    """Compare tracks across the original and refitted coordinate frames."""
    scene, ext, _, _ = calibration(source)
    ids = scene["sampling"]["original_indices"]
    frames = {
        v["frame"]: ids[v["frame"]]
        for v in scene["views"]
        if "source_index" not in v and v["split"] == "train"
    }
    path = Path(scene["model"])
    a, first, times = catalog(path.parents[1], read_sparse_model(path), frames)
    root = Path(ext["dataset"])
    b, second, pixels = catalog(
        root / "colmap",
        read_sparse_model(rig_folder(scene)),
        {f"frame_{i:06d}.png": i for i in ext["indices"]},
        point_ids=late_ids,
    )
    cameras = training_path(scene, ids, ext["registration_width"])
    return scene, cameras, a, b, first, second, times, pixels


def project_error(camera: dict, xyz: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Return pixel residuals, using infinity for points behind the camera."""
    q = (xyz - camera["center"]) @ np.asarray(camera["viewmat"])[:3, :3].T
    q = q @ np.asarray(camera["K"]).T
    error = np.linalg.norm(q[:, :2] / q[:, 2:].clip(1e-8) - xy, axis=1)
    return np.where(q[:, 2] > 0, error, np.inf)


def pose_test(views: dict, hits: list) -> dict | None:
    """Check a candidate relocalization without updating any cameras."""
    import pycolmap as pc
    from scipy.spatial.transform import Rotation

    if len(hits) < 12:
        return None
    sensors = sorted(views)
    base = views[sensors[0]]
    r = np.asarray(base["viewmat"])[:3, :3]
    cameras, rel = [], []
    for name in sensors:
        v = views[name]
        k = np.asarray(v["K"])
        params = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        cameras.append(
            pc.Camera(model="PINHOLE", width=v["width"], height=v["height"], params=params)
        )
        rotation = np.asarray(v["viewmat"])[:3, :3] @ r.T
        rel.append(pc.Rigid3d(np.column_stack((rotation, np.zeros(3)))))
    xy = np.stack([h[3] for h in hits])
    xyz = np.stack([h[4] for h in hits])
    indices = np.array([sensors.index(h[2]) for h in hits])
    result = pc.estimate_and_refine_generalized_absolute_pose(
        xy,
        xyz,
        indices.tolist(),
        rel,
        cameras,
        pc.RANSACOptions(max_error=4.0, min_num_trials=200, max_num_trials=3000, random_seed=36),
    )
    if not result:
        return None
    pose = result["rig_from_world"]
    n = int(result["num_inliers"])
    directions = len(set(indices[result["inlier_mask"]]))
    angle = Rotation.from_matrix(pose.rotation.matrix() @ r.T).magnitude()
    return dict(
        inliers=n,
        sensors=directions,
        delta_deg=float(np.degrees(angle)),
        delta_center=float(np.linalg.norm(pose.inverse().translation - base["center"])),
        supported=n >= 30 and n >= len(hits) * 0.5 and directions >= 4,
    )


def crosscheck(source: Path, output: Path) -> dict:
    """Score cross-projection and estimate independent poses using training data only."""
    if output.exists():
        raise ValueError("Use a fresh overlap report")
    scene, cameras, a, b, x, y, _, observations = correspondences(source)
    matches = mutual_matches(a, b)
    samples = defaultdict(list)
    for i, j in matches:
        for t, sensor, xy in observations[j]:
            samples[t, sensor].append((i, j, xy))
    hits = defaultdict(dict)
    for (t, sensor), rows in samples.items():
        indices, other, xy = zip(*rows, strict=True)
        view = cameras[t][sensor]
        local = project_error(view, y[list(other)], np.array(xy))
        earlier = project_error(view, x[list(indices)], np.array(xy))
        for k, (i, j, px) in enumerate(rows):
            if local[k] < 2 and (j not in hits[t] or hits[t][j][0] > local[k]):
                hits[t][j] = (local[k], earlier[k], sensor, px, x[i])
    frames = []
    for t in scene["refinement"]["extension"]["registered"]:
        best = list(hits[t].values())
        errors = np.array([h[1] for h in best])
        median = float(np.median(errors)) if len(errors) else np.inf
        frames.append(
            dict(
                source_index=t,
                matches=len(best),
                within_3px=int((errors < 3).sum()),
                median_px=median if np.isfinite(median) else None,
                behind=int(np.isinf(errors).sum()),
                pose=pose_test(cameras[t], best),
            )
        )
    report = dict(
        calibration_run_id=scene["run_id"],
        tracks=[len(a), len(b)],
        reciprocal=len(matches),
        frames=frames,
        method="Mutual ratio 0.8 on mean SIFT tracks spanning three training timestamps. "
        "One observation per track and panorama, local error below 2 px. "
        "Independent pose estimates are diagnostic only.",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report
