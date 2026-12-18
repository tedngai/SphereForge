"""Assemble two calibrated scenes while keeping their visibility independent."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from sphereforge.v3.local import calibration, check_parent, selection
from sphereforge.v3.prepare import fingerprint, write_json
from sphereforge.v3.route import sha256
from sphereforge.v3.validate import training_path


def transition(anchors: list[int], overlap: dict, *, full_overlap: bool = False) -> tuple[int, int]:
    """Require support at every anchor in the chosen part of the common path."""
    shared = sorted(set(anchors))
    if len(shared) < 4:
        raise ValueError("Need four common training anchors")
    by_frame = {r["source_index"]: r for r in overlap["frames"]}
    chosen = shared if full_overlap else shared[len(shared) // 2 :]
    for i in chosen:
        row = by_frame.get(i)
        if (
            not row
            or not row["pose"]
            or not row["pose"]["supported"]
            or (
                row["matches"] < 30
                or row["within_3px"] < 0.8 * row["matches"]
                or row["pose"]["delta_deg"] > 1.0
            )
        ):
            raise ValueError(f"Insufficient cross-section support at {i}")
    return chosen[0], chosen[-1]


def assemble(
    source: Path,
    early: Path,
    late: Path,
    report: Path,
    output: Path,
    *,
    static: bool = False,
    full_overlap: bool = False,
) -> dict:
    """Join the base export and its independently trained extension in a fresh folder."""
    if full_overlap and static:
        raise ValueError("Only a route can blend across the full overlap")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a fresh assembly folder")
    scene, ext, meta, _ = calibration(source)
    base, local = [json.loads((p / "scene.json").read_text(encoding="utf8")) for p in (early, late)]
    info = json.loads(report.read_text(encoding="utf8"))
    calibration_id = scene["run_id"]
    if info["calibration_run_id"] != calibration_id or (
        scene["refinement"]["base_run_id"] != base["run_id"]
        or base["sampling"] != scene["sampling"]
        or local["views"] != scene["views"]
    ):
        raise ValueError("The calibration, original run and local subset must match")
    calibration_files = [
        f for f in Path(base["model"]).iterdir() if f.suffix in {".bin", ".txt", ".json"}
    ]
    metadata = {k: v for k, v in base.items() if k not in {"seed_count", "run_id"}}
    metadata["settings"] = {
        k: v for k, v in base["settings"].items() if k != "export_clearance_ratio"
    }
    if fingerprint(calibration_files, metadata) != base["run_id"]:
        raise ValueError("Original training manifest changed")
    fitted = selection(scene, ext, meta)
    check_parent(local, calibration_id, fitted, False)
    ids = scene["sampling"]["original_indices"]
    cameras = training_path(scene, ids, None)
    original = training_path(base, ids, None)
    if set(original).union(fitted) != set(cameras):
        raise ValueError("Incompatible training paths")
    shared = set(original).intersection(fitted, meta["alignment"]["anchors"])
    start, stop = transition(sorted(shared), info, full_overlap=full_overlap)
    centers = {i: next(iter(cameras[i].values()))["center"] for i in sorted(cameras)}
    if np.linalg.norm(np.subtract(centers[start], centers[stop])) < 1e-5:
        raise ValueError("The transition needs a spatial baseline")
    export = output / "export"
    spec = dict(
        format="sphereforge-route-1",
        calibration_run_id=calibration_id,
        transition=[start, stop],
        overlap_sha256=sha256(report),
    )
    files = [early / "export/final.ply", late / "export/final.ply"]
    for part, parent, ply, path in (
        ("early", base, files[0], [v for k, v in centers.items() if k <= start]),
        ("late", local, files[1], [v for k, v in centers.items() if k >= stop]),
    ):
        spec[part] = dict(run_id=parent["run_id"], sha256=sha256(ply), polyline=path)
    export.mkdir(parents=True, exist_ok=True)
    if static:
        from sphereforge.v3.carve import static_merge

        stats = static_merge(scene, base, files, export)
        write_json(output / "conflicts.json", stats)
        spec.update(format="static", sha256=sha256(export / "final.ply"))
    else:
        for part, ply in zip(("early", "late"), files, strict=True):
            dest = export / f"{part}.ply"
            shutil.copyfile(ply, dest)
            if sha256(dest) != spec[part]["sha256"]:
                raise ValueError("Source changed while copying")
        write_json(export / "route.json", spec)
    # Keep the common calibrated trajectory for older diagnostics, not optimizer state.
    scene.pop("calibration_only", None)
    scene["assembly"] = spec
    scene["train_views"] = sum(map(len, cameras.values()))
    for k in ("seed_count", "training", "run_id"):
        scene.pop(k, None)
    scene["run_id"] = fingerprint([], scene)
    write_json(output / "scene.json", scene)
    return spec
