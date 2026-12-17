"""V3 camera, initialization, training state and export regression tests."""

from __future__ import annotations

import json
import struct
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from click.testing import CliRunner

from sphereforge.cli import main
from sphereforge.common.colmap_helpers import parse_images_txt, read_colmap_binary, write_images_txt
from sphereforge.common.io import write_image
from sphereforge.config import SphereForgeConfig, Stage06Config, V3Config
from sphereforge.stages.stage03_sfm.model_reader import read_sparse_model
from sphereforge.stages.stage06_optimization import training_loop as loop
from sphereforge.stages.stage06_optimization.pipeline import load_view_depth, write_optimized
from sphereforge.stages.stage08_export.pipeline import run_stage08
from sphereforge.v3 import pipeline
from sphereforge.v3.prepare import fingerprint, select_shot
from sphereforge.v3.scene import build_scene, isolated_jumps, sparse_seeds

if TYPE_CHECKING:
    from pathlib import Path


def test_binary_observation_alignment_and_text_roundtrip(tmp_path: Path) -> None:
    """An unmatched middle feature cannot shift subsequent coordinates or IDs."""
    binary = tmp_path / "images.bin"
    binary.write_bytes(
        struct.pack("<QI7dI", 1, 1, 1, 0, 0, 0, 0, 0, 0, 1)
        + b"img.png\0"
        + struct.pack("<Q", 3)
        + b"".join(struct.pack("<ddq", i + 0.25, i + 0.5, pid) for i, pid in enumerate([7, -1, 99]))
    )
    data = read_colmap_binary(binary)
    assert data[1]["point3D_ids"] == [7, 99]
    np.testing.assert_allclose(data[1]["xy"], [[0.25, 0.5], [2.25, 2.5]])
    write_images_txt(tmp_path / "images.txt", data)
    text = parse_images_txt(tmp_path / "images.txt")[1]
    np.testing.assert_allclose(text["xy"], data[1]["xy"])
    assert text["point3D_ids"] == [7, 99]


def test_model_priority_is_registered_coverage(tmp_path: Path) -> None:
    """Prefer a complete camera trajectory over an isolated dense cluster."""
    for i, count in enumerate([1, 3]):
        dest = tmp_path / str(i)
        dest.mkdir()
        (dest / "cameras.txt").write_text("1 PINHOLE 32 16 21 22 16 8\n")
        (dest / "images.txt").write_text(
            "".join(f"{j} 1 0 0 0 0 0 0 1 {j}.png\n\n" for j in range(1, count + 1))
        )
        (dest / "points3D.txt").write_text(
            "".join(f"{j} 0 1 2 3 4 5 0.1\n" for j in range(1, 6 - count))
        )
    assert len(read_sparse_model(tmp_path)["images"]) == 3


def _dataset(root: Path) -> dict:
    images = {}
    for i in range(6):
        frame = i // 2
        name = f"camera{i % 2}/f{frame}.png"
        pixel = [20, 255, 40][frame]
        write_image(root / "cubemaps/images" / name, np.full((16, 32, 3), pixel, dtype=np.uint8))
        ids = list(range(6 if frame == 0 else 5))
        images[i] = dict(
            camera_id=1,
            name=name,
            qw=1,
            qx=0,
            qy=0,
            qz=0,
            tx=-frame,
            ty=0,
            tz=0,
            point3D_ids=ids,
            xy=[[i + 1, 3] for i in ids],
        )
    return {
        "_source_dir": str(root),
        "cameras": {1: dict(width=32, height=16, model="PINHOLE", params=[24, 22, 16, 8])},
        "images": images,
        "points3D": {i: dict(x=i, y=1, z=3, error=0.5) for i in range(6)},
    }


def test_whole_frame_split_intrinsics_and_color(tmp_path: Path) -> None:
    """One timestamp cannot supply multiple votes or leak test image colors."""
    cfg = V3Config(max_width=16, holdout_frames=["f1.png"])
    model = _dataset(tmp_path)
    train, test, scene = build_scene(cfg, tmp_path, model)
    assert len(test) == 2 and len(train) == 4 and scene["holdout"] == ["f1.png"]
    assert not {v["frame"] for v in train} & {v["frame"] for v in test}
    assert train[0]["target_image"].shape == (3, 8, 16)
    assert train[0]["target_image"].dtype == torch.uint8
    assert train[0]["K"].tolist() == [[12, 0, 8], [0, 11, 4], [0, 0, 1]]
    assert pipeline.viewer_pose(test[0])["initial_camera_lookat"] == [1.0, 0.0, 1.0]
    seeds = sparse_seeds(cfg, model, train, 20)
    assert len(seeds["positions"]) == 5
    assert torch.allclose(seeds["colors"], torch.full((5, 3), 30 / 255))
    assert len(sparse_seeds(cfg, model, train, 4)["positions"]) == 4
    with pytest.raises(ValueError, match="Only training"):
        sparse_seeds(cfg, model, test, 20)
    model["cameras"][1]["params"][0] = 1000
    with pytest.raises(ValueError, match="calibration"):
        build_scene(cfg, tmp_path, model)


def test_depth_must_match_the_image(tmp_path: Path) -> None:
    """Use the frame's named map and fail closed on missing or invalid targets."""
    cam = {"height": 3, "width": 4}
    np.save(tmp_path / "unrelated.npy", np.ones((3, 4)))
    with pytest.raises(FileNotFoundError):
        load_view_depth("f.png", tmp_path, tmp_path, cam)
    np.save(tmp_path / "f_depth.npy", np.zeros((4, 3)))
    with pytest.raises(ValueError, match="Invalid depth"):
        load_view_depth("f.png", tmp_path, tmp_path, cam)
    np.save(tmp_path / "f_depth.npy", np.ones((3, 4)) * 2)
    assert load_view_depth("f.png", tmp_path, tmp_path, cam).mean() == 2


def test_pose_excursion_vs_permanent_move() -> None:
    """Quarantine a short excursion only when the trajectory returns."""
    centers = np.arange(12, dtype=float)[:, None]
    centers[4:6] += 100
    centers[9:] += 100
    assert isolated_jumps(centers, 12) == {4, 5}


def test_shot_selection_and_content_fingerprint(tmp_path: Path) -> None:
    """Choose a continuous sequence and bind resume to the actual pixels."""
    paths = [tmp_path / f"{i}.png" for i in range(7)]
    for i, path in enumerate(paths):
        write_image(path, np.full((8, 16, 3), int(i >= 3) * 200, np.uint8))
    assert select_shot(V3Config(), paths, tmp_path) == paths[3:]
    assert select_shot(V3Config(shot=1), paths, tmp_path) == paths[:3]
    assert json.loads((tmp_path / "shots.json").read_text())["selected"] == 1
    original = fingerprint(paths, {})
    paths[0].write_bytes(b"changed")
    assert fingerprint(paths, {}) != original


def test_optimizer_reindexes_rows_and_preserves_old_sh() -> None:
    """Retained rows keep Adam moments while appended splats and bands start at zero."""
    old = torch.ones(3, 1, 3, requires_grad=True)
    opt = torch.optim.Adam([{"name": "colors", "params": [old]}])
    old.grad = torch.arange(9, dtype=torch.float32).reshape_as(old)
    opt.step()
    moment = opt.state[old]["exp_avg"].clone()
    new = torch.zeros(4, 4, 3)
    loop._update_optimizer(opt, old, old, old, old, new, rows=torch.tensor([2, 0]))
    assert old not in opt.state
    updated = opt.state[new]["exp_avg"]
    assert torch.equal(updated[:2, :1], moment[[2, 0]])
    assert not updated[2:].any() and not updated[:, 1:].any()
    assert opt.state[new]["step"] == 1


def _fake_render(**kw: object) -> tuple:
    means2d = kw["means"][:, :2] * 1.0
    colors = kw["colors"][:, 0].mean(0)
    rgb = (means2d.mean() + colors * 0.1).sigmoid()[:, None, None].expand(3, 8, 16)
    result = (rgb, torch.ones(8, 16), torch.ones(8, 16))
    if kw.get("return_info"):
        return (*result, dict(means2d=means2d, gaussian_ids=torch.arange(len(means2d))))
    return result


def test_interrupted_training_matches_continuous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restart after topology changes restores raw parameters, RNG and Adam state."""
    monkeypatch.setattr(loop, "_HAS_GSPLAT", True)
    monkeypatch.setattr(loop, "render_gaussians", _fake_render)
    monkeypatch.setattr(
        loop, "erp_weighted_loss", lambda a, b, *args, **kwargs: (a - b).square().mean()
    )
    cfg = V3Config(max_width=16)
    model = _dataset(tmp_path)
    train, _, _ = build_scene(cfg, tmp_path, model)

    def run(n: int, resume: bool = False, run_id: str = "test") -> dict:
        torch.manual_seed(73)
        settings = Stage06Config(
            iterations=n,
            sh_degree=0,
            densify_from_iter=1,
            densify_every=2,
            densify_until_iter=6,
            densify_grad_threshold=0.0,
            max_gaussians=14,
            prune_every=0,
            depth_reg_weight=0.0,
            d_normal_weight=0.0,
            checkpoint_every=3,
        )
        return loop.train_gaussians(
            sparse_seeds(cfg, model, train, 5),
            train,
            settings,
            device="cpu",
            checkpoint_dir=tmp_path,
            run_id=run_id,
            resume=resume,
        )

    complete = run(7)
    run(3)
    with pytest.raises(ValueError, match="Checkpoint"):
        run(7, True, "wrong")
    restored = run(7, True)
    assert len(complete["positions"]) == 14
    for key, value in restored.items():
        torch.testing.assert_close(value, complete[key], rtol=0, atol=0)


def test_score_activated_and_exported_ply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The quality check must decode log scale and logits exactly once."""
    cfg = V3Config(max_width=16)
    model = _dataset(tmp_path)
    train, test, _ = build_scene(cfg, tmp_path, model)
    seeds = sparse_seeds(cfg, model, train, 5)
    internal = write_optimized(seeds, tmp_path)
    export = SphereForgeConfig().stage08.model_copy(update={"export_format": ["ply", "html"]})
    paths = run_stage08(export, internal, tmp_path, viewer_pose=pipeline.viewer_pose(train[0]))[
        "output_paths"
    ]

    def render(**kw: object) -> tuple:
        torch.testing.assert_close(kw["scales"], seeds["scales"].exp())
        torch.testing.assert_close(kw["opacities"], seeds["opacities"].sigmoid())
        return _fake_render(**kw)

    monkeypatch.setattr(pipeline, "render_gaussians", render)
    baseline = pipeline.evaluate(internal, test, exported=False, device="cpu")
    final = pipeline.evaluate(paths["ply"], test, exported=True, device="cpu")
    assert baseline == final and paths["html"].exists()


def test_cli_dispatch_and_v2_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only an explicit v3 block activates the new pipeline."""
    assert SphereForgeConfig().v3 is None
    config = tmp_path / "test.yaml"
    config.write_text("v3: {}\nstage06:\n  iterations: 11\n")
    called = []

    def run(cfg: SphereForgeConfig, source: Path, output: Path, *, resume: bool) -> None:
        called.append((pipeline.training_settings(cfg), source, output, resume))

    monkeypatch.setattr(pipeline, "run_v3", run)
    args = ["process", str(tmp_path), "-c", str(config), "-o", str(tmp_path / "out"), "--resume"]
    runner = CliRunner()
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    settings, source, output, resume = called[0]
    assert settings.iterations == 11 and settings.depth_reg_weight == 0
    assert source == tmp_path and output == tmp_path / "out" and resume
    assert runner.invoke(main, [*args, "--stage", "6"]).exit_code != 0


def test_rig_viewer_and_center_validation(tmp_path: Path) -> None:
    """Use an upright horizontal camera and reject non-rigid input poses."""
    model = _dataset(tmp_path)
    rig = {
        "cameras": [
            {"name": f"camera{i}", "pitch_deg": p, "yaw_deg": 0} for i, p in enumerate((35, 0))
        ]
    }
    (tmp_path / "cubemaps/panorama_rig.json").write_text(json.dumps(rig))
    train, _, _ = build_scene(V3Config(), tmp_path, model)
    start = pipeline._initial_view(tmp_path, train)
    assert start["name"].startswith("camera1/")
    assert pipeline.viewer_pose(start)["camera_up"] == [0.0, 1.0, 0.0]
    model["images"][0]["tx"] = 1
    with pytest.raises(ValueError, match="Rig cameras"):
        build_scene(V3Config(), tmp_path, model)


def test_window_sampling_preserves_timeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sampling before trimming keeps the same original presentation timestamps."""
    import subprocess

    from sphereforge.stages.stage01_frames.extract_frames import extract_frames

    def record(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        if "-vf" in cmd:
            assert cmd[cmd.index("-vf") + 1] == "fps=6,trim=start=59.5:end=66.5,setpts=PTS-STARTPTS"
            (tmp_path / "frame_000001.png").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", record)
    video = tmp_path / "sample.mp4"
    video.touch()
    assert extract_frames(video, tmp_path, 6, start_seconds=59.5, duration_seconds=7) == [
        tmp_path / "frame_000001.png"
    ]


def test_guard_rejects_harmful_prune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the same cameras before and after a proposed prune, retaining the original set."""
    cfg = V3Config(max_width=16)
    model = _dataset(tmp_path)
    train, _, _ = build_scene(cfg, tmp_path, model)
    initial = sparse_seeds(cfg, model, train, 5)
    monkeypatch.setattr(loop, "_HAS_GSPLAT", True)
    monkeypatch.setattr(loop, "render_gaussians", _fake_render)
    monkeypatch.setattr(
        loop, "erp_weighted_loss", lambda a, b, *args, **kwargs: (a - b).square().mean()
    )
    monkeypatch.setattr(loop, "rap_prune", lambda *a, **kw: (None, None, None, torch.arange(5) > 0))
    scores = []

    def score(params: tuple, views: list[dict], degree: int) -> float:
        scores.append([v["name"] for v in views])
        return float(len(params[0]))

    monkeypatch.setattr(loop, "_fixed_psnr", score)
    settings = Stage06Config(
        iterations=2, prune_every=1, sh_degree=0, depth_reg_weight=0.0, d_normal_weight=0.0
    )
    out = loop.train_gaussians(initial, train, settings, device="cpu")
    assert len(scores) == 2 and scores[0] == scores[1]
    assert len(out["positions"]) == 5


def test_export_guard_and_changed_resume_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recover an unpruned export and refuse to reuse a checkpoint with changed images."""
    model = _dataset(tmp_path)
    cfg = SphereForgeConfig(v3=V3Config(max_width=16), stage06=Stage06Config(iterations=1))
    (tmp_path / "colmap/sparse").mkdir(parents=True)
    out = tmp_path / "out"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024)
    monkeypatch.setattr(pipeline, "read_sparse_model", lambda path: model)
    monkeypatch.setattr(pipeline, "train_gaussians", lambda initial, *a, **kw: initial)
    pruning = []

    def save(settings: object, *a: object, **kw: object) -> dict:
        pruning.append(settings.rap_final_pass)
        return {"output_paths": {"ply": out / "final.ply", "sog": out / "final.sog"}}

    monkeypatch.setattr(pipeline, "run_stage08", save)
    scores = iter([28.0, 24.0, 28.0])
    monkeypatch.setattr(pipeline, "evaluate", lambda *a, **kw: dict(mean_psnr_db=next(scores)))
    result = pipeline.run_v3(cfg, tmp_path, out)
    assert pruning == [True, False] and result["drop_db"] == 0
    assert "without pruning" in result["warnings"][0]
    with pytest.raises(ValueError, match="fresh output"):
        pipeline.run_v3(cfg, tmp_path, out)
    write_image(tmp_path / "cubemaps/images/camera0/f0.png", np.zeros((16, 32, 3), np.uint8))
    with pytest.raises(ValueError, match="changed"):
        pipeline.run_v3(cfg, tmp_path, out, resume=True)


def test_camera_clearance_tube_includes_between_frame_floaters() -> None:
    """Only splats inside the camera track tube are culled, including end caps."""
    from sphereforge.stages.stage08_export.pipeline import camera_path_mask

    path = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 2.0, 0.0]])
    points = np.array(
        [
            [2.0, 0.0, 0.0],
            [2.0, 0.5, 0.0],
            [-0.1, 0.0, 0.0],
            [4.0, 1.0, 0.1],
            [4.0, 2.5, 0.0],
            [2.0, 1.0, 0.0],
        ]
    )
    assert camera_path_mask(points, path, 0.25).tolist() == [False, True, False, False, True, True]


def test_clearance_alignment_and_checkpoint_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing export clearance alone reuses training and masks every PLY attribute."""
    from sphereforge.common.io import read_ply

    model = _dataset(tmp_path)
    cfg = SphereForgeConfig(v3=V3Config(max_width=16), stage06=Stage06Config(iterations=1))
    cfg.stage08.export_format = ["ply"]
    cfg.stage08.rap_final_pass = False
    cfg.stage08.compact_box_culling = False
    (tmp_path / "colmap/sparse").mkdir(parents=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024)
    monkeypatch.setattr(pipeline, "read_sparse_model", lambda path: model)
    monkeypatch.setattr(pipeline, "evaluate", lambda *a, **kw: dict(mean_psnr_db=28.0))

    def fit(initial: dict, *args: object, **kwargs: object) -> dict:
        initial["positions"][0] = torch.tensor([1.0, 0.0, 0.0])
        initial["colors"] = torch.arange(60, dtype=torch.float32).reshape(5, 4, 3)
        return initial

    monkeypatch.setattr(pipeline, "train_gaussians", fit)
    out = tmp_path / "out"
    first = pipeline.run_v3(cfg, tmp_path, out)
    cfg.v3.export_clearance_ratio = 0.05
    second = pipeline.run_v3(cfg, tmp_path, out, resume=True)
    assert first["run_id"] == second["run_id"] and second["removed_near_path"] == 1
    result = read_ply(out / "export/final.ply")
    assert len(result["positions"]) == 4 and len(result["sh_coeffs"]) == 4
    np.testing.assert_array_equal(result["colors"][0], [12.0, 13.0, 14.0])
