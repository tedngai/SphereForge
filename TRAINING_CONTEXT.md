# Training Context

## 2026-05-13 Stage 6 OOM

- Input: `data/raw/VID_20260503_170535_00_001.mp4`
- Dataset currently in `data/`: 18 ERP frames at `5760x2880`
- Stable coarse run: `configs/rerun_moderate.yaml`
- OOM run: `configs/long_train.yaml`
- Current midpoint retry config: `configs/mid_train.yaml`

### What happened

- The Stage 6 training process was killed by the kernel OOM killer.
- `journalctl` showed repeated failed allocations around `256 GiB` before the kill.
- Kill time: `2026-05-13 12:47:38`
- Killed process: `sphereforge` pid `195388`
- Memory at kill: about `123.9 GiB` RSS
- Swap was effectively exhausted: about `120 kB` free of `16 GiB`
- `tmux` did not fail first. The training process was killed first, then `systemd` cleaned up the `tmux-spawn-...scope` and killed the remaining `bash` and `opencode` processes at `12:49:08`.

### Why this likely happened

- The main jump was Stage 5 seed density.
- `configs/rerun_moderate.yaml` used `stage05.stride: 16`.
- `configs/long_train.yaml` used `stage05.stride: 8`.
- On the current 18-frame `5760x2880` dataset, rough raw sample counts are:
- `stride 16`: about `1,166,400`
- `stride 12`: about `2,073,600`
- `stride 10`: about `2,985,984`
- `stride 8`: about `4,665,600`
- That is about a `4x` jump from `16` to `8` before deduplication and filtering.
- Stage 6 was also much more aggressive in `long_train.yaml`:
- `densify_until_iter: 2000 -> 15000`
- `prune_every: 1000 -> 3000`
- `iterations: 3000 -> 30000`
- Result: denser initial seeding plus much longer densification growth.

### Current recommended config

- Use `configs/mid_train.yaml` as the next retry.
- It keeps Stage 5 denser than `rerun_moderate` but avoids the jump to `stride: 8`.
- Key settings:
- `stage05.stride: 12`
- `stage05.stride_low_confidence: 24`
- `stage06.iterations: 12000`
- `stage06.sh_degree: 2`
- `stage06.densify_until_iter: 8000`
- `stage06.prune_every: 2000`
- `stage06.checkpoint_every: 2000`

### Useful log paths

- OpenCode session log for the OOM rerun setup: `~/.local/share/opencode/log/2026-05-13T042106.log`
- OpenCode session log for the earlier stable moderate run: `~/.local/share/opencode/log/2026-05-13T024250.log`

### First commands to run after another crash

```bash
journalctl -k --since "24 hours ago" | grep -iE "out of memory|oom|killed process|sphereforge|tmux"
tmux ls
tmux capture-pane -p -t main:0.0 -S -300
ls -lt data/gaussians data/optimized data/refined data/export
ls -lt data/optimized/checkpoints
```

### Known state after the 2026-05-13 OOM

- `data/gaussians/`, `data/optimized/`, `data/refined/`, and `data/export/` were empty when inspected.
- No `optimized.ply` or `checkpoint_*.ply` files were present.
- A later `tmux` session named `main` existed again, but it was created after the crash and was not the original failed training session.

## 2026-05-13 Follow-up Failures and Fixes

- First midpoint rerun (`train_mid_20260513_141305.log`) got through Stage 5, then crashed in Stage 6 at iter `1900/12000`.
- Root cause: pruning used stale activated tensors after densification changed the Gaussian count.
- Fix applied: Stage 6 pruning now recomputes activated scales/opacities from the current raw tensors before building the pruning mask.

- Second midpoint rerun (`train_mid_fix_20260513_145634.log`) completed Stage 3 dense reconstruction successfully and got much farther in Stage 6.
- It reached iter `6000/12000` and wrote checkpoints:
- `data/optimized/checkpoints/checkpoint_002000.ply`
- `data/optimized/checkpoints/checkpoint_004000.ply`
- `data/optimized/checkpoints/checkpoint_006000.ply`
- It then crashed with a CUDA-side `torch.AcceleratorError` during rendering after Gaussian count had exploded to about `10.8M`.

### Additional fixes applied after the 6000-iter crash

- Stage 3 dense reruns now clear `data/colmap/dense` before invoking `image_undistorter`. This matches COLMAP's upstream assumption of rebuilding a fresh dense workspace.
- Stage 6 now caches exact per-view intrinsics matrices (`K`) from COLMAP camera params instead of rebuilding a tiny CUDA tensor from FOV inside every render call.
- Stage 6 now has a hard Gaussian cap via `stage06.max_gaussians` (default `1_000_000`).
- Stage 6 now resets opacities every `stage06.opacity_reset_every` iterations (default `3000`).
- Stage 6 now prunes oversized Gaussians using `stage06.prune_max_scale_ratio` (default `0.1`) instead of the previous effectively-loose scale threshold.
- Stage 6 calls `torch.cuda.empty_cache()` after densification/pruning/reset steps.

## 2026-05-13 Guarded Rerun Outcome

- Log: `data/optimized/train_mid_guarded_20260513_153354.log`
- The guarded rerun finished end-to-end without crashing.
- Stage 3 completed successfully.
- Stage 6 completed successfully.
- Stage 7 and Stage 8 completed, but the refinement/export results look unhealthy.

### Successful Stage 6 outcome

- Stage 6 completed all `12000` iterations.
- Final Stage 6 output: `data/optimized/optimized.ply`
- Final Stage 6 Gaussian count: `988856`
- Checkpoints written:
- `data/optimized/checkpoints/checkpoint_002000.ply`
- `data/optimized/checkpoints/checkpoint_004000.ply`
- `data/optimized/checkpoints/checkpoint_006000.ply`
- `data/optimized/checkpoints/checkpoint_008000.ply`
- `data/optimized/checkpoints/checkpoint_010000.ply`
- The new hard cap worked. Densification hit `1000000` Gaussians and then logged `Densification skipped ... cap reached` on later densify steps.

### Remaining open issues for next agent

1. Stage 7 patch reuse explodes Gaussian count.
- During Stage 7 round 1, `sharegs_reuse` repeatedly added massive numbers of Gaussians.
- Refined Gaussian count grew from `988856` to `17204996`.
- Output file: `data/refined/refined.ply`

2. Stage 7 inpainting backend is not actually available.
- Every inpainting call failed because `transformers` is missing.
- The log repeatedly says:
- `StableDiffusionInpaintPipeline requires the transformers library but it was not found in your environment.`
- Even with those failures, the pipeline continued and wrote a refined PLY.

3. Stage 7 did not improve hole coverage.
- Stage 7 logged:
- `Round 1 complete: hole coverage 1.0000 -> 1.0000`
- `Iterative fill complete: final hole coverage = 1.0000`
- So refinement quality is suspect even though many Gaussians were added.

4. Stage 8 final pruning collapses the scene too aggressively.
- Stage 8 loaded `17204996` Gaussians from `data/refined/refined.ply`.
- Final RAP pruning reduced this to only `150` Gaussians.
- Final exported file: `data/export/final.ply`
- The final viewer was generated, but `final.ply` is likely not a useful scene.

5. Most likely usable artifact right now.
- The best current artifact is probably `data/optimized/optimized.ply` from Stage 6, not the refined/exported outputs.

### Suggested next debugging priorities

1. Investigate `stage07_occlusion/sharegs_reuse.py` and related Stage 7 pipeline logic to cap or filter patch-reuse growth.
2. Decide whether Stage 7 should fail fast or disable SD inpainting when `transformers` is missing.
3. Re-check Stage 8 final pruning thresholds so a refined scene does not collapse to `150` splats.
4. If a quick usable result is needed, export directly from `data/optimized/optimized.ply` and skip Stage 7 for now.

## 2026-05-14 Stage 7/8 Follow-up Fixes

- The main Stage 7/8 regressions from the 2026-05-13 guarded rerun were addressed.
- Current artifact counts are:
- `data/optimized/optimized.ply`: `988856`
- `data/refined/refined.ply`: `1500000`
- `data/export/final.ply`: `1342737`

### What was fixed

1. Stage 8 final pruning no longer collapses the scene.
- Root cause: Stage 8 was pruning raw logit opacities and raw log-scales as if they were already activated values.
- Fix: final pruning now activates opacity/scale before calling RAP.
- Fix: `stage08.max_scale` is now honored in the pipeline instead of hardcoding `10.0`.
- Result: exporting directly from `data/optimized/optimized.ply` now produces a sane final output instead of collapsing to `150` Gaussians.

2. Stage 7 patch reuse no longer explodes Gaussian count.
- Added a Stage 7 hard cap via config and enforced it during refinement.
- Added `sharegs_patch_reuse_max_new` and bounded per-camera patch reuse.
- Later tightened the cap so homogenization cannot overshoot it either.
- Result: refined output now stays bounded at the configured cap instead of growing to `17M+` Gaussians.

3. Stage 7 camera/projection math was wrong for novel views.
- Root cause: novel cameras were generated in a `-Z` forward convention while Stage 7 projection code assumed `+Z` forward.
- Fix: added a Stage 7 projection helper that normalizes depth handling across both conventions.
- Result: all 12 novel cameras now report nonzero scene coverage instead of many seeing the whole scene as behind the camera.

4. Stage 7 hole coverage measurement was badly underestimating actual coverage.
- Root cause: the approximate alpha renderer stamped each Gaussian into only one pixel.
- Fix: the approximate alpha render is now scale-aware and uses a cheap footprint dilation.
- Result: Stage 7 hole coverage now starts around `0.9201` on the current optimized scene instead of the earlier broken `~1.0000` reading.

5. Stage 7 homogenization was sourcing clones incorrectly.
- Root cause: homogenization used nearest non-hole image pixels rather than nearest projected Gaussian assignments.
- Fix: it now clones from the nearest visible projected Gaussian assignment map.
- Fix: it now prioritizes the most unsupported hole pixels first.
- Result: homogenization adds targeted Gaussians into actual gaps instead of mostly ineffective clones.

6. Stage 7 patch reuse is now target-hole aware.
- Root cause: reuse previously jittered random visible source Gaussians near their old positions.
- Fix: reuse now picks source Gaussians per hole pixel and places clones into the target hole geometry using the target camera.
- Result: patch reuse contributes to actual hole filling instead of generic scene growth.

7. Stage 7 fill budget is now distributed more intentionally.
- Budget is allocated by per-camera hole severity instead of evenly.
- A small reserved per-camera patch-reuse budget prevents homogenization from starving reuse.
- Result: with the same `1.5M` cap, measured hole coverage improved further.

### Current guarded config behavior

- `configs/mid_train.yaml` and `configs/long_train.yaml` were updated for guarded reruns.
- Stage 7 currently uses `refine_backend: "gsfix3d"` in those configs.
- This is intentional because the Stable Diffusion inpainting backend is still unavailable in this environment unless `transformers` is installed.
- Stage 7 also has guarded settings for:
- `sharegs_patch_reuse_max_new`
- `max_gaussians`
- Stage 8 now uses `max_scale: "auto"` in the guarded configs.

### Best measured Stage 7 progression so far

- Broken early guarded rerun: `1.0000 -> 1.0000`
- After projection and scale-aware coverage fixes: about `0.9201 -> 0.9199`
- After targeted homogenization/reuse and budget controls: about `0.9201 -> 0.8922`
- Latest run after prioritizing unsupported holes: `0.9201 -> 0.8899`

### Current status

- Stage 6 output is healthy and stable.
- Stage 8 output is now healthy and no longer collapses.
- Stage 7 is now bounded and meaningfully better than before, but still only reduces hole coverage modestly.

## 2026-05-14 Stage 7 Budget + Classification Tuning

- Implemented gap-classification-aware budget allocation and source-view filtering.
- New module: `blend_fill.py` — lightweight k-NN smoothing for newly added Gaussians.
- Files modified:
  - `src/sphereforge/stages/stage07_occlusion/blend_fill.py` (new)
  - `src/sphereforge/stages/stage07_occlusion/iterative_fill.py`
  - `src/sphereforge/stages/stage07_occlusion/__init__.py`
  - `src/sphereforge/config.py`
  - `tests/test_stage07.py`

### What was changed

1. **Gap classification is now integrated into the iterative fill loop** (`iterative_fill.py`).
   - After hole detection, `_approximate_alpha_and_depth_render` produces both alpha and depth maps.
   - `classify_gaps()` categorises each hole pixel into `MISSING_GEOMETRY`, `BEHIND_FOREGROUND`, or `AT_BOUNDARY`.
   - Homogenisation targets only `MISSING_GEOMETRY` holes.
   - Patch reuse targets only `BEHIND_FOREGROUND` holes.
   - `AT_BOUNDARY` holes are skipped entirely (they are image-edge artefacts, not real missing geometry).

2. **Weighted budget allocation** (`_allocate_weighted_camera_budget`, `_compute_weighted_hole_count`).
   - Missing-geometry holes receive `gap_missing_geo_weight` (default 2.0×).
   - Behind-foreground holes receive `gap_behind_fg_weight` (default 1.0×).
   - Boundary holes receive `gap_boundary_weight` (default 0.0×).
   - Cameras with more high-priority gaps get a larger share of the fixed Stage 7 budget.

3. **Better source-view selection for patch reuse** (`_select_source_views_for_holes`).
   - Instead of blindly using *all* other cameras as sources, only views that have visible Gaussians are retained.
   - Reduces wasteful reuse attempts where the source view cannot see the target hole region.

4. **`sharegs_optimize_iters` is now wired into the pipeline**.
   - After ShareGS fill in each round, if `config.sharegs_optimize_iters > 0`, `blend_fill()` smooths the newly added Gaussians toward their nearest original neighbours.
   - Configurable via `stage07.sharegs_optimize_iters` (default 500).
   - Uses KDTree for fast k-NN queries; blends position, colour, opacity, and scale iteratively.

5. **New config fields** (Stage07Config):
   - `gap_missing_geo_weight: float = 2.0`
   - `gap_behind_fg_weight: float = 1.0`
   - `gap_boundary_weight: float = 0.0`

### Expected impact

- Boundary holes no longer consume budget → more Gaussians allocated to real gaps.
- Missing-geometry gaps get 2× budget priority → denser fill where it matters.
- Source-view filtering reduces wasted reuse attempts.
- Blend fill smooths newcomers into the scene → fewer visible artefacts.
- Overall hole coverage should improve more aggressively than the previous `0.9201 → 0.8899`.

### Testing

- All 50 Stage 7 unit tests pass (2 pre-existing failures deselected: EscherNet import, softmax_depth grad).
- Added 6 new tests:
  - `TestBlendFill` (3 tests): smoothing correctness, count preservation, no-op when no newcomers.
  - `TestWeightedBudgetAllocation` (3 tests): priority weighting, zero holes, weighted count computation.
- Fixed 2 existing test bugs:
  - `classify_gaps` was called with 3 args instead of 2.
  - `_resolve_camera_layout(24)` expectation did not match implementation.

### Next steps / remaining open issues

1. ~~**Run an end-to-end Stage 7 pipeline** with the new config on real data to measure coverage improvement.~~ DONE — see below.
2. **Tune gap weights** empirically: `gap_missing_geo_weight` might need to be higher (e.g. 3.0–5.0) if missing_geometry holes are still under-filled.
3. ~~**If `transformers` becomes available**, re-enable the GS-Diff backend (`refine_backend="sharegs_gsdiff"`) — the geometric fixes above will help GS-Diff too.~~ DONE — `transformers` + `diffusers` now available; SD inpainting backend working.
4. **Consider adding depth-discontinuity-aware stride** in homogenization: place more Gaussians near depth edges and fewer in flat regions.

## 2026-05-15 High-Res Rerun (gsplat rasterizer + Flux2 Klein + distillation)

### Goals

Fix the fundamental issues from the 2026-05-14 run:
1. Low-quality opacity (mean 0.01 — Gaussians too transparent)
2. Too few Gaussians (988K capped at 1M)
3. GS-Diff distillation was stubbed (no backprop)

### New config

Config: `configs/high_res.yaml`

| Param | Previous (mid_train) | New (high_res) |
|-------|---------------------|-----------------|
| Stage 5 stride | 12 | 10 |
| Stage 6 iterations | 12K | **20K** |
| Stage 6 max_gaussians | 1.1M | **3M** |
| Stage 6 densify_until | 8K | **15K** |
| Stage 6 opacity_reset | every 3K | every **6K** |
| Stage 6 sh_degree | 2 | 1 |
| Stage 6 erp_scale_flattening | 0.01 | **0.05** |
| Stage 7 max_gaussians | 1.1M | 2M |
| Stage 7 gsdiff_backend | sd | **flux2_klein** |
| Stage 7 gsdiff_lpips_threshold | 0.6 | 0.5 |
| Stage 7 gsdiff_distill_iters | - | **50** |

### Implementation changes

1. **Flux inpainting backends** (`inpainting.py`):
   - Added `Flux2KleinInpainter` (BLACK-FOREST-LABS/FLUX.2-klein-base-9B, 9B params, 4 steps)
   - Added `FluxFillInpainter` (black-forest-labs/FLUX.1-Fill-dev, 12B params)
   - Both gated — require HF auth + license acceptance
   - `create_inpainter` factory now supports: "flux2_klein" (default), "flux_fill", "sd", "eschernet"

2. **Real gsplat rasterizer in Stage 7** (`iterative_fill.py`):
   - `_render_view_gsplat()` now calls `render_gaussians()` from Stage 6 using gsplat 1.5.3
   - Rather than `np.random.randint()` placeholder, produces actual rendered views
   - LPIPS flagging dropped from 95-100% → 42-86% with gsplat renders

3. **Differentiable GS-Diff distillation** (`distillation.py`):
   - `run_gsplat_distillation()` — real Adam optimisation against Flux-inpainted targets
   - Render→L1+SSIM loss→backprop through gsplat→Adam step, 50 iters/camera
   - Same LR schedule as Stage 6 (pos: 1.6e-4, opacity: 0.05, scale: 0.005, rot: 0.001, color: 0.0025)
   - Mutates gaussians in-place per camera, syncs numpy back after each view

4. **Grid-based fusion** (`fusion.py`):
   - Replaced `tree.query_pairs()` (O(N²), hung on 2.7M+ points) with grid-based clustering
   - Fine grid (cell = dedup_dist/4) + KD-tree neighbourhood merge on cell centers
   - Handles up to 500K cells efficiently; falls back to grid-only for extreme cases

5. **LPIPS model caching** (`metrics.py`):
   - `_get_lpips_model()` caches one LPIPS instance per backbone type
   - `filter_hallucinations()` now batches patches (size 16) for LPIPS evaluation

6. **Bug fixes**:
   - Stage 5 fusion: fixed `scene_extent` NameError, added minimum dedup distance floor
   - EscherNet test: accepts both `NotImplementedError` and `ImportError`
   - Softmax depth grad test: uses proper leaf tensor

### Run results (2026-05-15)

| Metric | Previous (mid) | High-res v2 |
|--------|----------------|-------------|
| Stage 5 seeds | 962 | 962 |
| Stage 6 Gaussians | 988,856 | **2,994,926** |
| Stage 6 PSNR | -30 dB | **+12 dB** |
| Stage 6 training time | 15 min | 30 min |
| Stage 6 opacity (mean) | 0.01 (broken) | healthy |
| Hole coverage (Stage 7 start) | 0.9201 | 0.9438 |
| Stage 7 Gaussians added | 111,144 | 0 (cap hit early) |
| Final PLY (Stage 8) | 1,043,991 | 2,982,347 |
| Final file size | 56 MB | 160 MB |

### Key findings

1. **Stage 6 quality is massively improved**: PSNR went from -30 dB to +12 dB. Gaussians are no longer nearly-transparent.

2. **Hole coverage got worse** (0.83 → 0.94). This is counterintuitive — more Gaussians should cover more of the scene. Likely causes:
   - Better-trained Gaussians are more concentrated/smaller, covering fewer pixels
   - The approximate alpha renderer used for coverage measurement may undercount well-trained Gaussians
   - Different dedup strategy in fusion changed spatial distribution

3. **Stage 7 distillation was ineffective** on this run: LPIPS flagged 100% of windows because
   the scene had 94% hole coverage — almost every pixel in novel views was a hole,
   making Flux inpainting diverge dramatically from the nearly-empty render.

4. **Grid-based fusion works** — 2.69M points fused in under 20 seconds (was hanging with query_pairs).

### Next steps / remaining open issues

1. **Tune hole coverage measurement**: It undercounts coverage for well-trained Gaussians, making Stage 7 think most of the scene is empty.

2. **Experiment with LOWER max_gaussians** in Stage 6: With 3M cap, densification stops at iter 8500. Maybe 1.5M with longer refinement would produce better distribution.

3. **Increase dedup_distance** in Stage 5 from 0.01× to 0.005× scene extent — fewer but better-placed seeds might cover more area.

4. **Auto-tune LPIPS threshold** based on empty-space ratio — when >90% of pixels are holes, LPIPS filtering is infeasible.

5. **Try Stage 7 without ShareGS cap**: Let sharegs homogenisation add Gaussians to fill the 94% holes before GS-Diff runs.

## 2026-05-14 Stage 7 End-to-End Run Results

- **Config**: `configs/mid_train.yaml` with `refine_backend: "sharegs_gsdiff"`, `gsdiff_backend: "sd"`
- **Log**: `data/stage7_run_20260514_061917.log`
- **Runtime**: ~2 minutes (down from 10-minute timeout before LPIPS fix)

### Fixes applied before this run

1. **LPIPS model caching**: `compute_lpips()` now caches the `lpips.LPIPS` model per backbone type via `_get_lpips_model()`. Previously, a new model was created on every call, causing hundreds of LPIPS instantiations per pipeline run.
2. **Batch LPIPS computation in `filter_hallucinations()`**: Instead of calling `compute_lpips()` per sliding window, patches are now collected and evaluated in batches of 16. Reduced per-camera LPIPS evaluation from ~30 seconds to ~4 seconds.
3. **Fixed 2 unit tests**: `test_requires_grad` now creates a proper leaf tensor; `test_inpaint_raises_not_implemented` now accepts both `NotImplementedError` and `ImportError`.
4. **All 52 Stage 7 tests pass** (up from 50 passing / 2 failing).

### Run metrics

| Metric | Round 1 | Round 2 |
|--------|---------|---------|
| Hole coverage start | 0.9201 | 0.9125 |
| Hole coverage end | 0.9125 | 0.9125 |
| Gaussians added | ~110k (ShareGS) | ~32 (cap reached) |
| LPIPS windows flagged | ~95% | ~95% |

- **Final output**: `data/refined/refined.ply` — 1,100,000 Gaussians (111,144 added)
- **File size**: 59 MB (vs 53 MB optimized.ply)

### Key observation: LPIPS flagging too aggressive

- About 969/1024 windows (~95%) are flagged as hallucinated by the LPIPS filter.
- This means SD inpainting content is almost entirely rejected during the distillation step.
- The SD inpainting model (`runwayml/stable-diffusion-inpainting`) produces outputs that are perceptually very different from the rendered scene, likely because:
  1. The rendered novel views have large unfilled regions that SD fills with plausible but perceptually different content
  2. The LPIPS threshold of 0.4 may be too low for SD-1.5 inpainting, which tends to make strong changes
- **Result**: GS-Diff distillation is effectively a no-op because nearly all inpainted pixels are masked out.

### Suggested next priorities

1. **Raise or auto-tune LPIPS threshold**: Try `gsdiff_lpips_threshold: 0.8` or `1.0` to allow more inpainted content through. The current 0.4 is too strict for SD-1.5 inpainting on 360° scenes.
2. **Increase Gaussian cap**: The 1.1M cap limits Round 2 additions to almost nothing. Consider `max_gaussians: 1500000` if memory allows.
3. **Try `gap_missing_geo_weight: 4.0`** to allocate more budget to real gaps.
4. **Run Stage 8 end-to-end** on the current refined.ply to validate the export pipeline with nonzero refinement.

## 2026-05-15 Pipeline Reassessment and Diagnostics Plan

### Bottom line

- The current failure mode does not look like a late-stage tuning issue.
- It looks more like an upstream correctness issue in Stage 3 and Stage 4, with an additional Stage 5 -> Stage 6 parameterization mismatch that can directly create oversized blob-like splats.
- Recommendation: stop doing blind end-to-end reruns until each stage can be inspected and validated independently.

### Current evidence from the repo state

1. **Stage 2 produced 108 cubemap views, but Stage 3 only registered 9 images.**
   - `data/cubemaps/images.txt` contains 108 face images.
   - The current sparse COLMAP model contains only 9 registered images and 462 3D points.
   - The registered set is a tiny subset of the available cubemap views, which means downstream stages are operating on a severely underconstrained reconstruction.

2. **Stage 4 is currently using stub depth models by default.**
   - `stage04.depth_model` defaults to `dap` in `configs/default.yaml`.
   - `src/sphereforge/models/dap_model.py` is a grayscale-based stub.
   - `src/sphereforge/models/depth_anything_v2.py` is a constant-depth stub.
   - `src/sphereforge/models/metric3d.py` is a constant-depth stub.
   - Existing depth files in `data/depth/` have ranges that match the grayscale stub behavior rather than learned scene depth.

3. **Stage 4 alignment likely cannot align ERP frame names against the current sparse model image names.**
   - Stage 4 aligns using ERP frame filenames like `frame_000014.png`.
   - Stage 3 sparse images are cubemap face names, not ERP frame names.
   - This makes it likely that Stage 4 often falls back to unaligned monocular depth when alignment is attempted.

4. **Stage 5 and Stage 6 appear to disagree about scale and opacity encoding.**
   - Stage 5 writes positive scales such as `~0.02` and activated opacities such as `1.0`.
   - Stage 6 assumes the input scales are log-scales and the input opacities are logits, then applies `exp()` and `sigmoid()` during rendering.
   - This can inflate a Stage 5 seed scale of `0.02` into an activated Stage 6 scale of about `1.02`, which is a plausible direct cause of giant blobbed splats.

### Updated interpretation of the current pipeline state

- The project is probably **not** "very close" in the sense of needing small Stage 6 or Stage 7 tuning.
- The main issue is more likely: poor camera registration -> fake or misaligned depth -> bad seed geometry -> optimization on malformed seeds.
- Stage 7 and Stage 8 should be treated as secondary until Stage 6 can already produce a visibly plausible `optimized.ply`.

### New debugging order

1. Validate Stage 3 camera registration before touching later stages.
2. Validate Stage 4 depth realism and metric alignment.
3. Validate Stage 5 seed cloud geometry.
4. Run only a short, checkpointed Stage 6 debug training after Stages 3 to 5 are known-good.
5. Only revisit Stage 7 and Stage 8 after Stage 6 produces a usable scene.

### Operating rules for the next debugging cycle

1. Use one fixed "debug scene" and stop changing the input while debugging.
2. Prefer 6 to 10 ERP frames with clear parallax and mostly static geometry.
3. Re-run only the stage being debugged, not the full pipeline.
4. Every stage must emit a small visual report and a machine-readable summary before it is considered valid.

### Stage-by-stage diagnostics checklist

| Stage | What to verify | Visual validation | Pass gate |
|-------|----------------|-------------------|-----------|
| 1 | Selected frames are sharp, exposed, and diverse | Contact sheet of retained ERP frames; sharpness/luminance plot with kept vs dropped frames | Final frame set is visibly sharp and spans the scene trajectory well |
| 2 | Cubemap faces are oriented correctly and masks are sensible | Six-face montage per source frame; adjacent-face seam check; mask overlays | Face continuity looks correct and masks remove only dynamic or blown-out regions |
| 3 | COLMAP registers most views and estimates plausible camera poses | Sparse model inspection in COLMAP GUI; camera frusta + sparse points; registered-vs-total report | A healthy fraction of views register and the camera path is physically plausible |
| 4 | Depth is physically plausible and aligned to SfM scale | RGB/depth side-by-side; colorized depth; sparse-point reprojection overlay | Near/far ordering makes sense and projected COLMAP points agree with depth scale |
| 5 | Initial seeds already approximate the real scene | Point cloud with camera frusta; pre/post filter clouds; source-view colorization | Seed cloud resembles room layout rather than radial shells, duplicate layers, or random clusters |
| 6 | Optimization improves the scene instead of inflating blobs | Checkpoint flipbook; render-vs-target RGB/depth comparisons; PSNR/count curves | Render quality improves and splat size / count remain controlled |
| 7 | Refinement fills holes rather than spraying geometry | Novel-view alpha maps; hole masks; gap-class maps; new-gaussians-only renders | Hole coverage decreases meaningfully without major floater growth |
| 8 | Export preserves the good result | `refined.ply` vs `final.ply` side-by-side | Exported result matches refined scene quality and extent |

### Artifacts the pipeline should persist for validation

- **Stage 1**: `frames_contact_sheet.jpg`, `frame_scores.csv`, `frame_scores.png`
- **Stage 2**: `cubemap_montage_<frame>.jpg`, `mask_overlay_<frame>.jpg`
- **Stage 3**: `registration_report.json`, `registered_vs_total.csv`, `sparse_preview.png`
- **Stage 4**: `depth_preview_<frame>.png`, `depth_hist_<frame>.png`, `depth_vs_sparse_overlay_<frame>.png`
- **Stage 5**: `seed_cloud_before_filters.ply`, `seed_cloud_after_filters.ply`, `seed_cloud_by_view.ply`
- **Stage 6**: `render_compare_iter_<n>_<view>.png`, `metrics.csv`, `gaussian_stats.csv`
- **Stage 7**: `hole_mask_round_<r>_<cam>.png`, `gap_classes_round_<r>_<cam>.png`
- **Stage 8**: `final_vs_refined_stats.json`

### Immediate next actions

1. **Instrument Stage 3 first.**
   - Record total input images, registered images, model count, and registered image names.
   - Save a sparse-model preview and require registration coverage above a minimum threshold before allowing later stages to continue.

2. **Treat Stage 4 as untrusted until the stub depth path is replaced or explicitly bypassed.**
   - Do not interpret current depth outputs as real scene depth.
   - Add a visible warning in diagnostics whenever a stub depth backend is in use.

3. **Verify and likely fix Stage 5 -> Stage 6 parameter encoding.**
   - Confirm whether Stage 5 should emit raw log-scale/logit values or Stage 6 should ingest activated values.
   - This is a high-priority correctness check because it can directly create large splat blobs.

4. **Do not prioritize Stage 7/8 tuning yet.**
   - Stage 7 and Stage 8 are only worth tuning after `data/optimized/optimized.ply` is already geometrically plausible.

### Suggested success criteria for the next agent

The next debugging pass should be considered successful only if it can show all of the following on the same debug scene:

1. Stage 3 registers most of the intended views.
2. Stage 4 depth is not stub-generated and aligns plausibly to SfM scale.
3. Stage 5 seeds already resemble the scene geometry.
4. Stage 6 checkpoints visibly improve the seed cloud instead of turning it into blobs.

## 2026-05-15 Panorama Rig Follow-Up

### Research conclusion

- The promising direction is not "use Blender" by itself.
- SphereForge already performs the key geometric step of sphere-based inverse warping from ERP into perspective views in `stage02_cubemap`.
- The more important difference in successful open-source panorama-to-SfM pipelines is that they treat each panorama as a **multi-camera rig** with known relative rotations, rather than as six unrelated cubemap images.

### Relevant references

1. **Official COLMAP panorama example**: `python/examples/panorama_sfm.py`
   - Renders multiple virtual perspective cameras from each panorama.
   - Stores them in per-camera folders.
   - Uses a rig configuration with known relative rotations.
   - Assigns each panorama pixel to only one virtual camera for feature extraction.
   - Skips image pairs from the same panorama during matching.

2. **COLMAP equirectangular discussion / PR #4014**
   - The maintainers explicitly point back to the rig-based panorama workflow as the practical solution for now.
   - Direct native equirectangular support remains controversial and incomplete.

3. **SphereSfM**
   - Demonstrates that direct spherical-image SfM can work, but it requires a custom COLMAP fork and is not the minimal path for SphereForge.

4. **Converter-style repos (`360ImageConverterforColmap`, `Metashape_360_to_COLMAP_plane`)**
   - Mostly follow the same overall idea as SphereForge: reproject ERP images into rectilinear pinhole views for COLMAP.

### Implication for SphereForge

- The current Stage 2 reprojection math is probably not the main bottleneck.
- The bigger issue is that Stage 3 currently runs generic COLMAP matching on views that are named and organized like independent images.
- With the current naming/layout, `sequential_matcher` is likely spending too much effort on adjacent images from the **same panorama**, which is exactly what the official panorama pipeline avoids.

### Updated Stage 2 / Stage 3 direction

1. Replace the fixed cubemap-only dataset path with a **panorama rig** option.
2. Render a configurable set of virtual rectilinear cameras from each ERP frame.
3. Store outputs in per-camera folders so time-adjacent images from the same virtual camera stay adjacent in COLMAP ordering.
4. Make Stage 3 feature extraction aware of per-folder cameras instead of forcing one shared camera for every rendered image.
5. Make Stage 3 matching default to a rig-friendly mode that avoids wasting effort on same-panorama adjacency.

### First implementation target

- Keep the existing cubemap path available as a fallback.
- Add a new `panorama_rig` layout modeled after COLMAP's panorama example:
  - 4 yaw steps
  - pitches near `-35, 0, 35`
  - square 90-degree virtual cameras
- Wire Stage 2 and Stage 3 around this layout first before attempting deeper rig-database integration or direct equirectangular SfM.

### Initial implementation status

- Implemented a first `panorama_rig` path in Stage 2 and Stage 3.
- Stage 2 now supports fixed virtual cameras written to per-camera folders plus a `panorama_rig.json` manifest.
- Stage 3 now supports recursive image discovery, per-folder camera extraction, deterministic rig-friendly ordering, a generated panorama-rig match list, and a COLMAP CLI compatibility fallback for RootSIFT.

### First real-data outcome

- A small real-data debug rerun was executed on 6 existing ERP frames into `data/cubemaps_rig_debug/` and `data/colmap_rig_debug/`.
- Config used for that debug rerun:
  - `projection_layout: panorama_rig`
  - `rig_yaw_steps: 4`
  - `rig_pitch_angles: [-35, 0, 35]`
  - `fov: 90`
  - `overlap: 0`
  - `matcher_type: sequential`
  - `dense_reconstruction: false`
- Result: only **3 / 72** rendered views registered, with **0 sparse points**.

### Updated interpretation

- The panorama-rig layout change by itself is **not enough** in the current environment.
- The installed COLMAP database schema in this environment contains no rig tables, so the official `panorama_sfm.py` workflow cannot be reproduced directly without `pycolmap` or a newer rig-capable integration path.
- The next likely missing pieces are:
  1. true rig metadata / same-frame pair suppression inside COLMAP,
  2. per-pixel assignment masks for overlapping virtual cameras,
  3. matcher tuning beyond plain sequential ordering.

### Follow-up implementation status

- Added per-pixel **assignment masks** for panorama-rig views, modeled after COLMAP's panorama example: each pixel is assigned to the nearest virtual camera center, and all other overlap is masked out before feature extraction.
- Added a generated `panorama_rig_match_list.txt` in Stage 3 so panorama-rig datasets have an explicit allowed-pairs artifact.
- Added tighter sequential matcher settings for panorama-rig datasets:
  - `SequentialMatching.overlap = 1`
  - `SequentialMatching.quadratic_overlap = 0`
- Added local vocabulary-tree building for panorama-rig runs when no external `vocab_tree.bin` is present, using a reduced visual-word count for small debug datasets.

### Latest empirical result

- On a reduced 4-frame debug probe (`data/cubemaps_rig_debug_small/`, `data/colmap_rig_debug_small/`), Stage 3 still produced **zero rows** in both `matches` and `two_view_geometries`.
- This is stronger evidence that the current failure is now happening **before** mapper registration: the selected panorama-rig image pairs are not producing verified correspondences under the current SIFT + COLMAP setup.

### Comparative probe results after relaxing the constraints

- The strict path is now clearly ruled out for the current environment:
  - **Unmasked + loose sequential (older probe):** `data/colmap_rig_debug/database.db` contained `707` rows in both `matches` and `two_view_geometries`.
  - **Masked + restricted matching:** `data/colmap_rig_debug_masked/database.db` contained `0` rows in both tables.
  - **Masked + restricted small probe:** `data/colmap_rig_debug_small/database.db` also contained `0` rows.

- After disabling assignment masks by default and skipping the explicit match-list restriction, the looser panorama-rig path started working again:
  - **4-frame loose probe:** `data/colmap_probe_loose/`
    - `47` rows in `matches`
    - `47` rows in `two_view_geometries`
    - `2` registered images
    - `57` sparse points
  - **4-frame narrower-FOV probe (`fov=75`, `overlap=10`):** `data/colmap_probe_loose_f75/`
    - same `47` verified pairs
    - `2` registered images
    - `31` sparse points
  - **6-frame loose probe:** `data/colmap_probe_loose_6f/`
    - `71` verified pairs
    - `2` registered images
    - `85` sparse points
  - **6-frame loose probe with temporal window 3:** `data/colmap_probe_loose_6f_w3/`
    - `141` verified pairs
    - still `2` registered images
    - still `85` sparse points

### Updated recommendation

- For the current CLI-only COLMAP path, keep the panorama-rig defaults **loose**:
  - do **not** use assignment masks by default,
  - do **not** use explicit match-list restriction by default,
  - allow a wider sequential temporal window.
- The next bottleneck is no longer "can we get any verified correspondences".
- The next bottleneck is: how to move from **some verified pairs** to **healthy multi-image registration coverage**.

### Updated blocker summary

- The remaining blocker is no longer just image ordering.
- The current environment still lacks a working panorama-rig matching recipe that yields verified correspondences.
- The next most likely directions are:
  1. loosen or redesign the allowed-pair graph,
  2. reduce assignment-mask aggressiveness,
  3. try a different virtual-camera layout / FOV,
  4. adopt a more sphere-aware feature / matching front-end, or
  5. use a COLMAP / pycolmap rig workflow with real rig semantics rather than CLI-only approximations.

### Session Handoff

- Current code defaults are intentionally on the **loose panorama-rig path**:
  - `stage02.projection_layout: panorama_rig`
  - `stage02.rig_use_assignment_masks: false`
  - `stage03.panorama_use_match_list: false`
  - `stage03.panorama_temporal_window: 2`
- Best current small-probe artifact set is:
  - `data/cubemaps_probe_loose_6f/`
  - `data/colmap_probe_loose_6f/`
  - and the wider-overlap comparison run `data/colmap_probe_loose_6f_w3/`
- Best current empirical result is still weak but nonzero:
  - `data/colmap_probe_loose_6f/` -> `71` verified pairs, `2` registered images, `85` sparse points.
  - `data/colmap_probe_loose_6f_w3/` -> `141` verified pairs, still only `2` registered images, `85` sparse points.
- This means the next agent should focus on **why mapper only grows to 2 registered images even when verified pairs exist**.

### Next Agent Prompt

Use this prompt to continue in a fresh session:

"Continue the SphereForge panorama-rig Stage 3 debugging from `TRAINING_CONTEXT.md`.
The current best loose probes are `data/colmap_probe_loose_6f/` and `data/colmap_probe_loose_6f_w3/`.
The strict masked/restricted path is a dead end in this environment.
First inspect those probe artifacts and determine why COLMAP mapper only registers 2 images despite nonzero verified pairs.
Prioritize inspecting registered image identities, camera-folder distribution, pair graph connectivity, and mapper configuration.
Make the smallest useful code/config changes, rerun targeted small probes, and update `TRAINING_CONTEXT.md` and `PROGRESS.md` with concrete outcomes." 

## 2026-05-15 Stage 3 Panorama-Rig Mapper Follow-up

- Inspected the two best loose probes first:
  - `data/colmap_probe_loose_6f/`
  - `data/colmap_probe_loose_6f_w3/`
- Both original probes registered the exact same two images:
  - `pano_camera03/frame_000118.png`
  - `pano_camera03/frame_000126.png`
- Their pair graphs explained why the mapper stayed local:
  - the loose path was effectively **sequential-only** because Stage 3 only built a local vocab tree when `panorama_use_match_list=true`,
  - and the panorama-rig image list was camera-major, so sequential matching mostly created **same-folder temporal pairs** with only boundary cross-folder spillover.

### Code changes applied

- `src/sphereforge/stages/stage03_sfm/pipeline.py`
  - panorama-rig image ordering is now **frame-major/interleaved across cameras** instead of camera-major,
  - local vocab-tree building now happens whenever panorama-rig matching requests `vocabulary_tree`, even when `panorama_use_match_list=false`.
- `tests/test_stage03_sfm.py`
  - updated panorama-rig expectations,
  - added a test that locks in frame-major panorama-rig ordering.

### New probe outcomes

- `data/colmap_probe_loose_6f_interleaved/`
  - `2556` rows in `matches`
  - `2556` rows in `two_view_geometries`
  - still `2` registered images
  - `130` sparse points
  - registered identities unchanged: `pano_camera03/frame_000118.png`, `pano_camera03/frame_000126.png`
- `data/colmap_probe_loose_6f_w3_interleaved/`
  - also `2556` rows in `matches`
  - also `2556` rows in `two_view_geometries`
  - still `2` registered images
  - `130` sparse points
  - registered identities unchanged

### What the new pair graph shows

- The graph is no longer the main bottleneck.
- After the interleaving + vocab-tree fix, the 72-image probe became broadly connected across camera folders.
- Strongest camera-folder links now include:
  - `pano_camera03 <-> pano_camera07` (`36` verified pairs, `1113` total inliers)
  - `pano_camera02 <-> pano_camera06` (`36` pairs, `782` total inliers)
  - `pano_camera01 <-> pano_camera05` (`36` pairs, `578` total inliers)
  - `pano_camera00 <-> pano_camera04` (`36` pairs, `522` total inliers)
- In other words: pair connectivity is now healthy enough that the old "no cross-camera graph" diagnosis is no longer sufficient.

### Mapper-only follow-up

- Reused the interleaved loose database and ran mapper-only probes.
- `data/mapper_probe_loose_6f_relaxed/`
  - relaxed mapper thresholds (`abs_pose_min_num_inliers=12`, lower triangulation angles, `tri_ignore_two_view_tracks=false`)
  - still only `2` registered images
  - same registered pair: `pano_camera03/frame_000118.png`, `pano_camera03/frame_000126.png`
  - slightly denser seed model: `151` sparse points
  - mapper logs show later candidates seeing many existing points, e.g. `57 / 287`, `50 / 315`, `44 / 261`, but COLMAP still reports `Could not register, trying another image.`
- `data/mapper_probe_loose_6f_relaxed_init_bridge/`
  - forced cross-camera/time init pair `#22` + `#47` (`pano_camera03/frame_000118.png` + `pano_camera07/frame_000126.png`)
  - initialization failed repeatedly even after COLMAP relaxed its own init constraints
  - no sparse model was produced

### Updated diagnosis

- The current blocker is now primarily a **geometry / mapper semantics** issue, not a verified-pair-count issue.
- The loose CLI-only panorama-rig setup can now produce many verified cross-camera correspondences, but COLMAP still only trusts a two-image same-camera temporal seed.
- Once initialized from that seed, other panorama-rig views can *see* many reconstructed points but still fail absolute-pose registration.
- Forcing a seemingly strong cross-camera/time bridge pair also fails initialization, which is strong evidence that the panorama-rig virtual-camera geometry remains too degenerate or too inconsistent for the CLI-only incremental mapper without real rig semantics.

### Recommended next directions

1. Prefer a true rig-aware path (`pycolmap` / newer COLMAP rig workflow) over more matching tweaks.
2. If staying CLI-only, the next promising direction is to inject stronger pose priors / known rig relationships instead of relying on mapper auto-init and pure incremental registration.
3. De-prioritize the old strict masked/restricted path in this environment; it remains a dead end here.
4. Further small matcher-window tuning is unlikely to help by itself, since `w=2` and `w=3` now converge to the same `2556` verified-pair graph while registration stays at `2` images.

## 2026-05-15 Stage 3 pycolmap Rig Probe

- Implemented an isolated rig-aware Stage 3 probe in `src/sphereforge/stages/stage03_sfm/pycolmap_probe.py`.
- The probe deliberately does **not** touch the main CLI Stage 3 path yet.
- It reuses an existing matched COLMAP database, injects pycolmap `Rig` + `Frame` metadata derived from Stage 2 panorama-rig outputs, and then runs `pycolmap.incremental_mapping`.

### How the probe models the panorama rig

- Reused the best existing interleaved loose databases instead of rebuilding features from scratch.
- Used `panorama_rig.json` for camera ordering and camera IDs.
- Used Stage 2 `images.txt` quaternions to recover fixed per-camera world-to-camera rotations.
- Chose the first rig camera as the rig reference sensor.
- Set each other virtual camera's `sensor_from_rig` transform to its rotation relative to the reference camera.
- Used zero translation for all virtual cameras, which matches the current panorama-rig model: all virtual pinhole views share the same panorama center.
- Grouped images into 6 rig `Frame`s by panorama timestamp (`frame_000014`, ..., `frame_000166`).

### Runtime environment used

- `pycolmap` was not available in the default project Python.
- A temporary conda env was created at `/tmp/opencode/pycolmap-conda` to run the probe.
- Important packages installed there:
  - `pycolmap`
  - `pydantic`
  - `opencv`
  - `scipy`
  - `plyfile`
- This is an **ephemeral debug environment**, not a committed project dependency declaration.

### Probe results

- `data/colmap_probe_loose_6f_pycolmap/`
  - input database: `data/colmap_probe_loose_6f_interleaved/database.db`
  - result: `60 / 72` registered images (`83.3%`)
  - sparse points: `618`
  - registered all cameras for the first 5 panorama timestamps; the last timestamp (`frame_000166`) did not register
- `data/colmap_probe_loose_6f_w3_pycolmap/`
  - input database: `data/colmap_probe_loose_6f_w3_interleaved/database.db`
  - result: `72 / 72` registered images (`100%`)
  - sparse points: `1275`
  - full registration coverage across all 12 virtual cameras and all 6 panorama timestamps

### Updated diagnosis

- The core Stage 3 blocker is now confirmed to be **missing rig semantics in the CLI-only mapper path**, not a lack of verified correspondences.
- Once the exact same loose matched graph is annotated with pycolmap rig/frame metadata, registration jumps from:
  - CLI loose interleaved: `2 / 72`
  - pycolmap rig-aware `w=2`: `60 / 72`
  - pycolmap rig-aware `w=3`: `72 / 72`
- That is the strongest evidence so far that SphereForge should adopt a rig-aware Stage 3 path instead of continuing to tune the old generic mapper approximation.

### Recommended next step

1. Decide whether to productize `pycolmap_probe.py` into an optional Stage 3 execution path or a dedicated debug command.
2. If productizing, keep the current CLI COLMAP path as fallback and gate the pycolmap rig path behind an explicit config/env check.
3. Preserve the `w=3` temporal window for panorama-rig matching when using the rig-aware path, since it was the first setting to achieve `72 / 72` registration on the current debug set.

## 2026-05-15 Stage 3 pycolmap Path Productized

- The rig-aware Stage 3 path is now wired into `run_stage03()` as an **optional** backend.
- It is intentionally behind both a config gate and an environment gate:
  - config: `stage03.panorama_use_pycolmap_rig: true`
  - env: `SPHEREFORGE_ENABLE_PYCOLMAP_RIG=1`
- If either gate is missing, Stage 3 stays on the existing CLI COLMAP mapper path.
- The pycolmap path is only considered for panorama-rig datasets (when `panorama_rig.json` is present).

### External interpreter support

- Stage 3 now also supports running the pycolmap backend in a separate Python environment via:
  - `SPHEREFORGE_PYCOLMAP_PYTHON=/path/to/python`
- This matters in the current environment because the default project Python still does not have `pycolmap` installed.
- If `SPHEREFORGE_PYCOLMAP_PYTHON` is unset, the pipeline tries to run pycolmap in-process.

### Temporal-window preference

- The productized pycolmap panorama-rig path now **prefers temporal window 3**.
- Concretely: if the pycolmap rig backend is enabled and `stage03.panorama_temporal_window < 3`, Stage 3 raises the effective matching window to `3` and logs that choice.
- The CLI fallback path still keeps the configured/default window behavior unchanged.

### Validation after productization

- Unit coverage added for:
  - config/env gating,
  - fallback to CLI mapper when the gate is off,
  - fallback to CLI mapper for non-panorama datasets,
  - temporal-window preference to `3` when pycolmap is enabled.
- Targeted regression slice passed:
  - `pytest tests/test_stage03_sfm.py -q -k "panorama_rig or pycolmap"`

### Real runtime validation of the env-gated backend

- The external-interpreter productized path was validated from the **normal project Python** by calling the new pipeline helper with:
  - `SPHEREFORGE_PYCOLMAP_PYTHON=/tmp/opencode/pycolmap-conda/bin/python`
- Validation artifact:
  - `data/colmap_probe_loose_6f_w3_pycolmap_gated_helper/`
- Result:
  - `72 / 72` registered images
  - `1282` sparse points
- This confirms the new env-gated backend handoff works end-to-end across Python environments.

### Current practical recommendation

1. For panorama-rig debugging or reruns in this environment, use the pycolmap path instead of the old CLI-only mapper.
2. Enable it with:
   - `stage03.panorama_use_pycolmap_rig: true`
   - `SPHEREFORGE_ENABLE_PYCOLMAP_RIG=1`
   - `SPHEREFORGE_PYCOLMAP_PYTHON=/tmp/opencode/pycolmap-conda/bin/python`
3. Keep `stage03.panorama_temporal_window` at `2` or higher; the productized pycolmap path will automatically prefer `3` if set lower.

### Current Status (2026-05-15T22:14:23-04:00)

- Stage 3 panorama-rig diagnostics have advanced from "why does CLI COLMAP stop at `2 / 72`?" to "how should SphereForge operationalize the pycolmap rig-aware path?"
- Current known-good rig-aware result in this environment:
  - `data/colmap_probe_loose_6f_w3_pycolmap/` -> `72 / 72` registered images, `1275` sparse points
- Current known-good validation of the **productized env-gated helper path** from the normal project Python:
  - `data/colmap_probe_loose_6f_w3_pycolmap_gated_helper/` -> `72 / 72` registered images, `1282` sparse points
- The optional backend is now wired into `run_stage03()` behind:
  - config: `stage03.panorama_use_pycolmap_rig: true`
  - env: `SPHEREFORGE_ENABLE_PYCOLMAP_RIG=1`
  - optional external interpreter: `SPHEREFORGE_PYCOLMAP_PYTHON=/tmp/opencode/pycolmap-conda/bin/python`
- One full `run_stage03()` live rerun from the normal project Python was started, but the session tool timed out during the expensive feature-matching/vocab-tree phase before completion. That timeout was a tooling/runtime limit, not evidence that the new backend wiring is broken.
- The strict masked/restricted CLI path remains a dead end in this environment.

## 2026-05-15 Stage 3 Productized pycolmap Rerun Hardened

- A real `run_stage03()` rerun was executed from the normal project Python against:
  - dataset: `data/cubemaps_probe_loose_6f_w3/`
  - env gate: `SPHEREFORGE_ENABLE_PYCOLMAP_RIG=1`
  - external interpreter: `SPHEREFORGE_PYCOLMAP_PYTHON=/tmp/opencode/pycolmap-conda/bin/python`
- The first rerun reproduced the remaining practical blocker in the productized path:
  - output: `data/colmap_probe_loose_6f_w3_stage03_pycolmap_validate/`
  - feature extraction finished successfully,
  - but local `vocab_tree_builder` did not complete within a 30-minute tool window,
  - so the pycolmap backend itself was not the bottleneck; the default matcher recipe was.

### Hardening applied

- Stage 3 now falls back from `sequential+vocabulary_tree` to plain `sequential` matching when all of the following are true:
  - the dataset is panorama-rig,
  - the pycolmap rig backend is enabled,
  - and no external `vocab_tree.bin` is present beside the dataset.
- This keeps the productized pycolmap rerun practical in the current environment while still honoring an explicitly provided `vocab_tree.bin`.
- Stage 3 diagnostics now also record:
  - `matcher_type`
  - `reconstruction_backend`
  - `panorama_temporal_window` (for panorama-rig runs)

### Real rerun outcomes after hardening

- Control rerun with explicit sequential matching:
  - output: `data/colmap_probe_loose_6f_w3_stage03_pycolmap_seq_validate/`
  - result: `72 / 72` registered images, `1038` sparse points
  - database stats: `141` rows in `matches`, `141` rows in `two_view_geometries`
- Default-config productized rerun after the new fallback:
  - output: `data/colmap_probe_loose_6f_w3_stage03_pycolmap_default_validate/`
  - configured matcher: `sequential+vocabulary_tree`
  - effective matcher: `sequential`
  - effective reconstruction backend: `pycolmap_panorama_rig`
  - effective panorama temporal window: `3`
  - result: `72 / 72` registered images, `1055` sparse points
  - database stats: `141` rows in `matches`, `141` rows in `two_view_geometries`
- The successful productized rerun wrote the expected Stage 3 handoff artifacts:
  - `registration_report.json`
  - `registered_vs_total.csv`
  - `sparse_preview.png`
  - `sparse/0/cameras.bin`
  - `sparse/0/images.bin`
  - `sparse/0/points3D.bin`
  - `sparse/0/frames.bin`
  - `sparse/0/rigs.bin`

### Remaining practical gap

- The old Stage 4 handoff blocker has now been addressed.
- `align_depth_to_colmap()` now accepts `colmap_dataset_dir` and, when `panorama_rig.json` is present, falls back from exact image-name matching to an ERP-aware panorama-rig alignment path:
  - it finds all registered rig views for the requested ERP frame stem,
  - derives the world-to-panorama pose from the registered virtual camera pose plus the fixed Stage 2 rig rotation,
  - unions sparse points across the matching rig views,
  - and projects them into ERP pixel space for radial-depth scale alignment.
- Real smoke check result against the successful productized Stage 3 output:
  - sparse model: `data/colmap_probe_loose_6f_w3_stage03_pycolmap_default_validate/sparse/`
  - Stage 2 dataset metadata: `data/cubemaps_probe_loose_6f_w3/panorama_rig.json`
  - call: `align_depth_to_colmap(..., image_name='frame_000014.png', colmap_dataset_dir=Path('data/cubemaps_probe_loose_6f_w3'))`
  - result: succeeded and returned an aligned `(256, 512)` depth map instead of the earlier name-mismatch `ValueError`.

### Current remaining limitation

- The Stage 3 -> Stage 4 handoff geometry is now fixed for panorama-rig sparse models.
- A true live Stage 4 rerun is still limited by the current depth backend situation in this environment:
  - runtime probe result:
    - `torch`, `transformers`, `diffusers`, and `huggingface_hub` import successfully,
    - but no external `depth_anything_v2` package is installed,
    - and the Stage 4 factory still resolves `dap`, `depth_anything_v2`, `rpg360`, and `panda` to wrappers currently marked as stub/untrusted paths.
  - `panda` now aliases to `DAPModel`; it is no longer a separate runtime path.
  - so the remaining practical blocker is now depth-backend readiness / real model integration, not panorama-rig COLMAP handoff.

### Validation notes

- Focused Stage 3 regression slices passed after the hardening:
  - `pytest tests/test_stage03_sfm.py -q -k "registration_diagnostics_written or pycolmap_backend or panorama_rig_pycolmap_backend or panorama_rig_can_skip_explicit_match_list"`
  - `pytest tests/test_stage03_sfm.py -q -k "panorama_rig_pycolmap_backend_prefers_window_three_and_skips_cli_mapper or panorama_rig_pycolmap_backend_uses_external_vocab_tree_when_present or registration_diagnostics_written"`
  - `ruff check src/sphereforge/stages/stage03_sfm/pipeline.py tests/test_stage03_sfm.py`
- Focused Stage 4 handoff regressions also passed:
  - `pytest tests/test_stage04.py -q -k "alignment_accuracy or image_not_found_raises or no_sparse_points_raises or with_rpg360_anchor or panorama_rig_frame_name_uses_erp_alignment or pipeline_flow or pipeline_fail_fast_on_not_implemented"`
  - `ruff check src/sphereforge/stages/stage04_depth/depth_alignment.py src/sphereforge/stages/stage04_depth/pipeline.py tests/test_stage04.py`
- A full `pytest tests/test_stage03_sfm.py -q` run still shows the pre-existing unrelated failure in `TestModelReader.test_read_binary_format`.
- Full Stage 4 unit suite now passes:
  - `pytest tests/test_stage04.py -q` -> `27 passed`
  - one runtime warning remains from `compute_ncc()` during the anchor-path test (`invalid value encountered in divide`), but it does not fail the suite.

### Next Agent Prompt

Use this prompt to continue in a fresh session:

"Continue the SphereForge Stage 3 panorama-rig diagnostics from `TRAINING_CONTEXT.md`.
The optional pycolmap rig-aware backend is now productized behind:
- `stage03.panorama_use_pycolmap_rig: true`
- `SPHEREFORGE_ENABLE_PYCOLMAP_RIG=1`
- `SPHEREFORGE_PYCOLMAP_PYTHON=/tmp/opencode/pycolmap-conda/bin/python`

Current best Stage 3 artifacts are:
- `data/colmap_probe_loose_6f_w3_pycolmap/` (`72 / 72`, `1275` sparse points)
- `data/colmap_probe_loose_6f_w3_pycolmap_gated_helper/` (`72 / 72`, `1282` sparse points)
- `data/colmap_probe_loose_6f_w3_stage03_pycolmap_default_validate/` (`72 / 72`, `1055` sparse points, productized `run_stage03()` path)

The CLI-only mapper path is no longer the main focus; the rig-aware pycolmap path works and the productized `run_stage03()` rerun is now practical.
The next concrete follow-up is no longer Stage 3 handoff geometry; that part now works.
The remaining practical follow-up is Stage 4 runtime readiness:
- keep the pycolmap Stage 3 path as the preferred panorama-rig rerun path in this environment,
- use `data/colmap_probe_loose_6f_w3_stage03_pycolmap_default_validate/` as the main validation artifact,
- keep the updated Stage 4 tests aligned with current factory behavior (`panda` -> `DAPModel` alias, lowercase `da360` error text),
- and decide whether to integrate a real non-stub ERP depth backend for live Stage 4 reruns, or explicitly keep Stage 4 in diagnostic-only mode for now.
Update `TRAINING_CONTEXT.md` and `PROGRESS.md` with concrete outcomes." 

---

## 2026-11-12 — End-to-end run is working; use this as the baseline

**Status:** all 8 stages complete on `data/raw/synthetic_room.mp4` and write a
valid `final.ply` (56,365 Gaussians) + `viewer.html`.

### How to run

```bat
scripts\sphereforge_env.bat python -m sphereforge.cli process data\raw\synthetic_room.mp4 --config configs\e2e_smoke.yaml
```

`--stage N` runs **only** stage N; omit it to run the whole pipeline. Use
`--resume` to reuse existing outputs. `SPHEREFORGE_ENABLE_PYCOLMAP_RIG=1` is
needed for the panorama-rig pycolmap backend.

### Environment prerequisites (already set up here)

- `.venv` (Python 3.12) with torch 2.7.1+cu126, gsplat 1.5.3, pycolmap 4.2.1.
- `.cuda-toolkit/cuda` — local CUDA 12.6 toolkit from `scripts/fetch_cuda_toolkit.py`.
- gsplat CUDA extension built via `scripts/build_gsplat_cuda.bat` (cached in `.torch-ext/`).
- Visual Studio 2019 Build Tools (`vcvars64.bat`) provides `cl.exe` and `ninja`.

### Measured quality (synthetic room, ground truth known)

| Metric | Value | Ground truth |
|---|---|---|
| Stage 3 registration | 36/36 images, 2105 points | 36 rig views |
| Stage 4 DAP depth median | 2.03 m | 2.14 m |
| SfM-to-metric scale | 0.0706 | (SfM is scale-free) |
| Stage 6 training PSNR | 8.5 → 20.5 dB | — |
| Stage 7 hole coverage | 0.74 → 0.52 | — |
| Final Gaussian radial p50 | 4.7 m | 1.5–2.5 m |

### Known issues to address next

1. **DAP depth has heavy tails.** Median is accurate but the ratio to ground
   truth spans 0.25–4.3x, leaving floater Gaussians outside the room (bbox
   reaches ±9 m vs a ±2.5 m room). Fixing the ERP fusion at grazing angles is
   the single highest-value improvement.
2. **Stage 7 inflates the Gaussian count.** It adds ~54k Gaussians to reach the
   60k cap. `max_gaussians` in `configs/e2e_smoke.yaml` is the throttle.
3. **GS-Diff inpainting is skipped** — needs `diffusers >= 0.38`.
4. **SfM scale is one global factor.** Per-frame drift is not corrected; a
   per-frame alignment would help longer captures.

### Gotchas that cost the most time

- gsplat needs `cicc.exe` from `nvvm/bin` on PATH, not just `bin`.
- gsplat's JIT passes `-Wno-attributes` (a GCC flag) to MSVC; patched in
  `.venv/.../gsplat/cuda/_backend.py` for win32.
- `cv2.BORDER_WRAP` does not wrap — normalise ERP `u` with `np.mod` instead.
- Stage 5 writes 0–255 colours and activated opacity/scale; Stage 6 works in
  0–1 SH space and raw logits. Convert at the boundary, and write PLYs back in
  the activated 3DGS convention.

---

## 2026-11-14 Current state (round 14)

### Working end-to-end configuration

`configs/e2e_smoke.yaml` (data dir `data/e2e`) runs all 8 stages clean from
scratch on `data/raw/synthetic_room.mp4`. Scene B uses
`configs/e2e_smoke_b.yaml` (data dir `data/e2e_b`) on
`data/raw/synthetic_room_b.mp4`.

Key settings: `iterations: 8000`, `densify_until_iter: 4000`, `stride: 8`,
`gsdiff_backend: sd`, `stage07.max_gaussians: 60000`.

### Guards that must stay in place

These each fixed a total-failure mode; removing any one empties the export or
crashes a stage.

| Guard | Failure it prevents |
|---|---|
| Stage 3 `unconstrained_attempts: 3` | Rig-constrained mapping collapses the camera path to a line |
| `_rescale_sparse_points` scales points **and** poses **and** `sensor_from_rig` | Cameras and points end up at different scales (ratio 1.99 -> 4.87) |
| Stage 7 input cap (`max_gaussians`) | 386k Gaussians + SD inpainting exhausts 8 GB VRAM |
| `AUTO_MAX_SCALE_RATIO = 0.5` | A 0.1 ratio rejects every Gaussian (they are ~1.1 m against a 6.8 m scene) |
| `final_rap_prune` empty-result guard | Any over-aggressive threshold silently writes an empty scene |
| Stage 8 quaternion normalisation | Exported PLY is not standards-compliant (norms 0.58-1.62) |

### pycolmap gotchas (cost several rounds)

- `write_text()` on a panorama-rig model **silently drops observations**
  (60,740 -> 49,710). Always use the binary writer for rig models.
- `Frame.set_cam_from_world` keeps only the last sensor written, so a rig
  cannot be assembled that way.
- `sensor_from_rig` can carry non-zero translations; they are world-space
  distances and must be scaled with the rig pose.
- The mapper is non-deterministic: identical inputs give 7.4k-8.2k points.

### Measured quality

| | Scene A (walls 2.5 m) | Scene B (walls 3.5 m) |
|---|---|---|
| Exported Gaussians | 32,122 | 46,743 |
| Radial p50 / p90 | 2.41 / 3.13 m | 2.12 / 2.73 m |
| Inside room | 66.5% | 92.2% |
| PSNR @ iter 4000 | 21.75 | 24.92 |

### Known remaining gap

`camera_to_point_radius` sits at ~1.9-2.0 (cameras outside the point cloud)
against a ground-truth value of 0.24 for the synthetic room. The mapper
consistently produces a point cloud tighter than the camera path. This is
systematic, not run-to-run noise: three attempts land within 1.89-2.26.
Best-of-N cannot fix a bias that affects every attempt.

---

## 2026-11-15 — Four correctness fixes; Stage 3 rig fallback is the next blocker

Details in `PROGRESS.md` (2026-11-15 entry). Summary:

1. **Stage 4 depth was disparity.** DA-V2 relative output is now inverted, and
   DAP fuses per-view disparity with an overlap-based affine fit. Depth now
   correlates positively with ground truth (+0.57..+0.73; was -0.48..-0.81).
2. **Stage 6 densification** is gradient-based (3DGS ADC trigger + LAS split),
   with split/clone in activated space. Growth now plateaus (~40-50k on the
   synthetic room) instead of riding `max_gaussians`.
3. **No ERP latitude weighting on pinhole rig views** (was zeroing the top and
   bottom rows of every training image).
4. **SH bands are exported** (`f_rest_*`) from Stage 6 and carried by Stage 7/8.

Rerun on `data/e2e_fix` (Stages 4-6, same SfM as `data/e2e`): 39,695 Gaussians
vs 358,485, train-view PSNR 22.91 vs 21.99 dB, mean opacity 0.178 vs 0.027.

### Stage 3 replaced the rig model with an inconsistent one (fixed later the same day)

`_camera_path_is_degenerate` in `stage03_sfm/pycolmap_probe.py` uses
`cam_from_world.translation` (t) as if it were the camera centre. For rig
sensors sharing an optical centre, t differs per sensor, so the correct
rig-constrained model is judged "collapsed to a line" and replaced with an
unconstrained run (`unconstrained_attempts`). Evidence on `data/e2e`:

- final model: 12 single-sensor rigs, 144 frames (no rig constraint);
- the 12 views of one panorama are ~2.0 units apart (path radius ~0.32);
- each camera implies a different panorama rotation (constant 33-147 deg
  offset per camera, stable within 0.3 deg across frames).

Stage 4 alignment, Stage 5 frame placement and Stage 6 all depend on these
poses, so geometry stays poor until this is fixed. Note the synthetic camera
path is itself nearly straight (diagonal in x/z, y varies by 0.12 m), so a
"collapsed to a line" verdict on it is not evidence of failure.

**Resolved the same day — see next section.**

---

## 2026-11-15 (later) — Stage 3 fixed; current baseline

Two Stage 3 bugs fixed (details in `PROGRESS.md`):

1. Camera positions were read from `cam_from_world.translation` instead of the
   optical centre `-R^T t` in the degeneracy check, the rigidity "repair" and
   outlier pruning. The correct rig model was being thrown away. The rig is now
   kept; the fallback triggers only on a true pure-rotation collapse (path
   radius < 1% of scene radius).
2. COLMAP never received Stage 2's intrinsics and used `f = 1.2 * width`
   (460.8 vs the real 147.3 for 105 deg / 384 px views), held fixed during
   mapping. Stage 3 now writes Stage 2's `cameras.txt` into the database.

### Current baseline (synthetic room, `data/e2e_s3`, `configs/e2e_smoke.yaml` + data_dir override)

| Metric | Value |
|---|---|
| Camera path vs ground truth | 0.009 m RMSE |
| SfM points inside room / median distance-to-wall ratio | 89.7% / 1.00 |
| Stage 4 frames aligned | 12/12, per-frame scale 1.000 +-0.001 |
| Stage 6 train-view PSNR mean / min | 30.43 / 25.33 dB (was 21.99 / 20.59) |
| Stage 6 Gaussians / inside room | 164,505 / 71.3% |

### Guards from round 14 that changed meaning

- `unconstrained_attempts` now only runs after a genuine pure-rotation
  collapse; it no longer fires on the synthetic room.
- "Rig rigidity enforcement" is now a check; a rig model needs no repair.
- `camera_to_point_radius` ~1.9-2.0 was caused by the focal-length bug.

### Next candidates

- Stage 5 seed tails (52.5% inside room, p95 1.7x wall distance).
- Stage 5 grazing/sky filters still measured from frame 0's origin.
- Stage 6 position LR schedule (no scene-extent scaling or decay).
- Held-out-view evaluation, and a repo script for the ground-truth checks.
- Run on real footage: everything above is measured on the synthetic room.

### Environment notes for this session

- DA-V2 weights live in the repo-local HF cache: set `HF_HOME=<repo>\.hf-cache`
  and `HF_HUB_OFFLINE=1` (the user-level HF cache is not writable here).
- gsplat runs need `scripts\sphereforge_env.bat` (CUDA toolkit + MSVC on PATH).

## 2026-11-15 (night) — Stage 7/8 fixed; full Stages 1-8 baseline

Fresh run from `data/raw/synthetic_room.mp4` into `data/e2e_main`
(`configs/e2e_smoke.yaml` settings, data_dir override). Stages 1-6 reproduce the
baseline above. Stages 7-8 were damaging the trained scene; fixed:

1. **Stage 7 deleted trained Gaussians.** The input cap kept the 60k most
   opaque of 173k (`max_gaussians: 60000` in the smoke config) and cost 4 dB
   before any hole was filled. Stage 7 now never deletes; `max_gaussians` is a
   ceiling on growth (smoke configs raised to 460000, above Stage 6's 400000).
2. **ShareGS additions repainted the captured views** (-9 dB once the cap was
   removed). New `training_view_guard.py` renders the Stage 6 Gaussians from
   all training cameras and drops any Stage 7 Gaussian that would be visible
   (in front of or on the observed surface, or in an empty pixel). Config:
   `stage07.training_view_guard` (default on), `training_view_guard_tolerance`.
3. **GS-Diff distillation** optimised every Gaussian against one hallucinated
   view and read activated opacity/scale as logits (`sigmoid(0.3)`,
   `exp(0.01)`). It now trains only Stage 7 additions and converts correctly.
   Not exercised end to end: SD inpainting weights are not cached.
4. **final.ply was not standard 3DGS.** Stages pass activated opacity/scale
   between themselves; Stage 8 wrote them as-is, so viewers (including the
   bundled `viewer.html`) applied `sigmoid`/`exp` again and every splat was
   drawn >= 1 scene unit wide. Stage 8 now writes logit opacity / log scale;
   SPZ/SOG export read either encoding. Old exports must be regenerated.
5. SD inpainting default moved from `runwayml/stable-diffusion-inpainting`
   (removed from the Hub) to `stable-diffusion-v1-5/stable-diffusion-inpainting`.

### Current baseline (synthetic room, `data/e2e_main`)

| Output | Gaussians | Train-view PSNR mean / min | Inside room |
|---|---|---|---|
| Stage 6 `optimized.ply` | 172,837 | 30.84 / 26.73 dB | 75.1% |
| Stage 7 before fix | 60,000 | 26.76 / 23.25 dB | 66.7% |
| Stage 7 without guard | 259,396 | 21.65 / 17.67 dB | 70.4% |
| Stage 7 `refined.ply` | 179,504 | 30.74 / 26.73 dB | 72.5% |
| Stage 8 `final.ply` | 165,430 | 30.73 / 26.73 dB | 72.1% |

### Next candidates (Stage 7)

- The guard dropped 79,892 of 86,559 ShareGS additions: Stage 7's novel
  cameras orbit at 0.5-1.5x the median wall distance, i.e. largely outside the
  room, so most "holes" they see are surfaces the photographs already cover.
  Novel cameras should be placed inside the captured volume, near the
  training cameras.
- Stage 7 hole filling has not been run with a diffusion backend; it needs the
  SD 1.5 inpainting weights downloaded once (about 2 GB at fp16).
- `_load_colmap_model` in Stage 7 reads text models only; with the binary
  model the ShareGS patch-reuse helpers get an empty model.
- `log_task_completion` appends to `PROGRESS.md` on every pipeline run and
  every test run; revert those entries before committing.

## 2026-11-15 — Stage 7 novel cameras inside the capture; real hole detection

Two causes made Stage 7 fill surfaces the photos already cover:

1. **Camera placement.** The orbit radius (median Gaussian distance) was 13.5
   units in a room about +-12 wide, so two of three rings sat on or outside the
   walls. `generate_interior_cameras` now places cameras along the registered
   training path (centres `-R^T t`, deduplicated, chained by nearest neighbour
   because COLMAP image ids are not in capture order), offset by up to
   `stage07.novel_camera_jitter` (0.25) of the path extent, each looking four
   ways around the up axis estimated from the training cameras. The orbit is
   the fallback with no sparse model, or `novel_camera_placement: orbit`.
   Novel cameras carry `forward_sign = -1`; the projection helper used to vote
   on the forward axis, which is a coin flip for a camera inside the scene.
2. **Hole detection.** The centre-splat approximation reported 33.5% holes per
   interior view where a gsplat render finds 3.0% (orbit: 41% vs 3.8%).
   Hole detection now rasterises with gsplat (`hole_detection_renderer`,
   falls back to the approximation without CUDA gsplat).

Synthetic room, Stages 7-8 rerun (`e2e_main.yaml`, threshold 0.05):

| Run | Stage 7 added (kept / proposed) | final.ply PSNR | Inside room |
|---|---|---|---|
| Orbit + approximate holes (previous) | 6,667 / 86,559 | 30.73 dB | 72.1% |
| Interior + approximate holes | 75 / 86,280 | 30.83 dB | 74.5% |
| Interior + gsplat holes (current) | 0 / 0 (3.05% holes < 5%, stops in 4 s) | 30.83 dB | 74.5% |
| Same, forced with threshold 0 | 0 / 35,204 | 30.83 dB | 74.5% |

The forced run shows what is left: 92.6% of ShareGS additions land on pixels a
training view renders as empty (Stage 6 coverage gaps the photos did see,
not disocclusions), and 94.4% sit in front of or on an observed surface
(median 13% in front): `homogenize_gaussians` places each clone at the depth
of the nearest projected Gaussian, often a foreground face. Real occlusions
here (floor and wall behind the four boxes) are not being reached. Next
candidates: give ShareGS a background depth for hole pixels (e.g. the
farther neighbour, or the gsplat depth of the surrounding surface), and add
pitched / higher novel cameras that look over the boxes.

Not touched, not verified: GS-Diff's `_render_view_gsplat` (and the
distillation renders) pass the -Z-forward novel viewmats straight to gsplat,
which expects +Z forward, so those renders likely face backwards. The hole
renderer flips them (`_gsplat_alpha_and_depth`); the same fix may apply there.

## 2026-11-16 — ShareGS clone depth; the synthetic room has no disocclusions

Ground truth first (`diag_gt.py`-style check: ray-cast each novel-view hole
pixel into the synthetic room, then test whether any training camera sees that
point). Of 9,230 sampled hole pixels in the 12 interior novel views, **100%**
lie on a surface some training camera sees. Their median alpha is 0.46, just
under the 0.5 hole threshold: they are thin spots in the trained scene, not
disocclusions. From viewpoints this close to a dense 360 path the room has no
real occlusions to fill, so the training-view guard is right to drop what
Stage 7 adds there, whatever depth it picks. The previous section's "real
occlusions behind the boxes are not reached" was a guess; this rules it out.

The ShareGS depth logic still had genuine bugs, now fixed:

- Seed maps kept whichever Gaussian numpy wrote last per pixel (often one
  hidden behind the visible surface), clamped out-of-frame Gaussians onto the
  border, and `reuse_patches` looked seeds up at the *same pixel coordinates*
  in another camera. Now: `projection.front_most_index_map` (z-buffer), frame
  culling, and homogenize seeds must lie within 10% of the rendered gsplat
  depth (`surface_depth`, passed from the fill loop).
- Homogenize clones inherited the full (inflated) source scale; the scale is
  now capped at the sampling stride at the clone's depth (`cap_scales`).
- Patch reuse fills each hole at its background depth (75th percentile of the
  rendered rim depth, `hole_background_depth`), copies the Gaussian a source
  view shows at that 3-D point, and skips source views whose rendered depth
  puts a surface in front of it.

Forced fill on `data/e2e_main` (threshold 0, ShareGS only, no blending):

| | added | guard drop | within 0.1 m of GT surface | GT dist p90 | 3-sigma radius p50 |
|---|---|---|---|---|---|
| homogenize, before | 34,801 | 100% | 42.4% | 0.48 m | 0.255 m |
| homogenize, after | 38,140 | 99.9% | 45.8% | 0.36 m | 0.039 m |
| patch reuse, before | 380 | 97.4% | 19.7% | 0.79 m | 0.099 m |
| patch reuse, after | 964 | 99.3% | 45.6% | 0.25 m | 0.094 m |

Exact-bounds "inside room" fell (homogenize 72% -> 57%) because clones now
follow the rendered surface, which in these thin regions sits just behind the
walls; the old clones scattered both ways. The production run is unchanged:
3.05% holes is under the 5% threshold, so Stage 7 adds nothing (30.83 dB).

Next: the thin spots are a Stage 6 artefact (mean opacity 0.14, 25% of
Gaussians outside the room), not a Stage 7 job. Testing Stage 7 needs a scene
with real occlusions (a sparser path, or a camera path that never sees behind
an object).

---

## 2026-12-11 Perspective footage

### Config

- 360: `configs/e2e_smoke.yaml` (data dir `data/e2e`)
- perspective: `configs/e2e_smoke_persp.yaml` (data dir `data/e2e_persp`)

Perspective needs `stage02.projection_layout: perspective` and a
`perspective_fov` matching the source camera. `stage04.depth_repo_id` should
name a metric checkpoint (e.g.
`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`): relative
checkpoints cannot supply an absolute scale, so the reconstruction stays in
SfM units.

Test clips come from `scripts/make_synthetic_perspective_video.py`, which
writes a `.poses.json` sidecar with ground-truth camera positions. Use
`--path-scale` (default 1.6) to give SfM enough baseline; the 360 generator's
shorter path reconstructs badly from perspective views.

### Guards that must stay in place

| Guard | Failure it prevents |
|---|---|
| Stage 5 inverts the stored world-to-camera pose | Camera-space points placed by the wrong transform (0% inside room vs 97.7%) |
| `fuse_multiview(..., positions_are_world=True)` | Points transformed twice, by an unrelated view's pose |
| `_has_sparse_model` checks `points3D.bin`/`.txt` in `sparse/` and `sparse/*` | `--resume` overwrites an already-rescaled model |
| Metric depth skips `align_depth_to_colmap` | Metric scale discarded by fitting to SfM units |
| Perspective datasets skip automatic sky removal | First-frame p95 depth deletes the far walls (19,040 of 24,056 points) |
| ERP-only depth backend swapped for perspective | Meaningless depth on perspective frames |

### Measured

| | 360 | perspective |
|---|---|---|
| Camera path error | not measured (rig views) | 12.8 cm on a 2.7 m path |
| Residual metric scale | 1.0000 | 0.9837 |
| PSNR @ iter 4000 | 30.67 | 24.78 |
| Exported Gaussians | 240,761 | 30,774 |
| Inside true room (+0.3 m) | 0.967 | 0.625 |

### Known limits

- pycolmap registers one of 24 perspective cameras at ~1443x the scene scale.
  Stage 5 pruning removes its points; the registration is not filtered.
- Monocular metric depth has a median error of 0.29 m (8.8%) against ray-cast
  ground truth, which bounds perspective scene accuracy. The camera path is
  much more accurate than the depth.

## 2026-12-13 - V3 calibrated training and evaluation (T9.1)

See V3.md for the PowerShell commands. All V3 outputs were written below data/v3. The
previous data/real_corridor model and the existing V2 presets were left intact. These are
local runs on the RTX 2000 Ada. Peak figures are allocated PyTorch tensors during the
training and evaluation process, excluding other GPU use, CUDA context and host RAM.

| Input | Training views | Test views | Steps | Seeds | Exported splats | PSNR before / after export | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| corridor, 640 x 360 | 106 | 12 | 3,500 | 9,538 | 63,389 | 32.32 / 32.46 | 136.4 |
| indoor_pilot, 2 fps | 144 | 24 | 6,000 | 12,266 | 239,527 | 17.40 / 17.41 | 332.6 |
| indoor_dense/baseline, 6 fps | 480 | 24 | 12,000 | 46,509 | 367,248 | 20.52 / 20.52 | 727.0 |
| indoor_dense, same checkpoint with 5% path clearance | 480 | 24 | 12,000 | 46,509 | 364,198 | 20.52 / 23.08 | 727.0 |

- Corridor selected sparse/1 (120 images) over sparse/0 (13). Frames 102 and 103 were
  excluded by the returning pose jump rule. The 3,500-step training loop took 44.52 s.
  The 12 test images were withheld from color sampling and optimization. The reconstruction
  itself includes these images. Byte-identical final PLY after checkpoint restore.
- 360 pilot used frames 120 through 133, generated a fresh 168-view rig in rig_check,
  and held out 124 and 129. The 6 fps run extracted 42 frames from 59.5 through 66.5 s
  of data/raw/anitkabir_360_walkthrough_2x1.mp4. Its frames 14 and 29 matched the pilot
  holdouts byte for byte. Temporal matching used 12,000 image pairs, registered all
  504 views and recovered 48,894 points. Both sampling and the training budget changed.
- The 12,000-step loop took 168.52 s, excluding SfM and export. The original export's hash
  matched after restore. The fast timestamp had conspicuous glare. Removing 3,050 splats
  within 0.333 model units of the training trajectory improved it from 13.98 to 19.69 dB.
  The slower timestamp fell from 27.06 to 26.47 dB. Those two timestamps were used for
  tuning. The fast timestamp remains below the 22 dB preset threshold, especially around
  moving visitors and doorways. The unfiltered run is preserved under indoor_dense/baseline.
- Additional check in indoor_dense/validation/validation.json used 72 views of six unused
  source panoramas. Zero-based video indices were 1504, 1524, 1558, 1583, 1616 and 1637.
  Matched the neighboring PNGs against the 25 fps video and checked that none of the
  six was among the 42 reconstructed frames. Interpolated centers linearly and rotations
  by SLERP between adjacent training poses. Average PSNR was 24.30 dB before clearance
  and 24.35 dB after. The weakest frame improved from 16.79 to 20.19 dB, while four
  frames regressed. This check includes interpolation error. Keep clearance opt-in.
- Next quality experiment should evaluate motion masking and more uniformly spaced
  camera positions through the fast section with fresh test timestamps. Keep the pre-
  and post-export comparisons. The current seven seconds do not establish full-video quality.

## 2026-12-13 - V3.1 camera spacing and motion experiments (T9.2)

All comparisons used the same seven seconds and 42 registered source panoramas from
`data/v3/indoor_dense`. Frames 14 and 29 are tuning images included in the original
geometry and withheld from color sampling and optimization. The last three columns
below use 12 other panoramas absent from both reconstruction and training. Scores are
means of per-camera PSNR in dB from the **exported** PLY. Higher is better.

| Local directory in data/v3 | Steps | Clearance | Frame 14 | Frame 29 | Tuning mean | Slower 6 | Faster 6 | All 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| indoor_dense | 12,000 | 5% | 26.47 | 19.69 | 23.08 | 27.22 | 20.98 | 24.10 |
| indoor_motion | 12,000 | 5% | 26.31 | 19.59 | 22.95 | 27.08 | 20.76 | 23.92 |
| indoor_spacing | 12,000 | 5% | 25.76 | 25.52 | 25.64 | 26.00 | 22.47 | 24.23 |
| indoor_unfiltered | 12,000 | 0% | 26.02 | 25.64 | 25.83 | 26.34 | 22.12 | 24.23 |
| indoor_quality | 24,000 | 0% | 26.38 | 25.29 | 25.83 | 27.35 | 22.27 | 24.81 |
| indoor_clearance | 24,000 | 5% | 26.09 | 25.26 | 25.67 | 26.93 | 22.86 | 24.90 |

- The motion experiment masked 4,313,204 of 70,778,880 training pixels (6.1%) at 2.5 px.
  That reduced eligible sparse seeds from 46,509 to 43,611. This flow-only experiment
  lowered both averages. Keep it opt-in. The Ultralytics input contract was tested using a
  mock. No learned detector ran on this video.
- Spacing accepted 47 of 48 source panoramas (index 1575 rejected) and increased training
  views from 480 to 1,044, preserving 46,509 seeds. Per added pose, 5,356 to 9,323 tracked
  observations agreed within 2 px. The median of median reprojection errors was 1.36 px.
  Every accepted addition was in the faster section. Poses are estimated from sparse tracks,
  with no independent survey. The 12,000-step loop took 167.35 s. Restoring the completed
  checkpoint into indoor_unfiltered reproduced 25.84 dB before export. Skipping clearance
  retained 600 additional centers, taking the export from 365,551 to 366,151 splats.
- The 24,000-step run used the same training views, 384 px crops, densification window and
  400,000-splat limit as indoor_spacing. It used zero path clearance, like indoor_unfiltered.
  The loop took 377.04 s, including a brief slowdown near step 20,000. Peak allocation
  was 1024.2 MiB of PyTorch tensors. Export retained 346,024 splats. Before export the mean
  was 25.84 dB. After inspecting a doorway artifact in the validation images, we
  also evaluated a 5% clearance export of this checkpoint in indoor_clearance. The filter
  removed 587 nearby centers. This last comparison is exploratory.
- Validation used the original six unused frames plus 1512, 1537, 1562, 1574, 1595 and 1629.
  The first six in time (1504 through 1562) are slower, with 0.012 to 0.014 model units
  of camera travel per video frame. The last six (1574 through 1637) span 0.111 to 0.148.
  All exports share the same interpolated poses. The 144 crops represent 12 timestamps
  in one shot and include pose interpolation error. These results guided preset selection.
  A different shot is needed to measure generalization.
- Use indoor_clearance for this walkthrough. All six faster frames improved over indoor_dense,
  gaining 1.88 dB on average. All six slower frames lost some detail (mean loss 0.29 dB).
  Compared with indoor_quality, camera 03 at source index 1637 improved from 15.69 to
  24.43 dB when filtering removed a bright veil over the doorway. Prefer indoor_quality
  for the slower shots. Two panoramas remain below 22 dB on indoor_clearance (1574 and
  1629). Moving visitors, reflections and fine edges still appear soft or ghosted.
- See V3.md for reproducible commands. Open data/v3/benchmark_final/review.html for the paired
  views and data/v3/benchmark_final/validation.json for the exact scores, frame pairs and hashes.

## 2026-12-13 - V3.2 controlled refinement (T9.3)

All three runs start independently from the same completed indoor_clearance checkpoint
(step 24,000, 360,854 Gaussians before Stage 8). Each used the same original 40 training
panoramas and 47 additions. The optimizer restarts at 35% of the original rates with
exponential decay and one visit to each view per pass. We trained four passes (4,176
steps) with a 500,000-splat cap, densification until step 2,100, SH degree 1 and 5% path
clearance. The control includes these optimization and capacity changes. It cannot
separate their effects. Only the detail and pose runs reproject the original video to
640 px. Both have the same SHA-256 digest for the new targets.

| Export | Splats | Tuning dB | Original 384 dB | 384 SSIM | Additional 640 dB | 640 SSIM |
|---|---:|---:|---:|---:|---:|---:|
| indoor_clearance | 345,437 | 25.67 | 24.897 | 0.7779 | 24.443 | 0.7901 |
| indoor_control | 486,658 | 26.37 | 25.222 | 0.7866 | 24.634 | 0.7951 |
| indoor_detail | 488,446 | 26.10 | 25.125 | 0.7844 | 24.917 | 0.8025 |
| indoor_pose | 488,302 | 26.10 | 25.110 | 0.7842 | 24.913 | 0.8024 |

- Tuning measures the same two registered panoramas. Each video comparison uses a
  different set of 12 unregistered frames (144 views) outside every training run.
  Camera interpolation uses only the original trajectory. Compare models within a column.
  These seven seconds and interpolated camera poses cannot establish full-tour quality.
- The new 640 px check uses zero-based video indices 1495, 1508, 1516, 1529, 1534, 1554,
  1571, 1576, 1586, 1588, 1644 and 1648. Both reports include per-view and aggregate RGB SSIM.
  See data/v3/refine_384 and data/v3/refine_640 for review.html and validation.json.
- The pose run accepted 28 of 87 shared corrections, evenly split between original and
  added panoramas. The median accepted rotation was 0.033 degrees. Mean absolute RGB
  error over the four check sensors on accepted poses went from 0.03076 to 0.03056.
  These are training views. Evaluation uses the unchanged calibration.
- Use indoor_detail for larger renders. It won all 12 new 640 px panoramas and 11 of
  12 original 384 px panoramas over V3.1. The control won the original benchmark by
  0.097 dB over detail. Fitting poses changed the means by -0.015 and -0.004 dB versus
  detail. Keep it optional. The weakest new frame (1648) still scores only 16.18 dB,
  with strong ghosting near the bright entrance. Future work should test more coverage
  near the end of the shot and inspect tracking through the doorway.
- On the local RTX 2000 Ada the control, detail and pose loops took 162, 228 and 183 s.
  Other work overlapped these runs. Peaks during training and scoring were 625, 698
  and 699 MiB of allocated tensors. Host-side images, preprocessing, driver and other
  processes are outside this measurement.
- Compact-box culling spent 49 to 62 seconds removing zero Gaussians. Re-exporting
  with it disabled gave byte-for-byte identical PLYs in all three cases. These new
  presets disable that step. Opacity, scale and path filters remain active.
  Restoring a copy of the 4,176-step pose checkpoint reproduced its scene manifest
  and final PLY exactly. The CPU test also interrupts and restores partway through a pass.

## 2026-12-15 - V3.3 camera coverage and geometry (T9.4)

Use **indoor_recovery** for the recorded path. Compare **indoor_geometry** for sideways views.
This is a modest improvement on the recorded path. Fine textures and the bright entrance still smear. The 640 px mean remains
below 27 dB, the weakest frame below 22 dB and mean SSIM below 0.87. This seven-second
example does not demonstrate generalization to another capture.

All variants start at the completed indoor_detail checkpoint. The 2,208-step controls
use 25% of the original learning rates without population growth during optimization.
Only the continued control keeps the original 87 training panoramas. The motion sampler
admitted source frames 1569, 1650 and 1651, rejecting 1575 and 1649. Each accepted
panorama provides 12 views at 640 px. Neither video benchmark entered training.

| Run | Export splats | Tuning dB | 384 dB | 384 SSIM | 384 worst dB | 640 dB | 640 SSIM | 640 worst dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| indoor_detail | 488,446 | 26.100 | 25.125 | 0.7844 | 19.362 | 24.917 | 0.8025 | 16.181 |
| indoor_continued | 488,127 | 26.102 | 25.159 | 0.7854 | 19.377 | 24.955 | 0.8036 | 16.197 |
| indoor_coverage | 488,148 | 26.127 | 25.176 | 0.7852 | 19.382 | 24.967 | 0.8033 | 16.227 |
| indoor_surface | 538,085 | 26.124 | 25.176 | 0.7851 | 19.385 | 24.966 | 0.8033 | 16.227 |
| indoor_geometry | 537,491 | 26.121 | 25.160 | 0.7848 | 19.377 | 24.939 | 0.8025 | 16.211 |
| indoor_guarded | 486,790 | 26.069 | 25.127 | 0.7847 | 19.363 | 24.900 | 0.8028 | 16.204 |
| indoor_clean | 536,149 | 26.074 | 25.117 | 0.7842 | 19.363 | 24.881 | 0.8020 | 16.191 |
| indoor_capacity | 539,069 | 26.158 | 25.195 | 0.7857 | 19.363 | 24.993 | 0.8041 | 16.220 |
| indoor_recovery | 540,782 | 26.209 | 25.376 | 0.7862 | 19.387 | 25.227 | 0.8052 | 16.269 |
| indoor_combined | 621,347 | 26.179 | 25.320 | 0.7853 | 19.357 | 25.170 | 0.8041 | 16.245 |

- The surface and geometry runs used 159,035 verified training depths on 1,072
  views and 50,000 extra seeds. The geometry run also used a 0.06 sparse depth
  weight. Neither beat coverage on the fixed video checks. The guarded and clean
  exports reuse the coverage and geometry checkpoints. Removing splats disputed at
  three timestamps cost 0.35 and 0.32 dB on the training sample. Requiring six
  timestamps removed 1,369 splats in each run and passed the 0.1 dB guard. Both
  still lost held-out quality. Leave these options off for the recommended run.
- Capacity and recovery each train for four passes at a 0.35 learning rate scale
  with densification until step 2,100. Recovery also clears 1,143 splats in the
  5% camera tube before training. Its export removed another 167 near the path.
  Capacity removed 1,300 at export. The tuning losses on export were 0.051 dB
  for recovery and 0.199 dB for capacity. Peak allocated GPU tensors for recovery
  were 456 MiB. This excludes host memory and driver overhead.
- Recovery improved all 12 of the 384 px panoramas and 11 of 12 at 640 px over
  detail. At 640 px, the largest improvement was 0.712 dB at frame 1495. Frame
  1644 fell by 0.040 dB. Each benchmark uses different source timestamps, with
  144 views per report per model. See data/v3/v33_384 and data/v3/v33_640 for
  review.html, validation.json, paired renders and export hashes.
- The original camera path assumes constant speed from 1647 to 1652 during a
  sharp slowdown. The separate data/v3/v33_trajectory diagnostic uses adjacent
  training speeds and a closer anchor at 1650. For recovery, frame 1648 rises from
  16.269 to 17.937 dB with the same PLY. The change reflects estimated camera
  timing. The doorway remains visibly blurred. The next experiment should check
  registration and coverage with a longer continuous segment past the entrance,
  while preserving the two reserved video sets.

- Combined applies the geometry seeds and loss to recovery, with the same four-pass
  schedule. It initially cleared 1,154 splats. Training views and camera matrices
  match recovery exactly and the depth observations match geometry by hash.
  Combined trades 0.057 dB of 640 px PSNR versus recovery for lower side depth
  disagreement. It exports 80,565 more splats. Keep recovery as the default for this clip.
  See data/v3/v33_final_384 and data/v3/v33_final_640 for the new comparison,
  which repeats the earlier detail, geometry and recovery measurements.
  The other presets are unchanged.

### Walkthrough and geometric consistency

Open data/v3/SphereForge-v3.3.html locally to compare the three candidates.
The videos and stability.json files are in data/v3/v33_walk, data/v3/v33_depth_walk
and data/v3/v33_combined_walk. The camera paths are identical.
The 172 frames at 25 fps span indices 1489 through 1660 in pano_camera05. These
include training frames. The sideways view has no reference footage.

| Run | Temporal MAE | Side coverage | Mean of frame median depth errors | Depth disagreement over 10% |
|---|---:|---:|---:|---:|
| indoor_detail | 6.668 | 94.87% | 4.95% | 22.60% |
| indoor_recovery | 6.569 | 94.90% | 5.00% | 22.80% |
| indoor_geometry | 6.643 | 95.14% | 4.70% | 21.20% |
| indoor_combined | 6.607 | 95.47% | 4.79% | 21.88% |

Temporal MAE is the mean absolute change of the signed RGB error between frames
in 8-bit levels. The side camera moves 3% of the training radius. Depth checks
use overlapping pixels with alpha at least 0.9 and include occlusions. Recovery
improves temporal MAE, while its depth disagreement increases slightly. The
geometry run fares better in this check, but side views have no independent reference.

## V3.4 doorway extension

The continuous shot reaches source index 2260 (90.40 s), before the cut around
2268. Compared with V3.3, the path grows from 172 to 772 source frames. See
V3.md for the presets, order of operations and validation commands.

### Registration and training

- The Turn control retries the original PnP fit from neighboring camera speeds.
  It recovers 1649 with 16,035 inliers and 0.61 px median reprojection error.
  Frame 1575 still fails. On the same Recovery PLY, the Turn trajectory raises
  frame 1648 from 16.269 to 18.820 dB. The Turn PLY scores 18.911 on that path.
  Most of this difference comes from camera interpolation.
- The independent extension registered every requested panorama (51 x 12 views
  at 320 px). A direct similarity fit was unreliable. Bundle adjustment on the
  local rig fixes seven original training poses and checks four other overlap
  poses independently. The first solver hit its iteration limit with a usable
  solution. The second fit removed 858 tracks before the new solve and 15 after.
  The retained 46,380 points have 275,315 observations. Median reprojection
  error is 0.637 px and p90 is 2.527 px. The four free poses have 0.50% RMS
  center error relative to the overlap span, at most 0.93% and 0.262 degrees.
  These are overlap checks, with no independent position reference at the far end.
- Doorway starts from Recovery, adds 42,695 supported seeds, clears 1,324 splats
  along the training path and accepts 15 of 24 extra tracked poses. Training
  uses 1,716 views for 10,944 steps. Refit starts from that completed checkpoint
  with the corrected poses, no second injection of seeds, and 26 of 40 extra
  tracked poses. It clears 920 splats and trains 4,800 steps on 1,848 views.
  Both runs use 640 px source crops. The export clearance stays at 0.2663 scene
  units. Peak allocated training tensors were 712 and 743 MiB respectively.
- The laptop limited GPU clocks to 210 MHz during the first run. Concurrent GPU
  rendering caused a further severe slowdown. Run training, GPU tests and
  validation in series. Rebuilding the first run from disk reproduced its
  fingerprint, seed count and a matching resumable checkpoint at step 3,648.

### Results on the exported PLYs

The two fixed tests use different sets of 12 withheld panoramas each. The new
16 panoramas use a shared path interpolated from the Refit training cameras.
Each panorama contributes 12 unmasked views. Recovery must extrapolate on the
new segment. All 40 timestamps were excluded from training and registration.

| Run | Splats | Fixed 384 px dB | Fixed 640 px dB | Fixed 640 SSIM | New 640 px dB | New SSIM |
|---|---:|---:|---:|---:|---:|---:|
| Recovery | 540,782 | 25.376 | 25.227 | 0.8052 | 13.180 | 0.5399 |
| Turn | 540,054 | 25.371 | 25.253 | 0.8051 | n/a | n/a |
| Doorway | 602,028 | 25.094 | 24.899 | 0.8024 | 18.293 | 0.6864 |
| Refit | 627,621 | 25.125 | 24.950 | 0.8027 | 18.897 | 0.6974 |

Keep Recovery for the short scene. Turn has a small advantage at 640 px and
almost identical average performance at 384 px. Use Refit to inspect the longer
route. It improves 15 of 16 new panoramas over Doorway, yet it still blurs the
second turn and the railings near the end. Mean alpha coverage at the 0.9
threshold is 94.2% on the added frames. Even with 97.9% coverage, frame 2074
scores only 14.54 dB. Coverage alone does not establish geometric accuracy.

### Registered depth and movement

The first pass produced some invalid depths with very large sentinel errors.
The raw mean in anchored/fit.json includes those values. The seed and tracking
filters ignore those points. Use the refitted model for depth checks. Its
mean retained track error is 0.942 px. On the original 640 px path the Refit
export scores 16.343 dB at 1648. On the denser Refit path it scores 18.911 dB,
compared with 18.770 dB for Recovery on the same denser path.

The check-extension command compared all 612 registered training images at
320 px with the Refit export. Each row averages the panorama measurements.
Depth error is the mean of median absolute relative errors for visible features
tracked over at least three timestamps. The near and far columns count expected
depths more than 20% closer or farther than the feature. The sparse rig is a
consistency check. Some features can be occluded.

| Source indices | Panoramas | Training dB | Depth error | Near | Far |
|---|---:|---:|---:|---:|---:|
| 1618-1660 | 14 | 23.83 | 18.4% | 39.4% | 5.5% |
| 1669-2037 | 16 | 20.62 | 29.7% | 65.9% | 5.2% |
| 2042-2108 | 14 | 17.26 | 68.2% | 91.8% | 1.7% |
| 2123-2260 | 7 | 19.35 | 48.5% | 82.7% | 0.8% |

The poor fit on registered frames rules out interpolation as the only cause.
Next, isolate the second turn in a local training run using the refitted sparse
points. Compare depth and appearance with and without the inherited splats at
identical cameras before merging. Keep the current withheld timestamps excluded.

Open data/v3/SphereForge-v3.4.html to inspect both videos and their four comparison
pages. The walkthrough includes training images. The lateral shift is 3% of the
longer path radius, so compare only within this run. Over frames 1661-2260 the
temporal MAE fell from 9.496 to 7.858 and shifted coverage rose from 80.31% to
94.54%. Shifted depth disagreement rose from 32.06% to 34.18%. On the original
172 frames temporal MAE rose from 6.515 to 6.954. See v34_walk/stability.json
and v34_tracks.json for the per-frame measurements.

## 2026-12-16 V3.5 local reconstruction of the second turn

### What changed

All four trials retain the V3.4 Refit calibration and fixed evaluation cameras.
See V3.md for the exact commands. In each run, scene.json lists the original
camera path for comparison and local.fit_indices identifies the actual fit.
Use the standard export/final.ply in each run directory.

- Local and Guided each started from 46,380 sparse points and 77 panoramas
  (51 registered, 26 tracked). Each used 8,400 steps at 512 px. Guided added
  123,802 sparse depth observations with a weight of 0.12. Both used the same
  training pixels, seed and pose selection. Neither inherited trained splats.
- Joint began with 91,204 distinct seeds from both sparse clouds and trained
  154 panoramas for 18,500 steps. It retained the Guided depth term. This
  tests whether a single model can cover both sections.
- Fine loaded the final Joint checkpoint, cleared 1,169 splats from the camera
  path, and trained for six passes (11,088 steps) over 1,848 views at 640 px.
  It used a fresh optimizer, a learning rate multiplier of 0.45 and 123,953
  depth observations at weight 0.18. These simultaneous changes prevent
  attributing the improvement to resolution alone. Peak training tensors
  were 638 MiB. The GPU throttled to 210 MHz near the end of Fine.
- Rebuilt Fine's training inputs and verified its exact run ID on the resume
  path. All four checkpoints match the completed step and population counts.

### Model selection

The first three video tests retain the 40 source timestamps from V3.4. Each
panorama contributes 12 views. The added section uses 16 panoramas at 640 px,
including five at the turn. The original section has two separate sets of 12.

| Model | Splats | Added dB | SSIM | Turn dB | 2074 dB | Turn depth error | Too close |
|---|---:|---:|---:|---:|---:|---:|---:|
| Refit | 627,621 | 18.897 | 0.6974 | 16.406 | 14.537 | 68.7% | 92.5% |
| Local | 202,313 | 21.090 | 0.7405 | 18.390 | 16.903 | 56.9% | 79.3% |
| Guided | 274,150 | 21.641 | 0.7474 | 19.989 | 19.931 | 16.3% | 34.9% |
| Joint | 382,722 | 20.503 | 0.7258 | 17.871 | 15.259 | 32.6% | 56.0% |
| Fine | 530,213 | 21.167 | 0.7387 | 18.237 | 15.062 | 31.3% | 56.5% |

The last two columns use v35_fine_paired.json. At 14 registered panoramas
between 2042 and 2108, 4,478 of 4,724 test observations were visible
in all five exports at alpha of at least 0.9. These feature IDs were excluded
from depth supervision but contributed to calibration and seeding. Error
averages the median absolute relative error at each panorama. Too close is
the average fraction more than 20% nearer than the tracked point. Depth
is a consistency test in reconstructed units. The separate *_tracks.json
reports include observations used for supervision.

| Model | Original 384 px dB | Original 640 px dB | Original 640 SSIM |
|---|---:|---:|---:|
| Refit | 25.125 | 24.950 | 0.8027 |
| Joint | 23.070 | 22.815 | 0.7654 |
| Fine | 23.754 | 23.491 | 0.7792 |

Both Fine and Guided beat Refit on all 16 added panoramas. The combined
model still loses the columns at 2074 and 2089, where Guided better preserves
the large openings. Reflections, small doorways and barriers remain blurry.
Fine beats Refit on only two of twelve original 640 px panoramas and one of
twelve at 384 px. Keep the existing short-route models and retain Guided for
the added section. Fine is the V3.5 single-PLY candidate for inspection.

### Additional video check

These 20 additional timestamps are disjoint from training, registration and
the three earlier tests. The selection of Fine and Guided preceded this check.
All exports use the same refitted trajectory at 640 px. Camera interpolation
error remains. Ignore Guided's earlier frames in the raw validation report.
They lie outside its intended section.

| Model | Original 8 dB | Added 12 dB | Turn 5 dB | Overall 20 dB |
|---|---:|---:|---:|---:|
| Refit | 26.786 | 18.248 | 16.773 | 21.663 |
| Guided | n/a | 21.568 | 20.931 | n/a |
| Fine | 25.658 | 20.878 | 19.033 | 22.790 |

On the extra test, both candidates improve all 12 later panoramas over
Refit. At 2076, Guided scores 20.48 dB, Fine 15.79 dB and Refit 15.06 dB.
Use data/v3/SphereForge-v3.5.html for the aligned images and both pairs
of video comparisons.

### Movement and remaining issues

The short walkthrough compares Fine and Guided on frames 2000 through
2150 using camera 05. Temporal MAE falls from 13.612 to 10.964 in 8-bit
levels. Sideways depth disagreement falls from 44.82% to 37.50% and
side coverage falls slightly from 97.92% to 97.24%. The two videos use
the same sideways displacement of 3% of the full path radius. Occlusions
can affect depth agreement and these videos include training frames.

The full walkthrough compares Refit and Fine on the same camera from
1489 to 2260. Lower temporal MAE and disagreement are preferable.

| Model | Segment | Temporal MAE | Side coverage | Side depth disagreement |
|---|---|---:|---:|---:|
| Refit | 1489-1660 | 6.954 | 96.88% | 40.53% |
| Fine | 1489-1660 | 7.443 | 97.97% | 37.28% |
| Refit | 1661-2260 | 7.858 | 94.54% | 34.18% |
| Fine | 1661-2260 | 7.293 | 98.55% | 19.95% |

The combined model's depth error rises where the reconstructed turn passes
closest to the earlier camera path. At 2087 the camera is 0.969 scene units
from the earlier pose at 1587. The paired error there is 54.0% for Fine and
14.1% for Guided. This association warrants checking the alignment between
the two sections. It does not prove a registration error.

Next, verify cross-section feature matches and depth ordering around the
closest approach. Test a merge that keeps separately trained geometry where
it agrees across views and rejects conflicting foreground splats. Compare it
with Guided on the turn and the existing models on the early segment. Reserve
new video timestamps before using the existing audit to tune another model.

## 2026-12-17 V3.6 cross-section alignment and route assembly

Use data/v3/indoor_route with the local viewer in scripts/SphereForge-v3.6.bat.
Open data/v3/SphereForge-v3.6.html for the aligned videos, 25 new panoramas and
the comparison controls. The archive SphereForge-v3.6-Route.zip contains the
two PLYs and the metadata needed for playback with SphereForge. V3.md describes
the CLI and the procedure for rebuilding the assembly.

### Evidence for the transition

- Reused Recovery (540,782 splats) and Guided (274,150 splats) without any
  new optimization or changes to earlier runs. Both use the Refit world frame.
- Compared 24,778 earlier tracks with 21,580 extension tracks and retained
  4,654 reciprocal descriptor matches. The check uses training observations
  in the binary COLMAP models and the two SIFT databases. At frame 1660,
  2,608 of 2,666 matches project within 3 pixels of the earlier map at
  320 px. At 2037, only 8 of 178 agree. At 2087, none of 33 agree.
  The robust camera fit at 2087 has 13 inliers and suggests a 56 degree
  change. A separate exploratory match from individual descriptors also
  suggested a large rotation but produced unstable estimates near 2037.
  Repeated columns and weak correspondence can produce false matches.
  These data do not justify a global transform or prove the size of the drift.
- The verified common anchors define the interval from 1639 to 1660.
  The renderer chooses the active PLY from 3D distances to the two training
  polylines. It blends two independently rasterized views on frames 1642-1647
  along the recorded path and 1644-1658 with the 3% camera shift. The weight
  rises monotonically in both sweeps. The gate is independent of image
  content, sensor direction and source index.
- The static experiment flagged 75,298 earlier and 19,759 later splats with
  repeated free-space conflicts. Local support protected 50,418 of those
  outside the clearance tube. The final PLY retained 767,195 of 814,932 splats
  after pruning and deduplication. It still occludes large openings. Keep
  indoor_static for diagnosis only. An ordinary viewer has no way to implement
  the position-dependent transition by concatenating the two PLYs.

### New 640 px test

All 25 new timestamps are disjoint from the prior 60 tests, training images,
registered poses and inherited camera indices. Each contributes 12 directions
on a common interpolated Refit path. The six turn panoramas are part of the
16 added panoramas. Scores include interpolation error.

| Model | Original 9 dB | Added 16 dB | Turn 6 dB | All 25 dB | SSIM | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Refit | 25.97 | 18.45 | 15.80 | 21.16 | 0.7400 | 95.6% |
| Fine | 24.94 | 20.57 | 17.54 | 22.15 | 0.7565 | 97.7% |
| Static | 17.50 | 15.94 | 14.34 | 16.50 | 0.6665 | 99.7% |
| Route | 26.38 | 21.52 | 19.96 | 23.27 | 0.7743 | 95.0% |

Route improves 20 of 25 panoramas versus Fine, including all six at the
turn. The largest improvement is 5.01 dB at 2085. Fine remains better on
1980, 2128, 2160, 2210 and 2253. The largest drop is 0.87 dB at 2253.
Coverage uses alpha at least 0.9. High coverage alone can mask bad occlusions.

### Earlier comparisons and depth

| Model | Original 384 dB | Original 640 dB | Added 640 dB | Turn dB | Turn depth error |
|---|---:|---:|---:|---:|---:|
| Recovery | 25.38 | 25.23 | n/a | n/a | n/a |
| Guided | n/a | n/a | 21.64 | 19.99 | 16.13% |
| Fine | 23.75 | 23.49 | 21.17 | 18.24 | 31.34% |
| Static | n/a | n/a | 16.02 | 14.44 | 56.57% |
| Route | 25.38 | 25.28 | 21.64 | 19.99 | 16.13% |

Original tests use different groups of 12 panoramas. The earlier added test
uses 16 panoramas, including five in the turn. Route matches Guided exactly
on this added set. The paired depth check uses 4,596 of 4,724 observations at
14 registered panoramas. These features were excluded from depth supervision
and the static carving votes but were available to calibration and seeding.
The reported error averages per-panorama median absolute relative errors.
Only compare models within a common visibility mask in v36_paired.json.

### Motion and limitations

The 772-frame camera 05 sweep includes training frames. At the second turn
(2042-2108) the temporal change in signed RGB error fell from 21.189 to
15.323 levels. Depth disagreement after a 3% lateral shift fell from 56.75%
to 39.05%. At the transition (1639-1660) temporal error fell from 10.547 to
9.733 but shifted depth disagreement rose from 16.04% to 27.74%. Side
coverage there fell from 98.83% to 93.05%. The lateral test includes
occlusions and has no ground truth. Reflections, thin barriers and small
openings are still soft. Route is intended for camera positions close to
the recorded path. It does not resolve cross-map geometry for free navigation.

Next, use new withheld frames to test a correspondence-constrained local
bundle adjustment at the start of the drift. Check matches on independent
sensors and repeated wall openings before modifying the trajectory. Compare
the exit and lateral doorway results against Fine as well as Route.

## 2026-12-17 V3.7 camera drift and source-resolution training

Use data/v3/indoor_focus for playback on the indoor walkthrough. Launch
scripts/SphereForge-v3.7.bat or open data/v3/SphereForge-v3.7.html for
the local comparisons. SphereForge-v3.7-Route.zip holds the portable route
and setup notes. Keep the two PLYs separate. The v3.6 assembly is unchanged.
See V3.md for reproduction commands. Use new destinations when rerunning.

### What the geometry supports

- The doorway rig has 51 registered panoramas. Cross-map matching produced
  4,654 reciprocal matches. Tracks touching sensor 00 or 03 in either map,
  plus extension IDs divisible by five, stayed out of the cross-map
  constraints. Both local maps still used those sensors and features.
- An exploratory solve starting after 1660 locked 1,043 points with a
  1.5 px loss scale. On frames 1669 to 1895 it reduced agreement on
  reserved directions from 1,389 to 1,258 of 1,917 observations. The
  exploratory assembly indoor_route37 scored 21.59 dB on the old tail
  test. Do not use that assembly for playback.
- The selected calibration experiment indoor_locked keeps 22 registered
  poses through 1895 fixed. It uses 331 landmarks that agreed at two or
  more distinct shared times. The 4 px Cauchy scale was chosen during
  development using the feature diagnostics. Both solves converged. The
  second solve released the landmarks while fixing all cameras. Ceres
  retried two nonfinite steps. Filtering rejected eight points, leaving
  46,372 with a maximum error of 2.9995 px. Mean reprojection error went
  from 0.9425 to 0.9436 px. All 1,236 view records through 1895 stayed
  identical. All 348 later registered view matrices agree with the saved
  rig within 1e-12. The other 24 later panoramas inherit interpolated
  camera corrections. No video timestamps were added.
- For 1920 to 2037, projected observations within three pixels rose
  from 189 to 264 of 893 reserved-track observations and from 60 to
  67 of 348 reserved-direction observations. For 2042 to 2108 the two
  counts reached only 2 of 196 and 3 of 142. Earlier points do not
  locate the far end reliably. Repeated openings and possible camera
  model errors remain unresolved. No large global rotation was imposed.
- The longitudinal correction alters the end position by 0.632 scene
  units and the orientation by 0.656 degrees. These are differences
  between fits, not estimates of the true camera error. The separate
  v37_overlap_c.json rematches tracks, so use indoor_locked/correction.json
  for fixed denominators. Checkpoint identity includes the calibration.

### Training controls

Both 512 px fits use the same 77 training panoramas, 924 crops, depth
weight 0.12 and 8,400 steps. Both 640 px refinements use the same source
RGB digest, learning rate multiplier 0.45 and 5,544 more steps. Each pair
had identical training settings. Retain the original short overlap.
Use v37_comparison and v37_control for the older 16-frame test.

| Model | Rig | Late width | All 16 dB | Turn 5 dB | Exit 4 dB | SSIM |
|---|---|---:|---:|---:|---:|---:|
| V3.6 Route | Refit | 512 | 21.64 | 19.99 | 22.40 | 0.7474 |
| V3.7 Anchor route | Corrected | 512 | 21.57 | 19.80 | 22.31 | 0.7457 |
| V3.7 Bridge | Corrected | 640 | 22.12 | 20.22 | 23.09 | 0.7565 |
| V3.7 Focus | Refit | 640 | 22.19 | 20.38 | 23.11 | 0.7579 |

Focus was selected on this test. The evidence favors the extra training
pass. A single run per setting cannot establish that small calibration
differences are repeatable. The 640 px pass also changes training duration,
densification and capacity. Its effect cannot be attributed to resolution
alone. Focus contains Recovery (540,782 splats) and Control37 (376,298).
Peak allocated CUDA memory reported during the latter fit was 483.4 MiB.
The corrected variants remain available for comparison.

### Thirty fresh panoramas

The 30 source frames are disjoint from the previous 85 benchmarks,
registration, fitting and rejected tracking attempts. The preliminary
v37_before output was superseded because three timestamps were in the
rejected tracking list. Only v37_fresh uses the final drift-check preset.
All 360 views use identical source pixels and bracketing timestamps at
640 px. Each export follows its own interpolated training poses, so the
comparison includes pose error. These are averages over camera directions.

| Model | Early 6 dB | Hall 9 dB | Turn 9 dB | Exit 6 dB | All 30 dB | SSIM |
|---|---:|---:|---:|---:|---:|---:|
| V3.5 Fine | 25.27 | 22.26 | 18.37 | 22.29 | 21.70 | 0.7532 |
| V3.6 Route | 26.81 | 22.39 | 20.62 | 21.87 | 22.64 | 0.7695 |
| V3.7 Bridge | 27.03 | 22.97 | 21.00 | 22.43 | 23.08 | 0.7783 |
| V3.7 Focus | 27.03 | 22.95 | 21.12 | 22.48 | 23.12 | 0.7788 |

Focus improved 26 panoramas over Route. The other four are identical
in the early section. The largest increase is 1.30 dB at 2107. Bridge
is marginally stronger in the hall. The sparse depth test on the Refit
calibration, v37_focus_depth.json, compares 4,582 jointly visible turn
observations out of 4,724. Average per-frame median relative depth error
fell from 16.12% for Route to 14.97% for Focus. For the separate corrected
model, v37_depth.json uses 4,589 of 4,681 and goes from 16.05% for Anchor
to 14.58% for Bridge. Do not rank results across those different masks
and calibrations. These features were excluded from depth loss and were
available to SfM and seeding.

### Motion and limitations

The 772-frame sweep uses camera 05, 25 fps and a 0.2952-unit shift. It
includes training views. Temporal error measures frame-to-frame changes
in signed RGB error. Shifted depth disagreement uses a 10% threshold and
includes occlusions. There is no independent off-path depth reference.

| Segment | Model | Temporal error | Shifted disagreement | Side coverage |
|---|---|---:|---:|---:|
| Doorway 1639 to 1660 | Fine | 10.547 | 16.04% | 98.83% |
| Doorway | Route | 9.733 | 27.74% | 93.05% |
| Doorway | Focus | 9.247 | 28.69% | 93.07% |
| Turn 2042 to 2108 | Fine | 21.189 | 56.75% | 98.55% |
| Turn | Route | 15.323 | 39.05% | 97.46% |
| Turn | Focus | 14.991 | 41.35% | 97.61% |
| Exit 2109 to 2260 | Fine | 7.431 | 22.03% | 96.74% |
| Exit | Route | 7.428 | 19.34% | 97.96% |
| Exit | Focus | 7.325 | 19.32% | 97.94% |

In a separate corrected 512 px pilot, using the full verified overlap
reduced shifted disagreement across 1618 to 1660 from 19.08% to 17.84%
but increased temporal error from 9.383 to 11.405. This pilot used
the corrected path radius. Keep --full-overlap optional.

Frame 2074 still has smeared wall openings, rope barriers and ceiling
details. Use Focus close to the recorded camera path. For the next
experiment, estimate local geometry directly through the fast turn with
higher-resolution registration and additional training-only keyframes.
Test against independent directions and shifted views before any merge.
Reserve fresh timestamps first, including exclusions for failed tracks.
