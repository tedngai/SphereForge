# SphereForge

Transform 360° camera footage into high-quality 3D Gaussian Splat scenes.

**Start with [SphereForge V3](V3.md)** for new reconstructions. The V3 presets use registered
cameras, sparse RGB initialization, bounded gsplat training, resumable checkpoints and held-out
evaluation of the exported file. Use the corridor preset for perspective footage and the 360
preset for equirectangular video. For fast walkthroughs, see the [camera spacing and video
validation guide](V3.md#improve-fast-sections-of-a-360-shot). For completed sampled runs,
[V3.2 refinement](V3.md#v32-refinement) adds source-resolution crops and optional rig pose
corrections with a fixed validation path. [V3.3 geometry and camera coverage](V3.md#v33-geometry-and-camera-coverage)
adds training-only multiview tracks, camera sampling around turns and synchronized walkthroughs.
[V3.4 doorway extension](V3.md#v34-doorway-extension) continues a calibrated shot across
a rapid turn, with independent checks on the overlap and unseen video frames.
[V3.5 local reconstruction](V3.md#v35-local-reconstruction-and-joint-training)
rebuilds the extension from sparse points, checks depth at shared features
and combines both camera paths in a fresh training run.
[V3.6 route assembly](V3.md#v36-route-assembly) checks landmark agreement,
keeps conflicting geometry in separate layers and adds a local CUDA viewer.
[V3.7 camera correction and resolution comparison](V3.md#v37-camera-correction-and-resolution-comparison)
tests cross-map pose adjustment against a matched high-resolution control.
Open `scripts/SphereForge-v3.7.bat` for Focus, the recommended indoor route.
The previous route remains available in `scripts/SphereForge-v3.6.bat`.

Configs without a V3 section continue to use the original eight-stage pipeline documented below.

## Pipeline Overview

```
Video/ERP Images
       │
  ┌────▼────┐
  │ Stage 1 │  Frame Selection — extract sharpest frames, filter by luminance
  └────┬────┘
       │
  ┌────▼────┐
  │ Stage 2 │  Cubemap Prep — ERP→cubemap, YOLO masking, COLMAP dataset
  └────┬────┘
       │
  ┌────▼────┐
  │ Stage 3 │  SfM — COLMAP feature extraction, matching, bundle adjustment
  └────┬────┘
       │
  ┌────▼────┐
  │ Stage 4 │  Depth Estimation — DAP (ERP-native) or RPG360 depth alignment
  └────┬────┘
       │
  ┌────▼────┐
  │ Stage 5 │  Gaussian Seeding — project to 3D, fuse, prune, write PLY
  └────┬────┘
       │
  ┌────▼────┐
  │ Stage 6 │  Optimization — ErpGS loss, 360-GeoGS reg, ImprovedGS+ densify
  └────┬────┘
       │
  ┌────▼────┐
  │ Stage 7 │  Occlusion Recovery — ShareGS fill + SD/EscherNet inpainting
  └────┬────┘
       │
  ┌────▼────┐
  │ Stage 8 │  Export — final pruning, PLY/SOG/SPZ/HTML output
  └────┬────┘
       │
  Final 3DGS Scene
```

## Key Features

- **ERP-native depth**: Uses [DAP (Depth Any Panoramas)](https://github.com/Insta360-Research-Team/DAP) for distortion-aware equirectangular depth estimation — no cubemap conversion needed for depth
- **Distortion-aware optimization**: ErpGS `cos(latitude)` weighted loss eliminates polar artifacts in 360° scenes
- **360-GeoGS regularization**: Ray-ellipsoid intersection depth + D-Normal loss for geometric consistency
- **ImprovedGS+ densification**: Edge-Aware Score triggers + Long-Axis Split + Recovery-Aware Pruning
- **Two-phase occlusion recovery**: ShareGS (Gaussian homogenization) fills small gaps, then Stable Diffusion inpainting fills remaining holes with LPIPS hallucination filtering
- **Multiple export formats**: Standard 3DGS PLY, SOG (structured streaming), SPZ (Morton-ordered + delta-encoded), and self-contained HTML viewer

## Installation

```bash
# Core pipeline
pip install -e .

# With depth estimation models
pip install -e ".[depth]"

# With gsplat rasterizer (recommended for training)
pip install -e ".[rasterizer]"

# With inpainting support
pip install -e ".[occlusion]"

# With YOLO dynamic object masking
pip install -e ".[yolo]"

# Everything
pip install -e ".[all]"

# Development
pip install -e ".[dev]"
```

### GPU Dependencies

For full GPU-accelerated training and depth estimation:

```bash
# CUDA 12.8+ with PyTorch 2.6+
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# gsplat rasterizer (required for Stage 6 training)
pip install gsplat>=1.0

# One-line install for GPU stack
pip install 'sphereforge[all]'
```

### External Dependencies

- **COLMAP**: Required for Stage 3 (SfM). Install from [colmap.github.io](https://colmap.github.io/)
  - If no `colmap` binary is on `PATH`, Stage 3 falls back to the bundled
    `pycolmap` bindings automatically.
- **FFmpeg**: Required for Stage 1 (video ingestion). Usually pre-installed or `apt install ffmpeg`
- **CUDA GPU**: Required for training (Stage 6) and depth estimation (Stage 4)

### Building the gsplat rasterizer (Windows)

gsplat ships no prebuilt Windows binaries — its CUDA kernels are JIT-compiled on
first use, which needs `nvcc`, MSVC and `ninja`. Two helper scripts handle this
without requiring an elevated CUDA installer:

```bat
:: 1. Assemble a local CUDA toolkit from conda packages (no admin rights)
python scripts\fetch_cuda_toolkit.py

:: 2. Build the gsplat CUDA extension (needs Visual Studio Build Tools)
scripts\build_gsplat_cuda.bat
```

Requires **Visual Studio 2019/2022 Build Tools** with the C++ workload, plus
`pip install ninja`. The build is cached in `.torch-ext/`, so later runs start
in seconds.

To run any command with the build environment configured (so the rasterizer is
available to Stage 6):

```bat
scripts\sphereforge_env.bat python -m sphereforge.cli process video.mp4 --config configs/e2e_smoke.yaml
```

Without this, Stage 6 raises a clear error rather than silently training against
a stub renderer.

## Quick Start

```bash
# Process a 360° video end-to-end
sphereforge process input_video.mp4 --output ./output

# Process a directory of ERP images
sphereforge process ./erp_frames/ --output ./output

# Export to specific formats
sphereforge export ./output/optimized/ --format ply sog html

# Check pipeline progress
sphereforge status
```

## Configuration

Each stage has sensible defaults, but all parameters can be overridden via YAML config:

```bash
sphereforge process input.mp4 --config my_config.yaml
```

Example config:

```yaml
stage01:
  input_fps: 5
  chunk_size: 30

stage04:
  depth_model: dap       # DAP for ERP-native depth
  max_depth: 10.0

stage06:
  iterations: 30000
  erp_distortion_weights: true
  densification: igs_plus

stage07:
  gsdiff_backend: sd      # Stable Diffusion inpainting
  gsdiff_prompt: "clean indoor scene, high quality"

stage08:
  export_format:
    - ply
    - html
```

## Project Structure

```
src/sphereforge/
├── cli.py                          # Click CLI entry point
├── config.py                       # Pydantic config models for all stages
├── logging_utils.py                # Progress tracking
├── common/
│   ├── io.py                       # Image/depth/PLY/COLMAP I/O
│   ├── colmap_helpers.py           # COLMAP text/binary parsers
│   ├── depth_utils.py              # Depth alignment, NCC, fusion
│   ├── metrics.py                  # PSNR, SSIM, LPIPS
│   └── model_cache.py             # Model weight download/cache
├── models/
│   ├── dap_model.py               # DAP (Depth Any Panoramas)
│   ├── depth_anything_v2.py       # Depth Anything V2
│   └── metric3d.py                # Metric3D v2
└── stages/
    ├── stage01_frames/            # Video ingestion & frame selection
    ├── stage02_cubemap/           # ERP→cubemap + COLMAP prep
    ├── stage03_sfm/               # COLMAP SfM wrappers
    ├── stage04_depth/             # Dense depth estimation
    ├── stage05_seeding/           # Initial Gaussian seeding
    ├── stage06_optimization/      # Multi-view Gaussian optimization
    ├── stage07_occlusion/         # Occlusion recovery & refinement
    └── stage08_export/            # Post-processing & export
```

## Research Credits

SphereForge integrates techniques from the following papers:

| Component | Paper | Source |
|-----------|-------|--------|
| DAP depth | [Depth Any Panoramas (CVPR 2026)](https://arxiv.org/abs/2512.16913) | [GitHub](https://github.com/Insta360-Research-Team/DAP) |
| ErpGS loss | [ErpGS (2025)](https://arxiv.org/abs/2505.19883) | Implemented from paper |
| 360-GeoGS reg | [360-GeoGS (2025)](https://arxiv.org/abs/2601.02102) | Implemented from paper |
| ImprovedGS+ | [ImprovedGS+ (2024)](https://arxiv.org/abs/2508.12313) | Adapted from code |
| ShareGS fill | [ShareGS (Pattern Recognition 2025)](https://doi.org/10.1016/j.patcog.2025.111573) | Implemented from paper |
| GS-Diff | [GS-Diff (2025)](https://arxiv.org/abs/2504.01960) | Implemented from paper |
| RPG360 depth | [RPG360 (2024)](https://arxiv.org/abs/2509.23991) | Adapted from code |
| gsplat rasterizer | [gsplat (2024)](https://github.com/nerfstudio-project/gsplat) | Direct use |
| FastGS culling | [FastGS (2024)](https://arxiv.org/abs/2408.14210) | Adapted from code |
| CDC-GS prior | [CDC-GS (2024)](https://arxiv.org/abs/2409.15266) | Adapted from code |

## License

GNU General Public License v3.0 or later (GPLv3+). See [LICENSE](LICENSE) for details.

This project incorporates code and model weights under various licenses:

- **MIT/Apache-2.0/BSD-2**: Core utilities and some model code — no restrictions
- **NC-3DGS**: ImprovedGS+, FastGS, CDC-GS inherit the original 3DGS non-commercial license
- **CreativeML RAIL-M**: EscherNet and Stable Diffusion weights — non-commercial use
- **GPLv3**: LichtFeld-Studio SOG/SPZ export — called as separate process

For commercial use, contact the respective rights holders or replace NC components with alternatives (e.g., gsplat for the INRIA 3DGS rasterizer).

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run only fast tests (skip GPU/slow)
pytest tests/ -v -m "not slow and not gpu"

# Lint
ruff check src/
black --check src/
```
