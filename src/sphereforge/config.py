"""SphereForge configuration models.

Pydantic models for each pipeline stage with defaults matching PIPELINE_DESIGN_V2.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class Stage01Config(BaseModel):
    """Stage 1: Video Ingestion & Frame Selection."""

    input_fps: int = Field(default=5, description="Frame extraction framerate")
    start_seconds: float = Field(default=0.0, ge=0)
    duration_seconds: float | None = Field(default=None, gt=0)
    chunk_size: int = Field(default=30, description="Frames per chunk for sharpness selection")
    min_luminance: float = Field(default=10.0, description="Discard frames darker than this")
    max_luminance: float = Field(default=245.0, description="Discard frames brighter than this")


class Stage02Config(BaseModel):
    """Stage 2: Equirect→Cubemap + COLMAP Prep."""

    projection_layout: Literal["cubemap", "panorama_rig", "perspective"] = Field(
        default="panorama_rig",
        description=(
            "Perspective view layout used for SfM preprocessing. 'perspective' "
            "treats the input as ordinary camera footage: frames pass through "
            "unreprojected and each one is its own pinhole image."
        ),
    )
    perspective_fov: float = Field(
        default=75.0,
        gt=0.0,
        lt=180.0,
        description="Horizontal field of view (degrees) of the source camera",
    )
    perspective_focal_px: float | None = Field(
        default=None,
        gt=0.0,
        description="Explicit focal length in pixels; overrides perspective_fov when set",
    )
    n_faces: int = Field(default=6, description="Cubemap faces per frame")
    fov: int = Field(default=90, description="Degrees per cubemap face")
    overlap: int = Field(default=15, description="Degrees of overlap between faces")
    yaw_offset_step: int = Field(default=30, description="Yaw offset increment per frame group")
    crop_resolution: int = Field(default=1024, description="Pixels per crop side")
    rig_yaw_steps: int = Field(default=4, description="Number of virtual cameras around the horizon")
    rig_pitch_angles: list[float] = Field(
        default_factory=lambda: [-35.0, 0.0, 35.0],
        description="Pitch angles for panorama_rig virtual cameras",
    )
    rig_use_assignment_masks: bool = Field(
        default=False,
        description="Whether panorama-rig overlapping regions should be hard-assigned to one virtual camera before feature extraction",
    )
    rig_assignment_margin_deg: float = Field(
        default=15.0,
        description="Keep pixels for a panorama-rig camera when its angular error is within this margin of the best camera",
    )
    generate_masks: bool = Field(default=True, description="Enable YOLO dynamic object masking")
    mask_classes: list[str] = Field(
        default=["person", "vehicle"], description="YOLO classes to mask"
    )
    overexposure_threshold: int = Field(default=250, description="Pixel value threshold for overexposure mask")

    # V2: RPG360 depth alignment
    rpg360_depth_model: Literal["metric3d_v2", "omnidata_v2"] = Field(
        default="metric3d_v2", description="Perspective depth model for RPG360"
    )
    rpg360_graph_optimize: bool = Field(
        default=True, description="Enable per-face scale + cross-face consistency"
    )
    rpg360_fallback: Literal["median_ratio"] = Field(
        default="median_ratio", description="Fallback if graph solve fails"
    )


class Stage03Config(BaseModel):
    """Stage 3: Multi-View SfM (COLMAP)."""

    unconstrained_attempts: int = Field(
        default=3,
        ge=1,
        description=(
            "How many unconstrained mapping runs to try when the panorama-rig "
            "constraint collapses the camera path. The mapper is not deterministic, "
            "so the best-scoring reconstruction is kept. 1 disables the search."
        ),
    )
    feature_type: Literal["root_sift", "sift"] = Field(default="root_sift")
    matcher_type: Literal["sequential+vocabulary_tree", "exhaustive", "sequential"] = Field(
        default="sequential+vocabulary_tree"
    )
    refine_intrinsics: bool = Field(default=False, description="Intrinsics are known from Stage 2")
    dense_reconstruction: bool = Field(default=True, description="Run COLMAP patch-match stereo")
    min_registration_fraction: float = Field(
        default=0.25,
        description="Require at least this fraction of Stage 2 images to register before later stages continue (0 disables gate)",
    )
    panorama_temporal_window: int = Field(
        default=2,
        description="For panorama-rig datasets, allow matches across this many forward frame steps",
    )
    panorama_pair_strategy: Literal["neighbors", "all"] = Field(
        default="all",
        description="How broadly to connect panorama-rig cameras across time",
    )
    force_rig_backend: bool = Field(default=False, description="Require rig-aware pycolmap without an environment switch")
    panorama_use_match_list: bool = Field(
        default=False,
        description="Whether panorama-rig datasets should restrict retrieval to an explicit allowed-pairs list",
    )
    panorama_use_pycolmap_rig: bool = Field(
        default=False,
        description="Whether panorama-rig datasets should use the optional pycolmap rig-aware reconstruction path when explicitly enabled via environment",
    )


class Stage04Config(BaseModel):
    """Stage 4: Dense Depth Estimation."""

    depth_model: Literal["dap", "depth_anything_v2", "rpg360", "panda", "da360"] = Field(
        default="dap", description="V2 default: DAP (Depth Any Panoramas). 'panda' is deprecated."
    )
    scale_alignment: Literal["median_ratio_with_rpg360_anchor", "median_ratio"] = Field(
        default="median_ratio_with_rpg360_anchor",
        description="V2: uses RPG360/DAP depth as local anchor",
    )
    sky_threshold: str = Field(default="auto", description="Percentile or fixed value")
    depth_min: str = Field(default="auto", description="Clip near geometry")
    depth_max: str = Field(default="auto", description="Clip far geometry")

    # Perspective model used by the DAP rig, Depth Anything V2, and RPG360 faces.
    depth_model_size: Literal["small", "base", "large"] = Field(
        default="small",
        description="Perspective depth model size. 'small' (ViT-S) is Apache-2.0; "
        "'base'/'large' are CC-BY-NC-4.0 (non-commercial).",
    )
    depth_repo_id: str | None = Field(
        default=None,
        description=(
            "Explicit HuggingFace repo for the perspective depth model. A repo id "
            "containing 'Metric' (e.g. "
            "'depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf') yields true "
            "metric depth, which is what lets the SfM reconstruction be rescaled into "
            "metres; relative checkpoints cannot supply an absolute scale."
        ),
    )
    depth_device: str = Field(default="auto", description="'auto', 'cuda', 'cuda:1' or 'cpu'")
    depth_half: bool = Field(
        default=False, description="Run the perspective model in float16 on CUDA"
    )
    dap_erp_weights: Path | None = Field(
        default=None,
        description="Optional local directory with true ERP-native DAP weights "
        "(HuggingFace AutoModelForDepthEstimation layout). When set, ERP frames "
        "are fed directly to that model instead of rig-fusion.",
    )
    dap_yaw_steps: int = Field(
        default=8, description="Yaw samples in the DAP panorama rig (per pitch ring)"
    )
    dap_pitches: list[float] = Field(
        default_factory=lambda: [-90.0, -45.0, 0.0, 45.0, 90.0],
        description=(
            "Pitch angles (degrees) for the DAP panorama rig rings. Include the "
            "poles: without them the nadir/zenith are only seen at grazing angles."
        ),
    )
    dap_view_fov: float = Field(default=90.0, description="Field of view of each rig view")
    dap_view_res: int = Field(default=512, description="Side length (px) of each rig view")
    dap_max_depth: float = Field(
        default=0.0,
        description="Zero out fused depth above this value (relative units, 0 disables)",
    )

    # RPG360-only fallback config
    rpg360_perspective_model: Literal["metric3d_v2", "depth_anything_v2", "omnidata_v2"] = Field(
        default="depth_anything_v2", description="Perspective model for RPG360 cubemap faces"
    )


class Stage05Config(BaseModel):
    """Stage 5: Initial Gaussian Seeding."""

    stride: int = Field(default=1, description="V2: full resolution by default")
    stride_low_confidence: int = Field(
        default=4, description="V2: sparse seeding for unreliable depth pixels"
    )
    grazing_angle: int = Field(default=65, description="Edge clipping threshold (90=off)")
    outlier_pruning: float = Field(default=0.3, description="Floater removal strength")
    sparse_pruning: float = Field(default=0.3, description="Isolated splat removal strength")
    sky_threshold: str = Field(default="auto")
    dedup_distance: str | float = Field(
        default="auto",
        description="Merge distance for duplicate Gaussians: 'auto' (based on local point "
        "density) or an explicit distance in world units",
    )

    # V2: Depth-inlier filtering
    ncc_confidence_threshold: float = Field(
        default=0.5, description="NCC below this → low confidence → sparse seeding"
    )
    cross_validate_depth: bool = Field(
        default=True, description="Compare PanDA vs RPG360 depth"
    )


class Stage06Config(BaseModel):
    """Stage 6: Multi-View Gaussian Optimization."""

    iterations: int = Field(default=30000)
    densify_until_iter: int = Field(default=15000)
    densify_every: int = Field(default=500)
    prune_every: int = Field(default=3000)
    l1_weight: float = Field(default=0.8)
    ssim_weight: float = Field(default=0.2)
    sh_degree: int = Field(default=3, description="Full spherical harmonics")

    # V2: ImprovedGS+ densification
    densification: Literal["igs_plus", "cdc_gs", "adc", "mcmc"] = Field(
        default="igs_plus", description="V2 default: ImprovedGS+"
    )
    densify_from_iter: int = Field(
        default=500,
        description="First iteration at which densification may run (3DGS default)",
    )
    densify_grad_threshold: float = Field(
        default=0.0002,
        description=(
            "Densify Gaussians whose screen-space positional gradient (in pixels, "
            "averaged over the views that saw them) exceeds this (3DGS default 2e-4)"
        ),
    )
    densify_percent_dense: float = Field(
        default=0.01,
        description=(
            "Gaussians larger than this fraction of the scene extent are split along "
            "their long axis; smaller ones are cloned (3DGS default 0.01)"
        ),
    )

    # V2: ErpGS distortion-aware loss
    erp_distortion_weights: bool = Field(
        default=True, description="Enable cos(latitude) weighting"
    )
    erp_scale_flattening_loss: float = Field(
        default=0.01, description="Prevent oversized polar Gaussians"
    )
    erp_omnidirectional_neighbors: bool = Field(
        default=True, description="Tangent-plane neighbors for depth/normal reg"
    )

    # V2: 360-GeoGS D-Normal regularization
    depth_reg_weight: float = Field(
        default=0.2, description="V2: increased from 0.1 (intersection-depth is more reliable)"
    )
    d_normal_weight: float = Field(default=0.05, description="V2: depth-normal consistency loss")
    use_intersection_depth: bool = Field(
        default=True, description="V2: ray-surface intersection instead of center depth"
    )

    # V2 Optional: CDC-GS
    cdc_gs_enabled: bool = Field(default=False, description="Enable complexity-density prior")
    cdc_gs_wavelet: str = Field(default="db2", description="Daubechies-2 wavelet")

    # Checkpointing
    checkpoint_every: int = Field(
        default=5000, description="Save intermediate .ply every N iterations (0 = disabled)"
    )
    max_gaussians: int = Field(
        default=1_000_000,
        description="Hard cap on Gaussian count during densification",
    )
    opacity_reset_every: int = Field(
        default=3000,
        description="Reset opacities every N iterations (0 = disabled)",
    )
    prune_min_opacity: float = Field(
        default=0.005,
        description="Prune Gaussians below this activated opacity",
    )
    prune_max_scale_ratio: float = Field(
        default=0.5,
        description=(
            "Prune Gaussians whose max scale exceeds scene_extent * ratio. This is "
            "an outlier filter for floaters, not a detail filter: typical Gaussians "
            "are a sizeable fraction of the scene extent (measured p50 = 1.1 m "
            "against a 6.8 m extent), so a small ratio such as 0.1 rejects every "
            "Gaussian and empties the export."
        ),
    )


class Stage07Config(BaseModel):
    """Stage 7: Occlusion Recovery & Refinement."""

    # V2: Two-phase occlusion recovery
    refine_backend: Literal["sharegs_gsdiff", "gsfix3d", "omniroam"] = Field(
        default="sharegs_gsdiff", description="V2 default"
    )
    refine_cameras: int = Field(default=36, description="Novel-view cameras")
    novel_camera_placement: Literal["interior", "orbit"] = Field(
        default="interior",
        description=(
            "'interior' places novel cameras near the registered training camera "
            "path, looking outward; 'orbit' rings the scene centre at 0.5-1.5x the "
            "median Gaussian distance (used anyway when no sparse model is found)"
        ),
    )
    novel_camera_jitter: float = Field(
        default=0.25,
        ge=0.0,
        description="Interior cameras: max offset from the training path, as a fraction of its extent",
    )
    refine_hole_threshold: float = Field(default=0.02, description="Stop when holes < 2%")
    hole_detection_renderer: Literal["gsplat", "approximate"] = Field(
        default="gsplat",
        description=(
            "Renderer for novel-view hole detection: 'gsplat' rasterises the real "
            "coverage (falls back to 'approximate' without CUDA gsplat); "
            "'approximate' splats Gaussian centres and over-reports holes ~10x"
        ),
    )

    # ShareGS pre-pass
    sharegs_enabled: bool = Field(default=True, description="V2: lightweight gap fill before diffusion")
    sharegs_homogenization: bool = Field(default=True, description="Feature-scale guided Gaussian redistribution")
    sharegs_patch_reuse: bool = Field(default=True, description="Copy Gaussians from other viewpoints")
    sharegs_optimize_iters: int = Field(default=500, description="Quick blend optimization")
    sharegs_patch_reuse_max_new: int = Field(
        default=5000,
        description="Maximum Gaussians patch reuse may add per camera per round",
    )
    max_gaussians: int = Field(
        default=2_000_000,
        description="Hard cap on total Gaussian count during Stage 7 refinement",
    )

    # Gap-aware budget tuning
    gap_missing_geo_weight: float = Field(
        default=2.0,
        description="Budget weight for MISSING_GEOMETRY holes (most important)",
    )
    gap_behind_fg_weight: float = Field(
        default=1.0,
        description="Budget weight for BEHIND_FOREGROUND holes",
    )
    gap_boundary_weight: float = Field(
        default=0.0,
        description="Budget weight for AT_BOUNDARY holes (usually skipped)",
    )

    # GS-Diff (V2 replaces GSFix3D)
    # GS-Diff inpainting backend
    gsdiff_backend: Literal["flux2_klein", "flux_fill", "sd", "eschernet"] = Field(
        default="flux2_klein",
        description="Inpainting backend: 'flux2_klein' (FLUX.2 Klein 9B, recommended), "
        "'flux_fill' (FLUX.1-Fill-dev, 12B), 'sd' (Stable Diffusion 1.5, legacy), "
        "or 'eschernet' (multi-view, RAIL-M license)",
    )
    gsdiff_prompt: str = Field(
        default="clean indoor scene, high quality, detailed", description="Text prompt for SD inpainting"
    )
    gsdiff_lpips_threshold: float = Field(
        default=0.4, description="Exclude hallucinated pixels from training"
    )
    gsdiff_softmax_depth: bool = Field(default=True, description="Depth-prior-guided training")
    gsdiff_depth_prior: str = Field(default="marigold", description="Monocular depth model")
    gsdiff_strict_backend: bool = Field(
        default=False,
        description="Raise instead of skipping when the configured GS-Diff backend is unavailable",
    )
    training_view_guard: bool = Field(
        default=True,
        description=(
            "Drop Stage 7 Gaussians that any training camera would see, so hole "
            "filling cannot repaint surfaces the photographs observed"
        ),
    )
    training_view_guard_tolerance: float = Field(
        default=0.05,
        ge=0.0,
        description="Relative margin behind the observed surface that still counts as hidden",
    )
    gsdiff_distill_iters: int = Field(
        default=100,
        description="Number of distillation iterations per novel camera",
    )
    gsdiff_max_cameras: int = Field(
        default=8,
        ge=0,
        description=(
            "Maximum number of novel cameras to inpaint with the diffusion backend, "
            "highest hole count first. Diffusion is the dominant cost of Stage 7; "
            "0 means no limit."
        ),
    )
    refine_rounds: int = Field(
        default=2, description="V2: reduced from 3 (ShareGS pre-pass handles easy gaps)"
    )

    # OmniRoam (optional)
    trajectory_mode: str = Field(default="auto")
    tier2_weight: float = Field(default=0.20)
    upscale: str = Field(default="seedvr2")


class Stage08Config(BaseModel):
    """Stage 8: Post-Processing & Export."""

    min_opacity: float = Field(default=0.005)
    max_scale: str = Field(default="auto", description="Relative to scene bounds")

    # V2: Improved pruning
    rap_final_pass: bool = Field(default=True, description="Recovery-aware pruning")
    compact_box_culling: bool = Field(default=True, description="V2: FastGS Mahalanobis tile culling")
    compact_box_sigma: float = Field(default=3.0, description="Cull tiles outside No of Gaussian extent")

    export_format: list[Literal["ply", "sog", "spz", "html"]] = Field(
        default=["ply", "sog"], description="Export formats"
    )
    extract_mesh: bool = Field(default=False, description="Poisson mesh for navigation")


class VideoSamplingConfig(BaseModel, extra="forbid"):
    """Additional source frames for long gaps between calibrated panorama poses."""

    video: Path
    spacing_ratio: float = Field(default=0.03, gt=0)
    max_frames: int = Field(default=48, ge=1)
    reserve_indices: list[int] = Field(default_factory=list)
    min_inliers: int = Field(default=60, ge=12)


class GeometryConfig(BaseModel, extra="forbid"):
    """Training-only coverage and multiview geometry for a completed RGB refinement."""

    extra_frames: int = Field(default=0, ge=0, le=128)
    angular_gap_deg: float = Field(default=3.0, gt=0)
    baseline_ratio: float = Field(default=0.02, gt=0)
    reserve_indices: list[int] = Field(default_factory=list)
    depth_seeds: int = Field(default=0, ge=0)
    depth_weight: float = Field(default=0, ge=0)
    filter_floaters: bool = False
    retry_turns: bool = False
    training_clearance_ratio: float = Field(default=0.0, ge=0, le=0.2)


class ExtensionConfig(BaseModel, extra="forbid"):
    """A second, overlapping panorama reconstruction tied to a fixed V3.3 scene."""

    dataset: Path
    indices: list[int] = Field(min_length=5)
    reserve_indices: list[int] = Field(default_factory=list)
    registration_width: int = Field(default=320, ge=128, le=1024)
    max_seeds: int = Field(default=70000, ge=0)
    update_overlap: bool = True
    fixed_anchors: list[int] = Field(default_factory=list)
    refit_tracks: bool = False
    continue_from: Path | None = None
    extra_frames: int = Field(default=0, ge=0, le=128)
    training_clearance_ratio: float = Field(default=0.0, ge=0, le=0.2)
    max_alignment_ratio: float = Field(default=0.025, gt=0, le=0.1)


class RefinementConfig(BaseModel, extra="forbid"):
    """Fine-tune a completed calibrated V3 run with the same training split."""

    parent: Path
    geometry: GeometryConfig | None = None
    extension: ExtensionConfig | None = None
    crop_width: int | None = Field(default=None, ge=32, le=2048)
    refine_poses: bool = False
    lr_scale: float = Field(default=0.35, gt=0, le=1)


class V3Config(BaseModel, extra="forbid"):
    """Settings for the sparse, camera-consistent training pipeline."""

    max_width: int = Field(default=640, ge=16)
    seed: int = Field(default=42, ge=0)
    seed_limit: int = Field(default=75000, ge=4)
    max_track_error: float = Field(default=3.0, gt=0)
    min_track_frames: int = Field(default=2, ge=2)
    holdout_every: int = Field(default=10, ge=2)
    holdout_frames: list[str] = Field(default_factory=list)
    exclude_frames: list[str] = Field(default_factory=list)
    jump_factor: float = Field(default=12.0, gt=1)
    cut_threshold: float = Field(default=55.0, ge=0, le=255)
    shot: int | None = Field(default=None, ge=1)
    depth_weight: float = Field(default=0.0, ge=0)
    video_sampling: VideoSamplingConfig | None = None
    refinement: RefinementConfig | None = None
    use_masks: bool = Field(default=False, description="Apply the saved Stage 2 masks")
    motion_threshold_px: float = Field(default=0, ge=0, description="Flow outlier threshold, 0 disables")
    export_clearance_ratio: float = Field(
        default=0.0, ge=0, le=0.25,
        description="Exclude splats inside this fraction of the training trajectory radius",
    )
    max_export_drop_db: float = Field(default=0.5, ge=0)
    min_psnr_db: float | None = Field(default=None, gt=0)
    max_seed_scale: float = Field(default=0.20, ge=0.002)


class SphereForgeConfig(BaseModel):
    """Top-level SphereForge configuration."""

    data_dir: Path = Field(default=Path("data"), description="Root data directory")
    model_cache_dir: Path = Field(
        default=Path.home() / ".cache" / "sphereforge" / "models",
        description="Model weight cache directory",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")
    num_workers: int = Field(
        default=1,
        description="Parallel workers for CPU-bound stages (1 = serial). "
        "Stages 2, 4, 5 use this when > 1.",
    )

    v3: V3Config | None = None
    stage01: Stage01Config = Field(default_factory=Stage01Config)
    stage02: Stage02Config = Field(default_factory=Stage02Config)
    stage03: Stage03Config = Field(default_factory=Stage03Config)
    stage04: Stage04Config = Field(default_factory=Stage04Config)
    stage05: Stage05Config = Field(default_factory=Stage05Config)
    stage06: Stage06Config = Field(default_factory=Stage06Config)
    stage07: Stage07Config = Field(default_factory=Stage07Config)
    stage08: Stage08Config = Field(default_factory=Stage08Config)
