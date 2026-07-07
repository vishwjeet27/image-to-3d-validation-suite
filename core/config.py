"""
Centralized Configuration Module for the 3D GLB Validation Pipeline.

Consolidates all system parameters, environmental options, and thresholds
to maintain consistency across different deployment environments.

Supports runtime adjustments via environment variable overrides. Includes
preconfigured, CPU-optimized defaults to support systems lacking dedicated
GPU hardware (e.g., standard workstation setups).
"""
from __future__ import annotations

import os
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    try:
        return int(val) if val is not None else default
    except ValueError:
        return default


class Settings:
    # ------------------------------------------------------------------ #
    # General Parameters
    # ------------------------------------------------------------------ #
    APP_NAME: str = "Image-to-3D Validation Pipeline"
    APP_VERSION: str = "1.0.0"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_TO_FILE: bool = _env_bool("LOG_TO_FILE", False)
    HF_TOKEN: str | None = os.getenv("HF_TOKEN")

    # ------------------------------------------------------------------ #
    # File Persistence Layout
    # ------------------------------------------------------------------ #
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    STORAGE_DIR: Path = BASE_DIR / "storage"
    SESSIONS_DIR: Path = STORAGE_DIR / "sessions"
    LOGS_DIR: Path = BASE_DIR / "logs"
    STATIC_DIR: Path = BASE_DIR / "static"

    MAX_UPLOAD_MB: int = _env_int("MAX_UPLOAD_MB", 25)

    # ------------------------------------------------------------------ #
    # Computational Device Allocation
    # ------------------------------------------------------------------ #
    # Configured for CPU execution fallback by default. Uses hardware-accelerated
    # execution contexts (CUDA) only if explicitly detected at runtime.
    FORCE_CPU: bool = _env_bool("FORCE_CPU", True)

    # ------------------------------------------------------------------ #
    # Part A: Background Removal Configuration (briaai/RMBG-2.0)
    # ------------------------------------------------------------------ #
    BG_REMOVAL_MODEL_ID: str = os.getenv("BG_REMOVAL_MODEL_ID", "briaai/RMBG-2.0")
    BG_REMOVAL_INPUT_SIZE: int = _env_int("BG_REMOVAL_INPUT_SIZE", 1024)
    # Provides fallback mechanisms using traditional computer vision methods (GrabCut)
    # in the event that model weight caching fails or RAM allocation limits are exceeded.
    ALLOW_CLASSICAL_BG_FALLBACK: bool = _env_bool("ALLOW_CLASSICAL_BG_FALLBACK", False)

    # ------------------------------------------------------------------ #
    # Part B: 3D Relief Mesh Generation Parameters
    # ------------------------------------------------------------------ #
    DEPTH_MODEL_ID: str = os.getenv(
        "DEPTH_MODEL_ID", "depth-anything/Depth-Anything-V2-Small-hf"
    )
    # Configures the grid resolution (NxN) for the generated relief mesh.
    # Recommended settings span from 96 to 160 vertices for optimal CPU performance.
    MESH_GRID_RESOLUTION: int = _env_int("MESH_GRID_RESOLUTION", 128)
    MESH_DEPTH_SCALE: float = float(os.getenv("MESH_DEPTH_SCALE", "0.35"))
    MESH_BACK_THICKNESS: float = float(os.getenv("MESH_BACK_THICKNESS", "0.08"))

    # ------------------------------------------------------------------ #
    # Soft Rasterization Settings
    # ------------------------------------------------------------------ #
    # Dedicated software rasterizer settings used solely for orthographic validation.
    # Bypasses GPU dependencies (OpenGL/DirectX) to ensure execution reliability.
    RENDER_SIZE: int = _env_int("RENDER_SIZE", 384)
    COMPARE_CANVAS_SIZE: int = _env_int("COMPARE_CANVAS_SIZE", 256)
    AUTO_VIEW_TRIAL_SIZE: int = _env_int("AUTO_VIEW_TRIAL_SIZE", 96)

    # ------------------------------------------------------------------ #
    # Quantitative Validation Score Allocation (Weight sets must sum to 1.0)
    # ------------------------------------------------------------------ #
    GEOMETRY_WEIGHT_INTEGRITY: float = 0.5
    GEOMETRY_WEIGHT_SILHOUETTE: float = 0.5

    TEXTURE_WEIGHT_PRESENCE: float = 0.2
    TEXTURE_WEIGHT_SSIM: float = 0.65
    TEXTURE_WEIGHT_DETAIL: float = 0.15

    COLOR_DELTA_E_SCALE: float = 1.2  # penalty multiplier applied to mean dE

    # ------------------------------------------------------------------ #
    # Semantic Scoring Parameters (DINOv2 Visual Alignment)
    # ------------------------------------------------------------------ #
    SEMANTIC_MODEL_ID: str = "facebook/dinov2-base"
    # Hard-caps overall score to 35.0 if the semantic score drops below this threshold.
    # Configured to filter out mismatched objects while tolerating geometric deformation.
    SEMANTIC_FAIL_THRESHOLD: float = 25.0

    # Overall weights — must sum to 1.0
    OVERALL_WEIGHT_GEOMETRY: float = 0.25
    OVERALL_WEIGHT_TEXTURE: float = 0.25
    OVERALL_WEIGHT_COLOR: float = 0.20
    OVERALL_WEIGHT_SEMANTIC: float = 0.30


settings = Settings()

# Verifies and instantiates the required system directories upon module initialization.
for _d in (settings.STORAGE_DIR, settings.SESSIONS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
