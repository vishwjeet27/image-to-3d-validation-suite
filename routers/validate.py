"""
API Controller for Quantitative Asset Validation.

Executes a multi-dimensional validation pipeline, comparing the 3D model
against the preprocessed reference image across semantic, geometric,
texture, and color features.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter
from PIL import Image

from core.exceptions import SessionNotFoundError
from core.session_manager import session_manager
from schemas.models import ScoreBlock, ValidationResponse, ErrorResponse
from services.validation.pipeline import run_validation
from utils.mesh_utils import load_single_mesh

logger = logging.getLogger(__name__)
router = APIRouter()

PREPROCESSED_FILENAME  = "preprocessed.png"
GLB_FILENAME           = "model.glb"
RENDER_PREVIEW_FILENAME = "render_preview.png"


@router.post(
    "/validate",
    response_model=ValidationResponse,
    summary="Validate 3D Model Alignment",
    description=(
        "Executes a multi-dimensional validation pipeline comparing the session's 3D mesh model "
        "against the background-removed reference image. Evaluates Semantic similarity (using DINOv2), "
        "Geometry alignment (Silhouette IoU + watertight checks), Surface texture details (SSIM), "
        "and CIE76 color difference. Returns detailed sub-scores, descriptive metrics, and candidate renders."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "The requested session, reference image, or GLB asset was not found."},
        500: {"model": ErrorResponse, "description": "Internal failure inside the validation, rendering, or assessment pipelines."}
    }
)
async def validate_session(session_id: str) -> ValidationResponse:
    logger.info("POST /api/validate - session_id=%s", session_id)

    session_dir       = session_manager.session_dir(session_id)
    preprocessed_path = session_dir / PREPROCESSED_FILENAME
    glb_path          = session_dir / GLB_FILENAME

    if not preprocessed_path.exists():
        raise SessionNotFoundError(
            f"Session '{session_id}' has no preprocessed image yet - call /api/preprocess first."
        )
    if not glb_path.exists():
        raise SessionNotFoundError(
            f"Session '{session_id}' has no 3D model yet - call /api/generate or /api/generate/upload first."
        )

    reference_image = Image.open(preprocessed_path).convert("RGBA")
    mesh = load_single_mesh(glb_path)

    logger.info(
        "[%s] Running validation pipeline (%d verts, %d faces)...",
        session_id, len(mesh.vertices), len(mesh.faces),
    )
    result = run_validation(mesh, reference_image)

    # Persist the designated best-match orthographic render as the session preview.
    result["rendered_image"].save(session_dir / RENDER_PREVIEW_FILENAME)

    session_manager.update_meta(
        session_id,
        last_overall_score=result["overall_score"],
        last_view_used=result["view_used"],
    )

    # Write all candidate orthographic views to disk and populate resource URL map.
    all_renders: dict[str, str] = {}
    for name, img in result.get("all_rendered_images", {}).items():
        try:
            filename = f"render_{name}.png"
            img.save(session_dir / filename)
            all_renders[name] = f"/storage/sessions/{session_id}/{filename}"
        except Exception as exc:
            logger.warning("[%s] Failed to save render '%s': %s", session_id, name, exc)

    logger.info(
        "[%s] Validation result: semantic=%.1f geometry=%.1f texture=%.1f color=%.1f overall=%.1f",
        session_id,
        result["semantic"]["score"], result["geometry"]["score"],
        result["texture"]["score"],  result["color"]["score"],
        result["overall_score"],
    )

    return ValidationResponse(
        session_id=session_id,
        semantic=ScoreBlock(**result["semantic"]),
        geometry=ScoreBlock(**result["geometry"]),
        texture=ScoreBlock(**result["texture"]),
        color=ScoreBlock(**result["color"]),
        overall_score=result["overall_score"],
        overall_reason=result["overall_reason"],
        rendered_preview_url=f"/storage/sessions/{session_id}/{RENDER_PREVIEW_FILENAME}",
        view_used=result["view_used"],
        all_renders=all_renders,
    )
