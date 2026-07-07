"""
API Controller for Foreground Isolation and Preprocessing.

Coordinates ingestion of source reference images and performs automatic foreground
isolation (background removal) utilizing neural networks or robust classical fallbacks.
Creates a dedicated session context to store reference and preprocessed image assets.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, File, UploadFile

from core.exceptions import InvalidFileError
from core.session_manager import session_manager
from schemas.models import PreprocessResponse, ErrorResponse
from services.background_removal import remove_background
from utils.image_utils import load_image_rgba, save_png

logger = logging.getLogger(__name__)
router = APIRouter()

ORIGINAL_FILENAME = "original.png"
PREPROCESSED_FILENAME = "preprocessed.png"

_ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp"}


@router.post(
    "/preprocess",
    response_model=PreprocessResponse,
    summary="Preprocess Reference Image",
    description=(
        "Accepts a source image file, isolates the primary foreground subject using "
        "deep learning model suites (RMBG-2.0) or fallback GrabCut algorithms, registers "
        "a new session token, and caches both original and isolated image assets."
    ),
    responses={
        400: {"model": ErrorResponse, "description": "The uploaded payload is invalid or empty."},
        500: {"model": ErrorResponse, "description": "Internal pipeline error during background isolation processing."}
    }
)
async def preprocess_image(file: UploadFile = File(...)) -> PreprocessResponse:
    logger.info("POST /api/preprocess - received file '%s' (%s)", file.filename, file.content_type)

    if not file.filename:
        raise InvalidFileError("No file was uploaded.")

    data = await file.read()
    if not data:
        raise InvalidFileError("Uploaded file is empty.")

    try:
        original_img = load_image_rgba(data)
    except Exception as exc:  # noqa: BLE001
        raise InvalidFileError(f"Could not decode the uploaded image: {exc}") from exc

    session_id = session_manager.create_session()
    session_dir = session_manager.session_dir(session_id)

    save_png(original_img, session_dir / ORIGINAL_FILENAME)

    logger.info("[%s] Running background removal...", session_id)
    preprocessed_img, method_used = remove_background(original_img)
    save_png(preprocessed_img, session_dir / PREPROCESSED_FILENAME)
    logger.info("[%s] Background removal done (method=%s)", session_id, method_used)

    session_manager.update_meta(
        session_id,
        original_filename=file.filename,
        preprocess_method=method_used,
        width=original_img.width,
        height=original_img.height,
    )

    return PreprocessResponse(
        session_id=session_id,
        original_url=f"/storage/sessions/{session_id}/{ORIGINAL_FILENAME}",
        preprocessed_url=f"/storage/sessions/{session_id}/{PREPROCESSED_FILENAME}",
        width=original_img.width,
        height=original_img.height,
        method_used=method_used,
    )
