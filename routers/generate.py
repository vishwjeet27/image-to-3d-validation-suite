"""
API Controller for 3D Asset Generation and Management.

Provides endpoints to generate 3D relief meshes from preprocessed images
using monocular depth estimation, or to ingest custom user-supplied GLB models.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, File, UploadFile
from PIL import Image

from core.exceptions import InvalidFileError, SessionNotFoundError
from core.session_manager import session_manager
from schemas.models import GenerateResponse, UploadGlbResponse, ErrorResponse
from services.depth_estimation import estimate_depth
from services.mesh_generator import export_glb, generate_mesh_from_image
from utils.image_utils import alpha_mask
from utils.mesh_utils import load_single_mesh

logger = logging.getLogger(__name__)
router = APIRouter()

PREPROCESSED_FILENAME = "preprocessed.png"
GLB_FILENAME = "model.glb"
DEPTH_PREVIEW_FILENAME = "depth_preview.png"


@router.post(
    "/generate",
    response_model=GenerateResponse,
    summary="Generate 3D Relief Mesh",
    description=(
        "Processes the preprocessed image associated with the session to generate a 3D relief mesh "
        "(GLB format) using monocular depth estimation (Depth-Anything-V2) or synthetic fallbacks. "
        "Returns the asset location and structural metadata."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "The requested session or preprocessed reference image was not found."},
        500: {"model": ErrorResponse, "description": "Failure during depth estimation or 3D mesh reconstruction."}
    }
)
async def generate_mesh(session_id: str) -> GenerateResponse:
    logger.info("POST /api/generate - session_id=%s", session_id)

    session_dir = session_manager.session_dir(session_id)
    preprocessed_path = session_dir / PREPROCESSED_FILENAME
    if not preprocessed_path.exists():
        raise SessionNotFoundError(
            f"Session '{session_id}' has no preprocessed image yet - call /api/preprocess first."
        )

    image = Image.open(preprocessed_path).convert("RGBA")
    mask = alpha_mask(image)

    logger.info("[%s] Estimating depth...", session_id)
    depth_map, method_used = estimate_depth(image, mask)
    logger.info("[%s] Depth estimation done (method=%s)", session_id, method_used)

    depth_preview = Image.fromarray((depth_map * 255).astype("uint8")).convert("L")
    depth_preview.save(session_dir / DEPTH_PREVIEW_FILENAME)

    logger.info("[%s] Generating relief mesh...", session_id)
    mesh = generate_mesh_from_image(image, depth_map)
    glb_path = session_dir / GLB_FILENAME
    export_glb(mesh, glb_path)
    logger.info(
        "[%s] Mesh generated: %d vertices, %d faces -> %s",
        session_id, len(mesh.vertices), len(mesh.faces), glb_path,
    )

    session_manager.update_meta(
        session_id,
        generate_method=method_used,
        vertex_count=len(mesh.vertices),
        face_count=len(mesh.faces),
    )

    return GenerateResponse(
        session_id=session_id,
        glb_url=f"/storage/sessions/{session_id}/{GLB_FILENAME}",
        depth_preview_url=f"/storage/sessions/{session_id}/{DEPTH_PREVIEW_FILENAME}",
        vertex_count=len(mesh.vertices),
        face_count=len(mesh.faces),
        method_used=method_used,
    )


@router.post(
    "/generate/upload",
    response_model=UploadGlbResponse,
    summary="Ingest Custom 3D Model",
    description=(
        "Ingests a custom 3D asset (GLB or GLTF format) into the specified validation session. "
        "This model will bypass the automated mesh generator and be evaluated directly."
    ),
    responses={
        400: {"model": ErrorResponse, "description": "The uploaded file is empty or does not match the allowed 3D model formats."},
        404: {"model": ErrorResponse, "description": "The requested session record was not found."},
        500: {"model": ErrorResponse, "description": "Failed to parse or write the 3D model file."}
    }
)
async def upload_glb(session_id: str, file: UploadFile = File(...)) -> UploadGlbResponse:
    logger.info("POST /api/generate/upload - session_id=%s file=%s", session_id, file.filename)

    session_dir = session_manager.session_dir(session_id)

    if not file.filename or not file.filename.lower().endswith((".glb", ".gltf")):
        raise InvalidFileError("Please upload a .glb (or .gltf) 3D model file.")

    data = await file.read()
    if not data:
        raise InvalidFileError("Uploaded GLB file is empty.")

    glb_path = session_dir / GLB_FILENAME
    with open(glb_path, "wb") as f:
        f.write(data)

    # Validate it actually parses before reporting success.
    mesh = load_single_mesh(glb_path)

    session_manager.update_meta(
        session_id,
        generate_method="user-uploaded",
        vertex_count=len(mesh.vertices),
        face_count=len(mesh.faces),
    )

    logger.info(
        "[%s] User-uploaded GLB accepted: %d vertices, %d faces",
        session_id, len(mesh.vertices), len(mesh.faces),
    )

    return UploadGlbResponse(
        session_id=session_id,
        glb_url=f"/storage/sessions/{session_id}/{GLB_FILENAME}",
        vertex_count=len(mesh.vertices),
        face_count=len(mesh.faces),
    )
