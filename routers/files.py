"""
API Controller for Health Monitoring and Session Management.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter

from core.config import settings
from core.session_manager import session_manager
from schemas.models import HealthResponse, SessionMetaResponse, DeleteSessionResponse, ErrorResponse
from utils.device import get_device

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System Health Diagnostics Check",
    description=(
        "Performs an operational health check on the API gateway instance. Returns Core runtime "
        "specifications, versioning metadata, and the designated hardware execution environment (CPU/CUDA) "
        "initialized during startup."
    )
)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        app_version=settings.APP_VERSION,
        device=get_device(),
    )


@router.get(
    "/session/{session_id}",
    response_model=SessionMetaResponse,
    summary="Retrieve Session Metadata Record",
    description=(
        "Retrieves the metadata catalog for the specified session from the file persistence layer. "
        "Includes registered asset paths, intermediate process options, and quantitative validation scores."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "The specified session record was not found."}
    }
)
async def get_session(session_id: str) -> SessionMetaResponse:
    meta = session_manager.get_meta(session_id)
    return SessionMetaResponse(**meta)


@router.delete(
    "/session/{session_id}",
    response_model=DeleteSessionResponse,
    summary="Purge Session Resources",
    description=(
        "Permanently deletes the workspace directory associated with the specified session, "
        "purging all cached assets (including source images, processed layers, 3D meshes, "
        "and validation renders) from the persistence layer."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "The specified session record was not found."}
    }
)
async def delete_session(session_id: str) -> DeleteSessionResponse:
    session_manager.delete_session(session_id)
    return DeleteSessionResponse(deleted=session_id)
