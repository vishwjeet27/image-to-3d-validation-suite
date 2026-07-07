"""
Custom exception hierarchy for the pipeline + FastAPI exception handlers.

Every service module raises one of these (instead of letting raw
exceptions / stack traces leak to the client). main.py registers
`register_exception_handlers(app)` so that:

  * the client always gets a clean, predictable JSON error payload
  * the full traceback is always logged to the terminal / log file
  * unexpected (unhandled) exceptions never crash the worker - they are
    caught, logged with a stack trace, and turned into a 500 response.
"""
from __future__ import annotations

import logging
import traceback

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

# Plain integers instead of starlette's `status` constants - some of the
# named constants (e.g. HTTP_422_UNPROCESSABLE_ENTITY) have been renamed
# across starlette versions, so using raw codes keeps this file stable
# regardless of which starlette/fastapi version is installed.
HTTP_400 = 400
HTTP_404 = 404
HTTP_422 = 422
HTTP_500 = 500
HTTP_503 = 503


class AppException(Exception):
    """Base class for all expected, "handled" application errors."""

    status_code: int = HTTP_400

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InvalidFileError(AppException):
    """Raised when an uploaded file is missing, empty, or the wrong type."""

    status_code = HTTP_400


class SessionNotFoundError(AppException):
    """Raised when a session_id does not exist / has expired."""

    status_code = HTTP_404


class ImageProcessingError(AppException):
    """Raised when image preprocessing (background removal, decoding...) fails."""

    status_code = HTTP_422


class ModelLoadError(AppException):
    """Raised when an ML model fails to download / load."""

    status_code = HTTP_503


class MeshGenerationError(AppException):
    """Raised when building or exporting the 3D mesh fails."""

    status_code = HTTP_422


class MeshLoadError(AppException):
    """Raised when an uploaded/generated GLB cannot be parsed."""

    status_code = HTTP_422


class RenderingError(AppException):
    """Raised when rendering the mesh for comparison fails."""

    status_code = HTTP_422


class ValidationPipelineError(AppException):
    """Raised when the geometry/texture/color scoring pipeline fails."""

    status_code = HTTP_500


def register_exception_handlers(app: FastAPI) -> None:
    """Attach handlers so every error path returns clean JSON + is logged."""

    @app.exception_handler(AppException)
    async def handle_app_exception(request: Request, exc: AppException):
        logger.warning(
            "Handled error on %s %s -> %s: %s",
            request.method, request.url.path, exc.__class__.__name__, exc.message,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.__class__.__name__,
                "message": exc.message,
                "details": exc.details,
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(request: Request, exc: Exception):
        tb = traceback.format_exc()
        logger.error(
            "UNHANDLED exception on %s %s: %s\n%s",
            request.method, request.url.path, exc, tb,
        )
        return JSONResponse(
            status_code=HTTP_500,
            content={
                "error": "InternalServerError",
                "message": "Something went wrong while processing your request. "
                           "Check the server terminal/log for the full traceback.",
                "details": {},
            },
        )
