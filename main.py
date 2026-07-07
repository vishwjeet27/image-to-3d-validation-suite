"""
Application Gateway Entry Point.

Initializes the core FastAPI application instance, registers middleware layers,
binds API routing controllers, and configures static asset servers.

Execution Command:
    python main.py
or:
    uvicorn main:app --reload

Please consult the project documentation for details regarding CPU-optimized
PyTorch distributions and execution fallbacks.
"""
from __future__ import annotations

import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from core.config import settings
from core.exceptions import register_exception_handlers
from core.logging_config import setup_logging
from routers import files, generate, preprocess, validate
from utils.device import get_device

setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = get_device()
    logger.info("=" * 70)
    logger.info("%s v%s starting up", settings.APP_NAME, settings.APP_VERSION)
    logger.info("Device: %s (FORCE_CPU=%s)", device, settings.FORCE_CPU)
    logger.info("Background removal model: %s (classical fallback allowed=%s)",
                settings.BG_REMOVAL_MODEL_ID, settings.ALLOW_CLASSICAL_BG_FALLBACK)
    logger.info("Depth model: %s (synthetic fallback used if unavailable)", settings.DEPTH_MODEL_ID)
    logger.info("Storage dir: %s", settings.STORAGE_DIR)
    logger.info("This build runs entirely on CPU - no dedicated GPU is required.")
    logger.info("=" * 70)
    yield
    logger.info("Shutting down.")


app = FastAPI(title=settings.APP_NAME, version=settings.APP_VERSION, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)

app.include_router(preprocess.router, prefix="/api", tags=["preprocess"])
app.include_router(generate.router, prefix="/api", tags=["generate"])
app.include_router(validate.router, prefix="/api", tags=["validate"])
app.include_router(files.router, prefix="/api", tags=["files"])

# Mounts the storage directory to expose generated assets (source images, depth previews,
# and GLB meshes) directly, eliminating the need for custom download endpoints.
app.mount("/storage", StaticFiles(directory=str(settings.STORAGE_DIR)), name="storage")

# Exposes the frontend client interface at the root URL.
app.mount("/", StaticFiles(directory=str(settings.STATIC_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
