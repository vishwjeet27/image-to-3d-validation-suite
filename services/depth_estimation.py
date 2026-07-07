"""
Monocular depth estimation, used as the input to our lightweight relief-
mesh generator (see services/mesh_generator.py).

Primary method: a small open-source depth model (Depth-Anything-V2-Small,
~24M params, runs fine on CPU) via the `transformers` pipeline API.

Fallback: if the model can't be loaded (no internet, torch missing, very
low RAM) we synthesize a plausible "dome" depth map straight from the
foreground alpha mask using a distance transform. It is obviously a much
weaker signal than a real depth model, but it keeps the end-to-end demo
working everywhere, and is clearly labelled as such in the API response.
"""
from __future__ import annotations

import logging

import numpy as np
from PIL import Image

from core.config import settings

logger = logging.getLogger(__name__)

_pipeline = None
_pipeline_load_attempted = False


def _try_load_pipeline():
    global _pipeline, _pipeline_load_attempted
    if _pipeline is not None:
        return _pipeline
    if _pipeline_load_attempted:
        return None
    _pipeline_load_attempted = True

    try:
        from transformers import pipeline

        from utils.device import get_device

        device = get_device()
        device_index = 0 if device == "cuda" else -1
        logger.info("Loading depth estimation model '%s' (first run will download weights)...",
                    settings.DEPTH_MODEL_ID)
        _pipeline = pipeline(
            task="depth-estimation",
            model=settings.DEPTH_MODEL_ID,
            device=device_index,
            token=settings.HF_TOKEN
        )
        logger.info("Depth estimation model loaded successfully.")
        return _pipeline
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Could not load depth model '%s' (%s). Falling back to a synthetic "
            "distance-transform depth map.", settings.DEPTH_MODEL_ID, exc,
        )
        return None


def _synthetic_depth_from_mask(mask: np.ndarray) -> np.ndarray:
    """A crude but dependency-light 'dome' depth map built from the alpha mask."""
    try:
        from scipy.ndimage import distance_transform_edt
        dist = distance_transform_edt(mask)
    except ImportError:
        # Extremely defensive fallback if even scipy is missing.
        dist = mask.astype(np.float32)

    if dist.max() > 0:
        dist = dist / dist.max()
    return dist.astype(np.float32)


def estimate_depth(image_rgb: Image.Image, mask: np.ndarray) -> tuple[np.ndarray, str]:
    """
    Returns (depth_map[0..1] float32 array shaped like `mask`, method_used).
    method_used is either the HF model id, or 'synthetic-fallback'.
    """
    pipe = _try_load_pipeline()
    if pipe is not None:
        try:
            result = pipe(image_rgb.convert("RGB"))
            depth_img = result["depth"]  # PIL image, larger value = closer in most of these models
            depth_arr = np.array(depth_img.resize(image_rgb.size, Image.BILINEAR)).astype(np.float32)
            d_min, d_max = depth_arr.min(), depth_arr.max()
            if d_max - d_min < 1e-6:
                raise ValueError("Depth model returned a flat (degenerate) map.")
            depth_norm = (depth_arr - d_min) / (d_max - d_min)
            # Depth-Anything outputs larger = closer to camera; that's exactly
            # the convention we want for "height above the back plane".
            depth_norm = depth_norm * mask  # zero outside the subject
            return depth_norm, settings.DEPTH_MODEL_ID
        except Exception as exc:  # noqa: BLE001
            logger.error("Depth model inference failed (%s); using synthetic fallback.", exc)

    return _synthetic_depth_from_mask(mask), "synthetic-fallback"
