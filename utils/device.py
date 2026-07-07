"""
Small helper to decide which torch device to run ML models on.

This project is built to run with NO dedicated GPU (e.g. a laptop with
only Intel integrated graphics). We therefore default to CPU, and only
opt into CUDA if torch reports it is actually available AND the user
hasn't forced CPU via settings.FORCE_CPU.
"""
from __future__ import annotations

import logging

from core.config import settings

logger = logging.getLogger(__name__)

_cached_device = None


def get_device() -> str:
    """Returns 'cpu' or 'cuda', deciding lazily (and only once) at first use."""
    global _cached_device
    if _cached_device is not None:
        return _cached_device

    if settings.FORCE_CPU:
        _cached_device = "cpu"
        logger.info("FORCE_CPU=True -> using CPU for all ML inference.")
        return _cached_device

    try:
        import torch  # local import: torch is an optional/heavy dependency

        if torch.cuda.is_available():
            _cached_device = "cuda"
            logger.info("CUDA GPU detected -> using GPU for ML inference.")
        else:
            _cached_device = "cpu"
            logger.info("No CUDA GPU detected -> using CPU for ML inference.")
    except ImportError:
        _cached_device = "cpu"
        logger.warning("torch is not installed -> ML-based steps will be unavailable until installed.")

    return _cached_device
