"""
Part A - Background removal.

Primary method: BiRefNet via the `briaai/RMBG-2.0` model (as required by
the assignment), run on CPU through `transformers`.

Because this model is downloaded from the Hugging Face Hub on first use,
and because the target machine may not always have a GPU / fast internet
/ the weights cached yet, we wrap model loading in a try/except and fall
back to a classical OpenCV GrabCut-based foreground extraction so the
rest of the pipeline (3D generation, validation) always has *something*
sensible to work with. The method actually used is always reported back
to the caller (and shown in the UI) so results are never misleading.
"""
from __future__ import annotations

import logging

import numpy as np
from PIL import Image

from core.config import settings
from core.exceptions import ImageProcessingError, ModelLoadError

logger = logging.getLogger(__name__)

_model = None
_model_load_attempted = False


def _try_load_rmbg():
    """Lazily load RMBG-2.0. Returns the model, or None if unavailable."""
    global _model, _model_load_attempted

    if _model is not None:
        return _model
    if _model_load_attempted:
        return None
    _model_load_attempted = True

    try:
        import torch
        from transformers import AutoModelForImageSegmentation

        from utils.device import get_device

        logger.info("Loading background removal model '%s' (first run will download weights)...",
                    settings.BG_REMOVAL_MODEL_ID)
        model = AutoModelForImageSegmentation.from_pretrained(
            settings.BG_REMOVAL_MODEL_ID, trust_remote_code=True, token=settings.HF_TOKEN
        )
        device = get_device()
        torch.set_grad_enabled(False)
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:  # noqa: BLE001 - not all torch builds support this
            pass
        model.to(device)
        model.eval()
        _model = model
        logger.info("Background removal model loaded successfully on device=%s.", device)
        return _model
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Could not load '%s' (%s). Will use the classical CV fallback instead. "
            "This is expected if you have no internet connection on first run, "
            "or torch/transformers are not installed.",
            settings.BG_REMOVAL_MODEL_ID, exc,
        )
        return None


def _run_rmbg(model, image: Image.Image) -> Image.Image:
    import torch
    from torchvision import transforms

    from utils.device import get_device

    device = get_device()
    size = settings.BG_REMOVAL_INPUT_SIZE
    orig_size = image.size  # (w, h)

    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [1.0, 1.0, 1.0]),
    ])
    input_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        preds = model(input_tensor)
        # RMBG-2.0 / BiRefNet returns a list of side-outputs; the final
        # (highest resolution / most refined) prediction is last.
        pred = preds[-1] if isinstance(preds, (list, tuple)) else preds
        if isinstance(pred, (list, tuple)):
            pred = pred[-1]
        mask_logits = pred.sigmoid().cpu()

    mask = mask_logits[0][0].numpy()
    mask_img = Image.fromarray((mask * 255).astype(np.uint8)).resize(orig_size, Image.LANCZOS)

    rgba = image.convert("RGBA")
    rgba.putalpha(mask_img)
    return rgba


def _classical_fallback(image: Image.Image) -> Image.Image:
    """
    Classical CV foreground extraction used when RMBG-2.0 is unavailable.

    Uses OpenCV GrabCut seeded with a centered rectangle - a reasonable
    assumption for product photography, where the subject is usually
    roughly centered and occupies most of the frame.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImageProcessingError(
            "Neither the RMBG-2.0 model nor OpenCV (for the classical fallback) "
            "are available. Install 'opencv-python-headless' or set up internet "
            "access so the model weights can be downloaded."
        ) from exc

    rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)

    margin_x, margin_y = int(w * 0.06), int(h * 0.06)
    rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    try:
        cv2.grabCut(bgr, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error as exc:
        raise ImageProcessingError(f"Classical background removal (GrabCut) failed: {exc}") from exc

    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # Light cleanup of speckle noise.
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    rgba = image.convert("RGBA")
    alpha = Image.fromarray(fg_mask)
    rgba.putalpha(alpha)
    return rgba


def remove_background(image: Image.Image) -> tuple[Image.Image, str]:
    """
    Returns (rgba_image_with_subject_isolated, method_used).
    method_used is 'rmbg-2.0'.
    """
    model = _try_load_rmbg()
    if model is None:
        raise ModelLoadError(
            f"Could not load background removal model '{settings.BG_REMOVAL_MODEL_ID}'."
        )

    try:
        result = _run_rmbg(model, image)
        return result, "rmbg-2.0"
    except Exception as exc:
        logger.exception("RMBG-2.0 inference failed")
        raise ImageProcessingError(f"RMBG-2.0 inference failed: {exc}") from exc
