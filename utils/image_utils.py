"""
Image helper utilities shared across the preprocessing, rendering and
validation services.

The most important function here is `normalize_for_compare`: both the
"reference" (preprocessed input photo) and the "rendered" mesh image go
through this *same* function before any metric (SSIM, IoU, delta-E) is
computed on them. That guarantees we are comparing like-for-like (same
canvas size, subject cropped to its bounding box and centered) instead of
being thrown off by the mesh renderer and the source photo using
different framings/scales.
"""
from __future__ import annotations

import io
import logging

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def load_image_rgba(data: bytes) -> Image.Image:
    """Decode raw bytes into a PIL RGBA image, raising a clear error on failure."""
    img = Image.open(io.BytesIO(data))
    img.load()
    return img.convert("RGBA")


def alpha_mask(img_rgba: Image.Image) -> np.ndarray:
    """Boolean foreground mask from the alpha channel (True = subject)."""
    arr = np.array(img_rgba)
    if arr.shape[-1] == 4:
        return arr[..., 3] > 8
    # No alpha channel at all -> treat everything as foreground.
    return np.ones(arr.shape[:2], dtype=bool)


def bounding_box(mask: np.ndarray, pad_ratio: float = 0.06) -> tuple[int, int, int, int]:
    """Tight (x0, y0, x1, y1) box around True pixels, with a small padding margin."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        h, w = mask.shape
        return 0, 0, w, h
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    w, h = x1 - x0, y1 - y0
    pad_x = max(1, int(w * pad_ratio))
    pad_y = max(1, int(h * pad_ratio))
    H, W = mask.shape
    return (
        max(0, x0 - pad_x),
        max(0, y0 - pad_y),
        min(W, x1 + pad_x),
        min(H, y1 + pad_y),
    )


def normalize_for_compare(img_rgba: Image.Image, canvas_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """
    Crop `img_rgba` to its subject's bounding box, letterbox it onto a
    square `canvas_size`x`canvas_size` canvas (preserving aspect ratio),
    and return (rgb_uint8_array, boolean_mask) both at that fixed size.

    This makes two images with different original resolutions / framings
    directly comparable on a pixel-by-pixel basis.
    """
    arr = np.array(img_rgba)
    mask = alpha_mask(img_rgba)
    x0, y0, x1, y1 = bounding_box(mask)
    cropped = arr[y0:y1, x0:x1]
    if cropped.size == 0:
        cropped = arr

    crop_img = Image.fromarray(cropped)
    w, h = crop_img.size
    scale = canvas_size / max(w, h, 1)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = crop_img.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    offset = ((canvas_size - new_w) // 2, (canvas_size - new_h) // 2)
    canvas.paste(resized, offset, resized)

    canvas_arr = np.array(canvas)
    rgb = canvas_arr[..., :3].astype(np.uint8)
    out_mask = canvas_arr[..., 3] > 8
    return rgb, out_mask


def save_png(img: Image.Image, path) -> None:
    img.save(path, format="PNG")


def texture_detail_score(rgb: np.ndarray, mask: np.ndarray) -> float:
    """
    Cheap heuristic for "does this surface have real texture detail, or is
    it a flat/washed-out fill". Returns the mean local standard deviation
    (0-255 scale) of the grayscale image inside `mask`, computed over
    small blocks - a flat, untextured surface will have a very low value.
    """
    if mask.sum() < 16:
        return 0.0
    gray = rgb.mean(axis=-1)
    block = 8
    h, w = gray.shape
    stds = []
    for y in range(0, h - block, block):
        for x in range(0, w - block, block):
            block_mask = mask[y:y + block, x:x + block]
            if block_mask.mean() < 0.5:
                continue
            patch = gray[y:y + block, x:x + block]
            stds.append(patch.std())
    if not stds:
        return 0.0
    return float(np.mean(stds))
