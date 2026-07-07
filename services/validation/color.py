"""
Color score (Part B).

Mean perceptual color difference (CIE76 Delta-E, computed in LAB space)
between the rendered view and the reference photo, over their shared
foreground region (both already passed through the same
`normalize_for_compare` framing used everywhere else in validation).

score = max(0, 100 - mean_delta_e * COLOR_DELTA_E_SCALE)

Delta-E buckets used for the qualitative part of the reason string follow
the commonly cited (if informal) perceptual ranges: <1 imperceptible,
1-2 perceptible on close inspection, 2-10 perceptible at a glance,
10-50 colors are clearly different, >50 colors are essentially opposite.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.color import rgb2lab

from core.config import settings


def _delta_e_cie76(rgb_a: np.ndarray, rgb_b: np.ndarray) -> np.ndarray:
    lab_a = rgb2lab(rgb_a.astype(np.float64) / 255.0)
    lab_b = rgb2lab(rgb_b.astype(np.float64) / 255.0)
    diff = lab_a - lab_b
    return np.sqrt((diff ** 2).sum(axis=-1))


def _bucket(mean_de: float) -> str:
    if mean_de < 1.0:
        return "imperceptible"
    if mean_de < 2.0:
        return "perceptible only on close inspection"
    if mean_de < 10.0:
        return "perceptible at a glance"
    if mean_de < 50.0:
        return "noticeable / clearly different"
    return "poor - colors are essentially different hues"


def _reason(mean_de: float, score: float, overlap_ratio: float) -> str:
    bucket = _bucket(mean_de)
    base = f"Mean color difference (CIE76 \u0394E) between the render and the reference photo is {mean_de:.1f}, which is {bucket} (score {score:.0f}/100)."
    if overlap_ratio < 0.3:
        base += (f" Only {overlap_ratio * 100:.0f}% of the two silhouettes overlap, so this color comparison is based on a "
                  "fairly small shared region and may be less reliable.")
    return base


def score_color(rendered_image: Image.Image, reference_image: Image.Image, mesh: trimesh.Trimesh | None = None) -> dict:
    """
    `rendered_image` / `reference_image` are RGBA PIL images. Returns a
    dict matching the ScoreBlock schema.
    """
    if mesh is not None:
        from utils.mesh_utils import has_any_color_information
        if not has_any_color_information(mesh):
            return {
                "score": 0.0,
                "reason": "No texture or vertex-color information was found on the mesh, so color similarity is 0/100.",
                "details": {
                    "mean_delta_e": 100.0,
                    "delta_e_bucket": "poor - colors are essentially different hues",
                    "overlap_ratio": 0.0,
                }
            }

    from utils.image_utils import normalize_for_compare

    canvas_size = settings.COMPARE_CANVAS_SIZE
    rendered_rgb, rendered_mask = normalize_for_compare(rendered_image, canvas_size)
    reference_rgb, reference_mask = normalize_for_compare(reference_image, canvas_size)

    common = rendered_mask & reference_mask
    union = rendered_mask | reference_mask
    overlap_ratio = float(common.sum() / union.sum()) if union.sum() > 0 else 0.0

    if common.sum() < 16:
        mean_de = 100.0  # no meaningful overlap at all -> treat as worst case
    else:
        de_map = _delta_e_cie76(rendered_rgb[common], reference_rgb[common])
        mean_de = float(de_map.mean())

    score = max(0.0, min(100.0, 100.0 - mean_de * settings.COLOR_DELTA_E_SCALE))
    reason = _reason(mean_de, score, overlap_ratio)

    details = {
        "mean_delta_e": round(mean_de, 3),
        "delta_e_bucket": _bucket(mean_de),
        "overlap_ratio": round(overlap_ratio, 4),
    }

    return {"score": round(float(score), 2), "reason": reason, "details": details}
