"""
Texture score (Part B).

score = TEXTURE_WEIGHT_PRESENCE * presence_score
      + TEXTURE_WEIGHT_SSIM     * ssim_score
      + TEXTURE_WEIGHT_DETAIL   * detail_score

- presence_score: does the mesh carry any texture/material or vertex
  color information at all? A mesh with no color information at all
  cannot meaningfully be texture-matched, so this is checked first and
  weighted in separately rather than just silently producing a low SSIM.
- ssim_score: structural similarity (skimage) between the rendered view
  and the reference photo, both passed through the shared
  `normalize_for_compare` so they're on the same canvas/scale.
- detail_score: rewards renders that have *some* real local detail
  (texture_detail_score heuristic) rather than a single flat fill colour,
  relative to how much detail the reference photo itself has.
"""
from __future__ import annotations

import logging

import numpy as np
import trimesh
from PIL import Image
from skimage.metrics import structural_similarity as ssim

from core.config import settings
from utils.image_utils import normalize_for_compare, texture_detail_score
from utils.mesh_utils import has_any_color_information

logger = logging.getLogger(__name__)


def _presence_score(mesh: trimesh.Trimesh) -> tuple[float, bool]:
    present = has_any_color_information(mesh)
    return (100.0 if present else 0.0), present


def _ssim_score(rendered_rgb: np.ndarray, rendered_mask: np.ndarray,
                 reference_rgb: np.ndarray, reference_mask: np.ndarray) -> float:
    common = rendered_mask & reference_mask
    if common.sum() < 64:
        return 0.0

    # Crop to the bounding box of the union to prevent background inflation
    union = rendered_mask | reference_mask
    from utils.image_utils import bounding_box
    x0, y0, x1, y1 = bounding_box(union, pad_ratio=0.0)

    a = rendered_rgb[y0:y1, x0:x1].mean(axis=-1)
    b = reference_rgb[y0:y1, x0:x1].mean(axis=-1)

    if a.size < 64:
        return 0.0

    try:
        score = ssim(a, b, data_range=255.0)
    except Exception as exc:  # noqa: BLE001
        logger.debug("SSIM computation failed: %s", exc)
        return 0.0

    # Scale from [0.2, 0.7] to [0, 100] to correctly map similarity.
    # A raw SSIM of 0.2 represents very low similarity, while 0.7 is a solid match.
    scaled = (score - 0.2) / 0.5 * 100.0
    return float(max(0.0, min(100.0, scaled)))


def _detail_score(rendered_rgb: np.ndarray, rendered_mask: np.ndarray,
                   reference_rgb: np.ndarray, reference_mask: np.ndarray) -> tuple[float, float, float]:
    rendered_detail = texture_detail_score(rendered_rgb, rendered_mask)
    reference_detail = texture_detail_score(reference_rgb, reference_mask)
    if reference_detail < 1e-6:
        # Reference itself is flat (e.g. a plain-colored object) - don't
        # punish the render for also being flat.
        ratio = 1.0 if rendered_detail < 1e-6 else 1.0
    else:
        ratio = rendered_detail / reference_detail
    # A ratio close to 1.0 (similar amount of local detail as the
    # reference) scores well; both much-flatter and wildly-noisier than
    # the reference are penalised, since both indicate poor texture
    # transfer.
    score = 100.0 * float(np.exp(-abs(np.log(max(ratio, 1e-3)))))
    return score, rendered_detail, reference_detail


def _reason(present: bool, ssim_score: float, detail_score: float,
            rendered_detail: float, reference_detail: float) -> str:
    if not present:
        return ("No texture or vertex-color information was found on the mesh at all, "
                "so surface appearance cannot be compared to the source photo. "
                "(presence sub-score 0/100)")

    parts = [f"the mesh does carry texture/color information (presence sub-score 100/100)"]

    if ssim_score >= 70:
        parts.append(f"the rendered surface is structurally very similar to the reference photo (SSIM-based score={ssim_score:.0f}/100)")
    elif ssim_score >= 45:
        parts.append(f"the rendered surface is moderately similar to the reference photo (SSIM-based score={ssim_score:.0f}/100)")
    else:
        parts.append(f"the rendered surface differs noticeably in structure/appearance from the reference photo (SSIM-based score={ssim_score:.0f}/100)")

    if rendered_detail < 1e-6 and reference_detail > 1e-6:
        parts.append("the rendered surface looks flat/untextured compared to the reference, which has visible surface detail")
    elif detail_score >= 70:
        parts.append("the amount of local surface detail roughly matches the reference photo")
    else:
        parts.append("the amount of local surface detail differs noticeably from the reference photo (either too flat or too noisy)")

    return "Texture: " + "; ".join(parts) + "."


def score_texture(mesh: trimesh.Trimesh, rendered_image: Image.Image, reference_image: Image.Image) -> dict:
    """
    `rendered_image` / `reference_image` are RGBA PIL images (the final
    render of the chosen view, and the preprocessed source photo
    respectively). Returns a dict matching the ScoreBlock schema.
    """
    presence_score, present = _presence_score(mesh)

    canvas_size = settings.COMPARE_CANVAS_SIZE
    rendered_rgb, rendered_mask = normalize_for_compare(rendered_image, canvas_size)
    reference_rgb, reference_mask = normalize_for_compare(reference_image, canvas_size)

    if present:
        ssim_score = _ssim_score(rendered_rgb, rendered_mask, reference_rgb, reference_mask)
        detail_score, rendered_detail, reference_detail = _detail_score(
            rendered_rgb, rendered_mask, reference_rgb, reference_mask
        )
    else:
        ssim_score, detail_score, rendered_detail, reference_detail = 0.0, 0.0, 0.0, 0.0

    overall = (
        settings.TEXTURE_WEIGHT_PRESENCE * presence_score
        + settings.TEXTURE_WEIGHT_SSIM * ssim_score
        + settings.TEXTURE_WEIGHT_DETAIL * detail_score
    )

    reason = _reason(present, ssim_score, detail_score, rendered_detail, reference_detail)

    details = {
        "texture_present": present,
        "presence_score": round(presence_score, 2),
        "ssim_score": round(ssim_score, 2),
        "detail_score": round(detail_score, 2),
        "rendered_detail_raw": round(rendered_detail, 3),
        "reference_detail_raw": round(reference_detail, 3),
    }

    return {"score": round(float(max(0.0, min(100.0, overall))), 2), "reason": reason, "details": details}
