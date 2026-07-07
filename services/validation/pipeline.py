"""
Validation pipeline orchestrator (Part B entry point).

Given a reference (preprocessed) photo and a mesh, this:
  1. Renders the mesh for all candidate views (axis-aligned + isometric).
  2. Picks the best geometry/silhouette view for structural scoring.
  3. Runs four independent scorers:
       - Semantic  (30%): DINOv2 visual similarity, evaluated across ALL
                          rendered views; the best-matching view is used.
                          CLIP zero-shot labelling provides human-readable
                          object labels in the reason string.
       - Geometry  (25%): mesh integrity + silhouette IoU
       - Texture   (25%): SSIM-based surface appearance match
       - Color     (20%): CIE76 Delta-E perceptual color difference
  4. Combines them into an overall weighted score + human-readable reason.

Why render all views upfront?
  The best view for silhouette/texture comparison (front-facing) is often
  NOT the best view for semantic matching (which needs a perspective angle
  similar to how a real photographer would capture the object).  By
  evaluating DINOv2 across all 10 views (6 orthographic + 4 isometric) we
  ensure we always use the view that is most semantically similar to the
  reference photo.

Hard-fail rule:
  If semantic_score < SEMANTIC_FAIL_THRESHOLD (default 25), the overall
  score is capped at 20 — the model depicts a completely different object.
"""
from __future__ import annotations

import logging

import numpy as np
import trimesh
from PIL import Image

from core.config import settings
from core.exceptions import ValidationPipelineError
from services.renderer import CANDIDATE_VIEWS, _rasterize, _rasterize_lit, render_mesh, simplify_and_color_mesh
from services.validation.color import score_color
from services.validation.geometry import score_geometry
from services.validation.semantic import score_semantic
from services.validation.texture import score_texture
from utils.image_utils import alpha_mask

logger = logging.getLogger(__name__)


def _overall_reason(
    semantic: dict, geometry: dict, texture: dict, color: dict, overall_score: float
) -> str:
    if overall_score >= 80:
        verdict = "Overall, this is a strong reconstruction of the source image."
    elif overall_score >= 60:
        verdict = "Overall, this is a reasonable but imperfect reconstruction of the source image."
    elif overall_score >= 35:
        verdict = "Overall, this reconstruction has significant problems and only partially reflects the source image."
    else:
        verdict = "Overall, this reconstruction does not reflect the source image well."

    weakest = min(
        [
            ("semantic", semantic["score"]),
            ("geometry", geometry["score"]),
            ("texture", texture["score"]),
            ("color", color["score"]),
        ],
        key=lambda t: t[1],
    )
    weakest_note = f" The weakest area is {weakest[0]} ({weakest[1]:.0f}/100)."

    return (
        f"{verdict} "
        f"Semantic={semantic['score']:.0f}/100, Geometry={geometry['score']:.0f}/100, "
        f"Texture={texture['score']:.0f}/100, Color={color['score']:.0f}/100 "
        f"(weighted overall={overall_score:.0f}/100)."
        f"{weakest_note}"
    )


def run_validation(mesh: trimesh.Trimesh, reference_image: Image.Image) -> dict:
    """
    `reference_image` is the preprocessed (background-removed) RGBA
    source photo for this session.

    Returns a dict with keys: semantic, geometry, texture, color (each a
    ScoreBlock dict), overall_score, overall_reason, rendered_image (PIL),
    view_used (str), and all_rendered_images (dict[str, PIL.Image]).
    """
    try:
        reference_mask = alpha_mask(reference_image)

        # ------------------------------------------------------------------ #
        # Step 1 — Simplify mesh once; render ALL views in two passes:
        #   - Flat renders   (no lighting) for geometry/texture/color scoring
        #   - Lit renders    (Lambertian)  for semantic (DINOv2/CLIP) scoring
        # ------------------------------------------------------------------ #
        render_mesh_obj = simplify_and_color_mesh(mesh, max_faces=60000)

        all_rendered: dict[str, Image.Image] = {}      # flat (structural)
        all_rendered_lit: list[Image.Image]  = []      # lit  (semantic)

        # Views used for Lambertian-lit semantic renders.
        # We skip top/bottom as they give minimal semantic information
        # and focus on the views most similar to real-world photography.
        SEMANTIC_VIEWS = {"front", "back", "iso_front_left", "iso_front_right",
                          "iso_back_left", "iso_back_right"}
        # Semantic renders at half resolution — DINOv2 resizes to 224px anyway.
        sem_size = settings.COMPARE_CANVAS_SIZE  # 256

        for name, rot in CANDIDATE_VIEWS.items():
            try:
                # Flat render at full resolution — structural scoring
                rgba_flat = _rasterize(render_mesh_obj, rot, settings.RENDER_SIZE)
                all_rendered[name] = Image.fromarray(rgba_flat, mode="RGBA")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed flat render view '%s': %s", name, exc)
                continue

            if name in SEMANTIC_VIEWS:
                try:
                    # Lit render at smaller size — semantic scoring only
                    rgba_lit = _rasterize_lit(render_mesh_obj, rot, sem_size)
                    all_rendered_lit.append(Image.fromarray(rgba_lit, mode="RGBA"))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Lit render failed for '%s', using flat: %s", name, exc)
                    # Fall back to flat render resized to sem_size
                    flat_small = all_rendered[name].resize((sem_size, sem_size), Image.LANCZOS)
                    all_rendered_lit.append(flat_small)

        if not all_rendered:
            raise ValidationPipelineError("All views failed to render.")
        if not all_rendered_lit:
            # Absolute fallback: use flat renders
            all_rendered_lit = list(all_rendered.values())

        # ------------------------------------------------------------------ #
        # Step 2 — Pick the best silhouette-match view for structural scoring.
        # ------------------------------------------------------------------ #
        from services.renderer import _quick_silhouette_iou

        best_view = "front"
        best_iou = -1.0
        for name, img in all_rendered.items():
            alpha = np.array(img)[..., 3]
            iou = _quick_silhouette_iou(alpha, reference_mask)
            if iou > best_iou:
                best_iou = iou
                best_view = name

        rendered_image = all_rendered[best_view]
        rendered_alpha = np.array(rendered_image)[..., 3]
        logger.info("Structural view selected: '%s' (IoU=%.3f)", best_view, best_iou)

        # ------------------------------------------------------------------ #
        # Step 3 — Semantic scoring using LIT renders across ALL views.
        # ------------------------------------------------------------------ #
        semantic = score_semantic(all_rendered_lit, reference_image)

        # ------------------------------------------------------------------ #
        # Step 4 — Structural scorers on the silhouette-best view.
        # ------------------------------------------------------------------ #
        geometry = score_geometry(mesh, rendered_alpha, reference_mask)
        texture  = score_texture(mesh, rendered_image, reference_image)
        color    = score_color(rendered_image, reference_image, mesh)

        # ------------------------------------------------------------------ #
        # Step 5 — Combine into weighted overall score.
        # ------------------------------------------------------------------ #
        overall_score = (
            settings.OVERALL_WEIGHT_SEMANTIC * semantic["score"]
            + settings.OVERALL_WEIGHT_GEOMETRY * geometry["score"]
            + settings.OVERALL_WEIGHT_TEXTURE  * texture["score"]
            + settings.OVERALL_WEIGHT_COLOR    * color["score"]
        )

        # Hard-fail: if semantic is extremely low, the model is a completely
        # different object — cap the overall score at 20.
        if semantic["score"] < settings.SEMANTIC_FAIL_THRESHOLD:
            overall_score = min(overall_score, 20.0)
            logger.warning(
                "Semantic score %.1f below threshold %.1f — capping overall at 20.",
                semantic["score"], settings.SEMANTIC_FAIL_THRESHOLD,
            )

        overall_score  = float(max(0.0, min(100.0, overall_score)))
        overall_reason = _overall_reason(semantic, geometry, texture, color, overall_score)

        logger.info(
            "Validation complete: semantic=%.1f geometry=%.1f texture=%.1f color=%.1f overall=%.1f (struct_view=%s)",
            semantic["score"], geometry["score"], texture["score"],
            color["score"], overall_score, best_view,
        )

        return {
            "semantic":           semantic,
            "geometry":           geometry,
            "texture":            texture,
            "color":              color,
            "overall_score":      round(overall_score, 2),
            "overall_reason":     overall_reason,
            "rendered_image":     rendered_image,
            "view_used":          best_view,
            "all_rendered_images": all_rendered,
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("Validation pipeline failed")
        raise ValidationPipelineError(f"Validation pipeline failed: {exc}") from exc
