"""
Geometry score (Part B).

score = GEOMETRY_WEIGHT_INTEGRITY * integrity_score
      + GEOMETRY_WEIGHT_SILHOUETTE * silhouette_score

integrity_score itself blends several independent mesh-health checks
(watertightness, normal/winding consistency, degenerate-face ratio,
disconnected-component count, vertex "spike" outliers) into one 0-100
number. silhouette_score is the IoU between the rendered mesh's mask and
the reference (preprocessed) photo's mask, both put through the shared
`normalize_for_compare` framing so scale/position differences don't
unfairly penalise an otherwise-correct shape.

All sub-scores and the final reason string are deterministic / rule
based - there is no LLM in this scoring loop.
"""
from __future__ import annotations

import logging

import numpy as np
import trimesh

from core.config import settings

logger = logging.getLogger(__name__)


def _integrity_checks(mesh: trimesh.Trimesh) -> dict:
    """Run the individual mesh-health checks and return their raw values."""
    is_watertight = bool(mesh.is_watertight)
    try:
        is_winding_consistent = bool(mesh.is_winding_consistent)
    except Exception:  # noqa: BLE001
        is_winding_consistent = False

    n_faces = max(len(mesh.faces), 1)
    try:
        nondeg = mesh.nondegenerate_faces()
        degenerate_ratio = float(1.0 - (nondeg.sum() / n_faces))
    except Exception as exc:  # noqa: BLE001
        logger.debug("nondegenerate_faces check failed: %s", exc)
        degenerate_ratio = 0.0

    try:
        from trimesh.graph import connected_components
        adjacency = mesh.face_adjacency
        components = connected_components(
            edges=adjacency, nodes=np.arange(len(mesh.faces)), min_len=1
        )
        n_components = len(components)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Connected component count via graph face adjacency failed: %s", exc)
        n_components = 1

    spike_ratio = _vertex_spike_ratio(mesh)

    return {
        "is_watertight": is_watertight,
        "is_winding_consistent": is_winding_consistent,
        "degenerate_face_ratio": round(degenerate_ratio, 4),
        "component_count": int(n_components),
        "spike_outlier_ratio": round(spike_ratio, 4),
    }


def _vertex_spike_ratio(mesh: trimesh.Trimesh, z_thresh: float = 4.0) -> float:
    """
    Fraction of vertices whose distance from the mesh centroid is an
    extreme outlier (z-score > z_thresh) relative to the rest of the
    vertices. A handful of wildly spiking vertices usually indicates a
    generation artifact rather than genuine geometric detail.
    """
    verts = mesh.vertices
    if len(verts) < 8:
        return 0.0
    centroid = verts.mean(axis=0)
    dists = np.linalg.norm(verts - centroid, axis=1)
    mu, sigma = dists.mean(), dists.std()
    if sigma < 1e-9:
        return 0.0
    z = np.abs((dists - mu) / sigma)
    return float((z > z_thresh).mean())


def _integrity_score(checks: dict) -> float:
    score = 100.0
    if not checks["is_watertight"]:
        score -= 25.0
    if not checks["is_winding_consistent"]:
        score -= 20.0
    score -= min(30.0, checks["degenerate_face_ratio"] * 300.0)
    extra_components = max(0, checks["component_count"] - 1)
    score -= min(20.0, extra_components * 5.0)
    score -= min(15.0, checks["spike_outlier_ratio"] * 500.0)
    return float(max(0.0, min(100.0, score)))


def _silhouette_score(rendered_mask: np.ndarray, reference_mask: np.ndarray) -> tuple[float, float]:
    from utils.image_utils import bounding_box
    from PIL import Image

    size = settings.COMPARE_CANVAS_SIZE

    def crop_resize(mask: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = bounding_box(mask, pad_ratio=0.0)
        crop = mask[y0:y1, x0:x1]
        if crop.size == 0:
            return np.zeros((size, size), dtype=bool)
        img = Image.fromarray((crop * 255).astype(np.uint8))
        w, h = img.size
        scale = size / max(w, h, 1)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.NEAREST)
        canvas = Image.new("L", (size, size), 0)
        canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
        return np.array(canvas) > 127

    a = crop_resize(rendered_mask)
    b = crop_resize(reference_mask)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    iou = float(inter / union) if union > 0 else 0.0
    return iou * 100.0, iou


def _reason(checks: dict, integrity_score: float, iou: float, silhouette_score: float) -> str:
    parts = []
    if checks["is_watertight"] and checks["is_winding_consistent"]:
        parts.append("the mesh is watertight with consistent face winding")
    elif checks["is_watertight"]:
        parts.append("the mesh is watertight but has some inconsistent face winding")
    elif checks["is_winding_consistent"]:
        parts.append("face winding is consistent but the mesh is not fully watertight (it has small gaps/holes)")
    else:
        parts.append("the mesh is neither watertight nor consistently wound, which usually means visible holes or flipped faces")

    if checks["degenerate_face_ratio"] > 0.01:
        parts.append(f"about {checks['degenerate_face_ratio'] * 100:.1f}% of faces are degenerate (zero-area)")

    if checks["component_count"] > 1:
        parts.append(f"the mesh is split into {checks['component_count']} disconnected pieces rather than one solid body")

    if checks["spike_outlier_ratio"] > 0.005:
        parts.append(f"{checks['spike_outlier_ratio'] * 100:.2f}% of vertices are extreme outlier 'spikes' from the surface")

    integrity_sentence = "Mesh integrity: " + "; ".join(parts) + f" (integrity sub-score {integrity_score:.0f}/100)."

    if iou >= 0.8:
        sil_sentence = f"The rendered silhouette matches the reference photo's outline very closely (IoU={iou:.2f})."
    elif iou >= 0.55:
        sil_sentence = f"The rendered silhouette resembles the reference outline reasonably well but with noticeable shape differences (IoU={iou:.2f})."
    elif iou >= 0.3:
        sil_sentence = f"The rendered silhouette only partially matches the reference outline (IoU={iou:.2f}), suggesting the overall proportions or pose differ."
    else:
        sil_sentence = f"The rendered silhouette barely matches the reference outline (IoU={iou:.2f}) - the generated/uploaded shape may not correspond well to the source image."

    return integrity_sentence + " " + sil_sentence


def score_geometry(mesh: trimesh.Trimesh, rendered_alpha: np.ndarray, reference_mask: np.ndarray) -> dict:
    """
    Returns a dict matching the ScoreBlock schema: {score, reason, details}.

    `rendered_alpha` is the alpha channel (or boolean mask) of the final
    chosen-view render; `reference_mask` is the foreground mask of the
    preprocessed source photo.
    """
    checks = _integrity_checks(mesh)
    integrity_score = _integrity_score(checks)

    rendered_mask = rendered_alpha > 0 if rendered_alpha.dtype != bool else rendered_alpha
    silhouette_score, iou = _silhouette_score(rendered_mask, reference_mask)

    overall = (
        settings.GEOMETRY_WEIGHT_INTEGRITY * integrity_score
        + settings.GEOMETRY_WEIGHT_SILHOUETTE * silhouette_score
    )

    reason = _reason(checks, integrity_score, iou, silhouette_score)

    details = {
        **checks,
        "integrity_score": round(integrity_score, 2),
        "silhouette_iou": round(iou, 4),
        "silhouette_score": round(silhouette_score, 2),
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
    }

    return {"score": round(float(max(0.0, min(100.0, overall))), 2), "reason": reason, "details": details}
