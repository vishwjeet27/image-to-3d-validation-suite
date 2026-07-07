"""
Semantic score (Part B).

Uses two models in combination:

1. DINOv2 (facebook/dinov2-base) — primary scorer.
   Computes CLS-token embeddings for the reference photo and for EVERY
   rendered GLB view (axis-aligned + isometric), then picks the view with
   the highest cosine similarity.  Using all views is critical because:
     - The best geometry/silhouette view (e.g. front) is often a flat blob
       that looks nothing like the reference photo's perspective angle.
     - A 45-degree isometric view usually looks far more similar to a real
       product photo, giving DINOv2 a fair chance to recognise the object.

2. CLIP (openai/clip-vit-base-patch32) — zero-shot labelling only.
   Given a large vocabulary of object categories, CLIP identifies the top-3
   most likely labels for the reference image AND the best-matching rendered
   view.  These labels are included in the reason string so the user sees
   exactly what the system "read" from both images.

Cosine-similarity mapping:
  SIM_LOW  = 0.50  (lower than pure image-to-image baseline because
                    rendered views have different lighting, background and
                    perspective from real-world photos; we account for this
                    domain gap by starting the scale 0.10 lower than before)
  SIM_HIGH = 0.92  (same-object, good-angle, excellent match)
  Anything <= SIM_LOW -> 0/100; >= SIM_HIGH -> 100/100.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
from PIL import Image

from core.config import settings

logger = logging.getLogger(__name__)

# Cosine-similarity range that maps to [0, 100]
#
# Empirical observations from render-vs-real-photo comparison:
#   Wrong object  (tube photo vs elephant render): cosine ~0.07-0.08
#   Correct + poor render quality (sofa):          cosine ~0.35-0.40
#   Correct + distinctive shape   (elephant):      cosine ~0.78-0.90
#
# SIM_LOW = 0.10 cleanly separates wrong objects (< 0.10) from any correct
# object (> 0.30) regardless of render/photo domain gap.
_SIM_LOW  = 0.10
_SIM_HIGH = 0.92

# ------------------------------------------------------------------ #
# Broad object vocabulary for CLIP zero-shot labelling
# ------------------------------------------------------------------ #
_LABELS = [
    # Animals
    "cat", "dog", "bird", "fish", "rabbit", "hamster", "horse", "cow",
    "sheep", "goat", "pig", "chicken", "duck", "elephant", "lion", "tiger",
    "bear", "wolf", "fox", "deer", "giraffe", "zebra", "monkey", "gorilla",
    "penguin", "frog", "snake", "turtle", "crocodile", "shark", "whale",
    # Vehicles
    "car", "truck", "bus", "motorcycle", "bicycle", "scooter", "airplane",
    "helicopter", "boat", "ship", "train", "rocket", "tractor", "forklift",
    # Furniture & interiors
    "chair", "sofa", "armchair", "bed", "table", "desk", "bookshelf",
    "cabinet", "lamp", "door", "window", "stairs", "bathtub", "toilet",
    "sink", "couch",
    # Electronics
    "laptop", "computer", "keyboard", "mouse", "monitor", "phone",
    "tablet", "television", "camera", "speaker", "headphones", "microwave",
    "refrigerator", "washing machine",
    # Food & drinks
    "apple", "banana", "orange", "pizza", "burger", "sandwich", "cake",
    "bread", "cup", "mug", "bottle", "wine glass", "bowl", "plate",
    # Containers & packaging
    "box", "bag", "backpack", "suitcase", "jar", "can", "tube",
    "cosmetic tube", "lotion bottle", "perfume bottle", "spray can",
    # Clothing & accessories
    "shoe", "sneaker", "boot", "hat", "cap", "glasses", "watch",
    "ring", "necklace", "bracelet", "handbag",
    # Tools & objects
    "hammer", "screwdriver", "wrench", "knife", "scissors", "pen",
    "book", "vase", "clock", "candle", "trophy", "statue", "toy",
    "ball", "racket", "gun", "sword", "shield",
    # Buildings & structures
    "house", "building", "bridge", "tower", "tree", "rock", "mountain",
    # People
    "person", "human body", "hand", "face", "skull",
]


# ------------------------------------------------------------------ #
# Lazy model loaders
# ------------------------------------------------------------------ #

@lru_cache(maxsize=1)
def _load_dino():
    """Load DINOv2 processor + model. Called at most once per process."""
    try:
        from transformers import AutoImageProcessor, AutoModel
        import torch

        model_id = "facebook/dinov2-base"
        logger.info("Loading DINOv2 '%s' (first call — may download ~350 MB)...", model_id)
        processor = AutoImageProcessor.from_pretrained(model_id, token=settings.HF_TOKEN)
        model = AutoModel.from_pretrained(model_id, token=settings.HF_TOKEN)
        model.eval()
        logger.info("DINOv2 loaded successfully.")
        return processor, model, torch
    except Exception as exc:
        logger.warning("DINOv2 could not be loaded: %s", exc)
        return None, None, None


@lru_cache(maxsize=1)
def _load_clip():
    """Load CLIP processor + model for zero-shot labelling. Called at most once."""
    try:
        from transformers import CLIPProcessor, CLIPModel
        import torch

        model_id = "openai/clip-vit-base-patch32"
        logger.info("Loading CLIP '%s' for zero-shot labelling...", model_id)
        processor = CLIPProcessor.from_pretrained(model_id, token=settings.HF_TOKEN)
        model = CLIPModel.from_pretrained(model_id, token=settings.HF_TOKEN)
        model.eval()
        logger.info("CLIP loaded successfully.")
        return processor, model, torch
    except Exception as exc:
        logger.warning("CLIP could not be loaded for labelling: %s", exc)
        return None, None, None


def _to_rgb_white_bg(image: Image.Image) -> Image.Image:
    """Convert an image (potentially RGBA) to RGB, placing it on a solid white background."""
    if image.mode == "RGBA":
        bg = Image.new("RGB", image.size, (255, 255, 255))
        bg.paste(image, mask=image.split()[3])
        return bg
    return image.convert("RGB")


# ------------------------------------------------------------------ #
# DINOv2 embedding
# ------------------------------------------------------------------ #

def _embed(image: Image.Image) -> np.ndarray | None:
    """Return the normalised CLS-token embedding for `image`, or None."""
    processor, model, torch = _load_dino()
    if processor is None:
        return None
    try:
        inputs = processor(images=_to_rgb_white_bg(image), return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        cls = outputs.last_hidden_state[:, 0, :]
        vec = cls.squeeze(0).numpy().astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-9 else None
    except Exception as exc:
        logger.warning("DINOv2 embedding failed: %s", exc)
        return None


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def _scale(sim: float) -> float:
    """Map cosine similarity [_SIM_LOW, _SIM_HIGH] -> [0, 100]."""
    return float(max(0.0, min(100.0, (sim - _SIM_LOW) / (_SIM_HIGH - _SIM_LOW) * 100.0)))


# ------------------------------------------------------------------ #
# CLIP zero-shot labelling
# ------------------------------------------------------------------ #

def _top_labels(image: Image.Image, top_k: int = 3) -> list[str]:
    """Return the top-k CLIP zero-shot labels for `image`. Empty list on failure."""
    processor, model, torch = _load_clip()
    if processor is None:
        return []
    try:
        text_inputs = processor(
            text=[f"a photo of a {lbl}" for lbl in _LABELS],
            images=_to_rgb_white_bg(image),
            return_tensors="pt",
            padding=True,
        )
        with torch.no_grad():
            outputs = model(**text_inputs)
        probs = outputs.logits_per_image.softmax(dim=-1).squeeze(0).numpy()
        top_idx = probs.argsort()[::-1][:top_k]
        return [_LABELS[i] for i in top_idx]
    except Exception as exc:
        logger.warning("CLIP zero-shot labelling failed: %s", exc)
        return []


# ------------------------------------------------------------------ #
# Reason builder
# ------------------------------------------------------------------ #

def _build_reason(
    sim: float,
    score: float,
    best_view: str,
    model_available: bool,
    ref_labels: list[str],
    rend_labels: list[str],
) -> str:
    if not model_available:
        return (
            "Semantic scoring is unavailable because the DINOv2 model could not be loaded. "
            "This sub-score has been set to 0/100 and the overall score may be unreliable."
        )

    if score >= 75:
        quality = "very high"
        verdict = "The rendered model appears to depict the same object as the reference photo."
    elif score >= 50:
        quality = "moderate"
        verdict = "The rendered model is somewhat similar to the reference photo in subject matter."
    elif score >= 25:
        quality = "low"
        verdict = "The rendered model differs noticeably in subject matter from the reference photo."
    else:
        quality = "very low"
        verdict = "The rendered model appears to depict a completely different object than the reference photo."

    parts = [
        f"Semantic (DINOv2) similarity is {quality} "
        f"(best view: {best_view}, cosine={sim:.3f}, score={score:.0f}/100). {verdict}"
    ]

    if ref_labels:
        parts.append(f"Reference photo identified as: {', '.join(ref_labels)}.")
    if rend_labels:
        parts.append(f"Rendered GLB view identified as: {', '.join(rend_labels)}.")

    return " ".join(parts)


# ------------------------------------------------------------------ #
# Public API
# ------------------------------------------------------------------ #

def score_semantic(rendered_images: list[Image.Image], reference_image: Image.Image) -> dict:
    """
    Returns a dict matching the ScoreBlock schema: {score, reason, details}.

    `rendered_images` is a list of ALL rendered GLB views (RGBA PIL images).
    `reference_image` is the preprocessed (background-removed) RGBA source photo.

    The function computes DINOv2 similarity for each rendered view against the
    reference and uses the MAXIMUM similarity (best-matching view) as the score.
    This ensures the semantic score is not penalised by a bad view angle.
    """
    ref_emb = _embed(reference_image)
    model_available = ref_emb is not None

    best_sim  = 0.0
    best_view_idx = 0

    if model_available:
        sims = []
        for img in rendered_images:
            emb = _embed(img)
            sims.append(_cosine(ref_emb, emb) if emb is not None else 0.0)
        best_sim = max(sims) if sims else 0.0
        best_view_idx = int(np.argmax(sims)) if sims else 0

    score = _scale(best_sim) if model_available else 0.0

    # CLIP labels on the reference and best-matching rendered view
    best_render = rendered_images[best_view_idx] if rendered_images else reference_image
    ref_labels  = _top_labels(reference_image)
    rend_labels = _top_labels(best_render)

    # Derive the view name (positional — matches CANDIDATE_VIEWS order)
    try:
        from services.renderer import CANDIDATE_VIEWS
        view_names = list(CANDIDATE_VIEWS.keys())
        best_view_name = view_names[best_view_idx] if best_view_idx < len(view_names) else str(best_view_idx)
    except Exception:
        best_view_name = str(best_view_idx)

    reason = _build_reason(best_sim, score, best_view_name, model_available, ref_labels, rend_labels)

    details = {
        "cosine_similarity":  round(best_sim, 4),
        "best_semantic_view": best_view_name,
        "sim_low_threshold":  _SIM_LOW,
        "sim_high_threshold": _SIM_HIGH,
        "model_available":    model_available,
        "reference_labels":   ref_labels,
        "rendered_labels":    rend_labels,
    }

    return {"score": round(score, 2), "reason": reason, "details": details}
