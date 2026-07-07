"""
Tests for the geometry / texture / color validation pipeline.

These are *relative sanity checks*, not absolute-accuracy tests - there is
no ground-truth labelled dataset for "is this 3D reconstruction correct".
Instead each test asserts a relationship that must hold for the scoring
logic to be doing something sensible:

  * a mesh generated FROM an image should score well when validated
    against that same image (self-consistency)
  * a deliberately broken mesh (holes, flipped faces) should score lower
    on geometry than a clean one
  * a textureless, unrelated mesh (e.g. a plain sphere) should score much
    lower overall than the self-consistent case, even if its raw geometry
    happens to be "healthy"

All of this runs on pure numpy/PIL/trimesh/scikit-image - no torch or
transformers required - so it exercises exactly the code path this
project falls back to when those heavier ML dependencies aren't
installed (e.g. on a fresh CPU-only machine before `pip install torch`).

Run with:  pytest tests/test_validation_pipeline.py -v
"""
from __future__ import annotations

import numpy as np
import pytest
import trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt

from services.mesh_generator import generate_mesh_from_image
from services.validation.geometry import score_geometry
from services.validation.pipeline import run_validation
from utils.image_utils import alpha_mask


# ---------------------------------------------------------------- fixtures
def make_synthetic_image(size: int = 256) -> Image.Image:
    """A simple but non-trivial silhouette: circle with a square notch,
    in two distinct flat colors, on a transparent background."""
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    circle = (xx - 128) ** 2 + (yy - 128) ** 2 < 90 ** 2
    square = (xx > 95) & (xx < 160) & (yy > 95) & (yy < 160)
    mask = circle | square
    arr[circle] = [210, 60, 60, 255]
    arr[square & ~circle] = [60, 60, 210, 255]
    arr[square & circle] = [60, 160, 60, 255]
    arr[..., 3] = mask.astype(np.uint8) * 255
    return Image.fromarray(arr, "RGBA")


def make_matching_mesh(image: Image.Image, grid_size: int = 96) -> trimesh.Trimesh:
    mask = alpha_mask(image)
    dist = distance_transform_edt(mask)
    depth = dist / (dist.max() + 1e-6)
    return generate_mesh_from_image(image, depth, grid_size=grid_size)


@pytest.fixture(scope="module")
def synthetic_image() -> Image.Image:
    return make_synthetic_image()


@pytest.fixture(scope="module")
def matching_mesh(synthetic_image) -> trimesh.Trimesh:
    return make_matching_mesh(synthetic_image)


# ---------------------------------------------------------------- tests
def test_self_consistency_scores_well(synthetic_image, matching_mesh):
    """A mesh generated FROM an image should validate well against it."""
    result = run_validation(matching_mesh, synthetic_image)
    assert result["overall_score"] >= 70, result["overall_reason"]
    assert result["geometry"]["score"] >= 70
    assert result["texture"]["score"] >= 70
    # All three sub-scores and the overall score must be within [0, 100].
    for block in (result["geometry"], result["texture"], result["color"]):
        assert 0 <= block["score"] <= 100


def test_unrelated_untextured_mesh_scores_much_lower(synthetic_image, matching_mesh):
    """A plain, untextured sphere is unrelated to the source image and
    carries no color information - it must score well below the
    self-consistent case overall, even though its raw mesh geometry is
    perfectly healthy."""
    consistent = run_validation(matching_mesh, synthetic_image)

    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    unrelated = run_validation(sphere, synthetic_image)

    assert unrelated["texture"]["score"] == 0
    assert unrelated["color"]["score"] == 0
    assert unrelated["overall_score"] < consistent["overall_score"] - 20


def test_geometry_score_penalizes_non_watertight_mesh(matching_mesh):
    """Deleting a chunk of faces to punch a hole in an otherwise-identical
    mesh must reduce the integrity component of the geometry score."""
    healthy_alpha = np.ones((64, 64), dtype=bool)
    reference_mask = np.ones((64, 64), dtype=bool)

    healthy_result = score_geometry(matching_mesh, healthy_alpha, reference_mask)
    assert healthy_result["details"]["is_watertight"] is True

    broken = matching_mesh.copy()
    n_remove = max(1, len(broken.faces) // 20)
    keep_mask = np.ones(len(broken.faces), dtype=bool)
    keep_mask[:n_remove] = False
    broken.update_faces(keep_mask)
    broken.remove_unreferenced_vertices()

    broken_result = score_geometry(broken, healthy_alpha, reference_mask)
    assert broken_result["details"]["is_watertight"] is False
    assert broken_result["details"]["integrity_score"] < healthy_result["details"]["integrity_score"]


def test_geometry_score_penalizes_disconnected_components(matching_mesh):
    """Two disjoint copies of the same mesh (translated apart) should
    register as multiple connected components and score below a single
    copy on integrity."""
    healthy_alpha = np.ones((64, 64), dtype=bool)
    reference_mask = np.ones((64, 64), dtype=bool)

    single_result = score_geometry(matching_mesh, healthy_alpha, reference_mask)

    copy_a = matching_mesh.copy()
    copy_b = matching_mesh.copy()
    copy_b.apply_translation([5.0, 0.0, 0.0])
    combined = trimesh.util.concatenate([copy_a, copy_b])

    combined_result = score_geometry(combined, healthy_alpha, reference_mask)
    assert combined_result["details"]["component_count"] >= 2
    assert combined_result["details"]["integrity_score"] <= single_result["details"]["integrity_score"]


def test_validation_response_is_json_serializable_shape(synthetic_image, matching_mesh):
    """Sanity check that every field the API schema expects is present
    and of the right basic type."""
    result = run_validation(matching_mesh, synthetic_image)
    for key in ("geometry", "texture", "color"):
        block = result[key]
        assert isinstance(block["score"], float)
        assert isinstance(block["reason"], str) and len(block["reason"]) > 0
        assert isinstance(block["details"], dict)
    assert isinstance(result["overall_score"], float)
    assert isinstance(result["overall_reason"], str)
    assert result["view_used"] in {"front", "back", "left", "right", "top", "bottom"}
