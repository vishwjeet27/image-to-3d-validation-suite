"""
Mesh loading helpers.

A `.glb` file can contain either a single mesh or a whole `trimesh.Scene`
graph with multiple sub-meshes/materials. For validation purposes we want
one flat `trimesh.Trimesh` to run integrity checks and rendering on, so
this module collapses whatever comes in into that shape, as robustly as
possible, with a sane fallback if texture-preserving concatenation fails.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import trimesh

from core.exceptions import MeshLoadError

logger = logging.getLogger(__name__)


def load_single_mesh(glb_path: str | Path) -> trimesh.Trimesh:
    """Load a GLB file and return a single, flattened trimesh.Trimesh."""
    glb_path = str(glb_path)
    try:
        loaded = trimesh.load(glb_path, force=None, process=False)
    except Exception as exc:  # noqa: BLE001 - want to wrap any parser error
        raise MeshLoadError(f"Could not parse GLB file: {exc}") from exc

    mesh = _flatten(loaded)

    if mesh is None or len(mesh.vertices) == 0:
        raise MeshLoadError("The GLB file does not contain any usable geometry.")

    return mesh


def _flatten(loaded) -> trimesh.Trimesh | None:
    if isinstance(loaded, trimesh.Trimesh):
        return loaded

    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        if not geoms:
            return None
        if len(geoms) == 1:
            return geoms[0]

        # Convert all to vertex-colored meshes first, so concatenate can merge their colors cleanly
        processed_geoms = []
        for g in geoms:
            if not isinstance(g, trimesh.Trimesh):
                continue
            if hasattr(g, "visual") and hasattr(g.visual, "to_color"):
                try:
                    g_colored = g.copy()
                    g_colored.visual = g.visual.to_color()
                    processed_geoms.append(g_colored)
                except Exception as exc:
                    logger.debug("Failed to convert sub-mesh visual to color: %s", exc)
                    processed_geoms.append(g)
            else:
                processed_geoms.append(g)

        try:
            combined = trimesh.util.concatenate(processed_geoms)
            if isinstance(combined, trimesh.Trimesh) and len(combined.vertices) > 0:
                return combined
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not concatenate scene geometries (%s); using largest sub-mesh instead.", exc)
        return max(geoms, key=lambda g: len(g.faces) if hasattr(g, "faces") else 0)

    return None


def get_texture_image(mesh: trimesh.Trimesh) -> np.ndarray | None:
    """Return the baked texture image of a mesh as an RGB uint8 array, or None."""
    try:
        visual = mesh.visual
        if hasattr(visual, "material") and visual.material is not None:
            material = visual.material
            image = getattr(material, "image", None) or getattr(material, "baseColorTexture", None)
            if image is not None:
                arr = np.array(image.convert("RGB"))
                return arr
        # Check vertex colors directly
        if hasattr(visual, "vertex_colors") and visual.vertex_colors is not None and len(visual.vertex_colors) > 0:
            if getattr(visual, "defined", False):
                return np.array(visual.vertex_colors)[:, :3].astype(np.uint8).reshape(1, -1, 3)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not extract texture image: %s", exc)
    return None


def has_any_color_information(mesh: trimesh.Trimesh) -> bool:
    return get_texture_image(mesh) is not None
