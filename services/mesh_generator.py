"""
Part B - lightweight, CPU-only "3D generation".

True generative image-to-3D models (TripoSR, Wonder3D, InstantMesh, ...)
need a CUDA GPU with several GB of VRAM to run in reasonable time. The
target machine for this project has **no dedicated GPU** (Intel
integrated graphics only), so instead of pretending to run one of those
models on hardware that cannot realistically support it, this module
implements an honest, explainable, fully-CPU baseline:

    1. Estimate a monocular depth map of the (background-removed) subject.
    2. Build a textured "puffy sticker" relief mesh: a front surface
       displaced by depth, and a back surface, both tapering to zero
       thickness exactly at the silhouette boundary so the two layers
       meet and the resulting mesh is closed.
    3. Add explicit side-wall quads anywhere an "active" grid cell
       borders an inactive one, to properly close any remaining seam.
    4. Bake the original RGBA image as the front-face texture.

This is intentionally simple - the assignment explicitly allows using a
provided/uploaded GLB instead of generating one, and the validation
engine (the actual core of this assignment) works identically either
way. The README documents this design choice and its limitations.
"""
from __future__ import annotations

import logging

import numpy as np
import trimesh
from PIL import Image

from core.config import settings
from core.exceptions import MeshGenerationError

logger = logging.getLogger(__name__)


def _resize_to_grid(arr: np.ndarray, grid_size: int, is_mask: bool) -> np.ndarray:
    img = Image.fromarray(arr)
    resample = Image.NEAREST if is_mask else Image.BILINEAR
    resized = img.resize((grid_size, grid_size), resample)
    return np.array(resized)


def _smooth_falloff_mask(mask: np.ndarray, falloff_px: float) -> np.ndarray:
    try:
        from scipy.ndimage import distance_transform_edt
        dist = distance_transform_edt(mask)
    except ImportError:
        dist = mask.astype(np.float32) * falloff_px
    smooth = np.clip(dist / max(falloff_px, 1e-6), 0.0, 1.0)
    smooth[~mask] = 0.0
    return smooth.astype(np.float32)


def generate_mesh_from_image(
    rgba_image: Image.Image,
    depth_map: np.ndarray,
    grid_size: int | None = None,
) -> trimesh.Trimesh:
    """
    Build a textured relief mesh from a background-removed RGBA image and
    a normalized (0..1) depth map of the same pixel size.
    """
    grid_size = grid_size or settings.MESH_GRID_RESOLUTION
    n = grid_size  # number of cells per side -> (n+1) x (n+1) vertices
    try:
        rgba_arr = np.array(rgba_image.convert("RGBA"))
        h, w = rgba_arr.shape[:2]
        mask_full = rgba_arr[..., 3] > 8

        mask_small = _resize_to_grid(mask_full.astype(np.uint8) * 255, n + 1, is_mask=True) > 127
        depth_small = _resize_to_grid((depth_map * 255).astype(np.uint8), n + 1, is_mask=False).astype(np.float32) / 255.0

        if mask_small.sum() < 9:
            raise MeshGenerationError(
                "The background-removed image has almost no foreground pixels; "
                "cannot build a 3D mesh from an (almost) empty silhouette."
            )

        falloff_px = max(2.0, n * 0.06)
        mask_smooth = _smooth_falloff_mask(mask_small, falloff_px)

        # World-space grid coordinates: largest image dimension maps to 1.0
        aspect_x = w / max(w, h)
        aspect_y = h / max(w, h)
        xs = np.linspace(-aspect_x / 2, aspect_x / 2, n + 1)
        ys = np.linspace(-aspect_y / 2, aspect_y / 2, n + 1)
        grid_x, grid_y = np.meshgrid(xs, ys)  # shape (n+1, n+1), row=y, col=x

        front_z = settings.MESH_DEPTH_SCALE * depth_small * mask_smooth
        back_z = front_z - settings.MESH_BACK_THICKNESS * mask_smooth

        front_pts = np.stack([grid_x, -grid_y, front_z], axis=-1)  # flip y: image rows go down, world Y goes up
        back_pts = np.stack([grid_x, -grid_y, back_z], axis=-1)

        n_verts_layer = (n + 1) * (n + 1)
        front_verts = front_pts.reshape(-1, 3)
        back_verts = back_pts.reshape(-1, 3)
        all_verts = np.concatenate([front_verts, back_verts], axis=0)

        def idx_front(i, j):
            return i * (n + 1) + j

        def idx_back(i, j):
            return n_verts_layer + i * (n + 1) + j

        # Which of the n*n cells are "active" (touch the subject at all).
        m = mask_small
        active = m[0:n, 0:n] | m[0:n, 1:n + 1] | m[1:n + 1, 0:n] | m[1:n + 1, 1:n + 1]
        ii, jj = np.where(active)

        faces = []
        # --- front + back quads for every active cell -----------------
        tl, tr, bl, br = idx_front(ii, jj), idx_front(ii, jj + 1), idx_front(ii + 1, jj), idx_front(ii + 1, jj + 1)
        faces.append(np.stack([tl, bl, tr], axis=1))
        faces.append(np.stack([tr, bl, br], axis=1))

        btl, btr, bbl, bbr = idx_back(ii, jj), idx_back(ii, jj + 1), idx_back(ii + 1, jj), idx_back(ii + 1, jj + 1)
        faces.append(np.stack([btl, btr, bbl], axis=1))
        faces.append(np.stack([btr, bbr, bbl], axis=1))

        # --- side walls wherever an active cell borders an inactive one
        def add_walls(shift_i, shift_j, edge_a, edge_b):
            """edge_a/edge_b are (i,j) offsets of the two grid points that
            make up the shared edge between a cell and its neighbour."""
            ni, nj = ii + shift_i, jj + shift_j
            in_bounds = (ni >= 0) & (ni < n) & (nj >= 0) & (nj < n)
            neighbour_inactive = np.ones_like(ii, dtype=bool)
            neighbour_inactive[in_bounds] = ~active[ni[in_bounds], nj[in_bounds]]
            sel = neighbour_inactive
            if not np.any(sel):
                return
            ai, aj = ii[sel], jj[sel]
            p1i, p1j = ai + edge_a[0], aj + edge_a[1]
            p2i, p2j = ai + edge_b[0], aj + edge_b[1]
            f1, f2 = idx_front(p1i, p1j), idx_front(p2i, p2j)
            b1, b2 = idx_back(p1i, p1j), idx_back(p2i, p2j)
            faces.append(np.stack([f1, f2, b2], axis=1))
            faces.append(np.stack([f1, b2, b1], axis=1))

        add_walls(0, -1, (0, 0), (1, 0))   # left edge,  neighbour = cell to the left
        add_walls(0, 1, (0, 1), (1, 1))    # right edge, neighbour = cell to the right
        add_walls(-1, 0, (0, 0), (0, 1))   # top edge,   neighbour = cell above
        add_walls(1, 0, (1, 0), (1, 1))    # bottom edge,neighbour = cell below

        all_faces = np.concatenate(faces, axis=0)

        # --- UVs: front layer maps directly to image pixels, back layer
        # reuses the same texture (a known, documented simplification).
        u = np.linspace(0, 1, n + 1)
        v = np.linspace(1, 0, n + 1)
        uv_x, uv_y = np.meshgrid(u, v)
        front_uv = np.stack([uv_x, uv_y], axis=-1).reshape(-1, 2)
        all_uv = np.concatenate([front_uv, front_uv], axis=0)

        texture_image = Image.fromarray(rgba_arr).convert("RGB")
        material = trimesh.visual.texture.SimpleMaterial(image=texture_image)
        visual = trimesh.visual.TextureVisuals(uv=all_uv, image=texture_image, material=material)

        mesh = trimesh.Trimesh(vertices=all_verts, faces=all_faces, visual=visual, process=False)
        mesh.remove_unreferenced_vertices()
        try:
            trimesh.repair.fix_normals(mesh, multibody=True)
        except Exception as exc:  # noqa: BLE001 - normal-fixing is best-effort
            logger.debug("fix_normals best-effort step failed: %s", exc)

        logger.info(
            "Generated relief mesh: %d vertices, %d faces (grid=%dx%d, watertight=%s)",
            len(mesh.vertices), len(mesh.faces), n, n, bool(mesh.is_watertight),
        )
        return mesh

    except MeshGenerationError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Mesh generation failed")
        raise MeshGenerationError(f"Failed to generate 3D mesh: {exc}") from exc


def export_glb(mesh: trimesh.Trimesh, path) -> None:
    try:
        mesh.export(str(path), file_type="glb")
    except Exception as exc:  # noqa: BLE001
        raise MeshGenerationError(f"Failed to export mesh to GLB: {exc}") from exc
