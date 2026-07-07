"""
Mesh renderer used purely for *validation* (silhouette / texture / color
comparison against the source photo) - not for the optional 3D preview
in the UI (the browser can preview a GLB on its own if needed).

Design choice: this is a small, dependency-free orthographic software
rasterizer (numpy + Pillow only). We deliberately avoid pyrender/OpenGL
here because this project targets machines that may not have a reliable
OpenGL context available in every environment it might be run in
(headless servers, certain containers, etc.), and a correct, predictable,
pure-Python renderer is more important for a fair, reproducible scoring
pipeline than photorealistic shading. Shading is intentionally flat /
unlit (we sample the texture color directly) since we are comparing
*surface color and silhouette*, not lighting.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np
import trimesh
from PIL import Image

from core.config import settings
from core.exceptions import RenderingError

logger = logging.getLogger(__name__)

# 6 axis-aligned candidate views tried during auto view-selection.
# Each is a 3x3 rotation matrix applied to mesh vertices before an
# orthographic projection onto the (new) XY plane, looking down -Z.
def _rot_x(deg):
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(deg):
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


CANDIDATE_VIEWS = {
    # Axis-aligned (orthographic) views
    "front":  np.eye(3),
    "back":   _rot_y(180),
    "left":   _rot_y(90),
    "right":  _rot_y(-90),
    "top":    _rot_x(90),
    "bottom": _rot_x(-90),
    # Isometric / diagonal views — closer to real-world photography angles.
    # These are essential for semantic matching against real photos, which
    # are almost never taken from a pure axis-aligned orthographic direction.
    "iso_front_left":  _rot_y(45)  @ _rot_x(-30),
    "iso_front_right": _rot_y(-45) @ _rot_x(-30),
    "iso_back_left":   _rot_y(135) @ _rot_x(-30),
    "iso_back_right":  _rot_y(-135) @ _rot_x(-30),
}


def _get_face_colors(mesh: trimesh.Trimesh) -> np.ndarray:
    """
    Returns one RGB color per face (uint8, shape [F,3]) by sampling the
    mesh's texture/vertex colors at each face's centroid UV/color. This
    is a flat-color-per-triangle approximation, which is fast, simple,
    and plenty accurate at the resolutions used here (mesh is fairly
    fine-grained relative to render size).
    """
    n_faces = len(mesh.faces)
    try:
        visual = mesh.visual
        if hasattr(visual, "uv") and visual.uv is not None and hasattr(visual, "material"):
            uv = visual.uv
            material = visual.material
            image = getattr(material, "image", None)
            if image is None and hasattr(material, "baseColorTexture"):
                image = material.baseColorTexture
            if image is not None and uv is not None and len(uv) == len(mesh.vertices):
                tex = np.array(image.convert("RGB"))
                th, tw = tex.shape[0], tex.shape[1]
                face_uv = uv[mesh.faces].mean(axis=1)  # (F,2) centroid uv per face
                px = np.clip((face_uv[:, 0] * (tw - 1)).astype(int), 0, tw - 1)
                py = np.clip(((1 - face_uv[:, 1]) * (th - 1)).astype(int), 0, th - 1)
                return tex[py, px]
        if hasattr(visual, "vertex_colors") and visual.vertex_colors is not None and len(visual.vertex_colors) == len(mesh.vertices):
            vc = np.array(visual.vertex_colors)[:, :3]
            return vc[mesh.faces].mean(axis=1).astype(np.uint8)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not derive per-face colors from texture/vertex-colors: %s", exc)

    # No usable color/texture information at all -> neutral grey so the
    # silhouette is still renderable (texture score will reflect "no
    # texture present" separately).
    return np.tile(np.array([[160, 160, 160]], dtype=np.uint8), (n_faces, 1))


def _project(verts: np.ndarray, rotation: np.ndarray, canvas_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Orthographic projection shared by both the fast silhouette-only pass
    and the full z-buffered rasterizer, so the two always agree on
    framing/scale (otherwise the view chosen by the cheap pass could be
    cropped differently than the final detailed render).
    """
    verts = verts @ rotation.T
    mins = verts.min(axis=0)
    maxs = verts.max(axis=0)
    extent = max(maxs[0] - mins[0], maxs[1] - mins[1], 1e-6)
    margin = extent * 0.12
    extent_padded = extent + 2 * margin
    center = (mins[:2] + maxs[:2]) / 2.0

    scale = (canvas_size - 1) / extent_padded

    sx = (verts[:, 0] - center[0]) * scale + canvas_size / 2.0
    sy = canvas_size / 2.0 - (verts[:, 1] - center[1]) * scale  # flip: +Y up -> row decreases
    sz = verts[:, 2]
    return sx, sy, sz


def _fast_silhouette_render(mesh: trimesh.Trimesh, rotation: np.ndarray, canvas_size: int) -> np.ndarray:
    """
    Cheap silhouette-only render used purely during the 6-view trial
    selection. The silhouette (union of all projected faces) does not
    depend on draw order/depth, so unlike the full rasterizer we can
    hand *all* faces to a single OpenCV fillPoly call instead of looping
    per-face in Python - this is what makes the multi-view trial pass
    fast enough to run 6x per validation on a CPU-only machine.
    """
    sx, sy, _ = _project(mesh.vertices, rotation, canvas_size)
    tris = np.stack([sx[mesh.faces], sy[mesh.faces]], axis=-1).astype(np.int32)  # (F,3,2)
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    cv2.fillPoly(canvas, list(tris), 255)
    return canvas


def _compute_face_normals(mesh: trimesh.Trimesh, rotation: np.ndarray) -> np.ndarray:
    """
    Compute per-face surface normals in the rotated camera space.
    Returns an (F, 3) float array of unit normals.
    """
    verts_rot = mesh.vertices @ rotation.T          # (V, 3) — rotated
    v0 = verts_rot[mesh.faces[:, 0]]               # (F, 3)
    v1 = verts_rot[mesh.faces[:, 1]]
    v2 = verts_rot[mesh.faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)           # (F, 3)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.where(norms < 1e-10, 1.0, norms)    # avoid div-by-zero
    return normals / norms


def _shade_colors(face_colors: np.ndarray, face_normals: np.ndarray) -> np.ndarray:
    """
    Apply a simple 3-point Lambertian shading to face_colors.

    Light setup (in camera / rotated-mesh space, where +Z faces the viewer):
      Key   light: front-top-right,  intensity 0.60
      Fill  light: front-top-left,   intensity 0.25
      Back  light: back-bottom,      intensity 0.10
      Ambient:                        0.25
    Total ambient + max diffuse sums to > 1.0 so the output is clamped.
    """
    l_key  = np.array([ 0.5,  0.8,  1.0], dtype=np.float32); l_key  /= np.linalg.norm(l_key)
    l_fill = np.array([-0.6,  0.5,  0.7], dtype=np.float32); l_fill /= np.linalg.norm(l_fill)
    l_back = np.array([ 0.0, -0.5, -1.0], dtype=np.float32); l_back /= np.linalg.norm(l_back)

    d_key  = np.clip(face_normals @ l_key,  0.0, 1.0)   # (F,)
    d_fill = np.clip(face_normals @ l_fill, 0.0, 1.0)
    d_back = np.clip(face_normals @ l_back, 0.0, 1.0)

    shading = (0.25 + 0.60 * d_key + 0.25 * d_fill + 0.10 * d_back).clip(0.0, 1.2)  # (F,)
    shaded  = (face_colors.astype(np.float32) * shading[:, np.newaxis]).clip(0, 255).astype(np.uint8)
    return shaded


def _rasterize(mesh: trimesh.Trimesh, rotation: np.ndarray, canvas_size: int) -> np.ndarray:
    """Orthographic, flat-shaded, z-buffered render -> RGBA uint8 array."""
    faces = mesh.faces
    face_colors = _get_face_colors(mesh)

    sx, sy, sz = _project(mesh.vertices, rotation, canvas_size)

    rgba = np.zeros((canvas_size, canvas_size, 4), dtype=np.uint8)
    zbuffer = np.full((canvas_size, canvas_size), -np.inf, dtype=np.float32)

    tri_x = sx[faces]   # (F,3)
    tri_y = sy[faces]
    tri_z = sz[faces]

    x_min = np.clip(np.floor(tri_x.min(axis=1)).astype(int), 0, canvas_size - 1)
    x_max = np.clip(np.ceil(tri_x.max(axis=1)).astype(int), 0, canvas_size - 1)
    y_min = np.clip(np.floor(tri_y.min(axis=1)).astype(int), 0, canvas_size - 1)
    y_max = np.clip(np.ceil(tri_y.max(axis=1)).astype(int), 0, canvas_size - 1)

    for f in range(len(faces)):
        x0, x1 = x_min[f], x_max[f]
        y0, y1 = y_min[f], y_max[f]
        if x1 < x0 or y1 < y0:
            continue
        x_coords = np.arange(x0, x1 + 1) + 0.5
        y_coords = np.arange(y0, y1 + 1) + 0.5
        if x_coords.size == 0 or y_coords.size == 0:
            continue
        px, py = np.meshgrid(x_coords, y_coords)

        ax, ay = tri_x[f, 0], tri_y[f, 0]
        bx, by = tri_x[f, 1], tri_y[f, 1]
        cx, cy = tri_x[f, 2], tri_y[f, 2]

        denom = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(denom) < 1e-9:
            continue

        w1 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / denom
        w2 = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / denom
        w0 = 1.0 - w1 - w2

        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not np.any(inside):
            continue

        depth = w0 * tri_z[f, 0] + w1 * tri_z[f, 1] + w2 * tri_z[f, 2]
        sub_y, sub_x = np.where(inside)
        gy = y0 + sub_y
        gx = x0 + sub_x
        d = depth[sub_y, sub_x]

        closer = d > zbuffer[gy, gx]
        if not np.any(closer):
            continue
        gy, gx, d = gy[closer], gx[closer], d[closer]
        zbuffer[gy, gx] = d
        rgba[gy, gx, :3] = face_colors[f]
        rgba[gy, gx, 3] = 255

    return rgba


def _rasterize_lit(mesh: trimesh.Trimesh, rotation: np.ndarray, canvas_size: int) -> np.ndarray:
    """
    Lambertian-shaded, z-buffered render -> RGBA uint8 array.

    Identical to _rasterize() but applies 3-point lighting via _shade_colors()
    so that the output has realistic depth cues.  This is used ONLY for the
    semantic comparison renders passed to DINOv2/CLIP; structural scoring
    (silhouette IoU, SSIM, Delta-E) still uses the flat-shaded _rasterize()
    so that color/texture comparison is not confused by lighting gradients.
    """
    faces      = mesh.faces
    face_colors = _get_face_colors(mesh)
    face_normals = _compute_face_normals(mesh, rotation)
    face_colors  = _shade_colors(face_colors, face_normals)

    sx, sy, sz = _project(mesh.vertices, rotation, canvas_size)

    rgba    = np.zeros((canvas_size, canvas_size, 4), dtype=np.uint8)
    zbuffer = np.full((canvas_size, canvas_size), -np.inf, dtype=np.float32)

    tri_x = sx[faces]
    tri_y = sy[faces]
    tri_z = sz[faces]

    x_min = np.clip(np.floor(tri_x.min(axis=1)).astype(int), 0, canvas_size - 1)
    x_max = np.clip(np.ceil(tri_x.max(axis=1)).astype(int), 0, canvas_size - 1)
    y_min = np.clip(np.floor(tri_y.min(axis=1)).astype(int), 0, canvas_size - 1)
    y_max = np.clip(np.ceil(tri_y.max(axis=1)).astype(int), 0, canvas_size - 1)

    for f in range(len(faces)):
        x0, x1 = x_min[f], x_max[f]
        y0, y1 = y_min[f], y_max[f]
        if x1 < x0 or y1 < y0:
            continue
        x_coords = np.arange(x0, x1 + 1) + 0.5
        y_coords = np.arange(y0, y1 + 1) + 0.5
        if x_coords.size == 0 or y_coords.size == 0:
            continue
        px, py = np.meshgrid(x_coords, y_coords)

        ax, ay = tri_x[f, 0], tri_y[f, 0]
        bx, by = tri_x[f, 1], tri_y[f, 1]
        cx, cy = tri_x[f, 2], tri_y[f, 2]

        denom = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(denom) < 1e-9:
            continue

        w1 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / denom
        w2 = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / denom
        w0 = 1.0 - w1 - w2

        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not np.any(inside):
            continue

        depth = w0 * tri_z[f, 0] + w1 * tri_z[f, 1] + w2 * tri_z[f, 2]
        sub_y, sub_x = np.where(inside)
        gy = y0 + sub_y
        gx = x0 + sub_x
        d  = depth[sub_y, sub_x]

        closer = d > zbuffer[gy, gx]
        if not np.any(closer):
            continue
        gy, gx, d = gy[closer], gx[closer], d[closer]
        zbuffer[gy, gx] = d
        rgba[gy, gx, :3] = face_colors[f]
        rgba[gy, gx, 3]  = 255

    return rgba


def _quick_silhouette_iou(rendered_alpha: np.ndarray, reference_mask: np.ndarray) -> float:
    a = rendered_alpha > 0
    b = reference_mask > 0
    # Normalize both to the same bounding-box-fitted canvas before IoU so
    # the comparison is about *shape*, not absolute scale/position.
    from utils.image_utils import bounding_box

    def crop_resize(mask, size=64):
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

    a_n, b_n = crop_resize(a), crop_resize(b)
    inter = np.logical_and(a_n, b_n).sum()
    union = np.logical_or(a_n, b_n).sum()
    return float(inter / union) if union > 0 else 0.0


def simplify_and_color_mesh(mesh: trimesh.Trimesh, max_faces: int = 60000) -> trimesh.Trimesh:
    """
    Simplifies a high-polygon mesh to avoid high RAM/CPU usage during software rendering,
    while preserving its colors by mapping them from the original mesh using a cKDTree.
    """
    if len(mesh.faces) <= max_faces:
        return mesh

    logger.info("Mesh has %d faces. Simplifying to %d faces for rendering.", len(mesh.faces), max_faces)
    try:
        original_vertices = mesh.vertices.copy()
        
        # Get original vertex colors by converting visuals to vertex colors
        original_colors = None
        if hasattr(mesh.visual, "to_color"):
            original_colors = mesh.visual.to_color().vertex_colors
        
        # Decimate the mesh
        simplified_mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
        
        # Map colors back using cKDTree
        if original_colors is not None and len(simplified_mesh.vertices) > 0:
            from scipy.spatial import cKDTree
            tree = cKDTree(original_vertices)
            _, indices = tree.query(simplified_mesh.vertices)
            simplified_mesh.visual = trimesh.visual.ColorVisuals(vertex_colors=original_colors[indices])
            
        return simplified_mesh
    except Exception as exc:
        logger.warning("Mesh simplification or color mapping failed, using original mesh: %s", exc)
        return mesh


def render_mesh(
    mesh: trimesh.Trimesh,
    reference_mask: np.ndarray,
    canvas_size: int | None = None,
    auto_select_view: bool = True,
) -> tuple[Image.Image, str]:
    """
    Render `mesh` and return (rgba_PIL_image, view_name_used).

    If `auto_select_view` is True, all 6 axis-aligned candidate views are
    quickly test-rendered at low resolution and the one whose silhouette
    best matches `reference_mask` (by IoU) is chosen for the final,
    full-resolution render. This lets the validator cope reasonably with
    GLBs uploaded in an arbitrary/unknown orientation.
    """
    canvas_size = canvas_size or settings.RENDER_SIZE
    try:
        if len(mesh.faces) == 0:
            raise RenderingError("Mesh has no faces to render.")

        # Simplify high-polygon meshes for validation rendering to avoid high RAM / CPU usage in python rasterizer
        mesh = simplify_and_color_mesh(mesh, max_faces=60000)

        best_view_name = "front"
        if auto_select_view and len(CANDIDATE_VIEWS) > 1:
            best_iou = -1.0
            trial_size = settings.AUTO_VIEW_TRIAL_SIZE
            for name, rot in CANDIDATE_VIEWS.items():
                try:
                    trial_alpha = _fast_silhouette_render(mesh, rot, trial_size)
                    iou = _quick_silhouette_iou(trial_alpha, reference_mask)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("View trial '%s' failed: %s", name, exc)
                    continue
                if iou > best_iou:
                    best_iou = iou
                    best_view_name = name
            logger.info("Auto view-selection chose '%s' view (trial IoU=%.3f)", best_view_name, best_iou)

        rotation = CANDIDATE_VIEWS.get(best_view_name, np.eye(3))
        rgba_arr = _rasterize(mesh, rotation, canvas_size)
        return Image.fromarray(rgba_arr, mode="RGBA"), best_view_name

    except RenderingError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Rendering failed")
        raise RenderingError(f"Failed to render mesh for comparison: {exc}") from exc
