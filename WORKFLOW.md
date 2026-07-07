# Image-to-3D Object Validation Pipeline Workflow Document

This document provides a comprehensive, detailed technical specification of the end-to-end execution flow, algorithms, parameters, and scoring logic governing the Image-to-3D Validation Pipeline system.

---

## 1. High-Level System Architecture

The application is structured as a client-server architecture. The FastAPI backend orchestrates heavy computations, deep learning inferences, mesh parsing, and software rasterization. The client frontend displays resource metrics, allows manual background removal triggers, provides interactive 3D model previews using `<model-viewer>`, and shows a 6-angle candidates thumbnail switcher.

### System Flow Diagram

```mermaid
graph TD
    A[Upload Reference Image] --> B[Background Isolation]
    B -->|RMBG-2.0 / GrabCut Fallback| C[Transparent RGBA Image]
    C --> D[Generate or Upload GLB Model]
    D -->|model-viewer Preview| E[Trigger Validation API]
    E --> F[Auto View-Selection]
    F -->|6-Angle low-res rendering & IoU| G[Determine Best Angle]
    G --> H[Decimation & cKDTree Color Recovery]
    H --> I[Execute 4-Dimensional Scoring Scanners]
    I --> J[Return Validation Response & Views URLs]
    J --> K[Update Frontend Results Cards & Thumbnail Switcher]
```

---

## 2. Step-by-Step Technical Execution Workflow

### Step 1: Background Removal (Foreground Isolation)
- **Objective**: Segregate the foreground subject from the uploaded reference photo, producing a transparent RGBA image mask.
- **Inference Model**: BiRefNet (`briaai/RMBG-2.0`), loaded lazily upon the first request.
- **Inference Execution**:
  1. The uploaded file is verified to be a valid image format.
  2. The image is resized to 1024x1024 pixels, normalized, and formatted as a PyTorch tensor.
  3. The model outputs a probability mask representing foreground confidence.
  4. Values above a threshold (confidence > 0.03) are assigned to the alpha channel, creating a clean RGBA PNG file.
- **Classical Fallback**: If `torch` or `transformers` are missing, or if loading weights fails, the system executes an automated OpenCV `GrabCut` segmentation. The image is cropped, a bounding box margin is estimated, and 5 iterations of GrabCut segment foreground from background.

### Step 2: 3D Asset Loading and Generation
- **Path A: Automatic Mesh Generation (Naive)**:
  1. Monocular depth estimation is performed using the `Depth-Anything-V2-Small-hf` model (or a synthetic radial gradient fallback).
  2. The depth map (normalized from 0 to 1) is converted into a 3D relief mesh grid of dimensions `MESH_GRID_RESOLUTION x MESH_GRID_RESOLUTION` (default 128x128).
  3. Vertices are mapped to 3D space: X and Y coordinates map to the pixel grid, and Z coordinates are scaled using depth values multiplied by `MESH_DEPTH_SCALE` (default 0.35).
  4. A thin back surface is generated, and explicit side walls are constructed to close the mesh.
  5. Textures are baked into vertex colors by sampling pixel colors at corresponding UV coordinates.
  6. The final model is saved to the session directory in GLB format.
- **Path B: User Upload**:
  - The user uploads an externally generated GLB or GLTF asset.
  - The API verifies that the file parses successfully via `trimesh` before saving it to disk as `model.glb`.

### Step 3: Run Validation (Part B Core)

When validation is triggered, the system simplifes the mesh, renders orthographic views, and executes the scoring calculators:

#### 1. Mesh Simplification and Color Recovery
- To prevent CPU thread blocking and memory exhaustion in the Python rasterizer, high-polygon meshes are simplified to a target limit of `60,000` faces using quadric decimation.
- Since standard simplification algorithms drop vertex colors and UV textures, we run an automated color recovery step:
  1. Before decimation, original vertex coordinates and visual colors are extracted.
  2. After decimation, a `scipy.spatial.cKDTree` is constructed using the original vertex positions.
  3. The decimated vertices are queried against the KD-tree to map each vertex to its nearest original neighbor, restoring colors perfectly.

#### 2. Auto View-Selection
- Since uploaded GLB files can be in an arbitrary orientation, the system automatically selects the camera angle that best matches the reference photo.
- It tests 6 axis-aligned camera configurations: `front`, `back`, `left`, `right`, `top`, and `bottom`.
- For each view, it performs a fast low-resolution (96x96) silhouette render using OpenCV `fillPoly`.
- It evaluates the **Intersection-over-Union (IoU)** of each low-res silhouette versus the reference image mask:
  $$\text{IoU} = \frac{\text{Area of Overlap}}{\text{Area of Union}}$$
- The view direction that yields the maximum IoU is selected as the primary orientation for structural validation (`view_used`).

#### 3. Pure-Python Software Rasterization
- To ensure execution compatibility on headless servers lacking OpenGL contexts, we utilize a custom-built, Z-buffered orthographic software rasterizer:
  - **Flat Shader (`_rasterize`)**: Directly samples the baked vertex colors or materials. Used for structural metrics (IoU, SSIM, Delta-E) so shadows/lighting do not skew pixel-level comparison.
  - **Lambertian Shader (`_rasterize_lit`)**: Applies a 3-point lighting setup (key, fill, back lights) to produce depth cues. Used exclusively for semantic similarity matching.

---

## 3. Scoring Metrics and Formulations

The validation response combines four sub-scores into a single weighted score:

$$\text{Overall Score} = 0.30 \times \text{Semantic} + 0.25 \times \text{Geometry} + 0.25 \times \text{Texture} + 0.20 \times \text{Color}$$

### 1. Semantic Scorer (30% Weight)
- **Objective**: Verify that the 3D model represents the same object category as the reference photo.
- **Algorithm**:
  1. The preprocessed reference image and the lit renders from 6 candidate views (excluding top/bottom) are cropped to their bounding boxes and letterboxed on a **solid white background** at 256x256 resolution. (White backgrounds are critical to match the image distribution seen by pretrained vision models during training).
  2. Normalised CLS-token embeddings are computed for each view using DINOv2 (`facebook/dinov2-base`).
  3. The maximum cosine similarity between the reference embedding and the rendered embeddings determines the raw score.
  4. The similarity is scaled from a low threshold `_SIM_LOW = 0.10` to a high threshold `_SIM_HIGH = 0.92` to compute the 0-100 score:
     $$\text{Semantic Score} = \text{max}\left(0.0, \text{min}\left(100.0, \frac{\text{cosine} - 0.10}{0.92 - 0.10} \times 100\right)\right)$$
  5. The zero-shot labeling model CLIP (`openai/clip-vit-base-patch32`) identifies the top-3 categorizations from an 80-object vocabulary for both reference and render, writing them to the response diagnostic reason string.
- **Hard-Fail Rule**: If the semantic score falls below `25.0` (indicating a complete mismatch), the overall score is immediately capped at **`20.0`**.

### 2. Geometry Scorer (25% Weight)
- Consists of two equally weighted sub-components:
  - **Mesh Integrity (50%)**: Evaluates topological validity:
    - **Watertightness check**: Penalty of `-25` if the mesh is not closed/watertight.
    - **Normal consistency**: Penalty of `-20` if face normals are inconsistent.
    - **Degenerate faces**: Up to `-30` based on the ratio of zero-area faces.
    - **Disconnected bodies**: Penalty of `-5` per separate body (up to `-20`).
    - **Spikes check**: Up to `-15` penalty if vertex distances from the centroid are statistical outliers.
  - **Silhouette Matching (50%)**: Evaluates the normalized Intersection-over-Union (IoU) of the rendered primary view mask versus the reference mask:
    $$\text{Silhouette Score} = \text{IoU} \times 100$$

### 3. Texture Scorer (25% Weight)
- Formulated as:
  $$\text{Texture Score} = 0.20 \times \text{Presence} + 0.65 \times \text{SSIM} + 0.15 \times \text{Detail}$$
  - **Presence (20%)**: Returns `100.0` if the mesh has textures or vertex colors, else `0.0`.
  - **SSIM (65%)**: Computes the Structural Similarity Index (SSIM) in grayscale inside the bounding-box union of the overlapping masks, mapped from range `[0.2, 0.7]` to `[0.0, 100.0]`.
  - **Detail (15%)**: Measures local-block standard deviation ratios to compare high-frequency details. If the reference detail is non-zero:
    $$\text{Ratio} = \frac{\text{Render Detail}}{\text{Reference Detail}}$$
    $$\text{Detail Score} = 100.0 \times \exp(-|\ln(\text{Ratio})|)$$

### 4. Color Scorer (20% Weight)
- Evaluates average perceptual color similarity in CIELAB color space:
  1. The reference and render are cropped to their bounding-box overlap region.
  2. RGB colors are converted to CIELAB space.
  3. The CIE76 Delta-E ($dE$) color difference is computed for each overlapping pixel:
     $$dE = \sqrt{(L^*_1 - L^*_2)^2 + (a^*_1 - a^*_2)^2 + (b^*_1 - b^*_2)^2}$$
  4. The average Delta-E is mapped to a 0-100 score:
     $$\text{Color Score} = \text{max}\left(0.0, 100.0 - \text{mean}(dE) \times \text{COLOR\_DELTA\_E\_SCALE}\right)$$
     where `COLOR_DELTA_E_SCALE = 1.2` is configured to calibrate differences between flat-rendered colors and realistic, shaded reference photos.
