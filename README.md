# Image-to-3D Object Validation Pipeline

This repository houses the backend service, API endpoints, and quantitative validation suite for the Image-to-3D Validation Pipeline. The system is designed to preprocess reference images, generate a naive 3D mesh model, accept user-uploaded 3D assets, and perform a quantitative four-dimensional validation analysis comparing the 3D model against the original reference photo.

The architecture is fully optimized for CPU-only execution, making it compatible with environments lacking dedicated GPU hardware (e.g., standard developer machines, integration containers, or integrated graphics environments).

---

## 1. System Requirements and Environment Setup

### Prerequisites
- Python 3.9 or higher (Python 3.10+ recommended)
- Git (for repository cloning)
- Standard operating system shell (bash, cmd, or powershell)

### Quick Start Initialization

To automate the creation of virtual environments, dependency installation, and server execution, bootstrap scripts are provided:

**Linux / macOS:**
```bash
chmod +x run_unix.sh
./run_unix.sh
```

**Windows:**
```cmd
run_windows.bat
```

These scripts automate:
1. Virtual environment creation (under `.venv`).
2. Upgrade of `pip`.
3. Installation of the CPU-only PyTorch build.
4. Installation of the remaining project dependencies.
5. Server launch on `http://localhost:8000`.

### Manual Step-by-Step Installation

If you prefer to configure your environment manually, execute the following commands in sequence:

**1. Create a Python Virtual Environment:**
```bash
python -m venv .venv
```

**2. Activate the Virtual Environment:**
- **Windows (Command Prompt):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\activate.ps1
  ```
- **Linux / macOS (Bash/Zsh):**
  ```bash
  source .venv/bin/activate
  ```

**3. Install CPU-Only PyTorch Build:**
*Note: Installing the CPU-specific PyTorch distribution is critical to prevent the package manager from pulling down several gigabytes of unnecessary CUDA binaries.*
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**4. Install Remaining Dependencies:**
```bash
pip install -r requirements.txt
```

**5. Execute the FastAPI Application Server:**
```bash
python main.py
```
The server will bind to port `8000` by default. You can access the API documentation via Swagger UI at `http://localhost:8000/docs`.

---

## 2. Validation Execution and Diagnostic Suite

### Running Automated Unit Tests
To run the automated validation test suite locally:
```bash
pip install pytest
pytest tests/ -v
```

### Running the Diagnostic Integration Script
An integration diagnostic test script `test_validate.py` is included to run end-to-end tests against active sessions:
```bash
python test_validate.py
```
*Note: Ensure the backend API server is running (defaulting to port 4321 or 8000 as configured in the test script) before executing this validation diagnostic.*

---

## 3. Project Directory Architecture

```
main.py                  FastAPI application entry point, CORS middleware, and route mounting.
core/
  config.py               Application settings, default thresholds, weights, and directory paths.
  logging_config.py        Console logger with ANSI color styling and optional rotating file handler.
  exceptions.py            Custom error hierarchy and exception handlers mapping to JSON error formats.
  session_manager.py       Lightweight filesystem-backed session manager (storage/sessions/<session_id>/).
routers/
  preprocess.py            Endpoint definition for POST /api/preprocess.
  generate.py              Endpoint definitions for POST /api/generate and POST /api/generate/upload.
  validate.py              Endpoint definition for POST /api/validate.
  files.py                 Endpoint definitions for GET /api/health, GET /api/session/{id}, and DELETE /api/session/{id}.
services/
  background_removal.py    BiRefNet (RMBG-2.0) foreground extraction model with classical OpenCV GrabCut fallback.
  depth_estimation.py      Depth-Anything-V2-Small model with synthetic radial gradient distancefallback.
  mesh_generator.py        Vertices coordinate generation and GLB model construction.
  renderer.py              Pure-Python software rasterizer with Z-buffer, orthographic projection, and flat/Lambertian shaders.
  validation/
    geometry.py            Watertight, face winding, degenerate polygons, spikes, and silhouette IoU checks.
    texture.py             Color presence checking, SSIM (Structural Similarity) scoring, and standard deviation detail heuristics.
    color.py               Mean CIE76 Delta-E color difference calculations in CIELAB color space.
    pipeline.py            Orchestrator for the 4-dimensional score evaluation and overall score calculation.
schemas/
  models.py                Structured Pydantic response models, descriptions, and JSON schema extra examples.
utils/                   Execution device checker, image manipulation helpers, and mesh utilities.
static/                  Vanilla HTML5, CSS3, and Javascript single-page web interface.
storage/                 Filesystem cache storage for session assets (images, models, renders).
tests/                   Pytest suite for checking validation scoring components.
```

---

## 4. Part B Methodology (The Core Deliverable)

The validation engine evaluates a 3D model (GLB/GLTF) against a reference image across four independently calculated dimensions:

### 1. Semantic Score (30% Weight)
- Evaluates the conceptual equivalence of the 3D model versus the reference image using DINOv2 (`facebook/dinov2-base`).
- Renders the 3D model from 6 key camera angles (front, back, left, right, top, bottom) and 4 isometric angles.
- Computes cosine similarity of CLS embeddings mapped onto solid white backgrounds. The highest similarity determines the semantic score.
- Incorporates zero-shot categorization labels derived from CLIP (`openai/clip-vit-base-patch32`) to diagnose object misclassifications.
- **Hard-Fail Rule**: If the semantic score falls below `25.0`, the system concludes the object is a complete mismatch, and hard-caps the overall score at `20.0`.

### 2. Geometry Score (25% Weight)
- Evaluates mesh topology and shape matching:
  - **Mesh Integrity (50% of sub-score)**: Evaluates watertightness, normal orientation, degenerate polygons, disconnected components, and coordinate outliers (spikes).
  - **Silhouette Matching (50% of sub-score)**: Calculates the Intersection-over-Union (IoU) of the rendered silhouette mask versus the reference mask on normalized canvases.

### 3. Texture Score (25% Weight)
- Evaluates surface patterns:
  - **Presence (20% of sub-score)**: Checks for the presence of UV mappings, textures, or vertex colors.
  - **SSIM (65% of sub-score)**: Calculates structural similarity index in grayscale over overlapping foreground regions.
  - **Detail (15% of sub-score)**: Compares local-block standard deviation heuristics to identify washed-out surfaces.

### 4. Color Score (20% Weight)
- Converts overlapping foreground regions to CIELAB color space.
- Calculates mean CIE76 Delta-E perceptual color difference.
- Formulates a 0-100 score penalized by a scaling factor (`COLOR_DELTA_E_SCALE = 1.2`), mapping the results to standard perceptual color categories.

---

## 5. Detailed API Endpoint Specifications

### GET `/api/health`
- **Purpose**: Server status monitoring.
- **Response Example**:
  ```json
  {
    "status": "ok",
    "app_name": "Image-to-3D Validation Pipeline",
    "app_version": "1.0.0",
    "device": "cpu"
  }
  ```

### POST `/api/preprocess`
- **Purpose**: Upload reference image and isolate foreground.
- **Parameters**: `file` (UploadFile, multipart/form-data).
- **Response Example**:
  ```json
  {
    "session_id": "7b06b99b669e",
    "original_url": "/storage/sessions/7b06b99b669e/original.png",
    "preprocessed_url": "/storage/sessions/7b06b99b669e/preprocessed.png",
    "width": 1024,
    "height": 1024,
    "method_used": "rmbg-2.0"
  }
  ```

### POST `/api/generate`
- **Purpose**: Construct a relief mesh (GLB) from the preprocessed session image.
- **Query Parameter**: `session_id` (string).
- **Response Example**:
  ```json
  {
    "session_id": "7b06b99b669e",
    "glb_url": "/storage/sessions/7b06b99b669e/model.glb",
    "depth_preview_url": "/storage/sessions/7b06b99b669e/depth_preview.png",
    "vertex_count": 16384,
    "face_count": 32258,
    "method_used": "depth-anything/Depth-Anything-V2-Small-hf"
  }
  ```

### POST `/api/generate/upload`
- **Purpose**: Upload a pre-existing 3D GLB model.
- **Query Parameter**: `session_id` (string).
- **Multipart Form Parameter**: `file` (UploadFile).
- **Response Example**:
  ```json
  {
    "session_id": "7b06b99b669e",
    "glb_url": "/storage/sessions/7b06b99b669e/model.glb",
    "vertex_count": 69162,
    "face_count": 98695,
    "method_used": "user-uploaded"
  }
  ```

### POST `/api/validate`
- **Purpose**: Perform structural, color, and semantic validation checks.
- **Query Parameter**: `session_id` (string).
- **Response Example**:
  ```json
  {
    "session_id": "7b06b99b669e",
    "semantic": {
      "score": 74.04,
      "reason": "Semantic (DINOv2) similarity is moderate (best view: bottom, cosine=0.707, score=74/100).",
      "details": {
        "cosine_similarity": 0.7072,
        "best_semantic_view": "bottom",
        "model_available": true,
        "reference_labels": ["table", "desk", "chair"],
        "rendered_labels": ["table", "chair", "desk"]
      }
    },
    "geometry": {
      "score": 48.65,
      "reason": "Mesh integrity is poor: face winding is consistent but not watertight.",
      "details": {}
    },
    "texture": {
      "score": 35.38,
      "reason": "Rendered surface differs noticeably from reference.",
      "details": {}
    },
    "color": {
      "score": 72.43,
      "reason": "Mean color difference is 23.0.",
      "details": {}
    },
    "overall_score": 57.71,
    "overall_reason": "Overall, this is a reasonable but imperfect reconstruction.",
    "rendered_preview_url": "/storage/sessions/7b06b99b669e/render_preview.png",
    "view_used": "front",
    "all_renders": {
      "front": "/storage/sessions/7b06b99b669e/render_front.png",
      "back": "/storage/sessions/7b06b99b669e/render_back.png",
      "left": "/storage/sessions/7b06b99b669e/render_left.png",
      "right": "/storage/sessions/7b06b99b669e/render_right.png",
      "top": "/storage/sessions/7b06b99b669e/render_top.png",
      "bottom": "/storage/sessions/7b06b99b669e/render_bottom.png"
    }
  }
  ```

### GET `/api/session/{session_id}`
- **Purpose**: Get current metadata parameters stored for the session.
- **Path Parameter**: `session_id` (string).
- **Response Example**:
  ```json
  {
    "session_id": "7b06b99b669e",
    "original_filename": "chair.png",
    "preprocess_method": "rmbg-2.0",
    "width": 1024,
    "height": 1024,
    "generate_method": "user-uploaded",
    "vertex_count": 69162,
    "face_count": 98695,
    "last_overall_score": 57.71,
    "last_view_used": "front"
  }
  ```

### DELETE `/api/session/{session_id}`
- **Purpose**: Clean up disk space by deleting session files.
- **Path Parameter**: `session_id` (string).
- **Response Example**:
  ```json
  {
    "deleted": "7b06b99b669e"
  }
  ```
