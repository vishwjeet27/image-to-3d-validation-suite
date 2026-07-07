"""Pydantic schemas for API requests/responses, decorated with descriptive details and examples for OpenAPI generation."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, ConfigDict


class HealthResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "ok",
                "app_name": "Image-to-3D Validation Pipeline",
                "app_version": "1.0.0",
                "device": "cpu"
            }
        }
    )
    status: str = Field(description="Operational liveness status of the API server.")
    app_name: str = Field(description="Name of the running application.")
    app_version: str = Field(description="SemVer version of the running application.")
    device: str = Field(description="Hardware device selected at startup for machine learning execution.")


class PreprocessResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "session_id": "7b06b99b669e",
                "original_url": "/storage/sessions/7b06b99b669e/original.png",
                "preprocessed_url": "/storage/sessions/7b06b99b669e/preprocessed.png",
                "width": 1024,
                "height": 1024,
                "method_used": "rmbg-2.0"
            }
        }
    )
    session_id: str = Field(description="Unique 12-character hexadecimal session identifier.")
    original_url: str = Field(description="Direct HTTP URL to retrieve the original uploaded image file.")
    preprocessed_url: str = Field(description="Direct HTTP URL to retrieve the preprocessed (background-removed) transparent RGBA PNG image.")
    width: int = Field(description="Width of the uploaded image in pixels.")
    height: int = Field(description="Height of the uploaded image in pixels.")
    method_used: str = Field(description="Method used for background isolation: 'rmbg-2.0' (BiRefNet model) or 'classical-fallback' (contour extraction).")


class GenerateResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "session_id": "7b06b99b669e",
                "glb_url": "/storage/sessions/7b06b99b669e/model.glb",
                "depth_preview_url": "/storage/sessions/7b06b99b669e/depth_preview.png",
                "vertex_count": 16384,
                "face_count": 32258,
                "method_used": "depth-anything/Depth-Anything-V2-Small-hf"
            }
        }
    )
    session_id: str = Field(description="Unique 12-character hexadecimal session identifier.")
    glb_url: str = Field(description="Direct HTTP URL to retrieve the generated relief 3D model in GLB format.")
    depth_preview_url: Optional[str] = Field(None, description="Direct HTTP URL to retrieve the monocular depth estimation grayscale PNG preview.")
    vertex_count: int = Field(description="Number of vertices in the generated 3D relief mesh.")
    face_count: int = Field(description="Number of triangular polygon faces in the generated 3D relief mesh.")
    method_used: str = Field(description="Depth model identifier used, or 'synthetic-fallback' (radial gradient) if model was unavailable.")


class UploadGlbResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "session_id": "7b06b99b669e",
                "glb_url": "/storage/sessions/7b06b99b669e/model.glb",
                "vertex_count": 69162,
                "face_count": 98695,
                "method_used": "user-uploaded"
            }
        }
    )
    session_id: str = Field(description="Unique 12-character hexadecimal session identifier.")
    glb_url: str = Field(description="Direct HTTP URL to retrieve the uploaded 3D model in GLB format.")
    vertex_count: int = Field(description="Number of vertices in the uploaded 3D mesh.")
    face_count: int = Field(description="Number of triangular polygon faces in the uploaded 3D mesh.")
    method_used: str = Field("user-uploaded", description="Source classification of the GLB model.")


class ScoreBlock(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "score": 74.04,
                "reason": "Semantic (DINOv2) similarity is moderate (best view: bottom, cosine=0.707, score=74/100).",
                "details": {
                    "cosine_similarity": 0.7072,
                    "best_semantic_view": "bottom",
                    "model_available": True,
                    "reference_labels": ["table", "desk", "chair"],
                    "rendered_labels": ["table", "chair", "desk"]
                }
            }
        }
    )
    score: float = Field(ge=0, le=100, description="Numerical sub-score between 0 and 100.")
    reason: str = Field(description="Detailed human-readable diagnostic message explaining the score.")
    details: dict = Field(default_factory=dict, description="Metadata and sub-metrics associated with this score category.")


class ValidationResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "session_id": "7b06b99b669e",
                "semantic": {
                    "score": 74.04,
                    "reason": "Semantic (DINOv2) similarity is moderate (best view: bottom, cosine=0.707, score=74/100).",
                    "details": {}
                },
                "geometry": {
                    "score": 48.65,
                    "reason": "Mesh integrity is poor: face winding is consistent but not watertight.",
                    "details": {}
                },
                "texture": {
                    "score": 35.38,
                    "reason": "Rendered surface differs noticeably in structure/appearance from reference photo.",
                    "details": {}
                },
                "color": {
                    "score": 72.43,
                    "reason": "Mean color difference (CIE76 dE) is 23.0, which is noticeable.",
                    "details": {}
                },
                "overall_score": 57.71,
                "overall_reason": "Overall, this is a reasonable but imperfect reconstruction of the source image.",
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
        }
    )
    session_id: str = Field(description="Unique 12-character hexadecimal session identifier.")
    semantic: ScoreBlock = Field(description="Semantic visual equivalence score block derived from DINOv2 CLS cosine similarity.")
    geometry: ScoreBlock = Field(description="Mesh structural integrity and normalized silhouette overlap (IoU) score block.")
    texture: ScoreBlock = Field(description="Surface details, local variance, and structural similarity (SSIM) score block.")
    color: ScoreBlock = Field(description="Color accuracy score block derived from CIE76 Delta-E metrics in Lab space.")
    overall_score: float = Field(ge=0, le=100, description="Weighted composite score combining Semantic (30%), Geometry (25%), Texture (25%), and Color (20%).")
    overall_reason: str = Field(description="Human-readable summary of the validation run outlining main issues.")
    rendered_preview_url: Optional[str] = Field(None, description="HTTP URL to retrieve the rasterized preview of the mesh's best matching view.")
    view_used: Optional[str] = Field(None, description="View name of the orthographic orientation that achieved the best silhouette IoU.")
    all_renders: dict[str, str] = Field(default_factory=dict, description="URLs mapping view directions (front, back, left, right, top, bottom) to rendered PNG assets.")


class SessionMetaResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "session_id": "7b06b99b669e",
                "original_filename": "chair.png",
                "preprocess_method": "rmbg-2.0",
                "width": 1024,
                "height": 1024,
                "generate_method": "user-uploaded",
                "vertex_count": 69162,
                "face_count": 98695,
                "last_overall_score": 65.5,
                "last_view_used": "back"
            }
        }
    )
    session_id: str = Field(description="Unique 12-character hexadecimal session identifier.")
    original_filename: Optional[str] = Field(None, description="Name of the original uploaded reference image file.")
    preprocess_method: Optional[str] = Field(None, description="Algorithm used to remove the background.")
    width: Optional[int] = Field(None, description="Width of the original image in pixels.")
    height: Optional[int] = Field(None, description="Height of the original image in pixels.")
    generate_method: Optional[str] = Field(None, description="Mesh generation method: depth model ID, 'synthetic-fallback', or 'user-uploaded'.")
    vertex_count: Optional[int] = Field(None, description="Vertex count of the active mesh model.")
    face_count: Optional[int] = Field(None, description="Polygon face count of the active mesh model.")
    last_overall_score: Optional[float] = Field(None, description="Most recent validation score computed.")
    last_view_used: Optional[str] = Field(None, description="View direction chosen for structural matching.")


class ErrorResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "error": "SessionNotFoundError",
                "message": "Session '7b06b99b669e' was not found.",
                "details": {
                    "session_id": "7b06b99b669e"
                }
            }
        }
    )
    error: str = Field(description="Technical classification of the error type.")
    message: str = Field(description="Descriptive message detailing the cause of failure.")
    details: dict = Field(default_factory=dict, description="Metadata key-value pairs associated with this failure.")


class DeleteSessionResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "deleted": "7b06b99b669e"
            }
        }
    )
    deleted: str = Field(description="The unique identifier of the deleted session.")

