"""
api/app.py
----------
FastAPI backend for Semantic Search Engine.

Endpoints:
    POST /index/folder    — Index a folder of images/videos
    POST /index/upload    — Upload and index individual images
    POST /search/text     — Search by text query
    POST /search/image    — Search by image (find similar images)
    GET  /stats           — Index statistics
    GET  /health          — Health check
    GET  /image/{path}    — Serve indexed images
"""

import os
import shutil
import base64
import io
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image

from src.embedder import CLIPEmbedder
from src.vector_index import FAISSIndex
from src.indexer import SemanticIndexer


# ─────────────────────────────────────────────
# App Setup
# ─────────────────────────────────────────────

app = FastAPI(
    title="Semantic Image/Video Search Engine",
    description="Search images and video frames using natural language queries via CLIP + FAISS",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances (lazy-loaded on first request)
_embedder: CLIPEmbedder = None
_index: FAISSIndex = None
_indexer: SemanticIndexer = None

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def get_components():
    global _embedder, _index, _indexer
    if _embedder is None:
        _embedder = CLIPEmbedder(model_name="ViT-B/32")
        _index = FAISSIndex(embedding_dim=512)
        _index.load()  # Load existing index if available
        _indexer = SemanticIndexer(_embedder, _index)
    return _embedder, _index, _indexer


# ─────────────────────────────────────────────
# Request / Response Models
# ─────────────────────────────────────────────

class FolderIndexRequest(BaseModel):
    folder_path: str = Field(..., description="Absolute path to folder")
    recursive: bool = Field(True, description="Include subfolders")
    force_reindex: bool = Field(False, description="Re-index already indexed files")
    video_interval_sec: float = Field(2.0, description="Seconds between video frame extractions")


class TextSearchRequest(BaseModel):
    query: str = Field(..., description="Natural language search query")
    top_k: int = Field(12, ge=1, le=100, description="Number of results")
    min_score: float = Field(0.0, ge=0.0, le=1.0, description="Minimum similarity score")
    media_type: str = Field("all", description="Filter: 'all', 'image', 'video'")


class SearchResult(BaseModel):
    rank: int
    score: float
    file_name: str
    file_path: str
    media_type: str
    timestamp_str: str = ""
    image_base64: str = ""   # Thumbnail for display


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "message": "Semantic Search Engine is running"}


@app.get("/stats")
def stats():
    _, index, _ = get_components()
    return index.stats()


@app.post("/index/folder")
def index_folder(request: FolderIndexRequest, background_tasks: BackgroundTasks):
    """
    Index all images and videos in a folder.
    Runs in background for large collections.
    """
    folder = Path(request.folder_path)
    if not folder.exists():
        raise HTTPException(status_code=404, detail=f"Folder not found: {request.folder_path}")

    embedder, index, indexer = get_components()
    indexer.video_interval = request.video_interval_sec

    summary = indexer.index_folder(
        request.folder_path,
        recursive=request.recursive,
        force_reindex=request.force_reindex,
    )

    return {
        "status": "success",
        "summary": summary,
        "total_indexed": index.count,
    }


@app.post("/index/upload")
async def upload_and_index(files: list[UploadFile] = File(...)):
    """
    Upload one or more images and index them immediately.
    Returns the count of successfully indexed images.
    """
    embedder, index, indexer = get_components()
    indexed, failed = 0, 0

    for file in files:
        try:
            suffix = Path(file.filename).suffix.lower()
            save_path = UPLOAD_DIR / file.filename

            content = await file.read()
            with open(save_path, "wb") as f:
                f.write(content)

            success = indexer.index_single(str(save_path))
            if success:
                indexed += 1
            else:
                failed += 1

        except Exception as e:
            failed += 1
            print(f"[Upload] Error: {file.filename}: {e}")

    return {
        "status": "success",
        "indexed": indexed,
        "failed": failed,
        "total_in_index": index.count,
    }


@app.post("/search/text", response_model=list[SearchResult])
def search_by_text(request: TextSearchRequest):
    """
    Search indexed media using a natural language query.

    Example queries:
        - "person wearing red jacket"
        - "crowded street at night"
        - "empty shelf in supermarket"
        - "person looking at phone"
    """
    embedder, index, _ = get_components()

    if index.count == 0:
        raise HTTPException(status_code=400, detail="No images indexed. Please index a folder first.")

    query_embedding = embedder.embed_text(request.query)
    raw_results = index.search(query_embedding, top_k=request.top_k, min_score=request.min_score)

    # Filter by media type
    if request.media_type != "all":
        raw_results = [r for r in raw_results if r.media_type == request.media_type]

    # Build response with thumbnails
    results = []
    for r in raw_results:
        thumbnail = _get_thumbnail_b64(r.file_path)
        results.append(SearchResult(
            rank=r.rank,
            score=r.score,
            file_name=r.file_name,
            file_path=r.file_path,
            media_type=r.media_type,
            timestamp_str=r.timestamp_str,
            image_base64=thumbnail,
        ))

    return results


@app.post("/search/image", response_model=list[SearchResult])
async def search_by_image(
    file: UploadFile = File(...),
    top_k: int = 12,
):
    """
    Find similar images by uploading an example image.
    Uses CLIP image embedding for visual similarity search.
    """
    embedder, index, _ = get_components()

    if index.count == 0:
        raise HTTPException(status_code=400, detail="No images indexed. Please index a folder first.")

    content = await file.read()
    pil_image = Image.open(io.BytesIO(content)).convert("RGB")

    query_embedding = embedder.embed_image(pil_image)
    raw_results = index.search(query_embedding, top_k=top_k)

    results = []
    for r in raw_results:
        thumbnail = _get_thumbnail_b64(r.file_path)
        results.append(SearchResult(
            rank=r.rank,
            score=r.score,
            file_name=r.file_name,
            file_path=r.file_path,
            media_type=r.media_type,
            timestamp_str=r.timestamp_str,
            image_base64=thumbnail,
        ))

    return results


@app.delete("/index/reset")
def reset_index():
    """Clear the entire index."""
    _, index, _ = get_components()
    index.reset()
    return {"status": "success", "message": "Index cleared."}


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _get_thumbnail_b64(file_path: str, size: tuple = (224, 224)) -> str:
    """Load image, resize to thumbnail, return as base64 JPEG."""
    try:
        img = Image.open(file_path).convert("RGB")
        img.thumbnail(size)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=80)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
    except Exception:
        return ""


# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)
