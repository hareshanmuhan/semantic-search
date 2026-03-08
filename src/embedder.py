"""
embedder.py
-----------
CLIP-based multimodal embedding engine.

CLIP (Contrastive Language-Image Pretraining) maps both images
and text into the SAME vector space. This means:
    - "a dog running on grass" (text) 
    - [actual photo of dog running] (image)
    ...are close vectors in 512-dimensional space.

This is the core insight that makes semantic search work —
no labels, no training, just zero-shot understanding.
"""

import torch
import numpy as np
import clip
import cv2
from PIL import Image
from pathlib import Path
from typing import Union


SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class CLIPEmbedder:
    """
    Generates CLIP embeddings for images and text queries.

    Args:
        model_name : CLIP model variant
                     Options: "ViT-B/32" (fast), "ViT-B/16" (balanced),
                              "ViT-L/14" (best quality, slower)
        device     : "cuda" or "cpu"
        batch_size : Images processed per batch (tune based on GPU VRAM)
    """

    MODEL_DIMS = {
        "ViT-B/32": 512,
        "ViT-B/16": 512,
        "ViT-L/14": 768,
        "RN50":     1024,
    }

    def __init__(
        self,
        model_name: str = "ViT-B/32",
        device: str = None,
        batch_size: int = 64,
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.embedding_dim = self.MODEL_DIMS.get(model_name, 512)

        print(f"[CLIPEmbedder] Loading {model_name} on {self.device}...")
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()
        print(f"[CLIPEmbedder] Ready. Embedding dim: {self.embedding_dim}")

    # ──────────────────────────────────────────
    # Text Embedding
    # ──────────────────────────────────────────

    def embed_text(self, query: str) -> np.ndarray:
        """
        Convert a text query to a normalized CLIP embedding.

        Args:
            query : Natural language description

        Returns:
            Normalized embedding vector (embedding_dim,)
        """
        tokens = clip.tokenize([query], truncate=True).to(self.device)

        with torch.no_grad():
            embedding = self.model.encode_text(tokens)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)

        return embedding.cpu().numpy().squeeze().astype(np.float32)

    def embed_texts(self, queries: list[str]) -> np.ndarray:
        """Batch embed multiple text queries."""
        all_embeddings = []

        for i in range(0, len(queries), self.batch_size):
            batch = queries[i:i + self.batch_size]
            tokens = clip.tokenize(batch, truncate=True).to(self.device)

            with torch.no_grad():
                embeddings = self.model.encode_text(tokens)
                embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

            all_embeddings.append(embeddings.cpu().numpy())

        return np.vstack(all_embeddings).astype(np.float32)

    # ──────────────────────────────────────────
    # Image Embedding
    # ──────────────────────────────────────────

    def embed_image(self, image: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """
        Convert a single image to a normalized CLIP embedding.

        Args:
            image : File path, numpy array (BGR), or PIL Image

        Returns:
            Normalized embedding vector (embedding_dim,)
        """
        pil_image = self._to_pil(image)
        tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            embedding = self.model.encode_image(tensor)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)

        return embedding.cpu().numpy().squeeze().astype(np.float32)

    def embed_images_from_paths(
        self,
        image_paths: list[str],
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Batch embed a list of image file paths.

        Args:
            image_paths    : List of image file paths
            show_progress  : Print progress

        Returns:
            Embeddings array of shape (N, embedding_dim)
        """
        all_embeddings = []
        total = len(image_paths)

        for i in range(0, total, self.batch_size):
            batch_paths = image_paths[i:i + self.batch_size]
            batch_tensors = []

            for path in batch_paths:
                try:
                    pil = self._to_pil(path)
                    tensor = self.preprocess(pil)
                    batch_tensors.append(tensor)
                except Exception as e:
                    print(f"  [Warning] Skipping {path}: {e}")
                    batch_tensors.append(torch.zeros(3, 224, 224))

            batch = torch.stack(batch_tensors).to(self.device)

            with torch.no_grad():
                embeddings = self.model.encode_image(batch)
                embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

            all_embeddings.append(embeddings.cpu().numpy())

            if show_progress:
                done = min(i + self.batch_size, total)
                pct = done / total * 100
                print(f"  Embedded {done}/{total} ({pct:.0f}%)", end="\r")

        if show_progress:
            print()

        return np.vstack(all_embeddings).astype(np.float32)

    # ──────────────────────────────────────────
    # Video Frame Embedding
    # ──────────────────────────────────────────

    def embed_video(
        self,
        video_path: str,
        interval_sec: float = 2.0,
        max_frames: int = None,
    ) -> tuple[np.ndarray, list[dict]]:
        """
        Extract and embed frames from a video.

        Args:
            video_path   : Path to video file
            interval_sec : Extract one frame every N seconds
            max_frames   : Cap total frames

        Returns:
            embeddings  : (N, embedding_dim) array
            frame_meta  : List of dicts with timestamp and frame_id
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        interval_frames = int(fps * interval_sec)

        frames, meta = [], []
        frame_idx = 0
        saved = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if max_frames and saved >= max_frames:
                break

            if frame_idx % interval_frames == 0:
                pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                frames.append(self.preprocess(pil))
                meta.append({
                    "frame_id": saved,
                    "timestamp_sec": frame_idx / fps,
                    "timestamp_str": self._sec_to_str(frame_idx / fps),
                    "source": video_path,
                })
                saved += 1
                print(f"  Processed frame {saved}", end="\r")

            frame_idx += 1

        cap.release()
        print(f"\n[CLIPEmbedder] Video: {saved} frames embedded from {video_path}")

        if not frames:
            return np.empty((0, self.embedding_dim)), []

        batch = torch.stack(frames).to(self.device)
        with torch.no_grad():
            embeddings = self.model.encode_image(batch)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

        return embeddings.cpu().numpy().astype(np.float32), meta

    # ──────────────────────────────────────────
    # Similarity
    # ──────────────────────────────────────────

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two embeddings (already normalized)."""
        return float(np.dot(a, b))

    # ──────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────

    def _to_pil(self, image: Union[str, np.ndarray, Image.Image]) -> Image.Image:
        if isinstance(image, str):
            return Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        elif isinstance(image, Image.Image):
            return image.convert("RGB")
        raise TypeError(f"Unsupported image type: {type(image)}")

    def _sec_to_str(self, seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        return f"{h}:{m:02d}:{s:02d}"
