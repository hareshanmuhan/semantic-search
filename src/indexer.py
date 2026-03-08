"""
indexer.py
----------
Scans image/video folders, generates CLIP embeddings,
and builds the FAISS index for semantic search.

Handles:
    - Images: jpg, png, bmp, webp, tiff
    - Videos: mp4, avi, mov, mkv (frame extraction)
    - Incremental updates (re-index only new files)
    - Parallel preprocessing
"""

import os
import json
import hashlib
from pathlib import Path
from src.embedder import CLIPEmbedder, SUPPORTED_IMAGE_EXTS, SUPPORTED_VIDEO_EXTS
from src.vector_index import FAISSIndex
import numpy as np


class SemanticIndexer:
    """
    Orchestrates the full indexing pipeline.

    Args:
        embedder       : CLIPEmbedder instance
        vector_index   : FAISSIndex instance
        cache_dir      : Directory to store indexing state
        video_interval : Seconds between video frame extractions
    """

    def __init__(
        self,
        embedder: CLIPEmbedder,
        vector_index: FAISSIndex,
        cache_dir: str = "data/index",
        video_interval: float = 2.0,
    ):
        self.embedder = embedder
        self.index = vector_index
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.video_interval = video_interval
        self.indexed_hashes_path = self.cache_dir / "indexed_files.json"
        self.indexed_hashes: set = self._load_indexed_hashes()

    def index_folder(
        self,
        folder_path: str,
        recursive: bool = True,
        force_reindex: bool = False,
    ) -> dict:
        """
        Scan a folder and index all supported media files.

        Args:
            folder_path   : Root folder to scan
            recursive     : Include subfolders
            force_reindex : Re-embed already-indexed files

        Returns:
            Summary dict with counts
        """
        folder = Path(folder_path)
        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder_path}")

        # Discover files
        pattern = "**/*" if recursive else "*"
        all_files = list(folder.glob(pattern))

        image_files = [f for f in all_files if f.suffix.lower() in SUPPORTED_IMAGE_EXTS]
        video_files = [f for f in all_files if f.suffix.lower() in SUPPORTED_VIDEO_EXTS]

        print(f"\n[Indexer] Scanning: {folder_path}")
        print(f"  Images found : {len(image_files)}")
        print(f"  Videos found : {len(video_files)}")

        # Filter already-indexed (unless force)
        if not force_reindex:
            image_files = [f for f in image_files if not self._is_indexed(f)]
            video_files = [f for f in video_files if not self._is_indexed(f)]
            print(f"  New to index : {len(image_files)} images, {len(video_files)} videos")

        summary = {"images_indexed": 0, "video_frames_indexed": 0, "errors": 0}

        # Index images
        if image_files:
            img_embs, img_meta = self._process_images(image_files)
            if len(img_embs) > 0:
                self.index.add(img_embs, img_meta)
                summary["images_indexed"] = len(img_embs)

        # Index video frames
        if video_files:
            vid_embs, vid_meta = self._process_videos(video_files)
            if len(vid_embs) > 0:
                self.index.add(vid_embs, vid_meta)
                summary["video_frames_indexed"] = len(vid_embs)

        # Save index + state
        self.index.save()
        self._save_indexed_hashes()

        print(f"\n[Indexer] ✓ Done.")
        print(f"  Images indexed       : {summary['images_indexed']}")
        print(f"  Video frames indexed : {summary['video_frames_indexed']}")
        print(f"  Total in index       : {self.index.count}")

        return summary

    def index_single(self, file_path: str) -> bool:
        """Index a single image file (for real-time upload indexing)."""
        path = Path(file_path)
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            return False

        try:
            embedding = self.embedder.embed_image(str(path))
            embedding = embedding.reshape(1, -1)
            meta = [self._image_meta(path)]
            self.index.add(embedding, meta)
            self.index.save()
            self._mark_indexed(path)
            self._save_indexed_hashes()
            return True
        except Exception as e:
            print(f"[Indexer] Error indexing {path}: {e}")
            return False

    def _process_images(self, files: list[Path]) -> tuple[np.ndarray, list[dict]]:
        """Batch embed images."""
        print(f"\n[Indexer] Embedding {len(files)} images...")
        paths = [str(f) for f in files]
        embeddings = self.embedder.embed_images_from_paths(paths)

        metadata = [self._image_meta(f) for f in files]
        for f in files:
            self._mark_indexed(f)

        return embeddings, metadata

    def _process_videos(self, files: list[Path]) -> tuple[np.ndarray, list[dict]]:
        """Extract and embed video frames."""
        all_embeddings, all_meta = [], []

        for video_file in files:
            print(f"\n[Indexer] Processing video: {video_file.name}")
            try:
                embeddings, frame_meta = self.embedder.embed_video(
                    str(video_file),
                    interval_sec=self.video_interval,
                )
                # Add file info to each frame's metadata
                for m in frame_meta:
                    m.update({
                        "file_path": str(video_file),
                        "file_name": video_file.name,
                        "media_type": "video",
                    })

                all_embeddings.append(embeddings)
                all_meta.extend(frame_meta)
                self._mark_indexed(video_file)

            except Exception as e:
                print(f"  [Warning] Failed to process {video_file}: {e}")

        if not all_embeddings:
            return np.empty((0, self.embedder.embedding_dim)), []

        return np.vstack(all_embeddings), all_meta

    def _image_meta(self, path: Path) -> dict:
        return {
            "file_path": str(path),
            "file_name": path.name,
            "media_type": "image",
            "timestamp_str": "",
            "timestamp_sec": 0.0,
        }

    def _file_hash(self, path: Path) -> str:
        """Quick hash using file path + size (avoids reading entire file)."""
        stat = path.stat()
        return hashlib.md5(f"{path}{stat.st_size}{stat.st_mtime}".encode()).hexdigest()

    def _is_indexed(self, path: Path) -> bool:
        return self._file_hash(path) in self.indexed_hashes

    def _mark_indexed(self, path: Path):
        self.indexed_hashes.add(self._file_hash(path))

    def _load_indexed_hashes(self) -> set:
        if self.indexed_hashes_path.exists():
            with open(self.indexed_hashes_path) as f:
                return set(json.load(f))
        return set()

    def _save_indexed_hashes(self):
        with open(self.indexed_hashes_path, "w") as f:
            json.dump(list(self.indexed_hashes), f)
