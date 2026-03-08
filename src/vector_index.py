"""
vector_index.py
---------------
FAISS-powered vector index for billion-scale similarity search.

FAISS (Facebook AI Similarity Search) is the industry standard
for high-performance nearest neighbour search. It powers search
at Meta, Spotify, and most major recommendation systems.

Index types used here:
    - IndexFlatIP  : Exact inner product search (small collections < 100k)
    - IndexIVFFlat : Inverted file index (large collections > 100k, faster)
    - IndexIVFPQ   : Product quantization (massive collections, compressed)
"""

import json
import faiss
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict


@dataclass
class SearchResult:
    rank: int
    score: float               # Cosine similarity (0-1, higher = more similar)
    file_path: str
    file_name: str
    media_type: str            # "image" or "video"
    timestamp_str: str = ""    # For video frames only
    timestamp_sec: float = 0.0
    metadata: dict = None


class FAISSIndex:
    """
    Vector index with FAISS backend.

    Automatically selects the best index type based on collection size:
        < 10k   → IndexFlatIP (exact, fast for small sets)
        10k-1M  → IndexIVFFlat (approximate, 10x faster)
        > 1M    → IndexIVFPQ (compressed, handles massive scale)

    Args:
        embedding_dim : Dimension of CLIP embeddings (512 for ViT-B/32)
        index_dir     : Directory to persist index files
        index_name    : Name prefix for saved files
    """

    SMALL_THRESHOLD = 10_000
    LARGE_THRESHOLD = 1_000_000

    def __init__(
        self,
        embedding_dim: int = 512,
        index_dir: str = "data/index",
        index_name: str = "semantic_search",
    ):
        self.embedding_dim = embedding_dim
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_name = index_name

        self.index_path = self.index_dir / f"{index_name}.faiss"
        self.meta_path = self.index_dir / f"{index_name}_meta.json"

        self.index = None
        self.metadata: list[dict] = []   # Parallel list to FAISS index

        print(f"[FAISSIndex] Initialized. Dim: {embedding_dim}")

    # ──────────────────────────────────────────
    # Indexing
    # ──────────────────────────────────────────

    def build(self, embeddings: np.ndarray, metadata: list[dict]) -> None:
        """
        Build FAISS index from embeddings.

        Args:
            embeddings : (N, dim) float32 array
            metadata   : List of dicts, one per embedding (file path, type, etc.)
        """
        assert embeddings.shape[0] == len(metadata), \
            f"Mismatch: {embeddings.shape[0]} embeddings vs {len(metadata)} metadata entries"
        assert embeddings.dtype == np.float32, "Embeddings must be float32"

        n = embeddings.shape[0]
        print(f"[FAISSIndex] Building index for {n} items...")

        # Select index type based on collection size
        if n < self.SMALL_THRESHOLD:
            # Exact inner product — perfect for small collections
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            print(f"  Index type: FlatIP (exact search)")

        elif n < self.LARGE_THRESHOLD:
            # Inverted file index — ~10x faster, <1% accuracy loss
            nlist = min(int(np.sqrt(n)), 256)   # Number of Voronoi cells
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, nlist, faiss.METRIC_INNER_PRODUCT)
            self.index.train(embeddings)
            self.index.nprobe = min(nlist // 4, 32)   # Cells to search per query
            print(f"  Index type: IVFFlat (nlist={nlist}, nprobe={self.index.nprobe})")

        else:
            # Product quantization — compressed storage for massive scale
            nlist = 1024
            m = 8       # Number of subquantizers
            bits = 8    # Bits per subquantizer
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            self.index = faiss.IndexIVFPQ(quantizer, self.embedding_dim, nlist, m, bits)
            self.index.train(embeddings)
            self.index.nprobe = 64
            print(f"  Index type: IVFPQ (nlist={nlist}, m={m}, bits={bits})")

        self.index.add(embeddings)
        self.metadata = metadata

        print(f"[FAISSIndex] ✓ Indexed {self.index.ntotal} items.")

    def add(self, embeddings: np.ndarray, metadata: list[dict]) -> None:
        """Add new embeddings to existing index (incremental updates)."""
        if self.index is None:
            self.build(embeddings, metadata)
            return

        self.index.add(embeddings)
        self.metadata.extend(metadata)
        print(f"[FAISSIndex] Added {len(metadata)} items. Total: {self.index.ntotal}")

    # ──────────────────────────────────────────
    # Search
    # ──────────────────────────────────────────

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 12,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """
        Find top-k most similar items to a query embedding.

        Args:
            query_embedding : (dim,) or (1, dim) float32 array
            top_k           : Number of results to return
            min_score       : Minimum similarity threshold (0-1)

        Returns:
            List of SearchResult sorted by score descending
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        # Ensure correct shape
        query = query_embedding.reshape(1, -1).astype(np.float32)
        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(query, k)
        scores = scores[0]
        indices = indices[0]

        results = []
        for rank, (score, idx) in enumerate(zip(scores, indices)):
            if idx == -1 or float(score) < min_score:
                continue

            meta = self.metadata[idx]
            results.append(SearchResult(
                rank=rank + 1,
                score=round(float(score), 4),
                file_path=meta.get("file_path", ""),
                file_name=meta.get("file_name", ""),
                media_type=meta.get("media_type", "image"),
                timestamp_str=meta.get("timestamp_str", ""),
                timestamp_sec=meta.get("timestamp_sec", 0.0),
                metadata=meta,
            ))

        return results

    # ──────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────

    def save(self) -> None:
        """Save FAISS index and metadata to disk."""
        if self.index is None:
            print("[FAISSIndex] Nothing to save.")
            return

        faiss.write_index(self.index, str(self.index_path))

        with open(self.meta_path, "w") as f:
            json.dump(self.metadata, f)

        size_mb = self.index_path.stat().st_size / (1024 * 1024)
        print(f"[FAISSIndex] Saved: {self.index_path} ({size_mb:.1f} MB) | {self.index.ntotal} items")

    def load(self) -> bool:
        """Load saved FAISS index from disk."""
        if not self.index_path.exists():
            return False

        self.index = faiss.read_index(str(self.index_path))

        with open(self.meta_path) as f:
            self.metadata = json.load(f)

        print(f"[FAISSIndex] Loaded: {self.index.ntotal} items from {self.index_path}")
        return True

    def reset(self) -> None:
        """Clear the index."""
        self.index = None
        self.metadata = []
        if self.index_path.exists():
            self.index_path.unlink()
        if self.meta_path.exists():
            self.meta_path.unlink()
        print("[FAISSIndex] Reset complete.")

    # ──────────────────────────────────────────
    # Stats
    # ──────────────────────────────────────────

    @property
    def count(self) -> int:
        return self.index.ntotal if self.index else 0

    def stats(self) -> dict:
        return {
            "total_items": self.count,
            "embedding_dim": self.embedding_dim,
            "index_type": type(self.index).__name__ if self.index else "None",
            "index_size_mb": round(self.index_path.stat().st_size / (1024 * 1024), 2) if self.index_path.exists() else 0,
        }
