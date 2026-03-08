# 🔍 Semantic Image & Video Search Engine

Search thousands of images and video frames using **natural language** — not filenames, not tags, not keywords.

Type *"a person wearing a red jacket holding a cup"* and instantly retrieve the exact matching images using **CLIP + FAISS**.

---

## 🎯 The Problem with Keyword Search

Traditional image search:
```
Search: "red jacket" → looks for files named "red_jacket_*.jpg" → fails
```

Semantic search:
```
Search: "person wearing red jacket holding a cup"
  → CLIP converts query to vector
  → FAISS finds nearest image vectors
  → Returns exact matches regardless of filename ✓
```

---

## 🏗️ Architecture

```
Images / Video Frames
        │
        ▼
CLIP Image Encoder (ViT-B/32)
Converts each image → 512-dim vector
        │
        ▼
FAISS Vector Index
IndexFlatIP / IVFFlat / IVFPQ
(auto-selected based on collection size)
        │
        ▼
Text Query: "crowded street at night"
        │
        ▼
CLIP Text Encoder
Same 512-dim vector space as images ← KEY INSIGHT
        │
        ▼
Cosine Similarity Search (milliseconds)
        │
        ▼
Results ranked by similarity score
```

---

## ✨ Features

- 🔤 **Text → Image search** — natural language queries, zero labels needed
- 🖼️ **Image → Image search** — upload an image, find visually similar ones
- 🎥 **Video frame search** — index entire videos, search specific moments
- ⚡ **FAISS at scale** — handles 1M+ images with sub-20ms search
- 📤 **Upload or folder indexing** — flexible ingestion
- 🌐 **FastAPI backend** — production REST API with auto-scaling index
- 🎨 **Streamlit UI** — clean search interface with result grid + similarity scores
- 💾 **Persistent index** — index once, search forever

---

## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/hareshanmuhan/semantic-search.git
cd semantic-search
pip install -r requirements.txt
```

### 2. Start the API

```bash
python -m uvicorn api.app:app --reload --port 8000
```

### 3. Start the UI

```bash
streamlit run ui/streamlit_app.py
```

Open http://localhost:8501 → Index a folder → Search!

---

## 💻 API Usage

### Index a folder

```bash
curl -X POST http://localhost:8000/index/folder \
  -H "Content-Type: application/json" \
  -d '{"folder_path": "/path/to/images", "recursive": true}'
```

### Search by text

```bash
curl -X POST http://localhost:8000/search/text \
  -H "Content-Type: application/json" \
  -d '{"query": "person wearing red jacket", "top_k": 12}'
```

### Search by image

```bash
curl -X POST http://localhost:8000/search/image \
  -F "file=@query_image.jpg" \
  -F "top_k=12"
```

### Python SDK

```python
from src.embedder import CLIPEmbedder
from src.vector_index import FAISSIndex
from src.indexer import SemanticIndexer

# Setup
embedder = CLIPEmbedder(model_name="ViT-B/32")
index = FAISSIndex(embedding_dim=512)
indexer = SemanticIndexer(embedder, index)

# Index a folder
indexer.index_folder("/path/to/images")

# Search
query_vec = embedder.embed_text("person wearing red jacket")
results = index.search(query_vec, top_k=10)

for r in results:
    print(f"Score: {r.score:.3f} | File: {r.file_name}")
```

---

## 📁 Project Structure

```
semantic-search/
├── api/
│   └── app.py                  # FastAPI backend (6 endpoints)
├── ui/
│   └── streamlit_app.py        # Streamlit search UI
├── src/
│   ├── __init__.py
│   ├── embedder.py             # CLIP image + text embeddings
│   ├── vector_index.py         # FAISS index (Flat/IVF/PQ auto-select)
│   └── indexer.py              # Folder/video indexing pipeline
├── data/
│   ├── images/                 # Put your images here
│   └── index/                  # FAISS index persisted here
└── requirements.txt
```

---

## ⚙️ FAISS Index Auto-Selection

| Collection Size | Index Type | Accuracy | Speed |
|---|---|---|---|
| < 10k | IndexFlatIP | 100% exact | < 5ms |
| 10k – 1M | IndexIVFFlat | ~99% | < 10ms |
| > 1M | IndexIVFPQ (compressed) | ~97% | < 20ms |

The system automatically selects the right index type at build time — no configuration needed.

---

## 🧠 Why CLIP Works

CLIP (Contrastive Language-Image Pretraining) was trained by OpenAI on **400 million image-text pairs** to align visual and language representations in the same vector space.

This means:
- The text `"a dog running on grass"` and an actual photo of that scene are **close vectors**
- No image labels or training required for new domains
- Zero-shot — works on any image type out of the box

---

## 📦 Tech Stack

| Component | Technology |
|---|---|
| Multimodal Embeddings | OpenAI CLIP (ViT-B/32) |
| Vector Database | FAISS (Facebook AI) |
| API Backend | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Image Processing | Pillow, OpenCV |

---

## 👤 Author

**Hareshanmuhan V** — Computer Vision Engineer  
[LinkedIn](https://linkedin.com/in/hareshanmuhan-v-95715624a) · [Portfolio](https://hareshanmuhan.com) · [GitHub](https://github.com/hareshanmuhan)
