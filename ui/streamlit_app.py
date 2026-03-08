"""
ui/streamlit_app.py
-------------------
Streamlit frontend for Semantic Search Engine.

Features:
    - Upload folder path or individual images for indexing
    - Text query search with result grid
    - Image similarity search (upload an image, find similar ones)
    - Similarity score display per result
    - Filter by media type (images / video frames)
    - Index statistics sidebar

Run:
    streamlit run ui/streamlit_app.py
"""

import streamlit as st
import requests
import base64
import json
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
from PIL import Image
import io

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Semantic Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def api_get(endpoint: str) -> dict:
    try:
        r = requests.get(f"{API_URL}{endpoint}", timeout=10)
        return r.json() if r.ok else {}
    except Exception as e:
        st.error(f"API Error: {e}")
        return {}


def api_post(endpoint: str, json_data: dict = None, files=None) -> dict:
    try:
        if files:
            r = requests.post(f"{API_URL}{endpoint}", files=files, timeout=60)
        else:
            r = requests.post(f"{API_URL}{endpoint}", json=json_data, timeout=120)
        return r.json() if r.ok else {"error": r.text}
    except Exception as e:
        st.error(f"API Error: {e}")
        return {}


def b64_to_image(b64_str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64_str)))


def score_color(score: float) -> str:
    if score >= 0.85:
        return "🟢"
    elif score >= 0.70:
        return "🟡"
    else:
        return "🔴"


def render_result_grid(results: list, cols: int = 4):
    """Render search results as an image grid."""
    if not results:
        st.info("No results found. Try a different query or lower the minimum score.")
        return

    st.markdown(f"**{len(results)} results found**")

    for i in range(0, len(results), cols):
        row = results[i:i + cols]
        columns = st.columns(cols)

        for col, result in zip(columns, row):
            with col:
                if result.get("image_base64"):
                    img = b64_to_image(result["image_base64"])
                    st.image(img, use_column_width=True)

                score = result["score"]
                st.markdown(
                    f"{score_color(score)} **{score:.3f}** similarity  \n"
                    f"📄 `{result['file_name']}`"
                    + (f"  \n⏱️ `{result['timestamp_str']}`" if result.get("timestamp_str") else "")
                )


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/1/14/Gatto_europeo4.jpg/320px-Gatto_europeo4.jpg",
             width=60, caption="")
    st.title("🔍 Semantic Search")
    st.markdown("**CLIP + FAISS** powered semantic image search")
    st.divider()

    # Index stats
    st.subheader("📊 Index Stats")
    stats = api_get("/stats")
    if stats:
        st.metric("Images Indexed", stats.get("total_items", 0))
        st.metric("Index Type", stats.get("index_type", "—"))
        st.metric("Index Size", f"{stats.get('index_size_mb', 0):.1f} MB")
    else:
        st.warning("API not reachable. Start the FastAPI server first.")
        st.code("python -m uvicorn api.app:app --reload")

    st.divider()

    # Search settings
    st.subheader("⚙️ Search Settings")
    top_k = st.slider("Results to show", 4, 48, 12, step=4)
    min_score = st.slider("Min similarity score", 0.0, 1.0, 0.0, step=0.05)
    media_filter = st.selectbox("Media type", ["all", "image", "video"])
    grid_cols = st.selectbox("Grid columns", [2, 3, 4, 6], index=2)

    st.divider()
    st.caption("Built by Hareshanmuhan V  \nComputer Vision Engineer")


# ─────────────────────────────────────────────
# Main Tabs
# ─────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "🔎 Text Search",
    "🖼️ Image Search",
    "📂 Index Media",
    "ℹ️ How It Works",
])


# ── TAB 1: Text Search ────────────────────────────────────────────────
with tab1:
    st.header("Search by Text Query")
    st.markdown(
        "Type any natural language description — CLIP understands semantic meaning, "
        "not just keywords."
    )

    # Example queries
    st.markdown("**Try these:**")
    example_cols = st.columns(4)
    examples = [
        "person wearing red jacket",
        "crowded street at night",
        "empty shelf in store",
        "person looking at phone",
    ]
    for col, ex in zip(example_cols, examples):
        if col.button(f'"{ex}"', use_container_width=True):
            st.session_state["query"] = ex

    query = st.text_input(
        "Search query",
        value=st.session_state.get("query", ""),
        placeholder='e.g. "a person in a red jacket holding a cup"',
        key="search_input",
    )

    if st.button("🔍 Search", type="primary", use_container_width=True) and query:
        with st.spinner(f'Searching for: "{query}"...'):
            results = api_post("/search/text", {
                "query": query,
                "top_k": top_k,
                "min_score": min_score,
                "media_type": media_filter,
            })

        if isinstance(results, list):
            render_result_grid(results, cols=grid_cols)
        elif "error" in results:
            st.error(results["error"])


# ── TAB 2: Image Search ───────────────────────────────────────────────
with tab2:
    st.header("Search by Image")
    st.markdown("Upload an image to find visually similar images in the index.")

    uploaded = st.file_uploader(
        "Upload query image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="image_search_upload",
    )

    if uploaded:
        col1, col2 = st.columns([1, 3])
        with col1:
            st.image(uploaded, caption="Query image", use_column_width=True)

        with col2:
            if st.button("🔍 Find Similar Images", type="primary"):
                with st.spinner("Searching for similar images..."):
                    results = api_post(
                        f"/search/image?top_k={top_k}",
                        files={"file": (uploaded.name, uploaded.getvalue(), "image/jpeg")},
                    )

                if isinstance(results, list):
                    render_result_grid(results, cols=grid_cols)
                elif "error" in results:
                    st.error(results["error"])


# ── TAB 3: Index Media ────────────────────────────────────────────────
with tab3:
    st.header("Index Your Media")

    index_mode = st.radio("Index mode", ["📁 Folder", "⬆️ Upload Files"], horizontal=True)

    if index_mode == "📁 Folder":
        st.markdown("Point to a folder on your machine containing images or videos.")
        folder_path = st.text_input(
            "Folder path",
            placeholder="/path/to/your/images",
        )
        col1, col2, col3 = st.columns(3)
        recursive = col1.checkbox("Include subfolders", value=True)
        force = col2.checkbox("Force re-index", value=False)
        interval = col3.number_input("Video frame interval (sec)", 1.0, 30.0, 2.0, step=0.5)

        if st.button("🚀 Start Indexing", type="primary") and folder_path:
            with st.spinner(f"Indexing {folder_path}... (this may take a few minutes)"):
                result = api_post("/index/folder", {
                    "folder_path": folder_path,
                    "recursive": recursive,
                    "force_reindex": force,
                    "video_interval_sec": interval,
                })

            if result.get("status") == "success":
                summary = result.get("summary", {})
                st.success(
                    f"✅ Indexed successfully! "
                    f"{summary.get('images_indexed', 0)} images, "
                    f"{summary.get('video_frames_indexed', 0)} video frames. "
                    f"Total in index: {result.get('total_indexed', 0)}"
                )
                st.rerun()
            else:
                st.error(f"Indexing failed: {result}")

    else:
        st.markdown("Upload image files directly for instant indexing.")
        uploaded_files = st.file_uploader(
            "Upload images",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
            key="index_upload",
        )

        if uploaded_files and st.button("📤 Upload & Index", type="primary"):
            files = [
                ("files", (f.name, f.getvalue(), "image/jpeg"))
                for f in uploaded_files
            ]
            with st.spinner(f"Indexing {len(uploaded_files)} images..."):
                result = api_post("/index/upload", files=files)

            if result.get("status") == "success":
                st.success(
                    f"✅ {result['indexed']} images indexed. "
                    f"Total: {result['total_in_index']}"
                )
                st.rerun()
            else:
                st.error(f"Upload failed: {result}")

    st.divider()
    if st.button("🗑️ Reset Index", type="secondary"):
        if st.checkbox("Confirm reset — this deletes all indexed data"):
            api_get("/index/reset")
            st.warning("Index cleared.")
            st.rerun()


# ── TAB 4: How It Works ──────────────────────────────────────────────
with tab4:
    st.header("How It Works")
    st.markdown("""
    ## Architecture

    ```
    Your Images / Videos
           │
           ▼
    CLIP Image Encoder (ViT-B/32)
    Converts each image → 512-dimensional vector
           │
           ▼
    FAISS Vector Index
    Stores all embeddings for fast similarity search
           │
           ▼
    Search Query: "person wearing red jacket"
           │
           ▼
    CLIP Text Encoder
    Converts query → 512-dimensional vector (same space as images!)
           │
           ▼
    Cosine Similarity Search in FAISS
    Finds nearest image vectors to query vector
           │
           ▼
    Results ranked by similarity score
    ```

    ## Why CLIP is Different

    Traditional image search = keyword matching on filenames or tags.

    CLIP = trained on 400 million image-text pairs to understand that:
    - "a dog" and 🐕 are semantically close
    - "crowded street" and a photo of Times Square are close
    - "empty shelf" and a bare supermarket aisle are close

    Image and text share the **same vector space** — that's why you can
    search images with text without any labels.

    ## FAISS at Scale

    | Collection Size | Index Type | Search Speed |
    |---|---|---|
    | < 10k images | FlatIP (exact) | < 5ms |
    | 10k – 1M | IVFFlat (approximate) | < 10ms |
    | > 1M | IVFPQ (compressed) | < 20ms |

    FAISS is used in production at Meta, Spotify, and Airbnb for
    billion-scale vector search.
    """)
