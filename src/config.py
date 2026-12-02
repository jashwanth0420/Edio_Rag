"""Configuration constants for the Electronics Book Assistant."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def load_dotenv(env_path: Path | None = None, override: bool = False) -> None:
    """Load key=value pairs from .env into os.environ."""
    target = env_path or (BASE_DIR / ".env")
    if not target.exists():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val and (override or key not in os.environ):
            os.environ[key] = val


load_dotenv()

DATA_DIR = BASE_DIR / "data"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
FAISS_INDEX_PATH = DATA_DIR / "faiss.index"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
EVAL_RESULTS_PATH = DATA_DIR / "eval_results.json"

BOOKS = [
    {
        "filename": "Fiore_DC_Electrical_Circuit_Analysis.pdf",
        "title": "DC Electrical Circuit Analysis (James M. Fiore)",
        "short_title": "DC Circuit Analysis",
    },
    {
        "filename": "Fiore_Semiconductor_Devices.pdf",
        "title": "Semiconductor Devices: Theory and Application (James M. Fiore)",
        "short_title": "Semiconductor Devices",
    },
    {
        "filename": "Electronics_Reference_Pack.pdf",
        "title": "Electronics Reference Pack",
        "short_title": "Reference Pack",
    },
]

# Chunking parameters
CHUNK_TARGET_WORDS = 280
CHUNK_MAX_WORDS = 380
CHUNK_OVERLAP_WORDS = 45
MIN_CHUNK_WORDS = 25

# Embedding and reranking models (fastembed / ONNX)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

# Retrieval parameters
VECTOR_CANDIDATES = 15
BM25_CANDIDATES = 15
RERANK_CANDIDATES = 15
FINAL_TOP_K = 5
RRF_VECTOR_WEIGHT = 1.35
RRF_BM25_WEIGHT = 0.75
RRF_K = 40
RERANK_BLEND_ALPHA = 0.65
TOC_DEMOTION_PENALTY = 0.40
META_SECTION_PENALTY = 0.18
MIN_EVIDENCE_SCORE = 0.05  # Cross-encoder / relevance threshold for fallback

# LLM defaults (overridable via .env)
DEFAULT_LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "auto")
DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
