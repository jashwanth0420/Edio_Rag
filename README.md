# ⚡ Electronics Book Assistant

A grounded Retrieval-Augmented Generation (RAG) chatbot and SymPy numerical solver for diploma and B.E. electronics students, built over:
1. **DC Electrical Circuit Analysis** (James M. Fiore)
2. **Semiconductor Devices: Theory and Application** (James M. Fiore)
3. **Electronics Reference Pack**

> Note: Source PDFs are excluded from version control via `.gitignore`.

## Architecture

```mermaid
flowchart LR
    PDF["3 Electronics PDFs"] -->|PyMuPDF + Section Chunker| Chunks["data/chunks.jsonl (1,098 chunks)"]
    Chunks -->|BAAI/bge-small-en-v1.5| FAISS["FAISS Index (Top 15)"]
    Chunks -->|Tokenized Corpus| BM25["BM25Okapi (Top 15)"]
    Query["Student Question"] --> FAISS
    Query --> BM25
    FAISS --> RRF["Reciprocal Rank Fusion (Top 15)"]
    BM25 --> RRF
    RRF -->|Xenova/ms-marco-MiniLM-L-6-v2| Rerank["Cross-Encoder Reranker (Top 5)"]
    Query -->|Numerical Detection| SymPy["SymPy Calculator + Formula Citations"]
    Rerank --> Generator["Grounded Answer Generator (Gemini / OpenAI / Offline Extractive)"]
    SymPy --> Generator
    Generator --> UI["Streamlit UI: Chat + Verified Sources + Calculator + Eval"]
```

## Features

- **Book Chat with PDF Page Citations**: Answers strictly from the indexed textbooks with `[Title, p. XX]` citations and an explicit fallback when evidence is missing.
- **Hybrid Search + Reranking**: Combines dense BGE vector search (`BAAI/bge-small-en-v1.5` via `fastembed` + FAISS) and sparse `BM25Okapi` via Reciprocal Rank Fusion, then reranks the top 15 candidates with `Xenova/ms-marco-MiniLM-L-6-v2` to pass the best 5 to the generator.
- **SymPy Electronics Calculator**: Solves 10 built-in textbook formulas symbolically and numerically (with textbook page citations) plus free-form expressions and single-variable equations.
- **15-Question Retrieval Evaluation**: Benchmarks Vector-Only baseline vs Hybrid + Rerank on Top-5 Hit Rate and MRR@5.

## Setup & Usage

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Place the 3 source PDFs** in the project root (`Electronics_Reference_Pack.pdf`, `Fiore_DC_Electrical_Circuit_Analysis.pdf`, `Fiore_Semiconductor_Devices.pdf`) and extract chunks:
   ```bash
   python -m src.ingest
   ```
3. **(Optional) Run the 15-question evaluation**:
   ```bash
   python -m src.evaluate
   ```
4. **Launch the Streamlit Interface**:
   ```bash
   python -m streamlit run app.py
   ```
   *(Optional: an alternative FastAPI + React frontend is also available in `backend/main.py` and `frontend/`.)*

## Evaluation Results (Baseline vs Improved)

Evaluated across 15 electronics questions spanning all 3 source documents (`src/evaluate.py`):

| Retrieval Method | Top-5 Hits | Top-5 Hit Rate | MRR@5 |
|---|---:|---:|---:|
| **Vector-Only (Baseline)** | 14 / 15 | 93.3% | 0.856 |
| **Hybrid (Vector + BM25) + Cross-Encoder Rerank** | **15 / 15** | **100.0%** | **0.889** |

*Notable improvement*: On `Q11 (Early Voltage)`, Vector-Only missed the supporting page in the top 5, whereas Hybrid + Rerank recovered it cleanly via BM25 lexical matching + cross-encoder reranking.
