"""FastAPI API layer exposing the existing Electronics Book Assistant RAG pipeline."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
os.environ.setdefault("PYTHONPATH", str(ROOT_DIR))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.calculator import FORMULAS, evaluate_expression, solve_formula, try_solve_from_query
from src.config import DEFAULT_LLM_PROVIDER, EVAL_RESULTS_PATH
from src.evaluate import run_evaluation
from src.llm import generate_answer
from src.retriever import HybridRetriever

app = FastAPI(
    title="Electronics Book Assistant API",
    description="FastAPI wrapper over the existing FAISS + BM25 + Reranker + SymPy + Gemini RAG pipeline.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    """Lazily initialize and cache the HybridRetriever singleton."""
    return HybridRetriever(use_reranker=True)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Student question or numerical problem")
    retrieval_mode: str = Field(
        default="hybrid",
        description="Either 'hybrid' (Vector + BM25 + Rerank) or 'vector' (Vector-Only Baseline)",
    )


class FormulaCalcRequest(BaseModel):
    formula_id: str
    solve_for: str
    known_values: dict[str, float]


class ExpressionCalcRequest(BaseModel):
    expression: str = Field(..., min_length=1)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    calc_res = try_solve_from_query(query)
    retrieval_query = (
        f"{query} {calc_res['formula_name']}"
        if calc_res and "formula_name" in calc_res
        else query
    )

    retriever = get_retriever()
    mode = req.retrieval_mode.lower()
    if mode == "vector":
        sources = retriever.search_vector_only(retrieval_query, top_k=5)
        mode_label = "Vector-Only (Baseline)"
    else:
        sources = retriever.search_hybrid(retrieval_query, top_k=5, use_reranker=True)
        mode_label = "Hybrid (Vector + BM25 + Rerank)"

    gen = generate_answer(
        query,
        sources,
        calc_result=calc_res,
        provider=DEFAULT_LLM_PROVIDER,
    )

    visible_sources = [] if gen["used_fallback"] else [asdict(s) for s in sources]
    return {
        "answer": gen["answer"],
        "used_fallback": gen["used_fallback"],
        "provider": gen["provider"],
        "retrieval_mode": mode_label,
        "calculation": calc_res,
        "sources": visible_sources,
    }


@app.get("/api/formulas")
def list_formulas() -> list[dict[str, Any]]:
    return [
        {
            "id": spec.id,
            "name": spec.name,
            "display_eq": spec.display_eq,
            "variables": spec.variables,
            "units": spec.units,
            "source_title": spec.source_title,
            "source_page": spec.source_page,
            "source_section": spec.source_section,
        }
        for spec in FORMULAS.values()
    ]


@app.post("/api/calculate/formula")
def calculate_formula(req: FormulaCalcRequest) -> dict[str, Any]:
    try:
        return solve_formula(req.formula_id, req.solve_for, req.known_values)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/calculate/expression")
def calculate_expression(req: ExpressionCalcRequest) -> dict[str, Any]:
    try:
        return evaluate_expression(req.expression)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/evaluate")
def get_evaluation() -> dict[str, Any]:
    if not EVAL_RESULTS_PATH.exists():
        return run_evaluation(save=True)
    return json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))


@app.post("/api/evaluate/run")
def trigger_evaluation() -> dict[str, Any]:
    return run_evaluation(save=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
