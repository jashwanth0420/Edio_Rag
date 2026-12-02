"""Evaluation script comparing Vector-only vs Hybrid+Rerank retrieval on 15 questions."""

from __future__ import annotations

import json
from dataclasses import dataclass

from src.config import EVAL_RESULTS_PATH
from src.retriever import HybridRetriever, RetrievedChunk


@dataclass(frozen=True)
class EvalItem:
    """Single evaluation question with expected supporting textbook pages."""

    qid: str
    question: str
    filename: str
    expected_pages: list[int]
    topic: str


EVAL_QUESTIONS: list[EvalItem] = [
    EvalItem(
        qid="Q1",
        question="What is Ohm's law and how are voltage, current, and resistance related?",
        filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
        expected_pages=[47, 48, 50, 52, 54, 74, 75, 76, 79, 80, 81, 82],
        topic="Ohm's Law",
    ),
    EvalItem(
        qid="Q2",
        question="State Kirchhoff's Voltage Law (KVL) for a closed loop.",
        filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
        expected_pages=[74, 79, 82, 83, 88, 96, 97],
        topic="Kirchhoff's Voltage Law",
    ),
    EvalItem(
        qid="Q3",
        question="How does the voltage divider rule work in a series resistive circuit?",
        filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
        expected_pages=[88, 89, 90, 91, 96, 97],
        topic="Voltage Divider Rule",
    ),
    EvalItem(
        qid="Q4",
        question="How do you find the Thévenin equivalent voltage and resistance of a network?",
        filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
        expected_pages=[170, 181, 182, 183, 184, 185, 186, 187],
        topic="Thévenin's Theorem",
    ),
    EvalItem(
        qid="Q5",
        question="What is Norton's theorem and how is it related to Thévenin's equivalent?",
        filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
        expected_pages=[170, 187, 198, 206, 207],
        topic="Norton's Theorem",
    ),
    EvalItem(
        qid="Q6",
        question="Explain the Maximum Power Transfer Theorem for DC circuits.",
        filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
        expected_pages=[170, 188, 189, 190, 191],
        topic="Maximum Power Transfer",
    ),
    EvalItem(
        qid="Q7",
        question="How does nodal analysis solve for node voltages in a multi-source DC circuit?",
        filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
        expected_pages=[214, 215, 216, 217, 218, 219, 220],
        topic="Nodal Analysis",
    ),
    EvalItem(
        qid="Q8",
        question="What is the RC time constant tau and how long does a capacitor take to charge?",
        filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
        expected_pages=[275, 276, 277, 278, 279, 280, 281],
        topic="RC Time Constant",
    ),
    EvalItem(
        qid="Q9",
        question="How does a Zener diode regulate voltage in reverse breakdown?",
        filename="Fiore_Semiconductor_Devices.pdf",
        expected_pages=[47, 48, 49, 50, 56, 58, 59],
        topic="Zener Diode",
    ),
    EvalItem(
        qid="Q10",
        question="What is a Schottky diode and why is it used for fast switching?",
        filename="Fiore_Semiconductor_Devices.pdf",
        expected_pages=[47, 54, 56, 398, 399],
        topic="Schottky Diode",
    ),
    EvalItem(
        qid="Q11",
        question="What is the Early voltage (VA) in a bipolar junction transistor?",
        filename="Fiore_Semiconductor_Devices.pdf",
        expected_pages=[90, 96, 97, 98, 112],
        topic="Early Voltage",
    ),
    EvalItem(
        qid="Q12",
        question="Explain the Ebers-Moll model for a BJT transistor.",
        filename="Fiore_Semiconductor_Devices.pdf",
        expected_pages=[90, 101, 102, 103, 104, 112],
        topic="Ebers-Moll Model",
    ),
    EvalItem(
        qid="Q13",
        question="What is pinch-off voltage (Vp) in a JFET?",
        filename="Fiore_Semiconductor_Devices.pdf",
        expected_pages=[266, 267, 268, 269, 270, 271, 272],
        topic="JFET Pinch-off",
    ),
    EvalItem(
        qid="Q14",
        question="How does a Darlington pair increase current gain?",
        filename="Fiore_Semiconductor_Devices.pdf",
        expected_pages=[181, 182, 184, 190, 191],
        topic="Darlington Pair",
    ),
    EvalItem(
        qid="Q15",
        question="What are the ideal operational amplifier assumptions with negative feedback?",
        filename="Electronics_Reference_Pack.pdf",
        expected_pages=[6],
        topic="Ideal Op-Amp Assumptions",
    ),
]


def _score_results(item: EvalItem, results: list[RetrievedChunk]) -> tuple[bool, float, list[str]]:
    """Return (hit_at_5, reciprocal_rank, retrieved_citations)."""
    citations = [f"{r.short_title} p.{r.page}" for r in results]
    for rank, r in enumerate(results, start=1):
        if r.filename == item.filename and r.page in item.expected_pages:
            return True, 1.0 / rank, citations
    return False, 0.0, citations


def run_evaluation(save: bool = True) -> dict:
    """Run vector-only vs hybrid+rerank evaluation on all 15 questions."""
    retriever = HybridRetriever(use_reranker=True)

    rows = []
    vec_hits = 0
    hyb_hits = 0
    vec_rr_sum = 0.0
    hyb_rr_sum = 0.0

    for item in EVAL_QUESTIONS:
        vec_res = retriever.search_vector_only(item.question, top_k=5)
        hyb_res = retriever.search_hybrid(item.question, top_k=5, use_reranker=True)

        v_hit, v_rr, v_cites = _score_results(item, vec_res)
        h_hit, h_rr, h_cites = _score_results(item, hyb_res)

        vec_hits += int(v_hit)
        hyb_hits += int(h_hit)
        vec_rr_sum += v_rr
        hyb_rr_sum += h_rr

        rows.append(
            {
                "qid": item.qid,
                "topic": item.topic,
                "question": item.question,
                "expected": f"{item.filename} pp.{item.expected_pages[:3]}",
                "vector_hit": v_hit,
                "vector_mrr": round(v_rr, 3),
                "vector_top3": v_cites[:3],
                "hybrid_hit": h_hit,
                "hybrid_mrr": round(h_rr, 3),
                "hybrid_top3": h_cites[:3],
            }
        )

    n = len(EVAL_QUESTIONS)
    summary = {
        "num_questions": n,
        "vector_only": {
            "top5_hits": vec_hits,
            "top5_hit_rate": round(vec_hits / n * 100, 1),
            "mrr_at_5": round(vec_rr_sum / n, 3),
        },
        "hybrid_rerank": {
            "top5_hits": hyb_hits,
            "top5_hit_rate": round(hyb_hits / n * 100, 1),
            "mrr_at_5": round(hyb_rr_sum / n, 3),
        },
        "details": rows,
    }

    if save:
        EVAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        EVAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


if __name__ == "__main__":
    res = run_evaluation(save=True)
    print("=== Evaluation Summary ===")
    print(f"Questions: {res['num_questions']}")
    print(
        f"Vector-Only   -> Top-5 Hit Rate: {res['vector_only']['top5_hit_rate']}% "
        f"({res['vector_only']['top5_hits']}/{res['num_questions']}), MRR@5: {res['vector_only']['mrr_at_5']}"
    )
    print(
        f"Hybrid+Rerank -> Top-5 Hit Rate: {res['hybrid_rerank']['top5_hit_rate']}% "
        f"({res['hybrid_rerank']['top5_hits']}/{res['num_questions']}), MRR@5: {res['hybrid_rerank']['mrr_at_5']}"
    )
    for row in res["details"]:
        print(
            f"  {row['qid']} ({row['topic']:24s}): Vector={'HIT' if row['vector_hit'] else 'MISS'} | "
            f"Hybrid+Rerank={'HIT' if row['hybrid_hit'] else 'MISS'}"
        )
