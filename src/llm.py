"""Grounded answer generation with Gemini, OpenAI, or zero-key extractive fallback."""

from __future__ import annotations

import os
import re
from typing import Any

from src.config import DEFAULT_GEMINI_MODEL, DEFAULT_OPENAI_MODEL, load_dotenv
from src.retriever import RetrievedChunk, tokenize

SYSTEM_PROMPT = """You are an Electronics Book Assistant for diploma and B.E. electronics students.
Answer the student's question using ONLY the provided textbook excerpts and any verified SymPy Calculation Result.
Prioritize relevance, technical accuracy, and conciseness over length.

Structure valid answers using these numbered sections (omit Mathematical Formula or Example if not present in the excerpts):
1. **Definition** — One or two crisp sentences defining the concept, with `[Title, p. XX]` directly beside the statement.
2. **Explanation** — Concise, logical bullet points explaining the concept. Avoid unrelated concepts, filler, and repetition; place `[Title, p. XX]` directly alongside each supported statement. Distinguish mobile charge carriers from fixed ions where relevant.
3. **Mathematical Formula** — Only directly relevant equation(s) and variable meanings (or SymPy verified steps if provided), with `[Title, p. XX]` beside the formula. Omit this section if no formula applies.
4. **Example** — A brief worked example from the excerpts (or the SymPy calculation) if directly relevant. Omit this section if no example is available.
5. **Textbook References** — Bulleted list of ONLY the sources actually cited above, in `[Title, p. XX — Section]` format.

Rules:
- When a SymPy Calculation Result is provided, it is verified evidence from the cited textbook formula: ALWAYS explain the calculation step by step in LaTeX (`$...$` or `$$...$$`) and cite its Formula Source. Never say you could not find the answer when a SymPy Calculation Result is provided.
- Ignore retrieved excerpts that discuss a different component or unrelated topic.
- Never invent facts or include irrelevant/redundant citations.
- Only when NO SymPy Calculation Result is provided AND the excerpts do not contain the answer, reply clearly:
  "I could not find the answer to this question in the provided textbooks." """


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format top-k retrieved chunks into a numbered context block."""
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(
            f"[{i}] {c.short_title} ({c.document}), PDF Page {c.page}, Section: {c.section}\n"
            f"{c.text}"
        )
    return "\n\n".join(blocks)


def _has_sufficient_evidence(
    query: str, chunks: list[RetrievedChunk], calc_result: dict[str, Any] | None
) -> bool:
    """Check whether retrieved chunks or SymPy calculation provide valid evidence."""
    if calc_result is not None:
        return True
    if not chunks:
        return False

    top = chunks[0]
    # Cross-encoder ms-marco-MiniLM-L-6-v2 outputs logits; irrelevant queries typically score < -4.5
    if top.rerank_score is not None and top.rerank_score < -4.5:
        return False

    # Also verify at least minimal token overlap for very short / out-of-domain queries
    q_tokens = {t for t in tokenize(query) if len(t) > 2}
    if q_tokens:
        combined_tokens = set()
        for c in chunks[:3]:
            combined_tokens.update(tokenize(f"{c.section} {c.text}"))
        if not (q_tokens & combined_tokens):
            return False
    return True


STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "the", "and", "for", "with", "from", "into", "that", "this", "these",
    "those", "are", "was", "were", "can", "could", "does", "did", "has",
    "have", "had", "not", "but", "about", "between", "related", "explain",
    "state", "define", "find", "calculate", "work", "used", "use",
}

LEAD_SECTION_RE = re.compile(r"^(?:\d+\.\d+\s+[A-Z][A-Za-z0-9 ,'\-]{1,40}\s+|Summary\s+)")


def _clean_sentence(sent: str) -> str:
    """Trim leading section-number prefixes and normalize spaces."""
    s = re.sub(r"\s+", " ", sent).strip()
    s = LEAD_SECTION_RE.sub("", s).strip()
    return s


def _extractive_fallback(
    query: str,
    chunks: list[RetrievedChunk],
    calc_result: dict[str, Any] | None,
) -> str:
    """Synthesize a concise, high-precision 5-part answer without an external LLM API."""
    q_tokens = {t for t in tokenize(query) if len(t) > 1 and t not in STOPWORDS}
    if not q_tokens:
        q_tokens = {t for t in tokenize(query) if len(t) > 1}

    # Collect candidate sentences from non-TOC retrieved chunks
    candidates: list[tuple[str, RetrievedChunk, int, set[str]]] = []
    seen_sentences: set[str] = set()
    for rank_idx, c in enumerate(chunks[:5]):
        if ". ." in c.text or "table of contents" in c.section.lower():
            continue
        for raw_sent in re.split(r"(?<=[.!?])\s+", c.text):
            s_clean = _clean_sentence(raw_sent)
            if len(s_clean) < 28 or s_clean in seen_sentences:
                continue
            # Skip TOC-like, pure heading fragments, or mid-sentence lowercase fragments
            if ". ." in s_clean or s_clean.endswith(":") or s_clean[0].islower():
                continue
            seen_sentences.add(s_clean)
            s_toks = set(tokenize(f"{c.section} {s_clean}"))
            candidates.append((s_clean, c, rank_idx, s_toks))

    # Compute IDF-like weight for each query token across candidate sentences
    doc_freq = {
        tok: sum(1 for _, _, _, toks in candidates if tok in toks)
        for tok in q_tokens
    }
    n_cand = max(1, len(candidates))
    tok_weights = {
        tok: 1.0 + (n_cand / (1.0 + doc_freq[tok])) ** 0.5
        for tok in q_tokens
    }

    scored: list[tuple[float, str, RetrievedChunk]] = []
    for s_clean, chunk, rank_idx, s_toks in candidates:
        matched = q_tokens & s_toks
        if not matched:
            continue
        # Require strong relevance when multiple query terms exist
        coverage = len(matched) / len(q_tokens)
        if len(q_tokens) >= 3 and len(matched) < 2 and coverage < 0.35:
            continue

        rel_score = sum(tok_weights[t] for t in matched)
        # Prefer higher-ranked chunks from Hybrid+Rerank
        rank_bonus = max(0.0, 1.5 - 0.3 * rank_idx)
        # Prefer sentences that actually contain the matched terms in the text (not just section)
        text_toks = set(tokenize(s_clean))
        text_hits = len(q_tokens & text_toks)
        if text_hits == 0:
            continue
        scored.append((rel_score + rank_bonus + 0.5 * text_hits, s_clean, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    if scored:
        min_rel = scored[0][0] * 0.55
        scored = [item for item in scored if item[0] >= min_rel]

    # Pick 1. Definition (prefer definitional phrasing among top relevant sentences)
    def_cues = ("is called", "is defined", "denoted as", "states that", "is a ", "are that", "assumptions")
    def_item: tuple[str, RetrievedChunk] | None = None
    for _, s_clean, chunk in scored[:8]:
        s_low = s_clean.lower()
        if any(cue in s_low for cue in def_cues) and len(s_clean) <= 280:
            def_item = (s_clean, chunk)
            break
    if def_item is None and scored:
        def_item = (scored[0][1], scored[0][2])

    used_texts: set[str] = {def_item[0]} if def_item else set()
    cited_chunks: dict[tuple[str, int], RetrievedChunk] = {}
    if def_item:
        cited_chunks[(def_item[1].document, def_item[1].page)] = def_item[1]

    explanation_lines: list[str] = []
    formula_lines: list[str] = []
    example_lines: list[str] = []

    for _, s_clean, chunk in scored:
        if s_clean in used_texts:
            continue
        s_low = s_clean.lower()
        cite = f"[{chunk.short_title}, p. {chunk.page}]"
        if ("example" in s_low) and len(example_lines) < 1:
            example_lines.append(f"- {s_clean} **{cite}**")
            used_texts.add(s_clean)
            cited_chunks[(chunk.document, chunk.page)] = chunk
        elif ("=" in s_clean or "equation" in s_low or "formula" in s_low) and len(formula_lines) < 2:
            formula_lines.append(f"- {s_clean} **{cite}**")
            used_texts.add(s_clean)
            cited_chunks[(chunk.document, chunk.page)] = chunk
        elif len(explanation_lines) < 3:
            explanation_lines.append(f"- {s_clean} **{cite}**")
            used_texts.add(s_clean)
            cited_chunks[(chunk.document, chunk.page)] = chunk

    if calc_result is not None:
        if "formula_name" in calc_result:
            formula_lines.insert(0, f"- **SymPy Formula ({calc_result['formula_name']}):**")
        for step in calc_result.get("steps", []):
            formula_lines.append(f"  - {step}")
        if "citation" in calc_result:
            formula_lines.append(f"  - *Formula Source:* [{calc_result['citation']}]")

    def_str = (
        f"{def_item[0]} **[{def_item[1].short_title}, p. {def_item[1].page}]**"
        if def_item
        else "No explicit definition found in the retrieved excerpts."
    )
    ref_lines = [
        f"- [{c.short_title}, p. {c.page}] — *{c.section}* ({c.document})"
        for c in cited_chunks.values()
    ]

    sections = [
        f"### 1. Definition\n{def_str}",
        "### 2. Explanation\n" + ("\n".join(explanation_lines) if explanation_lines else "See the definition above."),
    ]
    if formula_lines:
        sections.append("### 3. Mathematical Formula\n" + "\n".join(formula_lines))
    if example_lines:
        sections.append("### 4. Example\n" + "\n".join(example_lines))
    sections.append("### Textbook References\n" + ("\n".join(ref_lines) if ref_lines else "None"))
    return "\n\n".join(sections)


def generate_answer(
    query: str,
    chunks: list[RetrievedChunk],
    calc_result: dict[str, Any] | None = None,
    provider: str = "auto",
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Generate a grounded answer with citations and missing-evidence fallback."""
    load_dotenv(override=True)
    if not _has_sufficient_evidence(query, chunks, calc_result):
        return {
            "answer": (
                "I could not find the answer to this question in the provided textbooks "
                "(DC Electrical Circuit Analysis, Semiconductor Devices, or Electronics Reference Pack)."
            ),
            "used_fallback": True,
            "provider": "evidence-guard",
        }

    context_str = format_context(chunks)
    calc_str = ""
    if calc_result is not None:
        calc_str = "\n\nSymPy Calculation Result:\n" + "\n".join(calc_result.get("steps", []))
        if "citation" in calc_result:
            calc_str += f"\nFormula Source: {calc_result['citation']}"

    calc_instruction = (
        "Explain the verified SymPy calculation step by step using LaTeX ($...$ or $$...$$) and cite the Formula Source."
        if calc_result is not None
        else "Provide a clear, concise answer with exact [Title, p. XX] citations. Format mathematical formulas using LaTeX ($...$ or $$...$$)."
    )
    user_prompt = (
        f"Student Question: {query}\n\n"
        f"Textbook Excerpts:\n{context_str}"
        f"{calc_str}\n\n"
        f"{calc_instruction}"
    )

    pasted = (api_key or "").strip()
    if provider == "gemini":
        gemini_key = pasted or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        openai_key = None
    elif provider == "openai":
        gemini_key = None
        openai_key = pasted or os.environ.get("OPENAI_API_KEY")
    elif provider == "auto":
        if pasted:
            gemini_key = None if pasted.startswith("sk-") else pasted
            openai_key = pasted if pasted.startswith("sk-") else None
        else:
            gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            openai_key = os.environ.get("OPENAI_API_KEY")
    else:
        gemini_key = None
        openai_key = None

    if provider in ("auto", "gemini") and gemini_key:
        gemini_model = (model or "").strip() or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=gemini_key)
            resp = client.models.generate_content(
                model=gemini_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,
                ),
            )
            if resp.text:
                return {
                    "answer": resp.text.strip(),
                    "used_fallback": False,
                    "provider": gemini_model,
                }
        except Exception as exc:
            return {
                "answer": f"> ⚠️ **Gemini API fallback:** `{exc}`\n\n" + _extractive_fallback(query, chunks, calc_result),
                "used_fallback": False,
                "provider": "extractive-fallback",
            }

    if provider in ("auto", "openai") and openai_key:
        openai_model = (model or "").strip() or os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        try:
            from openai import OpenAI

            client = OpenAI(api_key=openai_key)
            resp = client.chat.completions.create(
                model=openai_model,
                temperature=0.1,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = resp.choices[0].message.content
            if content:
                return {
                    "answer": content.strip(),
                    "used_fallback": False,
                    "provider": openai_model,
                }
        except Exception as exc:
            if provider == "openai":
                return {
                    "answer": f"OpenAI API error: {exc}\n\n" + _extractive_fallback(query, chunks, calc_result),
                    "used_fallback": False,
                    "provider": "extractive-fallback",
                }

    return {
        "answer": _extractive_fallback(query, chunks, calc_result),
        "used_fallback": False,
        "provider": "extractive-offline",
    }
