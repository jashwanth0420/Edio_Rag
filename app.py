"""Streamlit frontend for the Electronics Book Assistant (Cortex White + Lavender + Black theme)."""

from __future__ import annotations

import base64
import json
import uuid
from dataclasses import asdict
from pathlib import Path
import streamlit as st

from src.calculator import FORMULAS, evaluate_expression, solve_formula, try_solve_from_query
from src.config import BASE_DIR, DATA_DIR, DEFAULT_LLM_PROVIDER, EVAL_RESULTS_PATH
from src.evaluate import run_evaluation
from src.llm import generate_answer
from src.retriever import HybridRetriever, RetrievedChunk

CHAT_HISTORY_PATH = DATA_DIR / "chat_history.json"
ICONS_DIR = BASE_DIR / "assets" / "icons"


def _icon_uri(filename: str) -> str:
    path = ICONS_DIR / filename
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"

st.set_page_config(
    page_title="Electronics AI — Book Assistant",
    page_icon="✦",
    layout="wide",
)

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --primary-color: #7C3AED;
    --background-color: #FFFFFF;
    --secondary-background-color: #FAFAFC;
    --text-color: #111827;
}

html, body, .stApp, input, textarea, table {
    font-family: 'Inter', sans-serif !important;
}

h1, h2, h3, h4, .brand-title, .cortex-hello, .cortex-sub {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

button, .top-pill, .research-pill, .upgrade-pill {
    font-family: 'Geist', 'Inter', sans-serif !important;
}

div[data-testid="stExpander"] summary,
div[data-testid="stCaptionContainer"] {
    font-family: 'IBM Plex Sans', sans-serif !important;
}

div[data-testid="stMetricValue"] {
    font-family: 'Space Grotesk', sans-serif !important;
}

code, pre {
    font-family: 'IBM Plex Mono', monospace !important;
}

.stApp,
div[data-testid="stAppViewContainer"],
div[data-testid="stMain"],
div[data-testid="stBottom"],
div[data-testid="stBottom"] > div {
    background-color: #FFFFFF !important;
    color: #111827 !important;
}

header[data-testid="stHeader"] {
    background-color: #FFFFFF !important;
    border-bottom: 1px solid #F1F1F5 !important;
}
header[data-testid="stHeader"] * {
    color: #111827 !important;
}

/* Force crisp dark text in main content area and chat messages */
section[data-testid="stMain"] p,
section[data-testid="stMain"] li,
section[data-testid="stMain"] span,
section[data-testid="stMain"] label,
section[data-testid="stMain"] h1,
section[data-testid="stMain"] h2,
section[data-testid="stMain"] h3,
section[data-testid="stMain"] h4,
section[data-testid="stMain"] div[data-testid="stMarkdownContainer"] *,
div[data-testid="stChatMessage"] *,
div[data-testid="stChatMessageContent"] * {
    color: #111827 !important;
}

/* Pitch-black sidebar with crisp white text */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div {
    background-color: #090A0D !important;
    border-right: 1px solid #1C1F26 !important;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] *,
section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] * {
    color: #FFFFFF !important;
}

/* "+ New chat" button on black sidebar */
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"],
section[data-testid="stSidebar"] button[kind="primary"] {
    background-color: #7C3AED !important;
    border: 1px solid #8B5CF6 !important;
    border-radius: 12px !important;
}
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] *,
section[data-testid="stSidebar"] button[kind="primary"] * {
    color: #FFFFFF !important;
}

/* Clean borderless sidebar nav & history items (white text on black) */
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"],
section[data-testid="stSidebar"] button[kind="secondary"] {
    background-color: transparent !important;
    border: 1px solid #1E222B !important;
    border-radius: 10px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    padding: 0.45rem 0.7rem !important;
}
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] *,
section[data-testid="stSidebar"] button[kind="secondary"] * {
    color: #FFFFFF !important;
    background-color: transparent !important;
}
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover,
section[data-testid="stSidebar"] button[kind="secondary"]:hover {
    background-color: #181B22 !important;
    border-color: #2E3440 !important;
}

/* Search input: white background with grey placeholder & custom search icon */
section[data-testid="stSidebar"] div[data-baseweb="base-input"],
section[data-testid="stSidebar"] div[data-baseweb="input"],
section[data-testid="stSidebar"] input {
    background-color: #FFFFFF !important;
    border: 1px solid #D1D5DB !important;
    border-radius: 10px !important;
    color: #111827 !important;
}
section[data-testid="stSidebar"] input {
    background-image: url("__SEARCH_ICON__") !important;
    background-repeat: no-repeat !important;
    background-position: 10px center !important;
    background-size: 16px 16px !important;
    padding-left: 2.2rem !important;
}
section[data-testid="stSidebar"] input::placeholder {
    color: #6B7280 !important;
    opacity: 1 !important;
}

/* Custom PNG icons for sidebar navigation buttons */
.st-key-nav_chat button::before,
.st-key-nav_calc button::before,
.st-key-nav_eval button::before {
    content: "" !important;
    display: inline-block !important;
    width: 18px !important;
    height: 18px !important;
    min-width: 18px !important;
    margin-right: 10px !important;
    background-size: contain !important;
    background-repeat: no-repeat !important;
    background-position: center !important;
}
.st-key-nav_chat button::before {
    background-image: url("__BOOK_ICON__") !important;
    filter: invert(1) !important;
}
.st-key-nav_calc button::before {
    background-image: url("__CALC_ICON__") !important;
}
.st-key-nav_eval button::before {
    background-image: url("__EVAL_ICON__") !important;
}

/* Brand & Top bar */
.brand-row {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    margin: 0.25rem 0 1rem 0;
}
.brand-badge {
    width: 32px;
    height: 32px;
    border-radius: 9px;
    background: linear-gradient(135deg, #DDD6FE 0%, #A78BFA 100%);
    color: #FFFFFF !important;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 18px;
}
.brand-title {
    font-weight: 700;
    font-size: 1.45rem !important;
    color: #FFFFFF !important;
    letter-spacing: -0.01em;
}
.top-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 12px;
    border-radius: 10px;
    border: 1px solid #ECECF2;
    background: #FFFFFF;
    font-size: 0.85rem;
    font-weight: 500;
    color: #111827 !important;
}
.upgrade-pill {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 6px 14px;
    border-radius: 10px;
    background: #111113;
    color: #FFFFFF !important;
    font-size: 0.8rem;
    font-weight: 500;
}

/* Centered Cortex Orb Hero */
.cortex-hero {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    padding: 2.2rem 1rem 1.2rem 1rem;
}
.cortex-orb {
    width: 78px;
    height: 78px;
    border-radius: 9999px;
    background: radial-gradient(circle at 35% 30%, #F5F3FF 0%, #DDD6FE 40%, #A78BFA 72%, #C4B5FD 100%);
    box-shadow: 0 14px 36px rgba(139, 92, 246, 0.30), inset 0 4px 12px rgba(255, 255, 255, 0.85);
    margin-bottom: 1.1rem;
}
.cortex-hello {
    font-size: 1.55rem !important;
    font-weight: 500 !important;
    color: #A78BFA !important;
    margin: 0 !important;
}
.cortex-sub {
    font-size: 1.85rem !important;
    font-weight: 600 !important;
    color: #111827 !important;
    margin: 0.2rem 0 1rem 0 !important;
}
.research-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 9px;
    border: 1px solid #DDD6FE;
    background: #F5F3FF;
    color: #6D28D9 !important;
    font-size: 0.78rem;
    font-weight: 500;
    margin-bottom: 0.6rem;
}

/* Main action cards & download button */
section[data-testid="stMain"] div[data-testid="stButton"] > button,
.st-key-quick_1 button,
.st-key-quick_2 button,
.st-key-quick_3 button,
div[data-testid="stDownloadButton"] button {
    background: #FFFFFF !important;
    background-color: #FFFFFF !important;
    border: 1px solid #ECECF2 !important;
    border-radius: 14px !important;
    color: #111827 !important;
    padding: 0.85rem 1rem !important;
    text-align: left !important;
    box-shadow: 0 2px 8px rgba(17, 24, 39, 0.04) !important;
}
section[data-testid="stMain"] div[data-testid="stButton"] > button *,
.st-key-quick_1 button *,
.st-key-quick_2 button *,
.st-key-quick_3 button *,
div[data-testid="stDownloadButton"] button * {
    color: #111827 !important;
}
section[data-testid="stMain"] div[data-testid="stButton"] > button:hover,
.st-key-quick_1 button:hover,
.st-key-quick_2 button:hover,
.st-key-quick_3 button:hover,
div[data-testid="stDownloadButton"] button:hover {
    background: #FAF8FF !important;
    background-color: #FAF8FF !important;
    border-color: #C4B5FD !important;
}
section[data-testid="stMain"] div[data-testid="stButton"] > button[kind="primary"] {
    background: #7C3AED !important;
    background-color: #7C3AED !important;
    border: 1px solid #7C3AED !important;
    border-radius: 10px !important;
}
section[data-testid="stMain"] div[data-testid="stButton"] > button[kind="primary"] * {
    color: #FFFFFF !important;
}

/* Chat bubbles */
div[data-testid="stChatMessage"] {
    background-color: #FFFFFF !important;
    border: 1px solid #ECECF2 !important;
    border-radius: 14px !important;
    padding: 0.75rem 1rem !important;
}
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
    background-color: #F5F3FF !important;
    border: 1px solid #DDD6FE !important;
}

/* Chat input pill: clean white background + dark text + grey placeholder */
div[data-testid="stChatInput"],
div[data-testid="stChatInput"] > div,
div[data-testid="stChatInput"] div[data-baseweb="textarea"],
div[data-testid="stChatInput"] div[data-baseweb="base-input"],
div[data-testid="stChatInput"] textarea {
    background-color: #FFFFFF !important;
    color: #111827 !important;
}
div[data-testid="stChatInput"] > div {
    border: 1px solid #DDD6FE !important;
    border-radius: 16px !important;
    box-shadow: 0 6px 24px rgba(124, 58, 237, 0.08) !important;
}
div[data-testid="stChatInput"] textarea::placeholder {
    color: #6B7280 !important;
    opacity: 1 !important;
}
div[data-testid="stChatInput"] button {
    background-color: #7C3AED !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
}
div[data-testid="stChatInput"] button svg {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}

/* Source expanders */
div[data-testid="stExpander"] {
    background-color: #FAFAFC !important;
    border: 1px solid #ECECF2 !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] details > summary {
    background-color: #F5F3FF !important;
    color: #111827 !important;
}
div[data-testid="stExpander"] summary * {
    color: #111827 !important;
}

code {
    background-color: #F3E8FF !important;
    color: #5B21B6 !important;
    padding: 0.1rem 0.35rem !important;
    border-radius: 6px !important;
}
</style>
"""


@st.cache_resource(show_spinner="Loading FAISS index, BM25, and CrossEncoder reranker...")
def get_retriever() -> HybridRetriever:
    return HybridRetriever(use_reranker=True)


def _load_sessions() -> list[dict]:
    if CHAT_HISTORY_PATH.exists():
        try:
            data = json.loads(CHAT_HISTORY_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass
    return [{"id": str(uuid.uuid4()), "title": "New Chat", "messages": [], "latest_sources": []}]


def _save_sessions(sessions: list[dict]) -> None:
    CHAT_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHAT_HISTORY_PATH.write_text(json.dumps(sessions, ensure_ascii=False, indent=2), encoding="utf-8")


def init_state() -> None:
    if "sessions" not in st.session_state:
        st.session_state.sessions = _load_sessions()
    if "active_session_id" not in st.session_state:
        st.session_state.active_session_id = st.session_state.sessions[0]["id"]
    if "active_page" not in st.session_state:
        st.session_state.active_page = "chat"


def _get_active_session() -> dict:
    for s in st.session_state.sessions:
        if s["id"] == st.session_state.active_session_id:
            return s
    st.session_state.active_session_id = st.session_state.sessions[0]["id"]
    return st.session_state.sessions[0]


def render_sources_panel(sources: list[RetrievedChunk | dict]) -> None:
    st.subheader("📚 Verified Textbook Sources (Top 5)")
    if not sources:
        st.info("Ask a question to inspect the retrieved textbook passages and PDF page citations.")
        return

    for idx, raw_src in enumerate(sources, start=1):
        src = RetrievedChunk(**raw_src) if isinstance(raw_src, dict) else raw_src
        score_bits = []
        if src.rerank_score is not None:
            score_bits.append(f"Rerank: `{src.rerank_score:.2f}`")
        if src.vector_rank is not None:
            score_bits.append(f"Vec #{src.vector_rank}")
        if src.bm25_rank is not None:
            score_bits.append(f"BM25 #{src.bm25_rank}")
        meta_line = " · ".join(score_bits) if score_bits else f"Score: `{src.score:.3f}`"

        with st.expander(
            f"[{idx}] {src.short_title} — PDF p. {src.page} ({src.section})",
            expanded=(idx <= 2),
        ):
            st.caption(f"**Document:** {src.document} | {meta_line}")
            st.write(src.text)


def main() -> None:
    init_state()
    css_rendered = (
        THEME_CSS.replace("__SEARCH_ICON__", _icon_uri("search.png"))
        .replace("__BOOK_ICON__", _icon_uri("book_chat.png"))
        .replace("__CALC_ICON__", _icon_uri("calculator.png"))
        .replace("__EVAL_ICON__", _icon_uri("eval.png"))
    )
    st.markdown(css_rendered, unsafe_allow_html=True)
    active_session = _get_active_session()

    with st.sidebar:
        st.markdown(
            '<div class="brand-row"><span class="brand-badge">✦</span>'
            '<span class="brand-title">Electronics AI</span></div>',
            unsafe_allow_html=True,
        )

        if st.button("＋ New chat", type="primary", use_container_width=True):
            new_sess = {
                "id": str(uuid.uuid4()),
                "title": "New Chat",
                "messages": [],
                "latest_sources": [],
            }
            st.session_state.sessions.insert(0, new_sess)
            st.session_state.active_session_id = new_sess["id"]
            st.session_state.active_page = "chat"
            _save_sessions(st.session_state.sessions)
            st.rerun()

        search_q = st.text_input("Search", placeholder="Search chats...", label_visibility="collapsed")

        # Navigation items with custom PNG icons
        if st.button("Book Chat", key="nav_chat", use_container_width=True):
            st.session_state.active_page = "chat"
            st.rerun()
        if st.button("SymPy Calculator", key="nav_calc", use_container_width=True):
            st.session_state.active_page = "calc"
            st.rerun()
        if st.button("Retrieval Evaluation", key="nav_eval", use_container_width=True):
            st.session_state.active_page = "eval"
            st.rerun()

        st.divider()
        retrieval_mode = st.radio(
            "Retrieval Mode",
            ["Hybrid (Vector + BM25 + Rerank)", "Vector-Only (Baseline)"],
            index=0,
        )

        st.divider()
        st.caption("History")

        saved_sessions = [
            s for s in st.session_state.sessions
            if s["messages"] and (not search_q.strip() or search_q.strip().lower() in s["title"].lower())
        ]
        if not saved_sessions:
            st.caption("No previous chats yet.")
        else:
            for s in saved_sessions:
                c_btn, c_del = st.columns([5, 1])
                label = f"{s['title'][:32]}..." if len(s["title"]) > 32 else s["title"]
                with c_btn:
                    if st.button(label, key=f"hist_{s['id']}", use_container_width=True):
                        st.session_state.active_session_id = s["id"]
                        st.session_state.active_page = "chat"
                        st.rerun()
                with c_del:
                    if st.button("🗑️", key=f"del_{s['id']}", use_container_width=True):
                        st.session_state.sessions = [
                            x for x in st.session_state.sessions if x["id"] != s["id"]
                        ]
                        if not st.session_state.sessions:
                            st.session_state.sessions = [
                                {"id": str(uuid.uuid4()), "title": "New Chat", "messages": [], "latest_sources": []}
                            ]
                        if st.session_state.active_session_id == s["id"]:
                            st.session_state.active_session_id = st.session_state.sessions[0]["id"]
                        _save_sessions(st.session_state.sessions)
                        st.rerun()

    # Top Cortex-style header bar
    top_l, top_r1, top_r2 = st.columns([5, 1.3, 1.2])
    with top_l:
        mode_tag = "Hybrid + Rerank" if retrieval_mode.startswith("Hybrid") else "Vector-Only"
        st.markdown(
            f'<div class="top-pill"><span class="brand-badge" style="width:20px;height:20px;font-size:12px;">✦</span>'
            f'<span>Electronics AI · {mode_tag}</span></div>',
            unsafe_allow_html=True,
        )
    with top_r1:
        if active_session["messages"]:
            export_md = "\n\n".join(
                f"**{m['role'].title()}:**\n{m['content']}" for m in active_session["messages"]
            )
            st.download_button(
                "⬇ Export chat",
                data=export_md,
                file_name="electronics_chat.md",
                mime="text/markdown",
                use_container_width=True,
            )
    with top_r2:
        st.markdown('<div class="upgrade-pill">⚡ SymPy + RAG</div>', unsafe_allow_html=True)

    retriever = get_retriever()

    if st.session_state.active_page == "chat":
        if not active_session["messages"]:
            # Exact centered Cortex hero layout
            _, center_col, _ = st.columns([1, 2.6, 1])
            with center_col:
                st.markdown(
                    """
                    <div class="cortex-hero">
                        <div class="cortex-orb"></div>
                        <p class="cortex-hello">Hello, Student</p>
                        <h2 class="cortex-sub">How can I assist you today?</h2>
                        <div class="research-pill">✦ Deeper Textbook Research · Hybrid + SymPy</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                quick_prompt = None
                c1, c2, c3 = st.columns(3)
                with c1:
                    if st.button("**Explain Concept**\n\nIdeal op-amp assumptions with negative feedback.", key="quick_1", use_container_width=True):
                        quick_prompt = "What are the ideal operational amplifier assumptions with negative feedback?"
                with c2:
                    if st.button("**Solve Numerical**\n\n9V across 1.5kΩ — find current & power.", key="quick_2", use_container_width=True):
                        quick_prompt = "9V, 1.5kΩ"
                with c3:
                    if st.button("**Check Facts**\n\nWhat is Early voltage (VA) in a BJT?", key="quick_3", use_container_width=True):
                        quick_prompt = "What is the Early voltage (VA) in a bipolar junction transistor?"

            user_input = st.chat_input("Ask me an electronics question or numerical problem...") or quick_prompt
        else:
            chat_col, src_col = st.columns([3, 2], gap="large")
            with chat_col:
                for msg in active_session["messages"]:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
                        if msg.get("meta"):
                            st.caption(msg["meta"])
            with src_col:
                render_sources_panel(active_session["latest_sources"])

            user_input = st.chat_input("Ask me an electronics question or numerical problem...")

        if user_input:
            if not active_session["messages"]:
                active_session["title"] = user_input
            active_session["messages"].append({"role": "user", "content": user_input})

            with st.spinner("Searching textbooks and verifying calculations..."):
                calc_res = try_solve_from_query(user_input)
                retrieval_query = (
                    f"{user_input} {calc_res['formula_name']}"
                    if calc_res and "formula_name" in calc_res
                    else user_input
                )
                if retrieval_mode.startswith("Hybrid"):
                    sources = retriever.search_hybrid(retrieval_query, top_k=5, use_reranker=True)
                else:
                    sources = retriever.search_vector_only(retrieval_query, top_k=5)

                gen = generate_answer(
                    user_input,
                    sources,
                    calc_result=calc_res,
                    provider=DEFAULT_LLM_PROVIDER,
                )

            active_session["latest_sources"] = (
                [] if gen["used_fallback"] else [asdict(s) for s in sources]
            )
            meta_text = f"Mode: {retrieval_mode} · Generator: {gen['provider']}"
            active_session["messages"].append(
                {"role": "assistant", "content": gen["answer"], "meta": meta_text}
            )
            _save_sessions(st.session_state.sessions)
            st.rerun()

    elif st.session_state.active_page == "calc":
        st.subheader("🧮 SymPy Electronics Formula Solver")
        calc_mode = st.radio(
            "Calculator Mode",
            ["Textbook Formula Solver", "Free-form SymPy Expression / Equation"],
            horizontal=True,
        )

        if calc_mode == "Textbook Formula Solver":
            formula_ids = list(FORMULAS.keys())
            selected_id = st.selectbox(
                "Select Textbook Formula",
                formula_ids,
                format_func=lambda fid: f"{FORMULAS[fid].name}  ({FORMULAS[fid].display_eq})",
            )
            spec = FORMULAS[selected_id]
            st.info(f"**Source:** {spec.source_title}, p. {spec.source_page} ({spec.source_section})")

            solve_for = st.selectbox(
                "Solve For",
                list(spec.variables.keys()),
                format_func=lambda v: f"{v} — {spec.variables[v]}",
            )

            known_vals: dict[str, float] = {}
            cols = st.columns(len(spec.variables) - 1)
            other_vars = [v for v in spec.variables if v != solve_for]
            for col, var in zip(cols, other_vars):
                with col:
                    known_vals[var] = st.number_input(
                        f"{var} ({spec.variables[var]})",
                        value=1.0,
                        format="%.6g",
                        key=f"calc_{selected_id}_{var}",
                    )

            if st.button("Solve with SymPy", type="primary"):
                try:
                    out = solve_formula(selected_id, solve_for, known_vals)
                    st.success(f"**Result:** `{out['solve_for']} = {out['result']:.6g} {out['unit']}`")
                    for step in out["steps"]:
                        st.markdown(f"- {step}")
                    st.caption(f"Cited Formula Source: {out['citation']}")
                except Exception as exc:
                    st.error(f"Calculation error: {exc}")
        else:
            expr_in = st.text_input(
                "Enter expression or single-variable equation",
                value="1 / (2 * pi * 1000 * 10e-6)",
                help="Examples: `1/(2*pi*1000*10e-6)` or `12 = I * 4700`",
            )
            if st.button("Evaluate with SymPy", type="primary"):
                try:
                    res = evaluate_expression(expr_in)
                    st.success(f"**Numeric Result:** `{res['numeric']}`")
                    for step in res["steps"]:
                        st.markdown(f"- {step}")
                except Exception as exc:
                    st.error(f"SymPy error: {exc}")

    elif st.session_state.active_page == "eval":
        st.subheader("📊 Vector-Only vs Hybrid + Rerank (15 Questions)")
        col_btn, _ = st.columns([1, 3])
        with col_btn:
            if st.button("Re-run 15-Question Benchmark", type="primary"):
                with st.spinner("Running benchmark..."):
                    run_evaluation(save=True)
                st.rerun()

        if EVAL_RESULTS_PATH.exists():
            data = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
            v = data["vector_only"]
            h = data["hybrid_rerank"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Vector-Only Top-5 Hit Rate", f"{v['top5_hit_rate']}%", f"{v['top5_hits']}/{data['num_questions']}")
            m2.metric("Hybrid+Rerank Top-5 Hit Rate", f"{h['top5_hit_rate']}%", f"{h['top5_hits']}/{data['num_questions']}")
            m3.metric("Vector-Only MRR@5", f"{v['mrr_at_5']}")
            m4.metric("Hybrid+Rerank MRR@5", f"{h['mrr_at_5']}")

            table_rows = [
                {
                    "ID": r["qid"],
                    "Topic": r["topic"],
                    "Vector Hit": "✅" if r["vector_hit"] else "❌",
                    "Vector MRR": r["vector_mrr"],
                    "Hybrid+Rerank Hit": "✅" if r["hybrid_hit"] else "❌",
                    "Hybrid+Rerank MRR": r["hybrid_mrr"],
                    "Hybrid Top-3": ", ".join(r["hybrid_top3"]),
                }
                for r in data["details"]
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)
        else:
            st.warning("No evaluation results found yet. Click the button above to run the benchmark.")


if __name__ == "__main__":
    main()
