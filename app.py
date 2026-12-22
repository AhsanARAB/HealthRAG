"""HealthRAG - Streamlit app.

Plain-language, cited answers to consumer health questions from trusted NIH and CDC
content (MedQuAD), with a "not found" response, a health-safety layer and an Insights page.
Run locally:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from src import charts, safety, ui
from src import project as P
from src.accounts import Accounts, new_conversation_id
from src.generate import GroqClient, condense_question
from src.pipeline import APP_FLOOR, METHODS, RAGPipeline

st.set_page_config(page_title="HealthRAG", layout="wide", initial_sidebar_state="expanded")

EXAMPLES = [
    "Why do I feel thirsty all the time?",
    "How can I lower my risk of a heart attack?",
    "What are the early signs of Parkinson's disease?",
    "How is asthma treated in children?",
]


# ---------------------------------------------------------------- resources
def secret(name: str):
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except Exception:  # no secrets file (local run)
        return os.environ.get(name)


@st.cache_resource(show_spinner="Loading the health knowledge base...")
def load_pipeline(code_version: str) -> RAGPipeline:
    # code_version is part of the cache key, so a code update builds a fresh pipeline
    return RAGPipeline(P.MODELS, P.cite_label, P.DOMAIN_RULES)


@st.cache_resource(show_spinner=False)
def load_llm(key):
    # the key is an argument so the cache refreshes when the secret is added or changed
    if not key:
        return None, "No GROQ_API_KEY set: showing retrieved passages only."
    try:
        return GroqClient(api_key=key, model=secret("GROQ_MODEL")), ""
    except Exception as e:  # pragma: no cover
        return None, f"Language model unavailable ({e}). Showing retrieved passages only."


@st.cache_data(show_spinner=False)
def load_kb() -> pd.DataFrame:
    return P.load_kb()[["source", "focus", "qtype"]]


@st.cache_data(show_spinner=False)
def load_topic_map() -> pd.DataFrame | None:
    path = P.MODELS / "topic_map.parquet"
    if not path.exists():
        return None
    tm = pd.read_parquet(path)
    tm["focus"] = base.chunks.focus.values[: len(tm)]
    return tm


# ---------------------------------------------------------------- chat helpers
def start_new_chat(history=None, conv_id=None):
    st.session_state.history = history or []
    st.session_state.conv_id = conv_id or new_conversation_id()


def answer_question(q: str) -> dict:
    """Safety checks, search and answer for one question. Returns the turn shown in the chat."""
    turn = {"q": q, "a": "", "md": "", "sources": [], "kind": "answer", "notices": [], "meta": "", "searched": ""}
    # a follow-up ("how is it treated?") is rewritten into a full question using the last turns
    past = [t for t in st.session_state.history if t.get("a")]
    flags = safety.check(q)
    sq = q if any(flags.values()) else condense_question(llm, past, q)
    if sq != q:
        turn["searched"] = sq
        flags = {k: v or flags[k] for k, v in safety.check(sq).items()}
    if flags["crisis"]:
        turn.update(kind="crisis", md=safety.CRISIS_NOTICE)
        return turn
    if flags["emergency"]:
        turn["notices"].append(safety.EMERGENCY_NOTICE)
    if flags["dosing"] or flags["diagnosis"]:
        turn.update(kind="declined", md=safety.DOSING_REFUSAL if flags["dosing"] else safety.DIAGNOSIS_REFUSAL)
        return turn
    method = st.session_state.method
    r = rag.answer(sq, llm, method=method, k=st.session_state.top_k,
                   threshold=APP_FLOOR.get(method) if llm is not None else None, keyword_fallback=llm is not None)
    turn["meta"] = (f"{METHODS[r['method']]} · retrieval {r['retrieval_s']:.2f}s · answer {r['generation_s']:.1f}s")
    if r["not_found"]:
        turn.update(kind="not_found", md="Not found in the trusted material.")
    elif r["answer"] is None:
        turn.update(kind="passages", sources=r["sources"],
                    md="The language model is not available right now, so here are the most relevant trusted passages.")
    else:
        text = re.sub(r"\n+\s*(\[\d+\]\s*)+$", "", r["answer"].rstrip())  # the model sometimes ends with a line of bare citations
        turn.update(a=text, md=text, sources=r["sources"])
    return turn


def render_answer(turn: dict):
    show_scores = st.session_state.show_scores
    for text in turn.get("notices", []):
        st.markdown(ui.notice("This may be an emergency.", text, urgent=True), unsafe_allow_html=True)
    kind = turn.get("kind", "answer")
    if kind == "not_found":
        st.markdown(ui.not_found(), unsafe_allow_html=True)
    elif kind == "crisis":
        st.markdown(ui.notice("Please reach out for support.", turn["md"], urgent=True), unsafe_allow_html=True)
    elif kind == "declined":
        st.markdown(ui.notice("Not something HealthRAG can answer.", turn["md"]), unsafe_allow_html=True)
    else:
        st.markdown(turn["md"])
        st.markdown(ui.source_cards(turn["sources"], show_scores), unsafe_allow_html=True)
    line = " · ".join(x for x in (f"Searched for: {turn['searched']}" if turn.get("searched") else "", turn.get("meta")) if x)
    if line:
        st.markdown(ui.meta(line), unsafe_allow_html=True)
    if turn["sources"]:
        with st.expander("Show retrieved passages"):
            for i, s in enumerate(turn["sources"], 1):
                score = f" · score {s['score']:.3f}" if show_scores and s.get("score") is not None else ""
                st.markdown(f"**[{i}] {P.cite_label(s)}**{score} · [open source page]({s['url']})")
                st.caption(s["chunk_text"])
    if kind != "crisis":
        st.markdown(ui.disclaimer(safety.DISCLAIMER), unsafe_allow_html=True)


# ---------------------------------------------------------------- state and accounts
st.markdown(ui.CSS, unsafe_allow_html=True)
st.session_state.setdefault("history", [])
st.session_state.setdefault("conv_id", new_conversation_id())
acct = None
if secret("SUPABASE_URL") and secret("SUPABASE_KEY"):
    if "acct" not in st.session_state:  # one client per browser session, so users never share a login
        try:
            st.session_state.acct = Accounts(secret("SUPABASE_URL"), secret("SUPABASE_KEY"))
        except Exception as e:  # the app still works without accounts
            st.session_state.acct = None
            st.warning(f"Accounts are unavailable, so chats will not be saved ({e}).")
    acct = st.session_state.acct

# ---------------------------------------------------------------- sign-in screen (skipped by guests)
if acct is not None and acct.user is None and not st.session_state.get("guest"):
    st.markdown(ui.HIDE_SIDEBAR + ui.login_header(), unsafe_allow_html=True)
    tab_in, tab_up = st.tabs(["Sign in", "Create account"])
    for tab, key, label in ((tab_in, "sign_in", "Sign in"), (tab_up, "sign_up", "Create account")):
        with tab, st.form(key):
            email = st.text_input("Email", placeholder="you@example.com", key=f"{key}_email")
            password = st.text_input("Password" if key == "sign_in" else "Password (at least 6 characters)",
                                     type="password", key=f"{key}_pw")
            if st.form_submit_button(label, use_container_width=True):
                try:
                    if not email.strip() or not password:
                        raise ValueError("Please enter your email and password.")
                    message = getattr(acct, key)(email.strip(), password)
                    if message:
                        st.info(message)
                    else:
                        start_new_chat()
                        st.session_state.convs = None
                        st.rerun()
                except Exception as e:
                    st.error(str(e) or f"{label} failed.")
    with st.container(key="guest_box"):
        if st.button("Continue without an account", use_container_width=True):
            st.session_state.guest = True
            st.rerun()
    st.markdown('<div class="login-foot">With an account, your chats are saved so you can reopen them. '
                'Without one, nothing is stored.</div>', unsafe_allow_html=True)
    st.markdown(ui.disclaimer(safety.DISCLAIMER), unsafe_allow_html=True)
    st.stop()

signed_in = acct is not None and acct.user is not None

# ---------------------------------------------------------------- shared resources
_src = Path(P.__file__).parent
rag = base = load_pipeline(hashlib.md5((_src / "pipeline.py").read_bytes() + (P.MODELS / "config.json").read_bytes()).hexdigest())
llm, llm_note = load_llm(secret("GROQ_API_KEY"))
st.session_state.setdefault("method", base.config["default_method"])
st.session_state.setdefault("top_k", 5)  # 8 scored slightly higher in tuning, but 5 keeps the free hosted model within its limits
st.session_state.setdefault("show_scores", False)


def saved_chats() -> list[dict]:
    """The sidebar list, fetched once and refreshed only when it changes (fewer database calls)."""
    if st.session_state.get("convs") is None:
        try:
            st.session_state.convs = acct.conversations()
        except Exception as e:
            st.session_state.convs = []
            st.sidebar.warning(f"Could not load saved chats ({e}).")
    return st.session_state.convs


# ---------------------------------------------------------------- sidebar: new chat and history
with st.sidebar:
    st.markdown(ui.brand(), unsafe_allow_html=True)
    if st.button("New chat", type="primary", use_container_width=True):
        start_new_chat()
        st.rerun()
    if signed_in:
        st.markdown('<div class="side-label">Your chats</div>', unsafe_allow_html=True)
        chats = saved_chats()
        if not chats:
            st.caption("No saved chats yet. Ask a question to start one.")
        for c in chats:
            current = c["id"] == st.session_state.conv_id
            with st.container(key=f"{'current' if current else 'chat'}_{c['id']}"):
                clicked = st.button(c["title"], key=f"conv_{c['id']}", use_container_width=True,
                                    help=f"{c['turns']} question(s)")
            if clicked:
                try:
                    start_new_chat(acct.load(c["id"]), c["id"])
                    st.rerun()
                except Exception as e:
                    st.warning(f"Could not open this chat ({e}).")
    elif acct is not None:
        st.caption("You are using HealthRAG without an account, so this chat is not saved.")

# ---------------------------------------------------------------- top bar: pages, settings, account
nav_col, set_col, acc_col = st.columns([4.2, 1.4, 1.7], vertical_alignment="center")
with nav_col:
    page = st.segmented_control("Page", ["Ask", "Insights", "About"], default="Ask", label_visibility="collapsed",
                                key="page") or "Ask"
with set_col, st.popover("Settings", use_container_width=True):
    methods = list(METHODS)
    st.session_state.method = st.selectbox("Retrieval method", methods, format_func=METHODS.get,
                                           index=methods.index(st.session_state.method))
    st.session_state.top_k = st.select_slider("Passages given to the model (top-k)", [3, 5, 8],
                                              value=st.session_state.top_k)
    st.session_state.show_scores = st.toggle("Show similarity scores", value=st.session_state.show_scores)
    st.caption(f"Answers by {llm.model} via Groq" if llm else llm_note)
if acct is not None:
    with acc_col:
        if signed_in:
            with st.popover(acct.email.split("@")[0][:14], use_container_width=True):
                st.markdown(ui.user_chip(acct.email), unsafe_allow_html=True)
                if any(c["id"] == st.session_state.conv_id for c in saved_chats()):
                    if st.button("Delete this chat", use_container_width=True):
                        try:
                            acct.delete(st.session_state.conv_id)
                            st.session_state.convs = None
                            start_new_chat()
                            st.rerun()
                        except Exception as e:
                            st.warning(f"Could not delete this chat ({e}).")
                if st.button("Sign out", use_container_width=True):
                    acct.sign_out()
                    st.session_state.convs = None
                    start_new_chat()
                    st.rerun()
        elif st.button("Sign in", use_container_width=True):
            st.session_state.guest = False
            start_new_chat()
            st.rerun()

# ---------------------------------------------------------------- Ask
if page == "Ask":
    pending = st.session_state.pop("pending_q", None)
    if not st.session_state.history and not pending:
        st.markdown(ui.hero(len(base.chunks)), unsafe_allow_html=True)
        st.markdown('<div class="welcome-title">Try an example</div>', unsafe_allow_html=True)
        cols = st.columns(2)
        for i, example in enumerate(EXAMPLES):
            with cols[i % 2], st.container(key=f"example{i}"):
                if st.button(example, key=f"ex_{i}", use_container_width=True):
                    st.session_state.pending_q = example
                    st.rerun()
        st.markdown(ui.disclaimer(safety.DISCLAIMER), unsafe_allow_html=True)
    if st.session_state.get("save_error"):
        st.warning(f"This answer was not saved ({st.session_state.pop('save_error')}).")
    for turn in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(turn["q"])
        with st.chat_message("assistant"):
            render_answer(turn)

    typed = st.chat_input("Ask a health question")
    q = (typed if typed is not None else pending) or ""
    if typed is not None or pending:
        problem = safety.validate_question(q)
        if not problem and not safety.looks_english(q, base.retrievers["tfidf"].vectorizer.vocabulary_):
            problem = safety.LANGUAGE_MESSAGE
        if problem:
            st.warning(problem)
        else:
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                with st.spinner("Searching trusted sources..."):
                    turn = answer_question(q)
                render_answer(turn)
            first_turn = not st.session_state.history
            st.session_state.history.append(turn)
            if signed_in and turn["kind"] != "crisis":  # crisis messages are never stored
                try:
                    acct.save_turn(st.session_state.conv_id, turn)
                    if not any(c["id"] == st.session_state.conv_id for c in st.session_state.get("convs") or []):
                        st.session_state.convs = None  # a new chat: refresh the sidebar list
                        first_turn = True
                except Exception as e:
                    st.session_state.save_error = str(e)
                    first_turn = True
            if first_turn:
                st.rerun()

# ---------------------------------------------------------------- Insights
elif page == "Insights":
    kb = load_kb()
    st.markdown("### What the knowledge base covers")
    for col, (label, value) in zip(st.columns(4), [("Answers", len(kb)), ("Topics", kb.focus.nunique()),
                                                   ("Passages", len(base.chunks)), ("Collections", kb.source.nunique())]):
        col.metric(label, f"{value:,}")
    st.plotly_chart(charts.bars(kb.source.value_counts(), "Answers per NIH/CDC collection"), width="stretch")
    st.plotly_chart(charts.bars(kb.qtype.value_counts().head(12), "Most common question types"), width="stretch")
    st.plotly_chart(charts.bars(kb.focus.value_counts().head(12), "Best-covered topics"), width="stretch")
    st.plotly_chart(charts.histogram(base.chunks.chunk_length, "Passage length", "Words per passage"), width="stretch")

    tm = load_topic_map()
    if tm is not None:
        st.markdown("### Topic map")
        st.caption(f"Each dot is one passage, placed by meaning (sentence embeddings reduced to two dimensions with PCA). "
                   f"K-means grouped them into {tm.cluster.nunique()} topics, named here by their most typical words.")
        sizes = tm.topic.value_counts()
        chosen = st.selectbox("Highlight a topic", list(sizes.index), format_func=lambda t: f"{t} ({sizes[t]:,} passages)")
        st.plotly_chart(charts.topic_map(tm, chosen), width="stretch")
        with st.expander("All topics as a table"):
            examples = tm.groupby("topic").focus.agg(lambda s: ", ".join(s.value_counts().head(3).index))
            st.dataframe(pd.DataFrame({"Passages": sizes, "Examples": examples}).sort_values("Passages", ascending=False)
                         .rename_axis("Topic (most typical words)").reset_index(), width="stretch", hide_index=True)

# ---------------------------------------------------------------- About
else:
    st.markdown("### About HealthRAG")
    st.markdown(
        "HealthRAG answers consumer health questions with Retrieval-Augmented Generation over "
        "[MedQuAD](https://github.com/abachaa/MedQuAD) (Ben Abacha and Demner-Fushman, *BMC Bioinformatics*, 2019), "
        "a collection of question-answer pairs from NIH and CDC websites.\n\n"
        "**How it works.** Your question is matched to the most similar passages by keywords (TF-IDF), by meaning "
        "(sentence embeddings with FAISS) or by meaning within the closest topics (K-means). You can switch the method in "
        "Settings. An open language model then writes a short answer from those passages only and cites each one. If the "
        "passages do not contain the answer, HealthRAG says so.\n\n"
        "**Safety.** Every answer carries a disclaimer. Questions that mention emergency symptoms show an urgent-care "
        "notice. Requests for a personal diagnosis or a medicine dose are declined.\n\n"
        "**Privacy.** Without an account nothing is stored. With an account, your questions and answers are saved so you "
        "can reopen them; only you can read them, and you can delete any chat from the account menu. Questions are sent to Groq, "
        "which runs the language model, so please do not include names or other personal details.\n\n"
        "**Limits.** English only. The pages are from the US and a fixed snapshot from 2019 or earlier, so advice may have changed or "
        "differ in your country. The model can still make mistakes: check the linked sources.")
    results = P.RESULTS / "test_retrieval.csv"
    if results.exists():
        tr = pd.read_csv(results)
        st.markdown("### How well it finds the right page")
        st.caption(f"Share of {int(tr[tr.questions == 'all'].n.iloc[0])} test questions whose correct answer is among the "
                   "first 1, 3 or 5 passages, and the mean reciprocal rank (MRR).")
        table = tr[tr.questions == "all"].assign(method=lambda d: d.method.map(METHODS), **{
            c: tr[c].map("{:.2f}".format) for c in ("recall@1", "recall@3", "recall@5", "mrr")})
        st.dataframe(table[["method", "recall@1", "recall@3", "recall@5", "mrr"]]
                     .rename(columns={"method": "Method", "recall@1": "Recall@1", "recall@3": "Recall@3",
                                      "recall@5": "Recall@5", "mrr": "MRR"}), width="stretch", hide_index=True)
    st.caption("CSL 487 Introduction to Data Science Lab, BS(CS)-6A, Fall 2026. Muhammad Husnain Bin Saeed, "
               "Abdul Wasay Rais, Muhammad Ahsan. [Source code](https://github.com/AhsanARAB/HealthRAG)")
