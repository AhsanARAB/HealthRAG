"""HealthRAG - Streamlit app.

Plain-language, cited answers to consumer health questions from trusted NIH and
CDC content (MedQuAD), with a "not found" response and a health-safety layer.
Run locally:  streamlit run app.py
"""
from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import streamlit as st

from src import project as P
from src import safety
from src.generate import GroqClient
from src.pipeline import METHODS, RAGPipeline

st.set_page_config(page_title="HealthRAG", page_icon="🩺", layout="wide")


def secret(name: str):
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except Exception:  # no secrets file (local run)
        return os.environ.get(name)


@st.cache_resource(show_spinner="Loading the health knowledge base...")
def load_pipeline() -> RAGPipeline:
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
    return P.load_kb()


rag = load_pipeline()
llm, llm_note = load_llm(secret("GROQ_API_KEY"))

with st.sidebar:
    st.header("Settings")
    method = st.selectbox("Retrieval method", list(METHODS), index=list(METHODS).index(rag.config["default_method"]),
                          format_func=METHODS.get)
    top_k = st.select_slider("Passages given to the model (top-k)", [3, 5, 8],
                             value=rag.config["top_k"] if rag.config["top_k"] in (3, 5, 8) else 5)
    show_scores = st.checkbox("Show similarity scores", value=False)
    st.caption(f"'Not found' threshold for this method: {rag.config['thresholds'].get(method, 0):.3f}")
    if llm is None:
        st.warning(llm_note)
    else:
        st.caption(f"Answers by {llm.model} via Groq")
    if st.button("Clear chat"):
        st.session_state.history = []
    st.divider()
    st.caption(safety.DISCLAIMER)

st.title("🩺 HealthRAG")
st.caption("Trusted, cited answers to health questions from NIH and CDC material (MedQuAD). "
           "Information only, not medical advice.")

tab_ask, tab_insights, tab_about = st.tabs(["Ask", "Insights", "About"])

with tab_ask:
    st.session_state.setdefault("history", [])
    for turn in st.session_state.history:
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            for kind, text in turn.get("notices", []):
                getattr(st, kind)(text)
            st.markdown(turn["md"])
            if turn["sources"]:
                with st.expander("Retrieved source passages"):
                    for i, s in enumerate(turn["sources"], 1):
                        score = f" (score {s['score']:.3f})" if show_scores else ""
                        st.markdown(f"**[{i}] {P.cite_label(s)}**{score} · [source page]({s['url']})")
                        st.write(s["chunk_text"])

    q = st.chat_input("Ask a health question, e.g. 'Why do I feel thirsty all the time?'")
    if q:
        err = safety.validate_question(q)
        if err:
            st.warning(err)
        else:
            flags = safety.check(q)
            notices = []
            if flags["emergency"]:
                notices.append(("error", safety.EMERGENCY_NOTICE))
            sources = []
            if flags["dosing"]:
                md = safety.DOSING_REFUSAL
            elif flags["diagnosis"]:
                md = safety.DIAGNOSIS_REFUSAL
            else:
                with st.spinner("Searching trusted sources..."):
                    r = rag.answer(q, llm, method=method, k=top_k)
                if r["not_found"]:
                    md = ("**Not found in the trusted material.** HealthRAG's NIH and CDC sources do not seem "
                          "to cover this question. Please check MedlinePlus or ask a health professional.")
                else:
                    sources = r["sources"]
                    if r["answer"] is None:
                        md = ("_The language model is unavailable, so here are the most relevant trusted passages._"
                              if llm is not None else "_Retrieval-only mode: the most relevant trusted passages are below._")
                    else:
                        cites = "\n".join(f"- [{i}] {P.cite_label(s)} ([link]({s['url']}))"
                                          for i, s in enumerate(sources, 1))
                        md = f"{r['answer']}\n\n**Sources**\n{cites}"
                md += f"\n\n<sub>{METHODS[r['method']]} · retrieval {r['retrieval_s']:.2f}s · " \
                      f"answer {r['generation_s']:.1f}s</sub>"
            md += f"\n\n> {safety.DISCLAIMER}"
            st.session_state.history.append({"q": q, "md": md, "sources": sources, "notices": notices})
            st.rerun()

with tab_insights:
    kb = load_kb()
    st.subheader("What the knowledge base covers")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Answers (NIH/CDC)", f"{len(kb):,}")
    c2.metric("Topics", f"{kb.focus.nunique():,}")
    c3.metric("Text chunks", f"{len(rag.chunks):,}")
    c4.metric("Collections", kb.source.nunique())

    left, right = st.columns(2)
    src = kb.source.value_counts().rename_axis("collection").reset_index(name="answers")
    left.plotly_chart(px.bar(src, x="answers", y="collection", orientation="h", title="Answers per NIH/CDC collection")
                      .update_layout(yaxis={"categoryorder": "total ascending"}), width="stretch")
    qt = kb.qtype.value_counts().head(12).rename_axis("question type").reset_index(name="answers")
    right.plotly_chart(px.bar(qt, x="answers", y="question type", orientation="h", title="Most common question types")
                       .update_layout(yaxis={"categoryorder": "total ascending"}), width="stretch")

    left, right = st.columns(2)
    left.plotly_chart(px.histogram(rag.chunks, x="chunk_length", nbins=40, title="Chunk length (words)"),
                      width="stretch")
    per_topic = kb.groupby("focus").size().sort_values(ascending=False).head(15).rename_axis("topic").reset_index(name="answers")
    right.plotly_chart(px.bar(per_topic, x="answers", y="topic", orientation="h", title="Best-covered topics")
                       .update_layout(yaxis={"categoryorder": "total ascending"}), width="stretch")

    tm_path = P.MODELS / "topic_map.parquet"
    if tm_path.exists():
        tm = pd.read_parquet(tm_path)
        tm["focus"] = rag.chunks.focus.values[: len(tm)]
        st.plotly_chart(px.scatter(tm, x="x", y="y", color="topic", hover_data=["focus"], opacity=0.6, height=600,
                                   title="Topic map: K-means clusters of sentence embeddings (PCA projection)")
                        .update_layout(legend_title_text="Cluster (top terms)", xaxis_title="PCA 1", yaxis_title="PCA 2"),
                        width="stretch")

with tab_about:
    st.markdown(
        "**HealthRAG** answers consumer health questions using Retrieval-Augmented Generation over the "
        "[MedQuAD](https://github.com/abachaa/MedQuAD) collection (Ben Abacha and Demner-Fushman, BMC Bioinformatics "
        "2019), which gathers question-answer pairs from 12 NIH websites. Nine collections that include answers are "
        "used: CancerGov, GARD, GHR, MedlinePlus Health Topics, NIDDK, NINDS, NIH SeniorHealth, NHLBI and CDC.\n\n"
        "**How it works:** your question is matched to the most similar passages with one of three methods "
        "(TF-IDF keywords, dense sentence embeddings with FAISS, or K-means topic-filtered search). If nothing is "
        "similar enough, HealthRAG says the answer is not in its trusted material. Otherwise an open language "
        "model writes a short answer from those passages only, citing each one.\n\n"
        "**Safety:** every answer carries a disclaimer; questions mentioning emergency symptoms show an urgent-care "
        "notice; personal diagnosis and medication-dosing requests are declined. Questions are not stored.\n\n"
        "**Limits:** English only; the content is US-centric and a fixed snapshot; the model can still make "
        "mistakes, so check the cited sources.")
    st.caption("CSL 487 Introduction to Data Science Lab, BS(CS)-6A, Fall 2026.")
