"""VIDHYA Intelligent College Helpdesk Assistant: Streamlit application.

Run with::

    streamlit run app.py

Tabs:
    1. Helpdesk Chat Assistant      ask questions, see scores and NLP trace
    2. Knowledge Base Explorer      browse, add, bulk-import and export Q&As
    3. Evaluation & Analytics       run the 36-query benchmark live

Sidebar sliders change the confidence threshold, the semantic/TF-IDF weight
(alpha) and spelling correction for every query in this session, without
rebuilding the index.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.evaluator import load_test_queries, run_evaluation, write_reports
from src.kb_manager import KnowledgeBaseError, KnowledgeBaseManager
from src.retriever import HybridRetriever

st.set_page_config(
    page_title="VIDHYA College Helpdesk",
    page_icon=":material/school:",
    layout="wide",
)

# Categorical slots (validated default palette), used in fixed order.
SERIES = ["#257de0", "#f47230", "#00b894"]
CATEGORY_BADGE_COLOR = {
    "Admissions": "blue",
    "Academics": "violet",
    "Placements": "green",
    "Scholarships": "orange",
    "Examinations": "red",
    "Campus Facilities": "gray",
}
SAMPLE_PROMPTS: list[tuple[str, str]] = [
    ("Direct", "What is the minimum attendance requirement?"),
    ("Paraphrase", "Which firms come to hire final-year students?"),
    ("Paraphrase", "Where can I lift weights or swim inside the university?"),
    ("Typo", "scholrship renewl cgpa critria"),
    ("Typo", "libary timngs on sundy"),
    ("Ambiguous", "fee refund"),
    ("Out of scope", "Can you book a flight ticket for me?"),
    ("Out of scope", "What is the weather in Tokyo?"),
]


# ---------------------------------------------------------------------- #
# Shared resources
# ---------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the embedding model and building the index...")
def get_retriever() -> HybridRetriever:
    """One retriever per server process; per-query settings come from the sidebar."""
    return HybridRetriever(KnowledgeBaseManager())


def init_state() -> None:
    defaults: dict[str, Any] = {
        "messages": [],
        "pending_query": None,
        "evaluation": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


# ---------------------------------------------------------------------- #
# Sidebar
# ---------------------------------------------------------------------- #
def render_sidebar(retriever: HybridRetriever) -> dict[str, Any]:
    with st.sidebar:
        st.header("Retrieval controls")
        threshold = st.slider(
            "Confidence threshold", 0.20, 0.85, float(config.CONFIDENCE_THRESHOLD), 0.01,
            help="Queries whose best hybrid score is below this value get the fallback response.",
        )
        alpha = st.slider(
            "Semantic weight α", 0.0, 1.0, float(config.HYBRID_ALPHA), 0.05,
            help="Hybrid score = α × semantic + (1 − α) × TF-IDF. α = 1 is pure embeddings, α = 0 is pure TF-IDF.",
        )
        margin = st.slider(
            "Ambiguity margin", 0.0, 0.20, float(config.AMBIGUITY_MARGIN), 0.01,
            help="Flag a query as ambiguous when an entry from another category scores within this margin of the best match.",
        )
        spelling = st.toggle("Spelling correction", value=True,
                             help="Turn off to see how typo-heavy queries degrade.")
        st.caption(f"Hybrid score = {alpha:.2f} × semantic + {1 - alpha:.2f} × TF-IDF")

        st.divider()
        st.subheader("System")
        if retriever.uses_transformer:
            st.success(f"Embedding model: `{retriever.encoder.name.split('/')[-1]}`", icon=":material/memory:")
        else:
            st.warning(
                "MiniLM could not be loaded, so a lexical fallback encoder is active. "
                "Connect to the internet once, or set VIDHYA_EMBEDDING_MODEL to a local copy.",
                icon=":material/warning:",
            )
        counts = retriever.kb.category_counts()
        st.markdown(
            f"- Knowledge base: **{len(retriever.entries)}** Q&As in **{len(counts)}** categories\n"
            f"- Indexed phrasings: **{len(retriever._phrasing_owner)}**\n"
            f"- Index build time: **{retriever.index_build_seconds:.2f} s**"
        )
        if st.button("Clear chat history", icon=":material/delete_sweep:", width="stretch"):
            st.session_state.messages = []
            st.rerun()
    return {"threshold": threshold, "alpha": alpha, "ambiguity_margin": margin, "spell_correction": spelling}


# ---------------------------------------------------------------------- #
# Tab 1: chat
# ---------------------------------------------------------------------- #
def confidence_color(score: float, threshold: float) -> str:
    if score >= threshold + 0.15:
        return "green"
    if score >= threshold:
        return "orange"
    return "red"


def render_top_matches(result: dict[str, Any]) -> None:
    for rank, match in enumerate(result["top_3_matches"], start=1):
        st.markdown(f"**{rank}. {match['question']}**  \n`{match['id']}` · {match['category']}")
        st.progress(
            min(max(match["hybrid_score"], 0.0), 1.0),
            text=f"Hybrid {match['hybrid_score']:.3f} · Semantic {match['semantic_score']:.3f} · TF-IDF {match['tfidf_score']:.3f}",
        )


def render_trace(trace: dict[str, Any]) -> None:
    st.markdown(f"**1. Raw query:** `{trace['original_text']}`")
    st.markdown(f"**2. Normalised:** `{trace['normalized_text'] or '(empty)'}`")
    corrections = trace["spell_corrections_applied"]
    if corrections:
        fixes = ", ".join(f"`{c['original']}` → `{c['corrected']}` ({c['score']}%)" for c in corrections)
        st.markdown(f"**3. Spell-corrected:** `{trace['corrected_text']}`  \nCorrections: {fixes}")
    else:
        st.markdown(f"**3. Spell-corrected:** `{trace['corrected_text'] or '(empty)'}` (no changes)")
    st.markdown(
        f"**4. Stopwords removed:** {', '.join(f'`{w}`' for w in trace['removed_stopwords']) or 'none'}  \n"
        f"**5. Content tokens:** {', '.join(f'`{w}`' for w in trace['tokens']) or 'none'}  \n"
        f"**6. Lemmatised (TF-IDF input):** `{trace['lemmatized_text'] or '(empty)'}`"
    )


def render_answer_card(result: dict[str, Any]) -> None:
    threshold = result["threshold"]
    if not result["is_answered"]:
        st.warning(result["fallback_reason"], icon=":material/block:")
        st.markdown(result["answer"])
        st.badge(f"Best score {result['confidence_score']:.2f} < threshold {threshold:.2f}",
                 color="red", icon=":material/trending_down:")
        if result["suggestions"]:
            st.markdown("**Closest topics I do know about:**")
            for s in result["suggestions"]:
                st.markdown(f"- {s['question']} ({s['category']}, {s['hybrid_score']:.2f})")
    else:
        if result["is_ambiguous"]:
            st.info(
                "Your question could match more than one topic. Here is the best match; "
                "if it is not what you meant, pick one of the related questions below.",
                icon=":material/help:",
            )
        st.markdown(result["answer"])
        cols = st.columns([1, 1, 2])
        with cols[0]:
            st.badge(result["category"], color=CATEGORY_BADGE_COLOR.get(result["category"], "blue"),
                     icon=":material/sell:")
        with cols[1]:
            st.badge(f"Confidence {result['confidence_score']:.2f}",
                     color=confidence_color(result["confidence_score"], threshold),
                     icon=":material/verified:")
        with cols[2]:
            st.caption(f"Matched `{result['matched_question_id']}`: {result['matched_question']}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Hybrid", f"{result['confidence_score']:.3f}")
    m2.metric("Semantic", f"{result['semantic_score']:.3f}")
    m3.metric("TF-IDF", f"{result['tfidf_score']:.3f}")
    m4.metric("Latency", f"{result['latency_ms']:.0f} ms")
    with st.expander("Top 3 related questions", expanded=result["is_ambiguous"], icon=":material/list:"):
        render_top_matches(result)
    with st.expander("NLP preprocessing trace", icon=":material/account_tree:"):
        render_trace(result["preprocessing_trace"])


def render_chat_tab(retriever: HybridRetriever, settings: dict[str, Any]) -> None:
    st.subheader("Ask the helpdesk")
    st.caption("Admissions, academics, placements, scholarships, examinations and campus facilities. "
               "Try a sample below; they cover normal, paraphrased, typo-heavy, ambiguous and out-of-scope questions.")
    chip_cols = st.columns(4)
    for index, (label, prompt) in enumerate(SAMPLE_PROMPTS):
        if chip_cols[index % 4].button(f"{label}: {prompt}", key=f"chip_{index}", width="stretch"):
            st.session_state.pending_query = prompt

    history = st.container()
    typed = st.chat_input("Type your question, e.g. 'How do I apply for revaluation?'")
    query = typed or st.session_state.pending_query
    st.session_state.pending_query = None

    if query:
        try:
            result = retriever.retrieve(query, **settings).to_dict()
            st.session_state.messages.append({"role": "user", "content": query})
            st.session_state.messages.append({"role": "assistant", "result": result})
        except ValueError as exc:
            st.error(str(exc))

    with history:
        if not st.session_state.messages:
            st.info("No questions yet. Type one below or click a sample.", icon=":material/chat:")
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                if message["role"] == "user":
                    st.markdown(message["content"])
                else:
                    render_answer_card(message["result"])


# ---------------------------------------------------------------------- #
# Tab 2: knowledge base
# ---------------------------------------------------------------------- #
def kb_dataframe(entries: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ID": e["id"],
                "Category": e["category"],
                "Question": e["question"],
                "Answer": e["answer"],
                "Alternate phrasings": " | ".join(e["alternate_phrasings"]),
                "Keywords": ", ".join(e["keywords"]),
                "Updated": e["last_updated"],
            }
            for e in entries
        ],
        columns=["ID", "Category", "Question", "Answer", "Alternate phrasings", "Keywords", "Updated"],
    )


def _after_kb_change(retriever: HybridRetriever, added: list[dict[str, Any]]) -> None:
    with st.spinner("Rebuilding the retrieval index..."):
        retriever.refresh_if_needed()
    st.session_state["kb_flash"] = (
        f"Added {len(added)} entr{'y' if len(added) == 1 else 'ies'} "
        f"({', '.join(e['id'] for e in added)}). The index was rebuilt; they are searchable now."
    )


def render_kb_tab(retriever: HybridRetriever) -> None:
    kb = retriever.kb
    if flash := st.session_state.pop("kb_flash", None):
        st.success(flash, icon=":material/check_circle:")

    st.subheader("Knowledge base explorer")
    c1, c2, c3 = st.columns([1, 2, 1])
    category = c1.selectbox("Category", ["All", *config.CATEGORIES])
    search = c2.text_input("Search questions, answers and keywords", placeholder="e.g. refund, hostel, CGPA")
    rows = kb.search(search, category)
    c3.metric("Matching entries", f"{len(rows)} / {len(kb)}")
    st.dataframe(
        kb_dataframe(rows),
        hide_index=True,
        height=380,
        column_config={
            "Question": st.column_config.TextColumn(width="medium"),
            "Answer": st.column_config.TextColumn(width="large"),
        },
    )
    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("Export JSON", kb.to_json(), "knowledge_base.json", "application/json",
                       icon=":material/download:", width="stretch")
    d2.download_button("Export CSV", kb.to_csv(), "knowledge_base.csv", "text/csv",
                       icon=":material/download:", width="stretch")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Add a new Q&A pair")
        with st.form("add_entry", clear_on_submit=True):
            new_category = st.selectbox("Category", config.CATEGORIES, key="new_category")
            question = st.text_input("Question", placeholder="Is there a dress code for students?")
            answer = st.text_area("Answer", height=120)
            alternates = st.text_area("Alternate phrasings (one per line)", height=80)
            keywords = st.text_input("Keywords (comma separated)")
            submitted = st.form_submit_button("Validate and save", type="primary", icon=":material/save:")
        if submitted:
            try:
                added = kb.add_entry({
                    "category": new_category,
                    "question": question,
                    "answer": answer,
                    "alternate_phrasings": alternates.replace("\n", "|"),
                    "keywords": keywords.replace(",", "|"),
                })
                _after_kb_change(retriever, [added])
                st.rerun()
            except KnowledgeBaseError as exc:
                st.error("The entry was not saved:\n\n" + "\n".join(f"- {e}" for e in exc.errors))

    with right:
        st.subheader("Bulk upload")
        st.caption(
            "Upload a .json list of entries or a .csv with columns `category, question, answer` "
            "and optional `alternate_phrasings, keywords` (use `|` between items). "
            "IDs are generated automatically. Uploads are all-or-nothing."
        )
        upload = st.file_uploader("JSON or CSV file", type=["json", "csv"])
        if upload is not None and st.button("Import file", icon=":material/upload:"):
            try:
                content = upload.getvalue()
                items = (KnowledgeBaseManager.parse_csv(content) if upload.name.lower().endswith(".csv")
                         else KnowledgeBaseManager.parse_json(content))
                added = kb.add_entries(items)
                _after_kb_change(retriever, added)
                st.rerun()
            except KnowledgeBaseError as exc:
                st.error("Nothing was imported:\n\n" + "\n".join(f"- {e}" for e in exc.errors[:15]))


# ---------------------------------------------------------------------- #
# Tab 3: evaluation
# ---------------------------------------------------------------------- #
def _base_layout(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        title=title, height=height, margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        hoverlabel=dict(namelength=-1),
    )
    fig.update_xaxes(showgrid=False)
    return fig


def category_chart(counts: dict[str, int]) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=list(counts.values()), y=list(counts.keys()), orientation="h",
        marker=dict(color=SERIES[0], cornerradius=4), text=list(counts.values()), textposition="outside",
        hovertemplate="%{y}: %{x} Q&As<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Q&A pairs")
    return _base_layout(fig, "Knowledge base by category", 320)


def accuracy_by_type_chart(by_type: dict[str, dict[str, Any]]) -> go.Figure:
    labels = [t.replace("_", " ") for t in by_type]
    values = [v["accuracy"] * 100 for v in by_type.values()]
    text = [f"{v['correct']}/{v['n']}" for v in by_type.values()]
    fig = go.Figure(go.Bar(
        x=labels, y=values, text=text, textposition="outside",
        marker=dict(color=SERIES[0], cornerradius=4),
        hovertemplate="%{x}: %{y:.1f}% (%{text})<extra></extra>",
    ))
    fig.update_yaxes(title="Accuracy (%)", range=[0, 112])
    return _base_layout(fig, "Accuracy by query type")


def threshold_chart(sweep: list[dict[str, Any]], current: float) -> go.Figure:
    xs = [r["threshold"] for r in sweep]
    fig = go.Figure()
    for (key, name), color in zip(
        [("overall_accuracy", "Overall accuracy"), ("in_scope_end_to_end_accuracy", "In-scope accuracy"),
         ("oos_f1", "Out-of-scope F1")], SERIES,
    ):
        fig.add_trace(go.Scatter(
            x=xs, y=[r[key] * 100 for r in sweep], name=name, mode="lines+markers",
            line=dict(color=color, width=2), marker=dict(size=8),
            hovertemplate=f"{name}: %{{y:.1f}}<extra></extra>",
        ))
    fig.add_vline(x=current, line_dash="dot", line_width=1,
                  annotation_text=f"current {current:.2f}", annotation_position="bottom right")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="Confidence threshold", dtick=0.05)
    fig.update_yaxes(title="Score (%)", range=[0, 105])
    return _base_layout(fig, "Threshold sensitivity", 380)


def render_evaluation_tab(retriever: HybridRetriever, settings: dict[str, Any]) -> None:
    st.subheader("Evaluation & analytics")
    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(category_chart(retriever.kb.category_counts()), key="category_chart")
    with right:
        st.markdown(
            "The benchmark has **36 labelled queries**: 8 direct, 10 paraphrased, 6 typo-heavy, "
            "4 ambiguous and 8 out-of-scope. It runs with the sidebar settings "
            f"(threshold **{settings['threshold']:.2f}**, α **{settings['alpha']:.2f}**, spelling correction "
            f"**{'on' if settings['spell_correction'] else 'off'}**)."
        )
        save = st.checkbox("Also write outputs/evaluation_summary.json and outputs/error_analysis.md", value=False)
        if st.button("Run live evaluation suite", type="primary", icon=":material/play_arrow:"):
            with st.spinner("Evaluating 36 queries..."):
                summary = run_evaluation(
                    retriever, load_test_queries(),
                    threshold=settings["threshold"], alpha=settings["alpha"],
                    spell_correction=settings["spell_correction"],
                )
                if save:
                    write_reports(summary)
            st.session_state.evaluation = summary

    summary = st.session_state.evaluation
    if summary is None:
        st.info("Click **Run live evaluation suite** to compute metrics.", icon=":material/analytics:")
        return

    m = summary["metrics"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Overall accuracy", f"{m['overall_accuracy'] * 100:.1f}%", border=True)
    k2.metric("Top-1 retrieval", f"{m['in_scope_top1_accuracy'] * 100:.1f}%", border=True)
    k3.metric("Recall@3", f"{m['in_scope_recall_at_3'] * 100:.1f}%", border=True)
    k4.metric("Out-of-scope F1", f"{m['out_of_scope_rejection']['f1']:.3f}", border=True)
    k5.metric("Avg latency", f"{summary['latency_ms']['mean']:.1f} ms", border=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(accuracy_by_type_chart(m["accuracy_by_type"]), key="type_chart")
    with c2:
        st.plotly_chart(threshold_chart(summary["threshold_sweep"], settings["threshold"]), key="threshold_chart")
    best = summary["best_threshold"]
    st.caption(
        f"Recommended threshold ({best['rule']}): **{best['threshold']:.2f}**, overall accuracy "
        f"{best['overall_accuracy'] * 100:.1f}%. Highest out-of-scope score: "
        f"{summary['score_distribution']['out_of_scope_max_top_score']:.3f}."
    )

    with st.expander("Threshold and α sweeps as tables", icon=":material/table:"):
        st.dataframe(pd.DataFrame(summary["threshold_sweep"]), hide_index=True)
        st.dataframe(pd.DataFrame(summary["alpha_sweep"]), hide_index=True)
        if summary["spell_correction_ablation"]:
            st.dataframe(pd.DataFrame(summary["spell_correction_ablation"]).T)

    st.markdown(f"#### Error analysis ({len(summary['errors'])} incorrect, {len(summary['borderline'])} borderline)")
    rows = [
        {"Status": "Incorrect", "ID": p["id"], "Type": p["type"], "Query": p["query"],
         "Expected": ", ".join(p["expected_ids"]) or "reject", "Predicted": p["predicted_id"] or "rejected",
         "Score": p["top_score"], "Diagnosis": p.get("diagnosis", "")}
        for p in summary["errors"]
    ] + [
        {"Status": "Borderline", "ID": p["id"], "Type": p["type"], "Query": p["query"],
         "Expected": ", ".join(p["expected_ids"]) or "reject", "Predicted": p["predicted_id"] or "rejected",
         "Score": p["top_score"],
         "Diagnosis": "Flagged ambiguous" if p["is_ambiguous"] else "Within 0.05 of the threshold"}
        for p in summary["borderline"]
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True,
                     column_config={"Score": st.column_config.NumberColumn(format="%.3f")})
    else:
        st.success("Every query was handled correctly with comfortable margins.")
    with st.expander("All predictions", icon=":material/data_object:"):
        st.dataframe(pd.DataFrame(summary["predictions"]).drop(columns=["spell_corrections"]), hide_index=True)
    st.download_button("Download evaluation_summary.json", json.dumps(summary, indent=2),
                       "evaluation_summary.json", "application/json", icon=":material/download:")


# ---------------------------------------------------------------------- #
def main() -> None:
    init_state()
    retriever = get_retriever()
    retriever.refresh_if_needed()  # pick up edits made to the JSON file on disk
    settings = render_sidebar(retriever)

    st.title("VIDHYA Intelligent College Helpdesk")
    st.caption("Hybrid semantic + lexical retrieval over a curated college knowledge base. "
               "Runs fully offline after the first model download; no paid APIs.")
    chat_tab, kb_tab, eval_tab = st.tabs(
        [":material/chat: Helpdesk chat", ":material/library_books: Knowledge base", ":material/insights: Evaluation"]
    )
    with chat_tab:
        render_chat_tab(retriever, settings)
    with kb_tab:
        render_kb_tab(retriever)
    with eval_tab:
        render_evaluation_tab(retriever, settings)


main()
