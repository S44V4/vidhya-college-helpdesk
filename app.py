"""Ask Vidhya: Intelligent College Helpdesk, Streamlit application.

Run with::

    streamlit run app.py

Tabs:
    1. Ask Vidhya        chat with answer cards, score breakdown, NLP trace
    2. Knowledge base    browse, inspect, add, bulk-import and export Q&As
    3. Evaluation        36-query benchmark with live re-runs
    4. How it works      architecture, formulas and design decisions

The sidebar changes the confidence threshold, the semantic/TF-IDF weight (α),
the ambiguity margin and spelling correction for every query in the session,
without rebuilding the index.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src import ui_components as ui
from src.evaluator import load_test_queries, run_evaluation, write_reports
from src.kb_manager import KnowledgeBaseError, KnowledgeBaseManager
from src.retriever import HybridRetriever

st.set_page_config(
    page_title="Ask Vidhya · College Helpdesk",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.html(ui.CSS)

SERIES = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots, fixed order
PRIMARY = "#4F46E5"
FEEDBACK_LOG = config.OUTPUTS_DIR / "feedback_log.jsonl"

SAMPLE_PROMPTS: dict[str, str] = {
    "What is the minimum attendance requirement?": "✅ Direct",
    "Which firms come to hire final-year students?": "🔁 Paraphrase",
    "Where can I lift weights or swim inside the university?": "🔁 Paraphrase",
    "scholrship renewl cgpa critria": "⌨️ Typos",
    "libary timngs on sundy": "⌨️ Typos",
    "fee refund": "❓ Vague",
    "Can you book a flight ticket for me?": "🚫 Off-topic",
    "What is the weather in Tokyo?": "🚫 Off-topic",
}
CATEGORY_EXAMPLES: dict[str, str] = {
    "Admissions": "Is lateral entry available for diploma holders?",
    "Academics": "How is CGPA calculated?",
    "Placements": "What are the dream and super-dream company rules?",
    "Scholarships": "What CGPA is required to renew my scholarship?",
    "Examinations": "How do I download my hall ticket?",
    "Campus Facilities": "What are the mess and cafeteria timings?",
}
DEFAULTS = {
    "threshold": float(config.CONFIDENCE_THRESHOLD),
    "alpha": float(config.HYBRID_ALPHA),
    "margin": float(config.AMBIGUITY_MARGIN),
    "spelling": True,
}


# ---------------------------------------------------------------------- #
# Shared resources and state
# ---------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Warming up the language model and building the search index…")
def get_retriever() -> HybridRetriever:
    """One retriever per server process; per-query settings come from the sidebar."""
    return HybridRetriever(KnowledgeBaseManager())


def init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_query", None)
    st.session_state.setdefault("evaluation", None)
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)


def ask(question: str) -> None:
    """Queue a question (used by chips, tiles and suggestion buttons)."""
    st.session_state.pending_query = question


def _on_sample_pick() -> None:
    choice = st.session_state.get("sample_pick")
    if choice:
        ask(choice)
    st.session_state.sample_pick = None


def _reset_settings() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


def _log_feedback(index: int) -> None:
    """Persist thumbs up/down so low-rated answers can become new phrasings."""
    value = st.session_state.get(f"fb_{index}")
    if value is None or index >= len(st.session_state.messages):
        return
    result = st.session_state.messages[index].get("result", {})
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "query": result.get("preprocessing_trace", {}).get("original_text"),
        "matched_id": result.get("matched_question_id"),
        "answered": result.get("is_answered"),
        "score": result.get("confidence_score"),
        "helpful": bool(value),
    }
    try:
        FEEDBACK_LOG.parent.mkdir(parents=True, exist_ok=True)
        with FEEDBACK_LOG.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    except OSError:
        pass
    st.toast("Thanks! Feedback saved for the next knowledge base review.", icon="🙏")


# ---------------------------------------------------------------------- #
# Sidebar
# ---------------------------------------------------------------------- #
def render_sidebar(retriever: HybridRetriever) -> dict[str, Any]:
    with st.sidebar:
        st.html('<div class="side-brand"><div class="logo">V</div><div><b>Ask Vidhya</b>'
                '<span>Intelligent College Helpdesk</span></div></div>')
        st.markdown("##### ⚙️ Retrieval controls")
        threshold = st.slider(
            "Confidence threshold", 0.20, 0.85, step=0.01, key="threshold",
            help="If the best hybrid score is below this, the assistant declines instead of guessing. "
                 "0.40 was calibrated on the benchmark (best accuracy with zero off-topic answers).",
        )
        alpha = st.slider(
            "Semantic weight α", 0.0, 1.0, step=0.05, key="alpha",
            help="Hybrid = α × semantic + (1 − α) × TF-IDF. α = 1 uses only embeddings, α = 0 only keywords.",
        )
        margin = st.slider(
            "Ambiguity margin", 0.0, 0.20, step=0.01, key="margin",
            help="Flag a question as ambiguous when a different category scores within this margin of the best match.",
        )
        spelling = st.toggle("Spelling correction", key="spelling",
                             help="Switch off to see how typo-heavy questions degrade.")
        st.html(f'<div class="formula">hybrid = {alpha:.2f}·semantic + {1 - alpha:.2f}·tfidf<br>'
                f'answer if hybrid ≥ {threshold:.2f}</div>')
        st.button("Reset to calibrated defaults", on_click=_reset_settings,
                  icon=":material/restart_alt:", width="stretch")

        st.divider()
        st.markdown("##### 🖥️ System status")
        if retriever.uses_transformer:
            st.success("Language model loaded: all-MiniLM-L6-v2", icon=":material/check_circle:")
        else:
            st.warning("MiniLM unavailable, so a lexical fallback encoder is active. Connect to the "
                       "internet once, or set VIDHYA_EMBEDDING_MODEL.", icon=":material/warning:")
        c1, c2 = st.columns(2)
        c1.metric("Q&As", len(retriever.entries))
        c2.metric("Phrasings", len(retriever._phrasing_owner))
        st.caption(f"Index built in {retriever.index_build_seconds:.2f} s · embeddings cached on disk")
        if st.button("Clear conversation", icon=":material/delete_sweep:", width="stretch"):
            st.session_state.messages = []
            st.rerun()
    return {"threshold": threshold, "alpha": alpha, "ambiguity_margin": margin, "spell_correction": spelling}


# ---------------------------------------------------------------------- #
# Tab 1: chat
# ---------------------------------------------------------------------- #
def render_result(result: dict[str, Any], index: int) -> None:
    if result["is_answered"]:
        st.html(ui.answer_card_html(result))
        if result["is_ambiguous"]:
            st.caption("This could match more than one topic. Did you mean:")
            alternatives = [m for m in result["top_3_matches"] if m["id"] != result["matched_question_id"]]
            cols = st.columns(3)
            for col, match in zip(cols, alternatives):
                col.button(f"{ui.meta(match['category'])['icon']} {match['question']}",
                           key=f"amb_{index}_{match['id']}", on_click=ask, args=(match["question"],),
                           width="stretch")
    else:
        st.html(ui.fallback_card_html(result))
        if result["suggestions"]:
            cols = st.columns(3)
            for col, match in zip(cols, result["suggestions"]):
                col.button(f"{ui.meta(match['category'])['icon']} {match['question']}",
                           key=f"sug_{index}_{match['id']}", on_click=ask, args=(match["question"],),
                           width="stretch")

    left, right = st.columns(2)
    with left.expander("Top 3 matches", icon=":material/leaderboard:"):
        st.html(ui.top_matches_html(result["top_3_matches"]))
    with right.expander("How I read your question", icon=":material/account_tree:"):
        st.html(ui.trace_html(result["preprocessing_trace"]))
    st.feedback("thumbs", key=f"fb_{index}", on_change=_log_feedback, args=(index,))


def render_welcome(retriever: HybridRetriever) -> None:
    st.html('<div class="section-title">What can I help you with?</div>'
            '<div class="muted">Pick a topic to try an example, or just type your question below.</div>')
    counts = retriever.kb.category_counts()
    categories = list(config.CATEGORIES)
    for row in range(0, len(categories), 3):
        cols = st.columns(3)
        for col, category in zip(cols, categories[row:row + 3]):
            with col:
                st.html(ui.tile_html(category, counts.get(category, 0)))
                st.button(f"{CATEGORY_EXAMPLES[category]}", key=f"tile_{category}",
                          on_click=ask, args=(CATEGORY_EXAMPLES[category],), width="stretch",
                          icon=":material/arrow_forward:")


def render_chat_tab(retriever: HybridRetriever, settings: dict[str, Any]) -> None:
    st.pills(
        "Try a demo question: normal, reworded, misspelled, vague or off-topic",
        options=list(SAMPLE_PROMPTS),
        format_func=lambda q: f"{SAMPLE_PROMPTS[q]} · {q if len(q) < 34 else q[:32] + '…'}",
        key="sample_pick",
        on_change=_on_sample_pick,
    )

    history = st.container()
    typed = st.chat_input("Ask about admissions, exams, placements, hostels…")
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
            render_welcome(retriever)
        for index, message in enumerate(st.session_state.messages):
            if message["role"] == "user":
                with st.chat_message("user", avatar="🧑‍🎓"):
                    st.markdown(message["content"])
            else:
                with st.chat_message("assistant", avatar="🎓"):
                    render_result(message["result"], index)


# ---------------------------------------------------------------------- #
# Tab 2: knowledge base
# ---------------------------------------------------------------------- #
def kb_dataframe(entries: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ID": e["id"],
                "Category": f"{ui.meta(e['category'])['icon']} {e['category']}",
                "Question": e["question"],
                "Answer": e["answer"],
                "Alt. phrasings": len(e["alternate_phrasings"]),
                "Keywords": ", ".join(e["keywords"]),
                "Updated": e["last_updated"],
            }
            for e in entries
        ],
        columns=["ID", "Category", "Question", "Answer", "Alt. phrasings", "Keywords", "Updated"],
    )


def _after_kb_change(retriever: HybridRetriever, added: list[dict[str, Any]]) -> None:
    with st.spinner("Re-indexing the knowledge base…"):
        retriever.refresh_if_needed()
    st.session_state["kb_flash"] = (
        f"Saved {len(added)} new entr{'y' if len(added) == 1 else 'ies'} "
        f"({', '.join(e['id'] for e in added)}). The search index was rebuilt, so you can ask about "
        f"{'it' if len(added) == 1 else 'them'} in the chat right away."
    )


CSV_TEMPLATE = (
    "category,question,answer,alternate_phrasings,keywords\n"
    "Campus Facilities,Is there a stationery shop on campus?,"
    "\"Yes. A stationery and print shop in the Shopping Complex is open from 8 AM to 8 PM.\","
    "Where can I buy notebooks?|Is there a photocopy shop?,stationery|xerox|print\n"
)


def render_kb_tab(retriever: HybridRetriever) -> None:
    kb = retriever.kb
    if flash := st.session_state.pop("kb_flash", None):
        st.success(flash, icon=":material/check_circle:")

    counts = kb.category_counts()
    st.html('<div class="section-title">Knowledge base explorer</div>'
            '<div class="muted">Every answer the assistant gives comes from one of these entries. '
            'Filter, search, inspect, and extend them here, with no code changes needed.</div>')
    category = st.pills(
        "Category", ["All", *config.CATEGORIES], default="All", key="kb_category",
        format_func=lambda c: f"All · {len(kb)}" if c == "All" else f"{ui.meta(c)['icon']} {c} · {counts.get(c, 0)}",
    ) or "All"
    search = st.text_input("Search", placeholder="Search questions, answers and keywords, e.g. refund, hostel, CGPA",
                           label_visibility="collapsed", icon=":material/search:")
    rows = kb.search(search, category)
    st.caption(f"Showing {len(rows)} of {len(kb)} entries. Select a row to see it in full.")
    event = st.dataframe(
        kb_dataframe(rows), hide_index=True, height=340, on_select="rerun", selection_mode="single-row",
        key="kb_table",
        column_config={
            "ID": st.column_config.TextColumn(width="small"),
            "Question": st.column_config.TextColumn(width="medium"),
            "Answer": st.column_config.TextColumn(width="large"),
            "Alt. phrasings": st.column_config.NumberColumn(width="small"),
        },
    )
    selected = event.selection.rows if event and event.selection else []
    if selected and selected[0] < len(rows):
        entry = rows[selected[0]]
        m = ui.meta(entry["category"])
        alts = "".join(f'<span class="tok keep">{ui.escape(a)}</span>' for a in entry["alternate_phrasings"])
        kws = "".join(f'<span class="tok">{ui.escape(k)}</span>' for k in entry["keywords"])
        st.html(f'<div class="vcard accent" style="--accent:{m["color"]}"><div class="card-head">'
                f'{ui.category_pill(entry["category"])}<span class="pill neutral"><span class="dot"></span>'
                f'{entry["id"]} · updated {entry["last_updated"]}</span></div>'
                f'<div class="tm-q" style="font-size:1.05rem">{ui.escape(entry["question"])}</div>'
                f'<div class="answer-text" style="margin:8px 0">{ui.escape(entry["answer"])}</div>'
                f'<div class="muted">Alternate phrasings</div><div>{alts}</div>'
                f'<div class="muted" style="margin-top:6px">Keywords</div><div>{kws}</div></div>')

    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("Export JSON", kb.to_json(), "knowledge_base.json", "application/json",
                       icon=":material/download:", width="stretch")
    d2.download_button("Export CSV", kb.to_csv(), "knowledge_base.csv", "text/csv",
                       icon=":material/download:", width="stretch")

    st.write("")
    left, right = st.columns([3, 2], gap="large")
    with left, st.container(border=True):
        st.markdown("##### ➕ Add a new Q&A pair")
        with st.form("add_entry", clear_on_submit=True, border=False):
            new_category = st.selectbox("Category", config.CATEGORIES,
                                        format_func=lambda c: f"{ui.meta(c)['icon']} {c}")
            question = st.text_input("Question *", placeholder="Is there a robotics club on campus?")
            answer = st.text_area("Answer *", height=110,
                                  placeholder="Yes. The Robotics Club meets every Friday at 5 PM in the Innovation Lab.")
            c1, c2 = st.columns(2)
            alternates = c1.text_area("Other ways to ask (one per line)", height=90,
                                      placeholder="How can I join a robotics team?")
            keywords = c2.text_area("Keywords (comma separated)", height=90, placeholder="robotics, club")
            submitted = st.form_submit_button("Validate, save and re-index", type="primary",
                                              icon=":material/save:", width="stretch")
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
                st.error("Not saved. Please fix:\n\n" + "\n".join(f"- {e}" for e in exc.errors))

    with right, st.container(border=True):
        st.markdown("##### 📤 Bulk upload")
        st.caption("Upload a JSON list or a CSV (`category, question, answer`, plus optional "
                   "`alternate_phrasings`, `keywords` separated by `|`). IDs are generated automatically, "
                   "and an upload is all-or-nothing: if any row is invalid, nothing is saved.")
        st.download_button("Download CSV template", CSV_TEMPLATE, "kb_template.csv", "text/csv",
                           icon=":material/description:", type="tertiary")
        upload = st.file_uploader("JSON or CSV file", type=["json", "csv"], label_visibility="collapsed")
        if upload is not None and st.button("Import file", icon=":material/upload:", type="primary",
                                            width="stretch"):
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
def _style(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=36, b=10), font=dict(family="Inter, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), hoverlabel=dict(namelength=-1),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E9EBF3")
    return fig


def category_chart(counts: dict[str, int]) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=list(counts.values()), y=[f"{ui.meta(c)['icon']} {c}" for c in counts], orientation="h",
        marker=dict(color=PRIMARY, cornerradius=4), text=list(counts.values()), textposition="outside",
        hovertemplate="%{y}: %{x} Q&As<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(title="Q&A pairs")
    return _style(fig, "Knowledge base coverage", 300)


def accuracy_by_type_chart(by_type: dict[str, dict[str, Any]]) -> go.Figure:
    labels = [t.replace("_", "-").capitalize() for t in by_type]
    fig = go.Figure(go.Bar(
        x=labels, y=[v["accuracy"] * 100 for v in by_type.values()],
        text=[f"{v['correct']}/{v['n']}" for v in by_type.values()], textposition="outside",
        marker=dict(color=PRIMARY, cornerradius=4),
        hovertemplate="%{x}: %{y:.1f}% (%{text})<extra></extra>",
    ))
    fig.update_yaxes(title="Accuracy (%)", range=[0, 115])
    return _style(fig, "Accuracy by query type")


def threshold_chart(sweep: list[dict[str, Any]], current: float) -> go.Figure:
    xs = [r["threshold"] for r in sweep]
    fig = go.Figure()
    for (key, name), color in zip(
        [("overall_accuracy", "Overall accuracy"), ("in_scope_end_to_end_accuracy", "In-scope accuracy"),
         ("oos_f1", "Off-topic rejection F1")], SERIES,
    ):
        fig.add_trace(go.Scatter(
            x=xs, y=[r[key] * 100 for r in sweep], name=name, mode="lines+markers",
            line=dict(color=color, width=2), marker=dict(size=8),
            hovertemplate=f"{name}: %{{y:.1f}}<extra></extra>",
        ))
    fig.add_vline(x=current, line_dash="dot", line_width=1, line_color="#5B6175",
                  annotation_text=f"current {current:.2f}", annotation_position="bottom right")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="Confidence threshold", dtick=0.05)
    fig.update_yaxes(title="Score (%)", range=[0, 105])
    return _style(fig, "Threshold sensitivity", 360)


def alpha_chart(sweep: list[dict[str, Any]]) -> go.Figure:
    xs = [r["alpha"] for r in sweep]
    fig = go.Figure()
    for (key, name), color in zip(
        [("in_scope_top1_accuracy", "Top-1 ranking accuracy"), ("overall_accuracy", "Overall accuracy"),
         ("oos_f1", "Off-topic rejection F1")], SERIES,
    ):
        fig.add_trace(go.Scatter(x=xs, y=[r[key] * 100 for r in sweep], name=name, mode="lines+markers",
                                 line=dict(color=color, width=2), marker=dict(size=8),
                                 hovertemplate=f"{name}: %{{y:.1f}}<extra></extra>"))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="α (0 = TF-IDF only, 1 = embeddings only)", dtick=0.25)
    fig.update_yaxes(title="Score (%)", range=[0, 105])
    return _style(fig, "Fusion weight α at the current threshold", 360)


def _load_saved_summary() -> dict[str, Any] | None:
    try:
        return json.loads(config.EVALUATION_SUMMARY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def render_evaluation_tab(retriever: HybridRetriever, settings: dict[str, Any]) -> None:
    st.html('<div class="section-title">Evaluation & analytics</div>'
            '<div class="muted">36 labelled questions: 8 direct, 10 reworded, 6 misspelled, 4 vague '
            'and 8 off-topic. Re-run it with the sidebar settings to see how each choice changes the results.</div>')
    c1, c2, c3 = st.columns([2, 2, 3])
    run = c1.button("Run live evaluation", type="primary", icon=":material/play_arrow:", width="stretch")
    save = c2.toggle("Save reports to outputs/", value=False)
    if run:
        with st.spinner("Evaluating 36 questions…"):
            summary = run_evaluation(retriever, load_test_queries(), threshold=settings["threshold"],
                                     alpha=settings["alpha"], spell_correction=settings["spell_correction"])
            if save:
                write_reports(summary)
        st.session_state.evaluation = summary
        st.toast("Evaluation finished", icon="✅")

    summary = st.session_state.evaluation
    if summary is None:
        summary = _load_saved_summary()
        source = "last saved run (outputs/evaluation_summary.json)"
    else:
        source = "live run"
    if summary is None:
        st.info("Click **Run live evaluation** to compute metrics.", icon=":material/analytics:")
        return
    s = summary["settings"]
    c3.caption(f"Showing the **{source}** · threshold {s['confidence_threshold']:.2f} · α {s['alpha']:.2f} · "
               f"spelling {'on' if s['spell_correction'] else 'off'}")

    m = summary["metrics"]
    oos = m["out_of_scope_rejection"]
    st.html(ui.kpis_html([
        ("Overall accuracy", f"{m['overall_accuracy'] * 100:.1f}%",
         f"{sum(v['correct'] for v in m['accuracy_by_type'].values())}/{m['n_queries']} questions"),
        ("Top-1 retrieval", f"{m['in_scope_top1_accuracy'] * 100:.1f}%", "right answer ranked first"),
        ("Recall@3", f"{m['in_scope_recall_at_3'] * 100:.1f}%", "right answer in top 3"),
        ("Off-topic rejected", f"{oos['tp']}/{oos['tp'] + oos['fn']}", f"F1 {oos['f1']:.3f}"),
        ("Avg latency", f"{summary['latency_ms']['mean']:.1f} ms", f"p95 {summary['latency_ms']['p95']:.1f} ms"),
    ]))

    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Accuracy by query type**")
        st.plotly_chart(accuracy_by_type_chart(m["accuracy_by_type"]), key="type_chart")
    with c2, st.container(border=True):
        st.markdown("**Threshold sensitivity**")
        st.plotly_chart(threshold_chart(summary["threshold_sweep"], s["confidence_threshold"]),
                        key="threshold_chart")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Fusion weight α** (at the current threshold)")
        st.plotly_chart(alpha_chart(summary["alpha_sweep"]), key="alpha_chart")
    with c2, st.container(border=True):
        st.markdown("**Knowledge base coverage**")
        st.plotly_chart(category_chart(retriever.kb.category_counts()), key="category_chart")
        ab = summary.get("spell_correction_ablation") or {}
        if ab:
            on, off = ab["with_spell_correction"], ab["without_spell_correction"]
            st.html(f'<div class="muted">⌨️ <b>Spelling correction</b> lifts accuracy on misspelled questions from '
                    f'<b>{off["accuracy"] * 100:.0f}%</b> to <b>{on["accuracy"] * 100:.0f}%</b> and roughly doubles '
                    f'confidence ({off["mean_top_score"]:.2f} → {on["mean_top_score"]:.2f}).</div>')

    best = summary["best_threshold"]
    st.info(
        f"**Threshold calibration:** {best['threshold']:.2f} gives the best accuracy with **zero off-topic "
        f"questions answered** ({best['overall_accuracy'] * 100:.1f}%). The highest-scoring off-topic question "
        f"reached {summary['score_distribution']['out_of_scope_max_top_score']:.3f}.",
        icon=":material/tune:",
    )

    st.html(f'<div class="section-title">Error analysis · {len(summary["errors"])} incorrect, '
            f'{len(summary["borderline"])} borderline</div>')
    rows = [
        {"Status": "❌ Incorrect", "ID": p["id"], "Type": p["type"], "Question": p["query"],
         "Expected": ", ".join(p["expected_ids"]) or "reject", "Got": p["predicted_id"] or "declined",
         "Score": p["top_score"], "Why": p.get("diagnosis", "")}
        for p in summary["errors"]
    ] + [
        {"Status": "⚠️ Borderline", "ID": p["id"], "Type": p["type"], "Question": p["query"],
         "Expected": ", ".join(p["expected_ids"]) or "reject", "Got": p["predicted_id"] or "declined",
         "Score": p["top_score"],
         "Why": "Correct, flagged as ambiguous" if p["is_ambiguous"] else "Correct, within 0.05 of the threshold"}
        for p in summary["borderline"]
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True,
                     column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
                                    "Why": st.column_config.TextColumn(width="large")})
    else:
        st.success("Every question was handled correctly with a comfortable margin.")
    with st.expander("All 36 predictions", icon=":material/data_object:"):
        preds = pd.DataFrame(summary["predictions"]).drop(columns=["spell_corrections", "top_3_scores"])
        preds["correct"] = preds["correct"].map({True: "✅", False: "❌"})
        st.dataframe(preds, hide_index=True)
    st.download_button("Download evaluation_summary.json", json.dumps(summary, indent=2),
                       "evaluation_summary.json", "application/json", icon=":material/download:")


# ---------------------------------------------------------------------- #
# Tab 4: how it works
# ---------------------------------------------------------------------- #
ARCHITECTURE_DOT = """
digraph G {
  rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.45;
  node [shape=box, style="rounded,filled", fontname="Inter", fontsize=14, color="#C9CCF6", fillcolor="#FFFFFF", penwidth=1.2];
  edge [color="#8E93B8", fontname="Inter", fontsize=11, fontcolor="#5B6175"];
  q [label="Student question", fillcolor="#EEF0FB"];
  pre [label="NLP preprocessing\\nnormalise · spell-correct\\nstopwords · lemmatise"];
  emb [label="MiniLM-L6-v2\\nsentence embedding"];
  tfidf [label="TF-IDF\\nunigrams + bigrams"];
  kb [label="knowledge_base.json\\n60 Q&As · 240 phrasings", shape=cylinder, fillcolor="#F7F8FC"];
  idx [label="Index (cached)\\nphrasing vectors + TF-IDF matrix"];
  fuse [label="Hybrid score\\nα·semantic + (1−α)·tfidf", fillcolor="#EEF0FB"];
  dec [label="Decision", shape=diamond, fillcolor="#FFFFFF"];
  ans [label="Answer card", fillcolor="#E2F3E5", color="#A8D8B0"];
  amb [label="Answer + did-you-mean", fillcolor="#FFF4DB", color="#F5DFA6"];
  fb [label="Polite fallback\\n+ closest topics", fillcolor="#FDE8E8", color="#F3C9C9"];
  q -> pre; pre -> emb [label="corrected text"]; pre -> tfidf [label="lemmas"];
  kb -> idx; idx -> emb [style=dashed]; idx -> tfidf [style=dashed];
  emb -> fuse [label="max cosine"]; tfidf -> fuse [label="cosine"]; fuse -> dec;
  dec -> ans [label="confident"]; dec -> amb [label="close call"]; dec -> fb [label="< threshold"];
}
"""


def render_how_tab() -> None:
    st.html('<div class="section-title">How Ask Vidhya works</div>'
            '<div class="muted">A retrieval-based assistant: it never invents an answer. Every reply '
            'is a verified knowledge base entry, chosen by two complementary signals and checked by a '
            'confidence gate.</div>')
    with st.container(border=True):
        st.graphviz_chart(ARCHITECTURE_DOT)
    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True, height="stretch"):
        st.markdown("##### 🧹 1 · Clean the question")
        st.markdown("Keeps domain tokens such as `75%`, `a+`, `wi-fi` and `24/7`. Fixes typos against a "
                    "vocabulary learned from the knowledge base (`atendnce → attendance`). Removes filler "
                    "words but keeps *what, how, not, minimum*. Lemmatises (`companies → company`).")
    with c2, st.container(border=True, height="stretch"):
        st.markdown("##### 🔎 2 · Score every entry")
        st.latex(r"\text{sem}(q,d)=\max_{p\in P(d)}\cos\big(E(q),E(p)\big)")
        st.latex(r"\text{score}=\alpha\,\text{sem}+(1-\alpha)\,\text{tfidf}")
        st.caption("P(d) = the question plus every alternate phrasing, so a student only has to "
                   "resemble one way of asking.")
    with c3, st.container(border=True, height="stretch"):
        st.markdown("##### 🛡️ 3 · Decide honestly")
        st.markdown(f"- score < **{config.CONFIDENCE_THRESHOLD:.2f}** → decline, suggest close topics\n"
                    f"- another category within **{config.AMBIGUITY_MARGIN:.2f}** → answer + *did you mean*\n"
                    "- otherwise → confident answer\n\n"
                    "The threshold was calibrated on the benchmark: it is the most accurate value that "
                    "never answers an off-topic question.")
    st.markdown("##### 🧰 Built with")
    st.markdown("`sentence-transformers` · `all-MiniLM-L6-v2` · `scikit-learn` · `NLTK WordNet` · "
                "`RapidFuzz` · `Streamlit` · `Plotly` · `pytest`. Free and open source, runs offline after "
                "the first model download, and needs no API keys.")


# ---------------------------------------------------------------------- #
def main() -> None:
    init_state()
    retriever = get_retriever()
    retriever.refresh_if_needed()  # pick up edits made to the JSON file on disk
    settings = render_sidebar(retriever)

    st.html(ui.hero_html(len(retriever.entries), len(config.CATEGORIES),
                         len(retriever._phrasing_owner), retriever.uses_transformer))
    chat_tab, kb_tab, eval_tab, how_tab = st.tabs(
        ["💬 Ask Vidhya", "📚 Knowledge base", "📊 Evaluation", "🧠 How it works"]
    )
    with chat_tab:
        render_chat_tab(retriever, settings)
    with kb_tab:
        render_kb_tab(retriever)
    with eval_tab:
        render_evaluation_tab(retriever, settings)
    with how_tab:
        render_how_tab()


main()
