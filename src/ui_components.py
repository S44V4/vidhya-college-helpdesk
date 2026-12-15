"""Presentation helpers for the Streamlit app.

Everything visual that is not a Streamlit widget lives here: the CSS theme
layer and small functions that turn a :class:`~src.retriever.RetrievalResult`
(as a dict) into HTML cards. Keeping this out of ``app.py`` means the app file
reads as page logic, and every HTML snippet escapes user/KB text in one place.
"""

from __future__ import annotations

from html import escape
from typing import Any

#: Per-category accent colour (validated categorical palette, fixed order),
#: a light tint for pill backgrounds, and an icon.
CATEGORY_META: dict[str, dict[str, str]] = {
    "Admissions": {"color": "#257de0", "tint": "#E6F0FC", "icon": "🎓",
                   "blurb": "Entrance exams, eligibility, counselling, refunds"},
    "Academics": {"color": "#f47230", "tint": "#FEEDE4", "icon": "📚",
                  "blurb": "CGPA, attendance, credits, electives, minors"},
    "Placements": {"color": "#00a383", "tint": "#E0F6F1", "icon": "💼",
                   "blurb": "Recruiters, eligibility, internships, PPOs"},
    "Scholarships": {"color": "#d99500", "tint": "#FDF3DC", "icon": "🏅",
                     "blurb": "Merit waivers, NSP, need-based aid, deadlines"},
    "Examinations": {"color": "#e0528c", "tint": "#FCE8F0", "icon": "📝",
                     "blurb": "Hall tickets, grading, revaluation, make-ups"},
    "Campus Facilities": {"color": "#008a17", "tint": "#E2F3E5", "icon": "🏫",
                          "blurb": "Library, hostel, transport, health, security"},
}
_DEFAULT_META = {"color": "#6B7280", "tint": "#F1F2F6", "icon": "❔", "blurb": ""}

CSS = """
<style>
/* ---------- layout ---------- */
.block-container {padding-top: 1.6rem; max-width: 1180px;}
[data-testid="stSidebar"] .block-container {padding-top: 1.2rem;}

/* ---------- hero ---------- */
.hero {
  background: radial-gradient(1200px 300px at 0% 0%, #6D5DF6 0%, transparent 60%),
              linear-gradient(120deg, #3B32C9 0%, #4F46E5 45%, #1A9C8A 100%);
  border-radius: 20px; padding: 28px 32px 24px; color: #fff; margin-bottom: 18px;
  box-shadow: 0 10px 30px -12px rgba(79,70,229,.55);
}
.hero-badge {display:inline-block; font-size:12px; font-weight:600; letter-spacing:.04em;
  background: rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.28);
  padding:4px 10px; border-radius:999px; margin-bottom:10px;}
.hero h1 {color:#fff !important; font-size:2.1rem; margin:0 0 6px 0; padding:0; line-height:1.15;}
.hero p {color:rgba(255,255,255,.88); margin:0 0 18px 0; font-size:1.02rem; max-width:760px;}
.hero-stats {display:flex; gap:12px; flex-wrap:wrap;}
.hero-stat {background: rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.22);
  border-radius:12px; padding:8px 14px; min-width:120px;}
.hero-stat b {display:block; font-size:1.25rem; font-weight:700; color:#fff;}
.hero-stat span {font-size:.78rem; color:rgba(255,255,255,.8);}

/* ---------- generic card ---------- */
.vcard {background:#fff; border:1px solid #E3E6F0; border-radius:16px; padding:18px 20px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04); margin-bottom:10px;}
.vcard.accent {border-left: 5px solid var(--accent);}
.card-head {display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:10px;}
.pill {display:inline-flex; align-items:center; gap:6px; font-size:.8rem; font-weight:600;
  padding:4px 10px; border-radius:999px; background:var(--tint); color:#1E2235;
  border:1px solid color-mix(in srgb, var(--accent) 35%, transparent);}
.pill .dot {width:8px; height:8px; border-radius:50%; background:var(--accent);}
.pill.neutral {--tint:#F1F2F6; --accent:#9CA3AF;}
.pill.warn {--tint:#FFF4DB; --accent:#D99500;}
.pill.bad {--tint:#FDE8E8; --accent:#D93F3F;}
.pill.good {--tint:#E2F3E5; --accent:#008a17;}
.matched {font-size:.85rem; color:#5B6175; margin-bottom:8px;}
.matched code {font-size:.78rem; background:#F1F2F6; padding:1px 6px; border-radius:6px; color:#3B32C9;}
.answer-text {font-size:1.02rem; line-height:1.6; color:#1E2235;}

/* ---------- score bars ---------- */
.scores {display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:10px; margin-top:14px;}
.score {background:#F7F8FC; border:1px solid #ECEEF5; border-radius:12px; padding:10px 12px;}
.score .lbl {font-size:.75rem; color:#5B6175; font-weight:600; text-transform:uppercase; letter-spacing:.04em;}
.score .val {font-size:1.2rem; font-weight:700; color:#1E2235; margin:2px 0 6px;}
.bar {height:6px; background:#E6E8F2; border-radius:999px; overflow:hidden;}
.bar > i {display:block; height:100%; border-radius:999px; background:var(--accent, #4F46E5);}
@media (max-width: 760px) {.scores {grid-template-columns: repeat(2, minmax(0,1fr));}}

/* ---------- fallback ---------- */
.vcard.fallback {background:#FFFBF0; border-color:#F5DFA6; border-left:5px solid #D99500;}
.vcard.fallback.oos {background:#FFF6F6; border-color:#F3C9C9; border-left-color:#D93F3F;}
.fb-title {font-weight:700; font-size:1.02rem; margin-bottom:4px;}
.fb-reason {color:#5B6175; font-size:.9rem; margin-bottom:8px;}

/* ---------- top matches ---------- */
.tm-row {display:grid; grid-template-columns: 28px 1fr 64px; gap:10px; align-items:center;
  padding:10px 0; border-bottom:1px dashed #E3E6F0;}
.tm-row:last-child {border-bottom:none;}
.tm-rank {width:26px; height:26px; border-radius:8px; background:#EEF0FB; color:#3B32C9;
  font-weight:700; display:flex; align-items:center; justify-content:center; font-size:.85rem;}
.tm-q {font-weight:600; font-size:.92rem; color:#1E2235;}
.tm-meta {font-size:.76rem; color:#5B6175; margin:2px 0 6px;}
.tm-score {text-align:right; font-weight:700; color:#1E2235;}
.tm-sub {font-size:.72rem; color:#5B6175;}

/* ---------- NLP trace ---------- */
.flow {display:flex; flex-direction:column; gap:8px;}
.step {display:grid; grid-template-columns: 118px 1fr; gap:12px; align-items:start;}
.step-name {font-size:.78rem; font-weight:700; color:#3B32C9; text-transform:uppercase;
  letter-spacing:.04em; padding-top:5px;}
.step-body {background:#F7F8FC; border:1px solid #ECEEF5; border-radius:10px; padding:6px 10px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:.85rem; color:#1E2235;}
.tok {display:inline-block; padding:1px 7px; margin:2px 3px 2px 0; border-radius:6px; background:#fff;
  border:1px solid #E3E6F0;}
.tok.fix {background:#E2F3E5; border-color:#A8D8B0;}
.tok.drop {color:#9CA3AF; text-decoration: line-through; background:transparent;}
.tok.keep {background:#EEF0FB; border-color:#C9CCF6;}
del {color:#B42318;}

/* ---------- KPI ---------- */
.kpis {display:grid; grid-template-columns: repeat(5, minmax(0,1fr)); gap:12px; margin: 6px 0 14px;}
.kpi {background:#fff; border:1px solid #E3E6F0; border-radius:14px; padding:14px 16px;}
.kpi .lbl {font-size:.78rem; color:#5B6175; font-weight:600;}
.kpi .val {font-size:1.6rem; font-weight:800; color:#1E2235; font-family:'Plus Jakarta Sans', Inter, sans-serif;}
.kpi .sub {font-size:.75rem; color:#5B6175;}
@media (max-width: 900px) {.kpis {grid-template-columns: repeat(2, minmax(0,1fr));}}

/* ---------- category tiles ---------- */
.tile {background:#fff; border:1px solid #E3E6F0; border-top:4px solid var(--accent); border-radius:14px;
  padding:14px 16px 8px; height:100%;}
.tile .t-icon {font-size:1.4rem;}
.tile .t-name {font-weight:700; font-size:1rem; margin:4px 0 2px;}
.tile .t-blurb {font-size:.82rem; color:#5B6175;}

/* ---------- misc ---------- */
.section-title {font-family:'Plus Jakarta Sans', Inter, sans-serif; font-weight:700; font-size:1.15rem;
  margin: 8px 0 4px;}
.muted {color:#5B6175; font-size:.88rem;}
.side-brand {display:flex; gap:10px; align-items:center; margin-bottom:6px;}
.side-brand .logo {width:38px; height:38px; border-radius:10px; display:flex; align-items:center;
  justify-content:center; background:linear-gradient(135deg,#4F46E5,#1A9C8A); color:#fff; font-weight:800;}
.side-brand b {font-size:1rem;}
.side-brand span {display:block; font-size:.75rem; color:#5B6175;}
.formula {background:#F7F8FC; border:1px dashed #C9CCF6; border-radius:10px; padding:8px 10px;
  font-family: ui-monospace, Menlo, monospace; font-size:.8rem; color:#3B32C9;}
[data-testid="stChatMessage"] {background: transparent;}
</style>
"""


def meta(category: str) -> dict[str, str]:
    """Colour/icon metadata for a category (neutral for unknown ones)."""
    return CATEGORY_META.get(category, _DEFAULT_META)


def _pct(value: float) -> float:
    return max(0.0, min(1.0, float(value))) * 100


def category_pill(category: str) -> str:
    m = meta(category)
    return (f'<span class="pill" style="--accent:{m["color"]};--tint:{m["tint"]}">'
            f'<span class="dot"></span>{m["icon"]} {escape(category)}</span>')


def confidence_label(score: float, threshold: float) -> tuple[str, str]:
    """Human label and pill class for a confidence score."""
    if score >= threshold + 0.25:
        return "High confidence", "good"
    if score >= threshold + 0.1:
        return "Good confidence", "good"
    if score >= threshold:
        return "Moderate confidence", "warn"
    return "Low confidence", "bad"


def hero_html(n_entries: int, n_categories: int, n_phrasings: int, model_ok: bool) -> str:
    model = "MiniLM-L6-v2 + TF-IDF" if model_ok else "Fallback encoder"
    stats = [
        (str(n_entries), "verified Q&As"),
        (str(n_categories), "categories"),
        (str(n_phrasings), "indexed phrasings"),
        ("~10 ms", "per answer"),
        (model, "hybrid retrieval"),
    ]
    items = "".join(f'<div class="hero-stat"><b>{escape(v)}</b><span>{escape(k)}</span></div>' for v, k in stats)
    return f"""
<div class="hero">
  <div class="hero-badge">VIDHYA 2026–27 · Assignment 1 · Intelligent College Helpdesk</div>
  <h1>Ask Vidhya: your campus helpdesk</h1>
  <p>Instant, explainable answers about admissions, academics, placements, scholarships,
  examinations and campus life. It understands paraphrases and typos, and says so
  honestly when a question is outside its knowledge.</p>
  <div class="hero-stats">{items}</div>
</div>"""


def score_bars_html(result: dict[str, Any], accent: str) -> str:
    cells = [
        ("Hybrid", result["confidence_score"], True),
        ("Semantic", result["semantic_score"], True),
        ("TF-IDF", result["tfidf_score"], True),
    ]
    html = "".join(
        f'<div class="score"><div class="lbl">{lbl}</div><div class="val">{val:.3f}</div>'
        f'<div class="bar"><i style="width:{_pct(val):.0f}%;--accent:{accent}"></i></div></div>'
        for lbl, val, _ in cells
    )
    html += (f'<div class="score"><div class="lbl">Latency</div><div class="val">{result["latency_ms"]:.0f} ms</div>'
             f'<div class="tm-sub">threshold {result["threshold"]:.2f} · α {result["alpha"]:.2f}</div></div>')
    return f'<div class="scores">{html}</div>'


def answer_card_html(result: dict[str, Any]) -> str:
    """Card for an answered query."""
    m = meta(result["category"])
    label, cls = confidence_label(result["confidence_score"], result["threshold"])
    pills = category_pill(result["category"])
    pills += f'<span class="pill {cls}"><span class="dot"></span>{label} · {result["confidence_score"]:.2f}</span>'
    if result["is_ambiguous"]:
        pills += '<span class="pill warn"><span class="dot"></span>Possibly ambiguous</span>'
    if result["preprocessing_trace"]["spell_corrections_applied"]:
        n = len(result["preprocessing_trace"]["spell_corrections_applied"])
        pills += f'<span class="pill neutral"><span class="dot"></span>{n} typo{"s" if n > 1 else ""} fixed</span>'
    return f"""
<div class="vcard accent" style="--accent:{m['color']}">
  <div class="card-head">{pills}</div>
  <div class="matched">Matched question: <b>{escape(result['matched_question'])}</b> <code>{escape(result['matched_question_id'])}</code></div>
  <div class="answer-text">{escape(result['answer'])}</div>
  {score_bars_html(result, m['color'])}
</div>"""


def fallback_card_html(result: dict[str, Any]) -> str:
    """Card for a rejected (out-of-scope / low-confidence) query."""
    oos = result["category"] == "Out of Scope"
    title = ("That's outside what I can help with" if oos
             else "I'm not confident enough to answer that")
    return f"""
<div class="vcard fallback {'oos' if oos else ''}">
  <div class="card-head"><span class="pill {'bad' if oos else 'warn'}"><span class="dot"></span>{escape(result['category'])}</span>
  <span class="pill neutral"><span class="dot"></span>best score {result['confidence_score']:.2f} &lt; threshold {result['threshold']:.2f}</span></div>
  <div class="fb-title">{title}</div>
  <div class="fb-reason">{escape(result['fallback_reason'])}</div>
  <div class="answer-text">I cover admissions, academics, placements, scholarships, examinations and campus
  facilities. Try rephrasing{', or pick one of the related questions below' if result['suggestions'] else ''}.
  For anything else, the Student Helpdesk office (Administrative Block, 9 AM to 5 PM) can help.</div>
</div>"""


def top_matches_html(matches: list[dict[str, Any]]) -> str:
    rows = []
    for rank, mt in enumerate(matches, start=1):
        c = meta(mt["category"])
        rows.append(f"""
<div class="tm-row">
  <div class="tm-rank">{rank}</div>
  <div>
    <div class="tm-q">{escape(mt['question'])}</div>
    <div class="tm-meta">{c['icon']} {escape(mt['category'])} · <code>{escape(mt['id'])}</code> ·
      semantic {mt['semantic_score']:.3f} · TF-IDF {mt['tfidf_score']:.3f}</div>
    <div class="bar"><i style="width:{_pct(mt['hybrid_score']):.0f}%;--accent:{c['color']}"></i></div>
  </div>
  <div class="tm-score">{mt['hybrid_score']:.3f}<div class="tm-sub">hybrid</div></div>
</div>""")
    return f'<div>{"".join(rows)}</div>'


def trace_html(trace: dict[str, Any]) -> str:
    """Visual step-by-step NLP pipeline for one query."""
    fixes = {c["original"]: c for c in trace["spell_corrections_applied"]}
    normalized_tokens = trace["normalized_text"].split()
    corrected_view = []
    for token in normalized_tokens:
        if token in fixes:
            c = fixes[token]
            corrected_view.append(
                f'<span class="tok fix"><del>{escape(token)}</del> → {escape(str(c["corrected"]))} '
                f'<small>{c["score"]}%</small></span>')
        else:
            corrected_view.append(f'<span class="tok">{escape(token)}</span>')
    removed = set(trace["removed_stopwords"])
    stop_view = [
        f'<span class="tok {"drop" if t in removed else "keep"}">{escape(t)}</span>'
        for t in trace["corrected_text"].split()
    ]
    lemma_view = [f'<span class="tok keep">{escape(t)}</span>' for t in trace["lemmatized_tokens"]]

    def step(name: str, body: str) -> str:
        return f'<div class="step"><div class="step-name">{name}</div><div class="step-body">{body or "<i>(empty)</i>"}</div></div>'

    return '<div class="flow">' + "".join([
        step("1 · Raw input", escape(trace["original_text"])),
        step("2 · Normalised", escape(trace["normalized_text"])),
        step("3 · Spell-check", "".join(corrected_view) + ("" if fixes else " <small>no corrections needed</small>")),
        step("4 · Stopwords", "".join(stop_view)),
        step("5 · Lemmas → TF-IDF", "".join(lemma_view)),
        step("→ Embedding input", escape(trace["corrected_text"])),
    ]) + "</div>"


def kpis_html(items: list[tuple[str, str, str]]) -> str:
    cells = "".join(
        f'<div class="kpi"><div class="lbl">{escape(l)}</div><div class="val">{escape(v)}</div>'
        f'<div class="sub">{escape(s)}</div></div>'
        for l, v, s in items
    )
    return f'<div class="kpis">{cells}</div>'


def tile_html(category: str, count: int) -> str:
    m = meta(category)
    return (f'<div class="tile" style="--accent:{m["color"]}"><div class="t-icon">{m["icon"]}</div>'
            f'<div class="t-name">{escape(category)}</div>'
            f'<div class="t-blurb">{escape(m["blurb"])} · {count} Q&As</div></div>')
