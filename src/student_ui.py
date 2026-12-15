"""Look and feel of the student-facing helpdesk page.

The student page is meant to feel like a real campus product, not a lab
notebook: a warm header, chat bubbles, topic cards and a plain-language
answer with just the category and the match score the brief asks for.
Technical detail (score breakdown, NLP trace) lives on the staff page and
only appears in the chat when staff switch on the "matching details" view.

Every function here returns an HTML string; all KB and user text is escaped.
"""

from __future__ import annotations

import base64
from datetime import datetime
from html import escape
from typing import Any
from zoneinfo import ZoneInfo

from src.ui_components import meta

#: Short, friendly description of each topic for the welcome cards.
TOPIC_BLURBS: dict[str, str] = {
    "Admissions": "Eligibility, entrance exams, fees, refunds",
    "Academics": "Attendance, CGPA, credits, electives",
    "Placements": "Recruiters, eligibility, internships",
    "Scholarships": "Merit aid, NSP, renewals, deadlines",
    "Examinations": "Hall tickets, results, revaluation",
    "Campus Facilities": "Hostel, library, mess, health, Wi-Fi",
}

HELPDESK_CONTACT = "Student Helpdesk, Administrative Block, Mon to Sat, 9 AM to 5 PM"

STUDENT_CSS = """
<style>
/* ---------- page ---------- */
.stApp {background: #FBF8F3;}
.block-container {padding-top: 4.2rem; padding-bottom: 2rem; max-width: 820px;}
[data-testid="stSidebarCollapsedControl"], [data-testid="stSidebar"] {display: none;}
.serif {font-family: "Fraunces", Georgia, serif;}

/* ---------- brand bar ---------- */
.brand {display:flex; align-items:center; gap:12px; padding:6px 0 18px; border-bottom:1px solid #EEE6DA; margin-bottom:22px;}
.brand .mark {width:44px; height:44px; border-radius:14px; background:#1F3A8A; display:grid; place-items:center;
  box-shadow: inset 0 -3px 0 rgba(0,0,0,.18);}
.brand .mark img {width:26px; height:26px;}
.brand .name {font-family:"Fraunces", Georgia, serif; font-size:1.35rem; font-weight:650; color:#1D2433; line-height:1.1;}
.brand .sub {font-size:.82rem; color:#7A6F60;}
.brand .status {margin-left:auto; font-size:.8rem; color:#3F6B47; background:#E8F3EA; padding:5px 11px;
  border-radius:999px; display:flex; align-items:center; gap:6px;}
.brand .status i {width:7px; height:7px; border-radius:50%; background:#2E9B4E; display:inline-block;
  box-shadow:0 0 0 3px rgba(46,155,78,.18);}

/* ---------- welcome ---------- */
.hello {margin: 8px 0 20px;}
.hello h1 {font-family:"Fraunces", Georgia, serif !important; font-weight:600; font-size:2.25rem; color:#1D2433;
  margin:0 0 8px; padding:0; line-height:1.15; letter-spacing:-.01em;}
.hello h1 em {font-style:normal; color:#C46A14;}
.hello p {font-size:1.05rem; color:#5E5648; margin:0; max-width:620px; line-height:1.55;}
.label {font-size:.78rem; font-weight:650; letter-spacing:.08em; text-transform:uppercase; color:#9A8D7A;
  margin: 22px 0 10px;}

/* topic cards are real buttons, styled through their container key */
div[class*="st-key-topic_"] button {
  height: 62px; width:100%; justify-content:flex-start; text-align:left;
  background:#FFFFFF; border:1px solid #ECE3D6; border-radius:16px; padding:14px 16px;
  box-shadow: 0 1px 2px rgba(60,40,10,.04); transition: all .15s ease;}
div[class*="st-key-topic_"] button:hover {border-color:#1F3A8A; box-shadow:0 6px 18px -8px rgba(31,58,138,.35);
  transform: translateY(-1px);}
div[class*="st-key-topic_"] button p {font-size:.98rem; font-weight:650; color:#1D2433; margin:0; line-height:1.35;}
div[class*="st-key-topic_on_"] button {border-color:#1F3A8A; background:#F1F4FC;}

/* ---------- chat bubbles ---------- */
.row {display:flex; gap:10px; margin: 14px 0 6px;}
.row.me {justify-content:flex-end;}
.avatar {flex:0 0 34px; width:34px; height:34px; border-radius:11px; background:#1F3A8A; display:grid; place-items:center;}
.avatar img {width:19px; height:19px;}
.bubble {max-width: 86%; padding: 13px 16px; border-radius: 18px; font-size:1rem; line-height:1.6; color:#1D2433;}
.me .bubble {background:#1F3A8A; color:#fff; border-bottom-right-radius:6px;}
.bot .bubble {background:#FFFFFF; border:1px solid #EFE7DB; border-top-left-radius:6px;
  box-shadow: 0 2px 8px -4px rgba(60,40,10,.12);}
.bubble .fixed {font-size:.84rem; color:#7A6F60; margin-bottom:6px;}
.bubble .fixed b {color:#1D2433; font-weight:600;}
.bubble .meta {display:flex; gap:8px; flex-wrap:wrap; margin-top:12px; padding-top:10px; border-top:1px dashed #EEE6DA;}
.chip {display:inline-flex; align-items:center; gap:6px; font-size:.78rem; font-weight:600; color:#4A4337;
  background:#F7F2EA; border-radius:999px; padding:3px 10px;}
.chip i {width:7px; height:7px; border-radius:50%; background:var(--c, #9A8D7A);}
.chip.score {background:#EEF2FB; color:#1F3A8A;}
.bubble .title {font-weight:650; margin-bottom:4px;}
.bubble .help {font-size:.86rem; color:#7A6F60; margin-top:8px;}

/* follow-up chips under a bot bubble line up with the bubble, not the avatar */
div[class*="st-key-follow_"], div[class*="st-key-fbk_"], div[class*="st-key-dev_"] {
  margin-left:44px; width:calc(100% - 44px) !important; max-width:calc(86% + 8px);}
div[class*="st-key-follow_"] [data-testid="stWidgetLabel"] p {font-size:.8rem; color:#9A8D7A;}
div[class*="st-key-follow_"] button {background:#fff; border:1px solid #E6DCCD; color:#1F3A8A; font-size:.86rem;}
div[class*="st-key-follow_"] button:hover {border-color:#1F3A8A; background:#F1F4FC;}
div[class*="st-key-sugg_"] button {background:#fff; border:1px solid #E6DCCD; color:#1F3A8A;}

/* chat input */
[data-testid="stChatInput"] {border-radius:16px; border:1px solid #E2D7C6; background:#fff;
  box-shadow: 0 8px 24px -14px rgba(60,40,10,.35);}
[data-testid="stBottomBlockContainer"] {background: linear-gradient(180deg, rgba(251,248,243,0) 0%, #FBF8F3 30%);}

.foot {text-align:center; font-size:.78rem; color:#A0937F; margin-top:28px;}

/* developer view (staff toggle) */
.dev {font-size:.82rem; color:#4A4337;}
.dev table {width:100%; border-collapse:collapse; margin-top:4px;}
.dev td {padding:3px 6px; border-bottom:1px solid #F1EADF;}
.dev td:last-child {text-align:right; font-variant-numeric: tabular-nums;}
.dev code {font-size:.78rem;}
</style>
"""

_CAP_SVG_SOURCE = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#F4B544" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M2 9.5 12 5l10 4.5-10 4.5L2 9.5Z"/>'
    '<path d="M6 11.5V16c0 1.2 2.7 2.5 6 2.5s6-1.3 6-2.5v-4.5"/><path d="M22 9.5V14"/></svg>'
)
# st.html sanitises inline <svg>, so the logo travels as a data-URI image.
_CAP_SVG = ('<img alt="" src="data:image/svg+xml;base64,'
            + base64.b64encode(_CAP_SVG_SOURCE.encode()).decode() + '">')


def brand_html() -> str:
    return (
        f'<div class="brand"><div class="mark">{_CAP_SVG}</div>'
        '<div><div class="name">Vidhya</div><div class="sub">Campus Helpdesk</div></div>'
        '<div class="status"><i></i>Online, replies instantly</div></div>'
    )


def greeting(now: datetime | None = None) -> str:
    hour = (now or datetime.now(ZoneInfo("Asia/Kolkata"))).hour
    if hour < 12:
        return "Good morning"
    if hour < 17:
        return "Good afternoon"
    return "Good evening"


def welcome_html(now: datetime | None = None) -> str:
    return (
        f'<div class="hello"><h1>{greeting(now)}! <em>How can I help?</em></h1>'
        "<p>I'm Vidhya, the campus helpdesk. Ask me anything about admissions, classes, exams, "
        "placements, scholarships or life on campus, in your own words. Typos are fine.</p></div>"
    )


def label_html(text: str) -> str:
    return f'<div class="label">{escape(text)}</div>'


def user_bubble_html(text: str) -> str:
    return f'<div class="row me"><div class="bubble">{escape(text)}</div></div>'


def _bot_row(inner: str) -> str:
    return f'<div class="row bot"><div class="avatar">{_CAP_SVG}</div><div class="bubble">{inner}</div></div>'


def _spelling_note(result: dict[str, Any]) -> str:
    trace = result["preprocessing_trace"]
    if not trace.get("spell_corrections_applied"):
        return ""
    return f'<div class="fixed">Showing results for <b>{escape(trace["corrected_text"])}</b></div>'


def answer_bubble_html(result: dict[str, Any]) -> str:
    """The answer, plus the two facts the brief asks the UI to show: category and match score."""
    m = meta(result["category"])
    chips = (
        f'<span class="chip" style="--c:{m["color"]}"><i></i>{escape(result["category"])}</span>'
        f'<span class="chip score" title="How closely your question matched the handbook entry '
        f'(answers need at least {result["threshold"]:.2f})">Match score {result["confidence_score"]:.2f}</span>'
    )
    return _bot_row(
        f'{_spelling_note(result)}<div>{escape(result["answer"])}</div><div class="meta">{chips}</div>'
    )


def fallback_bubble_html(result: dict[str, Any]) -> str:
    """Polite refusal. Off-topic questions and unclear ones get different wording."""
    title = "Sorry, I can't answer that one."
    body = ("I am unable to answer this question. Please ask a question related to college services, such as "
            "admissions, academics, placements, scholarships, examinations or campus facilities.")
    if result["suggestions"]:
        body += " If you meant one of the related topics below, tap it."
    chips = (f'<span class="chip" style="--c:#C2410C"><i></i>No match in the handbook</span>'
             f'<span class="chip score">Match score {result["confidence_score"]:.2f}</span>')
    return _bot_row(
        f'{_spelling_note(result)}<div class="title">{title}</div><div>{body}</div>'
        f'<div class="help">Need a person? {escape(HELPDESK_CONTACT)}.</div>'
        f'<div class="meta">{chips}</div>'
    )


def dev_details_html(result: dict[str, Any]) -> str:
    """Compact score breakdown for the staff "matching details" view."""
    rows = "".join(
        f'<tr><td>{escape(mt["question"])} <code>{escape(mt["id"])}</code></td>'
        f'<td>{mt["semantic_score"]:.2f} / {mt["tfidf_score"]:.2f} → <b>{mt["hybrid_score"]:.3f}</b></td></tr>'
        for mt in result["top_3_matches"]
    )
    trace = result["preprocessing_trace"]
    fixes = ", ".join(f'{c["original"]}→{c["corrected"]}' for c in trace["spell_corrections_applied"]) or "none"
    status = "answered" if result["is_answered"] else f"fallback ({escape(result['fallback_reason'])})"
    return (
        f'<div class="dev"><b>Decision:</b> {status}{" · ambiguous" if result["is_ambiguous"] else ""} · '
        f'threshold {result["threshold"]:.2f} · α {result["alpha"]:.2f} · {result["latency_ms"]:.0f} ms<br>'
        f'<b>Spelling fixes:</b> {escape(fixes)} · <b>Lemmas:</b> {escape(" ".join(trace["lemmatized_tokens"]))}'
        f'<table><tr><td><b>Top 3 matches</b></td><td><b>semantic / TF-IDF → hybrid</b></td></tr>{rows}</table></div>'
    )


def footer_html(n_entries: int) -> str:
    return (f'<div class="foot">Answers come from the college handbook ({n_entries} topics, updated December 2026). '
            f'For anything else: {escape(HELPDESK_CONTACT)}.</div>')
