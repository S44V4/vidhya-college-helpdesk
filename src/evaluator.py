"""Automated evaluation and error analysis for the helpdesk retriever.

Run from the project root::

    python -m src.evaluator                    # default settings from config
    python -m src.evaluator --threshold 0.45   # try another threshold
    python -m src.evaluator --no-spell         # ablate spelling correction

Each labelled query in ``data/test_queries.json`` has a ``type`` (direct,
paraphrase, typo, ambiguous, out_of_scope) and a list of ``expected_ids``.
A prediction is **correct** when:

* direct / paraphrase / typo: the query is answered and the top-1 entry is
  one of ``expected_ids``;
* ambiguous: the query is answered with an expected entry, *or* it is flagged
  ambiguous and an expected entry is among the top 3 suggestions;
* out_of_scope: the query is rejected (fallback).

Raw similarity scores are computed once per query, so the threshold and
alpha sweeps re-use them and cost almost nothing.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src import config

logger = logging.getLogger(__name__)

QUERY_TYPES: tuple[str, ...] = ("direct", "paraphrase", "typo", "ambiguous", "out_of_scope")
ALPHA_SWEEP: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
BORDERLINE_BAND = 0.05


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #
def load_test_queries(path: str | Path = config.TEST_QUERIES_PATH) -> list[dict[str, Any]]:
    """Load and sanity-check the labelled test queries."""
    queries = json.loads(Path(path).read_text(encoding="utf-8"))
    for q in queries:
        for key in ("id", "type", "query", "expected_ids", "should_answer"):
            if key not in q:
                raise ValueError(f"Test query {q.get('id', '?')} is missing '{key}'")
        if q["type"] not in QUERY_TYPES:
            raise ValueError(f"Test query {q['id']} has unknown type {q['type']!r}")
    return queries


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def is_correct(query: dict[str, Any], result: dict[str, Any]) -> bool:
    """Apply the correctness rules described in the module docstring."""
    expected = set(query["expected_ids"])
    if not query["should_answer"]:
        return not result["is_answered"]
    top_ids = [m["id"] for m in result["top_3_matches"]]
    if result["is_answered"] and result["matched_question_id"] in expected:
        return True
    if query["type"] == "ambiguous" and result["is_ambiguous"]:
        return bool(expected.intersection(top_ids))
    return False


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(_safe_div(2 * precision * recall, precision + recall), 4),
        "tp": tp, "fp": fp, "fn": fn,
    }


def compute_metrics(queries: list[dict[str, Any]], results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate metrics for one set of predictions."""
    correct = [is_correct(q, r) for q, r in zip(queries, results)]
    in_scope = [(q, r) for q, r in zip(queries, results) if q["should_answer"]]

    top1 = recall3 = 0
    reciprocal_ranks: list[float] = []
    for q, r in in_scope:
        ids = [m["id"] for m in r["top_3_matches"]]
        expected = set(q["expected_ids"])
        top1 += ids[0] in expected
        recall3 += bool(expected.intersection(ids))
        rank = next((i + 1 for i, x in enumerate(ids) if x in expected), None)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)

    # Out-of-scope rejection: positive class = "rejected".
    tp = sum(1 for q, r in zip(queries, results) if not q["should_answer"] and not r["is_answered"])
    fp = sum(1 for q, r in zip(queries, results) if q["should_answer"] and not r["is_answered"])
    fn = sum(1 for q, r in zip(queries, results) if not q["should_answer"] and r["is_answered"])

    by_type: dict[str, dict[str, Any]] = {}
    for qtype in QUERY_TYPES:
        flags = [c for q, c in zip(queries, correct) if q["type"] == qtype]
        by_type[qtype] = {
            "n": len(flags),
            "correct": sum(flags),
            "accuracy": round(_safe_div(sum(flags), len(flags)), 4),
        }

    in_scope_correct = sum(c for q, c in zip(queries, correct) if q["should_answer"])
    return {
        "n_queries": len(queries),
        "n_in_scope": len(in_scope),
        "n_out_of_scope": len(queries) - len(in_scope),
        "overall_accuracy": round(_safe_div(sum(correct), len(queries)), 4),
        "in_scope_end_to_end_accuracy": round(_safe_div(in_scope_correct, len(in_scope)), 4),
        "in_scope_top1_accuracy": round(_safe_div(top1, len(in_scope)), 4),
        "in_scope_recall_at_3": round(_safe_div(recall3, len(in_scope)), 4),
        "in_scope_mrr_at_3": round(_safe_div(sum(reciprocal_ranks), len(in_scope)), 4),
        "out_of_scope_rejection": _prf(tp, fp, fn),
        "accuracy_by_type": by_type,
        "correct_flags": correct,
    }


# ---------------------------------------------------------------------- #
# Main evaluation
# ---------------------------------------------------------------------- #
def run_evaluation(
    retriever: Any,
    queries: list[dict[str, Any]] | None = None,
    *,
    threshold: float | None = None,
    alpha: float | None = None,
    spell_correction: bool | None = None,
) -> dict[str, Any]:
    """Evaluate the retriever on the labelled queries.

    Args:
        retriever: A :class:`src.retriever.HybridRetriever`.
        queries: Labelled queries; loaded from disk when None.
        threshold: Confidence threshold (defaults to the retriever's).
        alpha: Semantic weight (defaults to the retriever's).
        spell_correction: Spelling correction on/off (defaults to the retriever's).

    Returns:
        A JSON-serialisable summary with metrics, sweeps, per-query
        predictions and the error list.
    """
    queries = queries if queries is not None else load_test_queries()
    threshold = retriever.confidence_threshold if threshold is None else threshold
    alpha = retriever.alpha if alpha is None else alpha
    spelling = retriever.spell_correction if spell_correction is None else spell_correction

    raw_scores: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    for q in queries:
        start = time.perf_counter()
        scores = retriever.score(q["query"], spell_correction=spelling)
        result = retriever.decide(scores, alpha=alpha, threshold=threshold)
        latencies.append((time.perf_counter() - start) * 1000)
        result.latency_ms = round(latencies[-1], 2)
        raw_scores.append(scores)
        results.append(result.to_dict())

    metrics = compute_metrics(queries, results)
    correct_flags = metrics.pop("correct_flags")

    # Threshold sensitivity (re-uses the raw scores).
    threshold_sweep = []
    for t in config.THRESHOLD_SWEEP:
        swept = [retriever.decide(s, alpha=alpha, threshold=t).to_dict() for s in raw_scores]
        m = compute_metrics(queries, swept)
        threshold_sweep.append({
            "threshold": t,
            "overall_accuracy": m["overall_accuracy"],
            "in_scope_end_to_end_accuracy": m["in_scope_end_to_end_accuracy"],
            "oos_precision": m["out_of_scope_rejection"]["precision"],
            "oos_recall": m["out_of_scope_rejection"]["recall"],
            "oos_f1": m["out_of_scope_rejection"]["f1"],
            "false_accepts": m["out_of_scope_rejection"]["fn"],
            "false_rejects": m["out_of_scope_rejection"]["fp"],
        })
    best = recommend_threshold(threshold_sweep)

    # Alpha (fusion weight) sensitivity at the chosen threshold.
    alpha_sweep = []
    for a in ALPHA_SWEEP:
        swept = [retriever.decide(s, alpha=a, threshold=threshold).to_dict() for s in raw_scores]
        m = compute_metrics(queries, swept)
        alpha_sweep.append({
            "alpha": a,
            "overall_accuracy": m["overall_accuracy"],
            "in_scope_top1_accuracy": m["in_scope_top1_accuracy"],
            "in_scope_mrr_at_3": m["in_scope_mrr_at_3"],
            "oos_f1": m["out_of_scope_rejection"]["f1"],
        })

    # Spelling-correction ablation on the typo bucket.
    typo_queries = [q for q in queries if q["type"] == "typo"]
    ablation: dict[str, Any] = {}
    if typo_queries:
        for label, flag in (("with_spell_correction", True), ("without_spell_correction", False)):
            preds = [
                retriever.decide(
                    retriever.score(q["query"], spell_correction=flag), alpha=alpha, threshold=threshold
                ).to_dict()
                for q in typo_queries
            ]
            m = compute_metrics(typo_queries, preds)
            ablation[label] = {
                "accuracy": m["overall_accuracy"],
                "top1_accuracy": m["in_scope_top1_accuracy"],
                "mean_top_score": round(statistics.mean(p["confidence_score"] for p in preds), 4),
            }

    predictions = []
    for q, r, ok in zip(queries, results, correct_flags):
        predictions.append({
            "id": q["id"],
            "type": q["type"],
            "query": q["query"],
            "expected_ids": q["expected_ids"],
            "should_answer": q["should_answer"],
            "correct": bool(ok),
            "is_answered": r["is_answered"],
            "is_ambiguous": r["is_ambiguous"],
            "predicted_id": r["matched_question_id"] or None,
            "predicted_category": r["category"],
            "top_score": r["confidence_score"],
            "semantic_score": r["semantic_score"],
            "tfidf_score": r["tfidf_score"],
            "top_3": [m["id"] for m in r["top_3_matches"]],
            "top_3_scores": [m["hybrid_score"] for m in r["top_3_matches"]],
            "corrected_query": r["preprocessing_trace"]["corrected_text"],
            "spell_corrections": r["preprocessing_trace"]["spell_corrections_applied"],
            "latency_ms": r["latency_ms"],
        })

    errors = [p for p in predictions if not p["correct"]]
    borderline = [
        p for p in predictions
        if p["correct"] and (abs(p["top_score"] - threshold) < BORDERLINE_BAND or p["is_ambiguous"])
    ]
    for p in errors:
        p["diagnosis"] = diagnose(p, threshold)

    oos_scores = [p["top_score"] for p in predictions if not p["should_answer"]]
    in_scope_scores = [p["top_score"] for p in predictions if p["should_answer"]]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {
            "embedding_model": retriever.encoder.name,
            "uses_transformer": retriever.uses_transformer,
            "confidence_threshold": threshold,
            "alpha": alpha,
            "ambiguity_margin": retriever.ambiguity_margin,
            "spell_correction": spelling,
            "knowledge_base_entries": len(retriever.entries),
        },
        "metrics": metrics,
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 2),
            "median": round(statistics.median(latencies), 2),
            "p95": round(float(np.percentile(latencies, 95)), 2),
            "max": round(max(latencies), 2),
        },
        "score_distribution": {
            "in_scope_min_top_score": round(min(in_scope_scores), 4) if in_scope_scores else None,
            "in_scope_mean_top_score": round(statistics.mean(in_scope_scores), 4) if in_scope_scores else None,
            "out_of_scope_max_top_score": round(max(oos_scores), 4) if oos_scores else None,
            "out_of_scope_mean_top_score": round(statistics.mean(oos_scores), 4) if oos_scores else None,
        },
        "threshold_sweep": threshold_sweep,
        "best_threshold": best,
        "alpha_sweep": alpha_sweep,
        "spell_correction_ablation": ablation,
        "predictions": predictions,
        "errors": errors,
        "borderline": borderline,
    }


def recommend_threshold(sweep: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the threshold to recommend from a sensitivity sweep.

    Safety first: among thresholds with **zero false accepts** (no
    out-of-scope query ever gets a confident answer), choose the one with the
    highest overall accuracy, breaking ties towards the lower threshold
    (more in-scope coverage). If no threshold reaches zero false accepts,
    fall back to the best overall accuracy.
    """
    safe = [r for r in sweep if r["false_accepts"] == 0]
    pool = safe or sweep
    best = max(pool, key=lambda r: (r["overall_accuracy"], r["oos_f1"], -r["threshold"]))
    return {**best, "rule": "max accuracy with zero false accepts" if safe else "max accuracy"}


def diagnose(prediction: dict[str, Any], threshold: float) -> str:
    """One-line explanation of why a prediction was wrong."""
    if not prediction["should_answer"]:
        return (
            f"False accept: out-of-scope query scored {prediction['top_score']:.3f} "
            f">= threshold {threshold:.2f} against {prediction['predicted_id']}."
        )
    expected = set(prediction["expected_ids"])
    in_top3 = bool(expected.intersection(prediction["top_3"]))
    if not prediction["is_answered"]:
        if prediction["top_3"][0] in expected:
            return (
                f"False reject: correct entry ranked first but its score "
                f"{prediction['top_score']:.3f} is below the threshold {threshold:.2f}."
            )
        return (
            f"Rejected and mis-ranked: top score {prediction['top_score']:.3f} below threshold; "
            f"expected entry {'is' if in_top3 else 'is not'} in the top 3."
        )
    return (
        f"Wrong entry: answered with {prediction['predicted_id']} "
        f"({prediction['top_score']:.3f}); expected {', '.join(sorted(expected))} "
        f"{'was in the top 3' if in_top3 else 'was not in the top 3'}."
    )


# ---------------------------------------------------------------------- #
# Reporting
# ---------------------------------------------------------------------- #
def _table(headers: list[str], rows: list[list[Any]]) -> str:
    """Render a Markdown-compatible table without extra dependencies."""
    cells = [[str(h) for h in headers]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    lines = ["| " + " | ".join(c.ljust(w) for c, w in zip(cells[0], widths)) + " |",
             "| " + " | ".join("-" * w for w in widths) + " |"]
    lines += ["| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |" for row in cells[1:]]
    return "\n".join(lines)


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def format_report(summary: dict[str, Any]) -> str:
    """Human-readable console / Markdown report."""
    m = summary["metrics"]
    oos = m["out_of_scope_rejection"]
    s = summary["settings"]
    parts = [
        f"Model: {s['embedding_model']} | threshold={s['confidence_threshold']} | "
        f"alpha={s['alpha']} | margin={s['ambiguity_margin']} | spell_correction={s['spell_correction']} | "
        f"KB entries={s['knowledge_base_entries']}",
        "",
        "Headline metrics",
        _table(["Metric", "Value"], [
            ["Overall accuracy (36 queries)", _pct(m["overall_accuracy"])],
            ["In-scope end-to-end accuracy", _pct(m["in_scope_end_to_end_accuracy"])],
            ["In-scope top-1 retrieval accuracy", _pct(m["in_scope_top1_accuracy"])],
            ["In-scope Recall@3", _pct(m["in_scope_recall_at_3"])],
            ["In-scope MRR@3", f"{m['in_scope_mrr_at_3']:.3f}"],
            ["Out-of-scope rejection precision", _pct(oos["precision"])],
            ["Out-of-scope rejection recall", _pct(oos["recall"])],
            ["Out-of-scope rejection F1", f"{oos['f1']:.3f}"],
            ["Mean latency (ms/query)", summary["latency_ms"]["mean"]],
            ["p95 latency (ms/query)", summary["latency_ms"]["p95"]],
        ]),
        "",
        "Accuracy by query type",
        _table(["Type", "Correct", "Total", "Accuracy"], [
            [t, v["correct"], v["n"], _pct(v["accuracy"])] for t, v in m["accuracy_by_type"].items()
        ]),
        "",
        "Threshold sensitivity",
        _table(
            ["Threshold", "Overall acc", "In-scope acc", "OOS precision", "OOS recall", "OOS F1",
             "False accepts", "False rejects"],
            [[f"{r['threshold']:.2f}", _pct(r["overall_accuracy"]), _pct(r["in_scope_end_to_end_accuracy"]),
              _pct(r["oos_precision"]), _pct(r["oos_recall"]), f"{r['oos_f1']:.3f}",
              r["false_accepts"], r["false_rejects"]] for r in summary["threshold_sweep"]],
        ),
        f"Recommended threshold ({summary['best_threshold']['rule']}): "
        f"{summary['best_threshold']['threshold']:.2f} "
        f"(overall accuracy {_pct(summary['best_threshold']['overall_accuracy'])})",
        "",
        "Fusion weight (alpha) sensitivity at the chosen threshold",
        _table(["alpha", "Overall acc", "Top-1 acc", "MRR@3", "OOS F1"], [
            [r["alpha"], _pct(r["overall_accuracy"]), _pct(r["in_scope_top1_accuracy"]),
             f"{r['in_scope_mrr_at_3']:.3f}", f"{r['oos_f1']:.3f}"] for r in summary["alpha_sweep"]
        ]),
    ]
    if summary["spell_correction_ablation"]:
        ab = summary["spell_correction_ablation"]
        parts += ["", "Spelling correction ablation (typo queries)", _table(
            ["Setting", "Accuracy", "Top-1 acc", "Mean top score"],
            [[k, _pct(v["accuracy"]), _pct(v["top1_accuracy"]), v["mean_top_score"]] for k, v in ab.items()],
        )]
    return "\n".join(parts)


def format_error_analysis(summary: dict[str, Any]) -> str:
    """Markdown error analysis written to ``outputs/error_analysis.md``."""
    s = summary["settings"]
    lines = [
        "# Error Analysis",
        "",
        f"Generated {summary['generated_at']} by `python -m src.evaluator`.",
        "",
        f"Settings: model `{s['embedding_model']}`, threshold {s['confidence_threshold']}, "
        f"alpha {s['alpha']}, ambiguity margin {s['ambiguity_margin']}, "
        f"spelling correction {'on' if s['spell_correction'] else 'off'}.",
        "",
        "## Summary",
        "",
        format_report(summary),
        "",
        f"## Incorrect predictions ({len(summary['errors'])})",
        "",
    ]
    if not summary["errors"]:
        lines.append("None.")
    for p in summary["errors"]:
        lines += [
            f"### {p['id']} ({p['type']}): \"{p['query']}\"",
            "",
            f"- Expected: {', '.join(p['expected_ids']) or 'reject (out of scope)'}",
            f"- Predicted: {p['predicted_id'] or 'rejected'} "
            f"(answered={p['is_answered']}, ambiguous={p['is_ambiguous']})",
            f"- Top score {p['top_score']:.3f} (semantic {p['semantic_score']:.3f}, TF-IDF {p['tfidf_score']:.3f})",
            f"- Top 3: {', '.join(f'{i} ({sc:.3f})' for i, sc in zip(p['top_3'], p['top_3_scores']))}",
            f"- Cleaned query: `{p['corrected_query']}`",
            f"- Diagnosis: {p['diagnosis']}",
            "",
        ]
    lines += [f"## Borderline correct predictions ({len(summary['borderline'])})", "",
              f"Correct, but within {BORDERLINE_BAND} of the threshold or flagged as ambiguous.", ""]
    if not summary["borderline"]:
        lines.append("None.")
    else:
        lines.append(_table(
            ["Id", "Type", "Query", "Predicted", "Score", "Ambiguous"],
            [[p["id"], p["type"], p["query"], p["predicted_id"] or "rejected",
              f"{p['top_score']:.3f}", p["is_ambiguous"]] for p in summary["borderline"]],
        ))
    return "\n".join(lines) + "\n"


def write_reports(
    summary: dict[str, Any],
    summary_path: Path = config.EVALUATION_SUMMARY_PATH,
    error_path: Path = config.ERROR_ANALYSIS_PATH,
) -> tuple[Path, Path]:
    """Write the JSON summary and Markdown error analysis."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    error_path.write_text(format_error_analysis(summary), encoding="utf-8")
    return summary_path, error_path


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m src.evaluator``."""
    parser = argparse.ArgumentParser(prog="python -m src.evaluator", description=__doc__.split("\n")[0])
    parser.add_argument("--threshold", type=float, default=None, help="confidence threshold")
    parser.add_argument("--alpha", type=float, default=None, help="semantic weight in the hybrid score")
    parser.add_argument("--no-spell", action="store_true", help="disable spelling correction")
    parser.add_argument("--queries", default=str(config.TEST_QUERIES_PATH), help="labelled queries file")
    parser.add_argument("--no-write", action="store_true", help="print only, do not write outputs/")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    from src.kb_manager import KnowledgeBaseManager
    from src.retriever import HybridRetriever

    retriever = HybridRetriever(KnowledgeBaseManager())
    summary = run_evaluation(
        retriever,
        load_test_queries(args.queries),
        threshold=args.threshold,
        alpha=args.alpha,
        spell_correction=False if args.no_spell else None,
    )
    print(format_report(summary))
    print(f"\nIncorrect predictions: {len(summary['errors'])}")
    for p in summary["errors"]:
        print(f"  {p['id']} [{p['type']}] {p['query']!r}: {p['diagnosis']}")
    if not args.no_write:
        paths = write_reports(summary)
        print(f"\nWrote {paths[0].relative_to(config.PROJECT_ROOT)} and {paths[1].relative_to(config.PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
