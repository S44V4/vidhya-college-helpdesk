"""Pytest suite for the VIDHYA College Helpdesk Assistant.

Two kinds of tests live here:

* Fast, deterministic unit tests that use a tiny bag-of-words encoder, so the
  decision logic (thresholds, ambiguity, hot reload) is tested without
  downloading anything.
* Integration tests that load the real ``all-MiniLM-L6-v2`` model and check
  ranking quality on paraphrases, typos and out-of-scope queries. They are
  skipped automatically if the model cannot be loaded (e.g. offline CI).

Run with ``pytest`` from the project root.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402
from src.evaluator import compute_metrics, is_correct, load_test_queries, recommend_threshold  # noqa: E402
from src.kb_manager import KnowledgeBaseError, KnowledgeBaseManager, validate_entries  # noqa: E402
from src.preprocessor import TextPreprocessor  # noqa: E402
from src.retriever import HybridRetriever, RetrievalResult, load_encoder  # noqa: E402

KB_SOURCE = PROJECT_ROOT / "data" / "knowledge_base.json"


# ---------------------------------------------------------------------- #
# Fixtures and helpers
# ---------------------------------------------------------------------- #
class HashingEncoder:
    """Deterministic bag-of-words encoder used for fast unit tests."""

    name = "test-hashing-encoder"
    dim = 512

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in TextPreprocessor.tokenize(TextPreprocessor.normalize(text)):
                bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
                vectors[row, bucket] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


@pytest.fixture()
def kb_path(tmp_path: Path) -> Path:
    """A private copy of the knowledge base so tests can write to it."""
    target = tmp_path / "knowledge_base.json"
    shutil.copy(KB_SOURCE, target)
    return target


@pytest.fixture()
def kb(kb_path: Path) -> KnowledgeBaseManager:
    return KnowledgeBaseManager(kb_path)


@pytest.fixture()
def fast_retriever(kb: KnowledgeBaseManager, tmp_path: Path, monkeypatch) -> HybridRetriever:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    return HybridRetriever(kb, encoder=HashingEncoder())


@pytest.fixture(scope="session")
def real_retriever(tmp_path_factory) -> HybridRetriever:
    """Retriever backed by the real MiniLM model (read-only KB copy)."""
    encoder = load_encoder()
    if not hasattr(encoder, "_model"):
        pytest.skip("all-MiniLM-L6-v2 could not be loaded (offline?)")
    path = tmp_path_factory.mktemp("kb") / "knowledge_base.json"
    shutil.copy(KB_SOURCE, path)
    return HybridRetriever(KnowledgeBaseManager(path), encoder=encoder)


@pytest.fixture(scope="session")
def preprocessor() -> TextPreprocessor:
    entries = json.loads(KB_SOURCE.read_text(encoding="utf-8"))
    texts = [t for e in entries for t in (e["question"], e["answer"], *e["alternate_phrasings"], *e["keywords"])]
    return TextPreprocessor(texts)


# ---------------------------------------------------------------------- #
# Knowledge base design
# ---------------------------------------------------------------------- #
class TestKnowledgeBase:
    def test_shipped_kb_has_60_valid_entries_10_per_category(self, kb: KnowledgeBaseManager) -> None:
        assert len(kb) == 60
        assert set(kb.category_counts().values()) == {10}
        assert validate_entries(kb.entries).is_valid

    def test_every_entry_has_rich_metadata(self, kb: KnowledgeBaseManager) -> None:
        for entry in kb.entries:
            assert len(entry["alternate_phrasings"]) >= 2, entry["id"]
            assert len(entry["keywords"]) >= 3, entry["id"]
            assert len(entry["answer"]) >= 80, entry["id"]

    def test_add_entry_persists_and_generates_id(self, kb: KnowledgeBaseManager, kb_path: Path) -> None:
        added = kb.add_entry({
            "category": "Academics",
            "question": "Is there a dress code for students?",
            "answer": "Students must wear formal attire on weekdays and the uniform on lab days.",
            "alternate_phrasings": "Do I need to wear a uniform? | What clothes are allowed in class?",
            "keywords": ["Dress Code", "uniform"],
        })
        assert added["id"] == "ACA-011"
        assert added["alternate_phrasings"] == ["Do I need to wear a uniform?", "What clothes are allowed in class?"]
        assert added["keywords"] == ["dress code", "uniform"]
        reloaded = KnowledgeBaseManager(kb_path)
        assert reloaded.get_by_id("ACA-011")["question"] == "Is there a dress code for students?"

    @pytest.mark.parametrize(
        "bad_entry, message",
        [
            ({"category": "Sports", "question": "What is this category?", "answer": "A long enough answer text."}, "unknown category"),
            ({"category": "Academics", "question": "", "answer": "A long enough answer text."}, "non-empty"),
            ({"category": "Academics", "question": "How is CGPA calculated?", "answer": "Duplicate question here."}, "duplicate question"),
            ({"id": "ACA-001", "category": "Academics", "question": "A brand new question?", "answer": "A long enough answer text."}, "Duplicate id"),
        ],
    )
    def test_invalid_entries_are_rejected_atomically(self, kb, kb_path, bad_entry, message) -> None:
        before = kb_path.read_text(encoding="utf-8")
        with pytest.raises(KnowledgeBaseError) as excinfo:
            kb.add_entry(bad_entry)
        assert any(message in e for e in excinfo.value.errors), excinfo.value.errors
        assert kb_path.read_text(encoding="utf-8") == before
        assert len(kb) == 60

    def test_csv_round_trip_and_bulk_import(self, kb: KnowledgeBaseManager, tmp_path: Path) -> None:
        exported = tmp_path / "kb.csv"
        kb.export_file(exported)
        rows = KnowledgeBaseManager.parse_csv(exported.read_text(encoding="utf-8"))
        assert len(rows) == 60 and rows[0]["alternate_phrasings"].count("|") >= 1

        new_csv = tmp_path / "new.csv"
        new_csv.write_text(
            "category,question,answer,alternate_phrasings,keywords\n"
            "Campus Facilities,Is there a stationery shop on campus?,Yes. A stationery and print shop is open 8 AM to 8 PM in the Shopping Complex.,Where can I buy notebooks?|Photocopy shop on campus,stationery|xerox\n"
            "Campus Facilities,Is there a post office on campus?,Yes. A branch post office in the Shopping Complex is open 9 AM to 5 PM on weekdays.,Can I send a courier from campus?,post office|courier\n",
            encoding="utf-8",
        )
        added = kb.import_file(new_csv)
        assert [e["id"] for e in added] == ["CMP-011", "CMP-012"]
        assert len(kb) == 62

    def test_json_import_rejects_missing_columns(self) -> None:
        with pytest.raises(KnowledgeBaseError):
            KnowledgeBaseManager.parse_csv("question,answer\nfoo,bar\n")
        with pytest.raises(KnowledgeBaseError):
            KnowledgeBaseManager.parse_json("{not json")

    def test_fingerprint_changes_when_kb_changes(self, kb: KnowledgeBaseManager) -> None:
        before = kb.fingerprint
        kb.add_entry({
            "category": "Placements",
            "question": "Is there an alumni mentoring programme?",
            "answer": "Yes. Final-year students are paired with alumni mentors through the CIR portal.",
        })
        assert kb.fingerprint != before


# ---------------------------------------------------------------------- #
# NLP preprocessing
# ---------------------------------------------------------------------- #
class TestPreprocessing:
    def test_normalization_preserves_domain_tokens(self) -> None:
        text = TextPreprocessor.normalize("Is Wi-Fi 24/7? I need 75% for the A+ grade in B.Tech!!")
        for token in ("wi-fi", "24/7", "75%", "a+", "b.tech"):
            assert token in text.split()
        assert "!" not in text and "?" not in text

    def test_unicode_and_whitespace_normalization(self) -> None:
        assert TextPreprocessor.normalize("  What’s   the CGPA rule ") == "what s the cgpa rule"

    def test_stopwords_removed_but_intent_words_kept(self, preprocessor: TextPreprocessor) -> None:
        trace = preprocessor.process("What is the minimum attendance and why is it not lower?")
        for kept in ("what", "minimum", "why", "not"):
            assert kept in trace.tokens
        for removed in ("is", "the", "and", "it"):
            assert removed not in trace.tokens
            assert removed in trace.removed_stopwords

    def test_spell_correction_fixes_domain_typos(self, preprocessor: TextPreprocessor) -> None:
        trace = preprocessor.process("wat is minimun atendnce requird for exms?")
        assert trace.corrected_text == "wat is minimum attendance required for exams"
        fixed = {c["original"]: c["corrected"] for c in trace.spell_corrections_applied}
        assert fixed == {"minimun": "minimum", "atendnce": "attendance", "requird": "required", "exms": "exams"}
        assert all(c["score"] >= config.SPELL_SIMILARITY_THRESHOLD for c in trace.spell_corrections_applied)

    def test_swapped_letters_are_corrected(self, preprocessor: TextPreprocessor) -> None:
        trace = preprocessor.process("wat is the hostle fee")
        assert trace.corrected_text == "wat is the hostel fee"

    def test_valid_and_short_words_are_left_alone(self, preprocessor: TextPreprocessor) -> None:
        trace = preprocessor.process("What is the weather in Tokyo for a cat?")
        assert trace.spell_corrections_applied == []

    def test_spell_correction_can_be_disabled(self, preprocessor: TextPreprocessor) -> None:
        trace = preprocessor.process("scholrship renewl", spell_correction=False)
        assert trace.corrected_text == "scholrship renewl"
        assert trace.spell_corrections_applied == []

    def test_lemmatization_and_full_trace(self, preprocessor: TextPreprocessor) -> None:
        trace = preprocessor.process("Which companies visited for placements?").to_dict()
        assert set(trace) >= {"original_text", "normalized_text", "corrected_text",
                              "spell_corrections_applied", "tokens", "lemmatized_text"}
        assert "company" in trace["lemmatized_text"].split()
        assert "placement" in trace["lemmatized_text"].split()

    def test_empty_input_is_safe(self, preprocessor: TextPreprocessor) -> None:
        trace = preprocessor.process("?!  ")
        assert trace.normalized_text == "" and trace.tokens == []


# ---------------------------------------------------------------------- #
# Retrieval logic (fast, deterministic encoder)
# ---------------------------------------------------------------------- #
class TestRetrievalLogic:
    def test_exact_question_ranks_first_with_full_result_object(self, fast_retriever: HybridRetriever) -> None:
        result = fast_retriever.retrieve("How do I download my hall ticket?")
        assert isinstance(result, RetrievalResult)
        assert result.is_answered and result.matched_question_id == "EXM-002"
        assert result.category == "Examinations"
        assert len(result.top_3_matches) == 3
        assert {"id", "question", "category", "hybrid_score", "semantic_score", "tfidf_score"} <= set(result.top_3_matches[0])
        expected = fast_retriever.alpha * result.semantic_score + (1 - fast_retriever.alpha) * result.tfidf_score
        assert result.confidence_score == pytest.approx(expected, abs=1e-3)
        assert result.preprocessing_trace["original_text"] == "How do I download my hall ticket?"

    def test_scores_are_sorted_and_bounded(self, fast_retriever: HybridRetriever) -> None:
        result = fast_retriever.retrieve("scholarship renewal criteria")
        scores = [m["hybrid_score"] for m in result.top_3_matches]
        assert scores == sorted(scores, reverse=True)
        assert all(0.0 <= s <= 1.0 for s in scores)

    def test_threshold_controls_fallback(self, fast_retriever: HybridRetriever) -> None:
        query = "How is CGPA calculated?"
        assert fast_retriever.retrieve(query, threshold=0.2).is_answered
        rejected = fast_retriever.retrieve(query, threshold=0.999)
        assert not rejected.is_answered
        assert rejected.fallback_reason and rejected.matched_question_id == ""

    def test_alpha_extremes_select_single_signal(self, fast_retriever: HybridRetriever) -> None:
        semantic_only = fast_retriever.retrieve("library timings", alpha=1.0)
        lexical_only = fast_retriever.retrieve("library timings", alpha=0.0)
        assert semantic_only.confidence_score == pytest.approx(semantic_only.semantic_score, abs=1e-4)
        assert lexical_only.confidence_score == pytest.approx(lexical_only.tfidf_score, abs=1e-4)

    def test_ambiguity_flag_uses_cross_category_margin(self, fast_retriever: HybridRetriever) -> None:
        scores = fast_retriever.score("fee refund")
        flagged = fast_retriever.decide(scores, threshold=0.0, ambiguity_margin=1.0)
        assert flagged.is_answered and flagged.is_ambiguous and len(flagged.suggestions) == 3
        clear = fast_retriever.decide(scores, threshold=0.0, ambiguity_margin=0.0)
        assert not clear.is_ambiguous

    def test_new_entry_is_retrievable_without_restart(self, fast_retriever: HybridRetriever, kb: KnowledgeBaseManager) -> None:
        kb.add_entry({
            "category": "Campus Facilities",
            "question": "Is there a robotics club on campus?",
            "answer": "Yes. The Robotics Club meets every Friday at 5 PM in the Innovation Lab.",
            "keywords": ["robotics club", "innovation lab"],
        })
        result = fast_retriever.retrieve("robotics club on campus", threshold=0.2)
        assert result.matched_question_id == "CMP-011"

    def test_file_edits_are_hot_reloaded(self, fast_retriever: HybridRetriever, kb_path: Path) -> None:
        import os
        import time

        data = json.loads(kb_path.read_text(encoding="utf-8"))
        data.append({
            "id": "SCH-011", "category": "Scholarships",
            "question": "Is there a scholarship for women in engineering?",
            "alternate_phrasings": ["Girls engineering scholarship"],
            "answer": "Yes. The Women in Engineering award gives a 30% tuition waiver to the top 50 women rankers.",
            "keywords": ["women", "girls", "scholarship"], "last_updated": "2026-12-15",
        })
        kb_path.write_text(json.dumps(data), encoding="utf-8")
        future = time.time() + 5
        os.utime(kb_path, (future, future))
        assert fast_retriever.refresh_if_needed()
        assert len(fast_retriever.entries) == 61

    def test_embedding_cache_is_written_and_reused(self, fast_retriever: HybridRetriever) -> None:
        cache_files = list(config.CACHE_DIR.glob("kb_embeddings_*.npy"))
        assert len(cache_files) == 1
        fast_retriever.rebuild_index()
        assert list(config.CACHE_DIR.glob("kb_embeddings_*.npy")) == cache_files

    def test_empty_query_raises(self, fast_retriever: HybridRetriever) -> None:
        with pytest.raises(ValueError):
            fast_retriever.retrieve("   ")


# ---------------------------------------------------------------------- #
# Retrieval quality with the real model
# ---------------------------------------------------------------------- #
class TestRealModel:
    @pytest.mark.parametrize(
        "query, expected_id",
        [
            ("What is the minimum attendance requirement?", "ACA-002"),
            ("Which firms come to hire final-year students?", "PLC-001"),
            ("Somebody caught me with a phone during a test. What punishment do I face?", "EXM-005"),
            ("Where can I lift weights or swim inside the university?", "CMP-005"),
            ("scholrship renewl cgpa critria", "SCH-002"),
            ("libary timngs on sundy", "CMP-001"),
        ],
    )
    def test_paraphrase_and_typo_ranking(self, real_retriever: HybridRetriever, query: str, expected_id: str) -> None:
        result = real_retriever.retrieve(query)
        assert result.is_answered
        assert result.matched_question_id == expected_id

    @pytest.mark.parametrize(
        "query",
        [
            "Can you book a flight ticket for me?",
            "Write a Python binary search script",
            "What is the weather in Tokyo?",
            "How do I bake a chocolate cake?",
        ],
    )
    def test_out_of_scope_queries_fall_back(self, real_retriever: HybridRetriever, query: str) -> None:
        result = real_retriever.retrieve(query)
        assert not result.is_answered
        assert result.category in {"Out of Scope", "Low Confidence"}
        assert result.fallback_reason

    def test_spell_correction_raises_confidence(self, real_retriever: HybridRetriever) -> None:
        query = "wat is minimun atendnce requird for exms?"
        on = real_retriever.retrieve(query, spell_correction=True)
        off = real_retriever.retrieve(query, spell_correction=False)
        assert on.confidence_score > off.confidence_score
        assert on.matched_question_id == "ACA-002"


# ---------------------------------------------------------------------- #
# Evaluation metrics
# ---------------------------------------------------------------------- #
class TestEvaluator:
    def test_test_set_has_36_queries_in_5_buckets(self) -> None:
        queries = load_test_queries()
        counts: dict[str, int] = {}
        for q in queries:
            counts[q["type"]] = counts.get(q["type"], 0) + 1
        assert counts == {"direct": 8, "paraphrase": 10, "typo": 6, "ambiguous": 4, "out_of_scope": 8}
        kb_ids = {e["id"] for e in json.loads(KB_SOURCE.read_text(encoding="utf-8"))}
        assert all(set(q["expected_ids"]) <= kb_ids for q in queries)

    def test_correctness_rules(self) -> None:
        def result(answered: bool, ambiguous: bool, top: list[str]) -> dict:
            return {"is_answered": answered, "is_ambiguous": ambiguous,
                    "matched_question_id": top[0] if answered else "",
                    "top_3_matches": [{"id": i} for i in top]}

        oos = {"type": "out_of_scope", "should_answer": False, "expected_ids": []}
        assert is_correct(oos, result(False, False, ["A", "B", "C"]))
        assert not is_correct(oos, result(True, False, ["A", "B", "C"]))
        amb = {"type": "ambiguous", "should_answer": True, "expected_ids": ["C"]}
        assert is_correct(amb, result(True, True, ["A", "B", "C"]))
        para = {"type": "paraphrase", "should_answer": True, "expected_ids": ["C"]}
        assert not is_correct(para, result(True, True, ["A", "B", "C"]))

    def test_metrics_math(self) -> None:
        queries = [
            {"type": "direct", "should_answer": True, "expected_ids": ["A"]},
            {"type": "paraphrase", "should_answer": True, "expected_ids": ["B"]},
            {"type": "out_of_scope", "should_answer": False, "expected_ids": []},
            {"type": "out_of_scope", "should_answer": False, "expected_ids": []},
        ]
        results = [
            {"is_answered": True, "is_ambiguous": False, "matched_question_id": "A", "top_3_matches": [{"id": "A"}, {"id": "B"}, {"id": "C"}]},
            {"is_answered": False, "is_ambiguous": False, "matched_question_id": "", "top_3_matches": [{"id": "C"}, {"id": "B"}, {"id": "A"}]},
            {"is_answered": False, "is_ambiguous": False, "matched_question_id": "", "top_3_matches": [{"id": "A"}, {"id": "B"}, {"id": "C"}]},
            {"is_answered": True, "is_ambiguous": False, "matched_question_id": "A", "top_3_matches": [{"id": "A"}, {"id": "B"}, {"id": "C"}]},
        ]
        m = compute_metrics(queries, results)
        assert m["overall_accuracy"] == 0.5
        assert m["in_scope_top1_accuracy"] == 0.5
        assert m["in_scope_recall_at_3"] == 1.0
        assert m["in_scope_mrr_at_3"] == pytest.approx(0.75)
        oos = m["out_of_scope_rejection"]
        assert (oos["tp"], oos["fp"], oos["fn"]) == (1, 1, 1)
        assert oos["f1"] == pytest.approx(0.5)

    def test_threshold_recommendation_prefers_zero_false_accepts(self) -> None:
        sweep = [
            {"threshold": 0.35, "overall_accuracy": 0.92, "oos_f1": 0.88, "false_accepts": 1},
            {"threshold": 0.40, "overall_accuracy": 0.89, "oos_f1": 0.84, "false_accepts": 0},
            {"threshold": 0.45, "overall_accuracy": 0.83, "oos_f1": 0.76, "false_accepts": 0},
        ]
        assert recommend_threshold(sweep)["threshold"] == 0.40
