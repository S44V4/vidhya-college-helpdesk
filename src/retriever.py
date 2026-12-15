"""Hybrid retrieval engine: dense sentence embeddings + sparse TF-IDF.

For a query ``q`` and knowledge base entry ``d``::

    sim_semantic(q, d) = max over phrasings p of d of cos(E(q), E(p))
    sim_tfidf(q, d)    = cos(TFIDF(q), TFIDF(d))
    score(q, d)        = alpha * sim_semantic + (1 - alpha) * sim_tfidf

where ``E`` is ``all-MiniLM-L6-v2`` (mean-pooled, L2-normalised) and the
phrasings of ``d`` are its canonical question plus every alternate phrasing.
Taking the *max* over phrasings (instead of averaging them into one vector)
means a query only has to resemble one way of asking the question.

Decision rules (all thresholds live in :mod:`src.config`):

* ``top_score < confidence_threshold``   -> fallback (out of scope / low confidence)
* best competing entry from a different category within ``ambiguity_margin``
  of the top score                      -> answer, but flag as ambiguous
* otherwise                             -> confident answer
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src import config
from src.kb_manager import KnowledgeBaseManager
from src.preprocessor import TextPreprocessor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------- #
# Result object
# ---------------------------------------------------------------------- #
@dataclass
class RetrievalResult:
    """Everything the UI and the evaluator need to know about one query."""

    is_answered: bool
    is_ambiguous: bool
    answer: str
    category: str
    confidence_score: float
    semantic_score: float
    tfidf_score: float
    matched_question_id: str
    matched_question: str
    top_3_matches: list[dict[str, Any]] = field(default_factory=list)
    preprocessing_trace: dict[str, Any] = field(default_factory=dict)
    fallback_reason: str = ""
    suggestions: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    threshold: float = config.CONFIDENCE_THRESHOLD
    alpha: float = config.HYBRID_ALPHA

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return asdict(self)


# ---------------------------------------------------------------------- #
# Embedding backends
# ---------------------------------------------------------------------- #
class Encoder(Protocol):
    """Anything that turns texts into L2-normalised vectors."""

    name: str

    def encode(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - protocol
        ...


class SentenceTransformerEncoder:
    """Wrapper around ``sentence_transformers.SentenceTransformer``."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL_NAME) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            batch_size=config.EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class LexicalFallbackEncoder:
    """Offline fallback used only if the transformer model cannot be loaded.

    Character n-gram TF-IDF reduced with truncated SVD (latent semantic
    analysis). It is much weaker than MiniLM but keeps the app usable on a
    machine that has never downloaded the model. The UI shows a warning when
    this backend is active.
    """

    def __init__(self) -> None:
        self.name = "fallback: char-ngram LSA (MiniLM unavailable)"
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._svd = None
        self._fitted = False

    def fit(self, texts: list[str]) -> None:
        from sklearn.decomposition import TruncatedSVD

        matrix = self._vectorizer.fit_transform(texts)
        components = max(2, min(128, matrix.shape[0] - 1, matrix.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=components, random_state=42).fit(matrix)
        self._fitted = True

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(texts)
        reduced = self._svd.transform(self._vectorizer.transform(texts))
        norms = np.linalg.norm(reduced, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (reduced / norms).astype(np.float32)


def load_encoder(model_name: str = config.EMBEDDING_MODEL_NAME) -> Encoder:
    """Load the transformer encoder, or the lexical fallback if that fails."""
    try:
        return SentenceTransformerEncoder(model_name)
    except Exception as exc:  # network errors, missing files, etc.
        logger.warning("Could not load '%s' (%s). Using lexical fallback encoder.", model_name, exc)
        return LexicalFallbackEncoder()


# ---------------------------------------------------------------------- #
# Hybrid retriever
# ---------------------------------------------------------------------- #
class HybridRetriever:
    """Rank knowledge base entries for a query and decide whether to answer.

    Args:
        kb: Knowledge base manager. The index is rebuilt automatically when
            its fingerprint changes (new entries, file edited on disk).
        encoder: Embedding backend; loaded lazily from config when None.
        alpha: Default semantic weight in the hybrid score.
        confidence_threshold: Default minimum score to answer.
        ambiguity_margin: Default margin for the ambiguity flag.
        spell_correction: Default for the preprocessing typo correction.
    """

    def __init__(
        self,
        kb: KnowledgeBaseManager,
        encoder: Encoder | None = None,
        *,
        alpha: float = config.HYBRID_ALPHA,
        confidence_threshold: float = config.CONFIDENCE_THRESHOLD,
        ambiguity_margin: float = config.AMBIGUITY_MARGIN,
        spell_correction: bool = True,
    ) -> None:
        self.kb = kb
        self.encoder: Encoder = encoder if encoder is not None else load_encoder()
        self.alpha = alpha
        self.confidence_threshold = confidence_threshold
        self.ambiguity_margin = ambiguity_margin
        self.spell_correction = spell_correction
        self.preprocessor = TextPreprocessor()
        self._lock = threading.RLock()
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._fingerprint: str | None = None
        self.index_build_seconds: float = 0.0
        self.rebuild_index()

    # ------------------------------------------------------------------ #
    @property
    def uses_transformer(self) -> bool:
        """False when running on the offline fallback encoder."""
        return isinstance(self.encoder, SentenceTransformerEncoder)

    def _embedding_cache_path(self, texts: list[str]):
        digest = hashlib.sha256(("\n".join([self.encoder.name, *texts])).encode("utf-8")).hexdigest()
        return config.CACHE_DIR / f"kb_embeddings_{digest[:16]}.npy"

    def _encode_kb_phrasings(self, texts: list[str]) -> np.ndarray:
        """Encode KB phrasings, using the on-disk cache when possible."""
        if isinstance(self.encoder, LexicalFallbackEncoder):
            self.encoder.fit(texts)
            return self.encoder.encode(texts)
        cache_path = self._embedding_cache_path(texts)
        if cache_path.exists():
            try:
                cached = np.load(cache_path)
                if cached.shape[0] == len(texts):
                    return cached
            except (OSError, ValueError):
                logger.warning("Ignoring unreadable embedding cache %s", cache_path)
        vectors = self.encoder.encode(texts)
        try:
            config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, vectors)
        except OSError as exc:  # read-only filesystem is fine, just slower
            logger.warning("Could not write embedding cache: %s", exc)
        return vectors

    def rebuild_index(self) -> None:
        """Rebuild the spelling vocabulary, embeddings and TF-IDF matrix."""
        with self._lock:
            start = time.perf_counter()
            entries = self.kb.entries
            self.entries = entries
            self.ids = [e["id"] for e in entries]
            self.categories = np.array([e["category"] for e in entries])

            vocab_texts = [
                t for e in entries
                for t in (e["question"], e["answer"], *e["alternate_phrasings"], *e["keywords"])
            ]
            self.preprocessor.build_vocabulary(vocab_texts)

            # Dense index: one row per phrasing, mapped back to its entry.
            phrasings: list[str] = []
            owners: list[int] = []
            for index, entry in enumerate(entries):
                for text in (entry["question"], *entry["alternate_phrasings"]):
                    phrasings.append(text)
                    owners.append(index)
            self._phrasing_owner = np.array(owners, dtype=np.int64)
            self._phrasing_vectors = self._encode_kb_phrasings(phrasings)
            self._query_cache.clear()

            # Sparse index: one document per entry.
            documents = [
                self.preprocessor.clean_for_index(
                    " ".join([e["question"], *e["alternate_phrasings"], *e["keywords"]])
                )
                for e in entries
            ]
            self._tfidf = TfidfVectorizer(
                ngram_range=config.TFIDF_NGRAM_RANGE,
                sublinear_tf=config.TFIDF_SUBLINEAR_TF,
                token_pattern=r"[^\s]+",
            )
            self._tfidf_matrix = self._tfidf.fit_transform(documents)
            self._fingerprint = self.kb.fingerprint
            self.index_build_seconds = time.perf_counter() - start
            logger.info(
                "Index built: %d entries, %d phrasings, %.2fs (%s)",
                len(entries), len(phrasings), self.index_build_seconds, self.encoder.name,
            )

    def refresh_if_needed(self) -> bool:
        """Hot-reload the KB from disk and rebuild the index if anything changed."""
        with self._lock:
            self.kb.reload_if_changed()
            if self.kb.fingerprint != self._fingerprint:
                self.rebuild_index()
                return True
            return False

    # ------------------------------------------------------------------ #
    def _embed_query(self, text: str) -> np.ndarray:
        cached = self._query_cache.get(text)
        if cached is not None:
            self._query_cache.move_to_end(text)
            return cached
        vector = self.encoder.encode([text])[0]
        self._query_cache[text] = vector
        if len(self._query_cache) > config.QUERY_CACHE_SIZE:
            self._query_cache.popitem(last=False)
        return vector

    def score(self, query: str, *, spell_correction: bool | None = None) -> dict[str, Any]:
        """Compute raw per-entry similarity scores for a query.

        Returned arrays are aligned with ``self.entries``. The evaluator uses
        this to sweep thresholds and weights without re-encoding.
        """
        self.refresh_if_needed()
        use_spelling = self.spell_correction if spell_correction is None else spell_correction
        trace = self.preprocessor.process(query, spell_correction=use_spelling)
        semantic_input = trace.corrected_text or trace.normalized_text or query
        with self._lock:
            query_vector = self._embed_query(semantic_input)
            phrase_sims = self._phrasing_vectors @ query_vector
            semantic = np.full(len(self.entries), -1.0, dtype=np.float32)
            np.maximum.at(semantic, self._phrasing_owner, phrase_sims)
            semantic = np.clip(semantic, 0.0, 1.0)
            if trace.lemmatized_text:
                query_tfidf = self._tfidf.transform([trace.lemmatized_text])
                lexical = linear_kernel(query_tfidf, self._tfidf_matrix).ravel()
            else:
                lexical = np.zeros(len(self.entries))
        return {
            "semantic": semantic.astype(float),
            "tfidf": np.clip(lexical, 0.0, 1.0).astype(float),
            "trace": trace.to_dict(),
        }

    def decide(
        self,
        scores: dict[str, Any],
        *,
        alpha: float | None = None,
        threshold: float | None = None,
        ambiguity_margin: float | None = None,
    ) -> RetrievalResult:
        """Turn raw scores into a final answer / ambiguity / fallback decision."""
        alpha = self.alpha if alpha is None else float(alpha)
        threshold = self.confidence_threshold if threshold is None else float(threshold)
        margin = self.ambiguity_margin if ambiguity_margin is None else float(ambiguity_margin)
        semantic, lexical = scores["semantic"], scores["tfidf"]
        hybrid = alpha * semantic + (1.0 - alpha) * lexical

        order = np.argsort(-hybrid, kind="stable")
        top_matches = [
            {
                "id": self.ids[i],
                "question": self.entries[i]["question"],
                "category": self.entries[i]["category"],
                "hybrid_score": round(float(hybrid[i]), 4),
                "semantic_score": round(float(semantic[i]), 4),
                "tfidf_score": round(float(lexical[i]), 4),
            }
            for i in order[: config.TOP_K]
        ]
        best = int(order[0])
        top_score = float(hybrid[best])
        best_entry = self.entries[best]

        other_category = self.categories != self.categories[best]
        runner_up = float(hybrid[other_category].max()) if other_category.any() else 0.0

        if top_score < threshold:
            suggestions = [m for m in top_matches if m["hybrid_score"] > config.SUGGESTION_FLOOR]
            reason = (
                "Low confidence: the question looks related to campus topics but "
                "does not match any entry closely enough."
                if suggestions
                else "Out of scope: this question is outside what the college helpdesk covers."
            )
            return RetrievalResult(
                is_answered=False,
                is_ambiguous=False,
                answer=(
                    "Sorry, I can only help with college questions about admissions, "
                    "academics, placements, scholarships, examinations and campus "
                    "facilities, and I could not find a confident answer to this one. "
                    "Please rephrase, pick one of the related topics, or contact the "
                    "student helpdesk office."
                ),
                category="Out of Scope" if not suggestions else "Low Confidence",
                confidence_score=round(top_score, 4),
                semantic_score=round(float(semantic[best]), 4),
                tfidf_score=round(float(lexical[best]), 4),
                matched_question_id="",
                matched_question="",
                top_3_matches=top_matches,
                preprocessing_trace=scores["trace"],
                fallback_reason=reason,
                suggestions=suggestions,
                threshold=threshold,
                alpha=alpha,
            )

        is_ambiguous = (top_score - runner_up) < margin
        return RetrievalResult(
            is_answered=True,
            is_ambiguous=bool(is_ambiguous),
            answer=best_entry["answer"],
            category=best_entry["category"],
            confidence_score=round(top_score, 4),
            semantic_score=round(float(semantic[best]), 4),
            tfidf_score=round(float(lexical[best]), 4),
            matched_question_id=best_entry["id"],
            matched_question=best_entry["question"],
            top_3_matches=top_matches,
            preprocessing_trace=scores["trace"],
            suggestions=top_matches if is_ambiguous else [],
            threshold=threshold,
            alpha=alpha,
        )

    def retrieve(
        self,
        query: str,
        *,
        alpha: float | None = None,
        threshold: float | None = None,
        ambiguity_margin: float | None = None,
        spell_correction: bool | None = None,
    ) -> RetrievalResult:
        """Answer one query end to end (preprocess, score, decide).

        Args:
            query: Raw user text.
            alpha: Override the semantic weight for this call.
            threshold: Override the confidence threshold for this call.
            ambiguity_margin: Override the ambiguity margin for this call.
            spell_correction: Override spelling correction for this call.
        """
        start = time.perf_counter()
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string")
        scores = self.score(query, spell_correction=spell_correction)
        result = self.decide(
            scores, alpha=alpha, threshold=threshold, ambiguity_margin=ambiguity_margin
        )
        result.latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return result
