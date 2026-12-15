"""NLP preprocessing pipeline for helpdesk queries and knowledge base text.

Pipeline (each step is a separate method so it can be tested and explained):

1. ``normalize``      Unicode NFKC, lower-casing, punctuation cleanup that keeps
                      domain tokens such as ``cgpa``, ``75%``, ``a+``,
                      ``wi-fi``, ``24/7`` and ``b.tech`` intact.
2. ``correct_spelling`` Vocabulary-guided typo correction with rapidfuzz.
                      The dictionary is built from the knowledge base itself
                      plus a list of common college terms, so corrections
                      always move *towards* words the system can match.
3. ``remove_stopwords`` NLTK English stopwords minus question words and
                      negations (``what``, ``how``, ``not``, ``minimum``...).
4. ``lemmatize``      WordNet lemmatization (noun, then verb).

``process`` runs everything and returns a :class:`PreprocessingTrace`, which the
UI and evaluation logs display so you can see exactly how a messy query was
cleaned.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Iterable

from rapidfuzz import fuzz, process
from rapidfuzz.distance import OSA

from src import config

logger = logging.getLogger(__name__)

#: A token is a run of letters/digits, optionally joined by ``-``, ``/`` or
#: ``.`` (wi-fi, 24/7, b.tech) and optionally ending in ``%`` or ``+`` (75%, a+).
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*[%+]?")

_QUOTE_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                            "–": "-", "—": "-", " ": " "})

#: Minimal stopword list used only if the NLTK corpus cannot be downloaded.
_FALLBACK_STOPWORDS = frozenset(
    """a an the is are was were be been being am do does did doing have has had
    having i me my we our you your he she it its they them their this that these
    those of in on at by for with about into to from up down out over under again
    further then once here there all any both each few more most other some such
    only own same so than too very s t just don should now and but if or because
    as until while will would could shall may might must""".split()
)


@dataclass
class PreprocessingTrace:
    """Step-by-step record of how one piece of text was processed."""

    original_text: str
    normalized_text: str
    corrected_text: str
    spell_corrections_applied: list[dict[str, object]] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)
    removed_stopwords: list[str] = field(default_factory=list)
    lemmatized_tokens: list[str] = field(default_factory=list)
    lemmatized_text: str = ""

    def to_dict(self) -> dict[str, object]:
        """Plain-dict form for JSON logs and the Streamlit UI."""
        return asdict(self)


# ---------------------------------------------------------------------- #
# NLTK resources (downloaded once, with graceful fallback)
# ---------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def ensure_nltk_data() -> dict[str, bool]:
    """Make sure the NLTK corpora we need are present.

    Downloads missing corpora quietly on first run. Never raises: if a
    download fails (e.g. no internet), the caller falls back to simpler
    behaviour and the returned map says which resources are available.
    """
    import nltk

    available: dict[str, bool] = {}
    for package, resource in config.NLTK_RESOURCES.items():
        try:
            nltk.data.find(resource)
            available[package] = True
        except LookupError:
            try:
                available[package] = bool(nltk.download(package, quiet=True))
                nltk.data.find(resource)
            except Exception as exc:  # pragma: no cover - network dependent
                logger.warning("NLTK resource '%s' unavailable: %s", package, exc)
                available[package] = False
    return available


@lru_cache(maxsize=1)
def _load_stopwords() -> frozenset[str]:
    if ensure_nltk_data().get("stopwords"):
        from nltk.corpus import stopwords

        words = frozenset(stopwords.words("english"))
    else:  # pragma: no cover - offline fallback
        words = _FALLBACK_STOPWORDS
    return frozenset(words - config.STOPWORD_EXCEPTIONS)


@lru_cache(maxsize=1)
def _load_english_words() -> frozenset[str]:
    """General English dictionary: valid words are never 'corrected'."""
    if ensure_nltk_data().get("words"):
        from nltk.corpus import words

        return frozenset(w.lower() for w in words.words())
    return frozenset()  # pragma: no cover - offline fallback


class _Lemmatizer:
    """Thin wrapper over WordNet with an identity fallback."""

    def __init__(self) -> None:
        self._impl = None
        if ensure_nltk_data().get("wordnet"):
            from nltk.stem import WordNetLemmatizer

            self._impl = WordNetLemmatizer()

    @lru_cache(maxsize=8192)
    def lemmatize(self, token: str) -> str:
        if self._impl is None or len(token) <= 3 or not token.isalpha():
            return token
        lemma = self._impl.lemmatize(token, pos="n")
        if lemma == token:
            lemma = self._impl.lemmatize(token, pos="v")
        return lemma


# ---------------------------------------------------------------------- #
# Preprocessor
# ---------------------------------------------------------------------- #
class TextPreprocessor:
    """Domain-aware text cleaning for the helpdesk.

    Args:
        vocabulary_texts: Texts (typically every question, alternate phrasing,
            keyword and answer in the knowledge base) used to build the
            spelling dictionary.
        spell_correction: Enable typo correction by default.
        similarity_threshold: Minimum rapidfuzz similarity (0-100) to accept
            a correction.
        min_token_length: Shorter tokens are never corrected.
    """

    def __init__(
        self,
        vocabulary_texts: Iterable[str] = (),
        *,
        spell_correction: bool = True,
        similarity_threshold: float = config.SPELL_SIMILARITY_THRESHOLD,
        min_token_length: int = config.SPELL_MIN_TOKEN_LENGTH,
    ) -> None:
        self.spell_correction = spell_correction
        self.similarity_threshold = similarity_threshold
        self.min_token_length = min_token_length
        self.stopwords = _load_stopwords()
        self.english_words = _load_english_words()
        self._lemmatizer = _Lemmatizer()
        self.domain_vocabulary: frozenset[str] = frozenset()
        self._vocab_list: list[str] = []
        self.build_vocabulary(vocabulary_texts)

    # ------------------------------------------------------------------ #
    def build_vocabulary(self, texts: Iterable[str]) -> None:
        """(Re)build the spelling dictionary from knowledge base text."""
        vocab: set[str] = set(config.DOMAIN_TERMS)
        for text in texts:
            vocab.update(t for t in self.tokenize(self.normalize(text)) if t.isalpha())
        self.domain_vocabulary = frozenset(vocab)
        # Only words long enough to be correction targets are searched.
        self._vocab_list = sorted(w for w in vocab if len(w) >= self.min_token_length - 1)
        self._correct_token.cache_clear()

    # ------------------------------------------------------------------ #
    @staticmethod
    def normalize(text: str) -> str:
        """Unicode-normalise, lower-case and strip noise punctuation.

        Domain tokens such as ``75%``, ``a+``, ``wi-fi``, ``24/7`` and
        ``b.tech`` survive; everything else that is not a letter, digit or
        whitespace becomes a space.

        >>> TextPreprocessor.normalize("  What's the Wi-Fi & 75% ATTENDANCE rule?? ")
        'what s the wi-fi 75% attendance rule'
        """
        text = unicodedata.normalize("NFKC", text or "").translate(_QUOTE_MAP).lower()
        return " ".join(TOKEN_PATTERN.findall(text))

    @staticmethod
    def tokenize(normalized_text: str) -> list[str]:
        """Split already-normalised text into tokens."""
        return TOKEN_PATTERN.findall(normalized_text)

    # ------------------------------------------------------------------ #
    def _is_known(self, token: str) -> bool:
        return (
            token in self.domain_vocabulary
            or token in self.stopwords
            or token in config.STOPWORD_EXCEPTIONS
            or token in self.english_words
        )

    @lru_cache(maxsize=4096)
    def _correct_token(self, token: str) -> tuple[str, float] | None:
        """Return (correction, similarity) for a misspelled token, else None."""
        if (
            len(token) < self.min_token_length
            or not token.isalpha()
            or self._is_known(token)
            or not self._vocab_list
        ):
            return None
        match = process.extractOne(
            token,
            self._vocab_list,
            scorer=fuzz.ratio,
            score_cutoff=self.similarity_threshold,
        )
        if match is None and len(token) >= 5:
            # Swapped letters ("hostle", "recieve") score below the ratio cut-off
            # even though they are one keystroke away, so accept a single
            # edit (insert, delete, substitute or adjacent swap) for longer words.
            near = process.extractOne(token, self._vocab_list, scorer=OSA.distance, score_cutoff=1)
            if near is not None:
                match = (near[0], fuzz.ratio(token, near[0]), near[2])
        if match is None:
            return None
        candidate, score, _ = match
        return (candidate, float(score)) if candidate != token else None

    def correct_spelling(self, tokens: list[str]) -> tuple[list[str], list[dict[str, object]]]:
        """Correct tokens that are not in any dictionary.

        A token is only replaced when it is at least ``min_token_length``
        characters, unknown to both the domain vocabulary and the English
        dictionary, and at least ``similarity_threshold`` similar (normalised
        Levenshtein/Indel ratio) to a domain word, or (for words of 5+ letters)
        a single edit or adjacent-letter swap away from one.

        Returns:
            The corrected tokens and a list of ``{original, corrected, score}``.
        """
        corrected: list[str] = []
        applied: list[dict[str, object]] = []
        for token in tokens:
            fix = self._correct_token(token)
            if fix is None:
                corrected.append(token)
            else:
                corrected.append(fix[0])
                applied.append({"original": token, "corrected": fix[0], "score": round(fix[1], 1)})
        return corrected, applied

    def remove_stopwords(self, tokens: list[str]) -> tuple[list[str], list[str]]:
        """Drop stopwords but keep interrogatives, negations and limits."""
        kept, removed = [], []
        for token in tokens:
            (removed if token in self.stopwords else kept).append(token)
        return kept, removed

    def lemmatize(self, tokens: list[str]) -> list[str]:
        """WordNet lemmatisation; tokens with digits/symbols are kept as-is."""
        return [self._lemmatizer.lemmatize(t) for t in tokens]

    # ------------------------------------------------------------------ #
    def process(self, text: str, *, spell_correction: bool | None = None) -> PreprocessingTrace:
        """Run the full pipeline and return a trace of every step.

        Args:
            text: Raw user (or knowledge base) text.
            spell_correction: Override the instance default for this call.
        """
        use_spelling = self.spell_correction if spell_correction is None else spell_correction
        normalized = self.normalize(text)
        tokens = self.tokenize(normalized)
        corrections: list[dict[str, object]] = []
        if use_spelling:
            tokens, corrections = self.correct_spelling(tokens)
        corrected_text = " ".join(tokens)
        content_tokens, removed = self.remove_stopwords(tokens)
        lemmas = self.lemmatize(content_tokens)
        return PreprocessingTrace(
            original_text=text,
            normalized_text=normalized,
            corrected_text=corrected_text,
            spell_corrections_applied=corrections,
            tokens=content_tokens,
            removed_stopwords=removed,
            lemmatized_tokens=lemmas,
            lemmatized_text=" ".join(lemmas),
        )

    def clean_for_index(self, text: str) -> str:
        """Lemmatised, stopword-free text for TF-IDF (no spell correction)."""
        return self.process(text, spell_correction=False).lemmatized_text
