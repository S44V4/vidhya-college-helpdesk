"""Central configuration for the VIDHYA College Helpdesk Assistant.

Every tunable value (paths, model name, thresholds, hybrid weights, NLP
settings) lives here so that behaviour can be changed without touching the
retrieval or UI code. A few values can be overridden with environment
variables, which is useful for offline machines and CI.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
OUTPUTS_DIR: Final[Path] = PROJECT_ROOT / "outputs"
CACHE_DIR: Final[Path] = Path(os.getenv("VIDHYA_CACHE_DIR", PROJECT_ROOT / ".cache"))

KNOWLEDGE_BASE_PATH: Final[Path] = Path(
    os.getenv("VIDHYA_KB_PATH", DATA_DIR / "knowledge_base.json")
)
TEST_QUERIES_PATH: Final[Path] = DATA_DIR / "test_queries.json"
EVALUATION_SUMMARY_PATH: Final[Path] = OUTPUTS_DIR / "evaluation_summary.json"
ERROR_ANALYSIS_PATH: Final[Path] = OUTPUTS_DIR / "error_analysis.md"

# --------------------------------------------------------------------------- #
# Knowledge base schema
# --------------------------------------------------------------------------- #
CATEGORIES: Final[tuple[str, ...]] = (
    "Admissions",
    "Academics",
    "Placements",
    "Scholarships",
    "Examinations",
    "Campus Facilities",
)

#: Prefix used when auto-generating IDs for new entries (e.g. ``ADM-011``).
CATEGORY_ID_PREFIX: Final[dict[str, str]] = {
    "Admissions": "ADM",
    "Academics": "ACA",
    "Placements": "PLC",
    "Scholarships": "SCH",
    "Examinations": "EXM",
    "Campus Facilities": "CMP",
}

REQUIRED_FIELDS: Final[tuple[str, ...]] = (
    "id",
    "category",
    "question",
    "alternate_phrasings",
    "answer",
    "keywords",
    "last_updated",
)

# --------------------------------------------------------------------------- #
# Embedding model
# --------------------------------------------------------------------------- #
#: Hugging Face model id or a local directory containing a saved
#: SentenceTransformer. Override with ``VIDHYA_EMBEDDING_MODEL`` to point at a
#: pre-downloaded copy on machines without internet access.
EMBEDDING_MODEL_NAME: Final[str] = os.getenv(
    "VIDHYA_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_BATCH_SIZE: Final[int] = 32
#: Number of query embeddings kept in the in-memory LRU cache.
QUERY_CACHE_SIZE: Final[int] = 512

# --------------------------------------------------------------------------- #
# Hybrid retrieval
# --------------------------------------------------------------------------- #
#: Weight of the semantic signal in the hybrid score (1 - alpha goes to TF-IDF).
HYBRID_ALPHA: Final[float] = 0.75
#: Minimum hybrid score required to answer a query. Calibrated with the
#: threshold sweep in ``python -m src.evaluator``: 0.40 is the most accurate
#: setting that still rejects every out-of-scope test query (see
#: docs/TECHNICAL_REPORT.md, section 5.4). The brief's starting value was 0.48.
CONFIDENCE_THRESHOLD: Final[float] = 0.40
#: If the best match from a *different* category is within this margin of the
#: top score, the query is flagged as ambiguous.
AMBIGUITY_MARGIN: Final[float] = 0.05
#: Below the confidence threshold, still suggest related topics when the top
#: score is above this floor.
SUGGESTION_FLOOR: Final[float] = 0.30
TOP_K: Final[int] = 3

TFIDF_NGRAM_RANGE: Final[tuple[int, int]] = (1, 2)
TFIDF_SUBLINEAR_TF: Final[bool] = True

#: Thresholds evaluated by the sensitivity analysis (0.35 to 0.65, step 0.05).
THRESHOLD_SWEEP: Final[tuple[float, ...]] = tuple(
    round(0.35 + 0.05 * i, 2) for i in range(7)
)

# --------------------------------------------------------------------------- #
# NLP preprocessing
# --------------------------------------------------------------------------- #
#: Words that NLTK lists as stopwords but that carry question intent or
#: polarity in a helpdesk setting. They are never removed.
STOPWORD_EXCEPTIONS: Final[frozenset[str]] = frozenset(
    {
        "what", "when", "where", "who", "why", "how", "which",
        "not", "no", "without", "minimum", "maximum",
        "before", "after", "during", "above", "below",
    }
)

#: Common college terms added to the spelling dictionary on top of every token
#: found in the knowledge base.
DOMAIN_TERMS: Final[frozenset[str]] = frozenset(
    {
        "scholarship", "attendance", "syllabus", "hostel", "placement",
        "revaluation", "certificate", "internship", "examination", "semester",
        "admission", "eligibility", "counselling", "counseling", "library",
        "cafeteria", "curriculum", "transcript", "backlog", "supplementary",
        "required", "requirement", "criteria", "minimum", "maximum", "timings",
        "companies", "company", "visiting", "campus", "renewal", "fees",
        "elective", "credits", "professor", "faculty", "department",
        "university", "college", "deadline", "refund", "stipend", "gym",
        "transport", "medical", "ambulance", "laundry", "security", "exams",
    }
)

#: Tokens shorter than this are never spell-corrected.
SPELL_MIN_TOKEN_LENGTH: Final[int] = 4
#: Minimum rapidfuzz similarity (0-100) for a correction to be applied.
SPELL_SIMILARITY_THRESHOLD: Final[float] = 84.0

#: NLTK corpora needed at runtime. They are downloaded on first use.
NLTK_RESOURCES: Final[dict[str, str]] = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
    "words": "corpora/words",
}
