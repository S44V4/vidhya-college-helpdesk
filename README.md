# VIDHYA Intelligent College Helpdesk Assistant

**Assignment 1, Farm to Plate | VIDHYA 2026–2027 B.Tech Technical Screening**

A college helpdesk that answers student questions about admissions, academics, placements, scholarships, examinations and campus facilities. It combines sentence embeddings (`all-MiniLM-L6-v2`) with TF-IDF in a hybrid retriever, cleans messy queries with a domain-aware NLP pipeline (typo correction included), and refuses questions it can't answer confidently instead of guessing.

Everything runs locally with free, open-source libraries. There are no paid APIs and no API keys.

## Demo

▶️ **Demo video (2.5 minutes, captioned):** [`docs/demo/ask_vidhya_demo.mp4`](docs/demo/ask_vidhya_demo.mp4). GitHub may offer it as a download instead of playing it; it plays in any browser or video player once downloaded.

The app has two pages. **Helpdesk** is what a student sees: a plain chat that answers in everyday language, shows the category and match score, and offers related questions. **Staff console** is for the helpdesk team and reviewers: the knowledge base editor, the matching settings, the evaluation dashboard and an explanation of how matching works.

| Students ask in their own words | Typos are fixed quietly ("Showing results for…") |
| --- | --- |
| ![Home](docs/images/01_home.png) | ![Typo answer](docs/images/02_typo_answer.png) |
| **Off-topic questions are declined politely** | **Related questions under every answer** |
| ![Out of scope](docs/images/04_out_of_scope.png) | ![Related questions](docs/images/05_related_questions.png) |
| **Staff console: knowledge base explorer and editor** | **Staff console: evaluation dashboard** |
| ![KB explorer](docs/images/06_kb_explorer.png) | ![Evaluation](docs/images/08_evaluation.png) |

More screenshots (a paraphrase, adding a Q&A and asking about it straight away, the matching settings, the staff "matching details" view, and the "How it works" tab) are in [`docs/images/`](docs/images/).

## Results at a glance

Measured with `python -m src.evaluator` on the 36-query benchmark (default settings: threshold 0.40, α = 0.75, spelling correction on). Full details are in [`outputs/error_analysis.md`](outputs/error_analysis.md) and [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md).

| Metric | Value |
| --- | --- |
| Overall accuracy (36 queries) | **88.9%** (32/36) |
| In-scope top-1 retrieval accuracy | **96.4%** (27/28) |
| In-scope Recall@3 | **100%** (28/28) |
| In-scope MRR@3 | 0.982 |
| Out-of-scope rejection precision / recall / F1 | 72.7% / **100%** / 0.842 |
| Typo queries, spelling correction on vs off | **100%** vs 33.3% |
| Mean latency per query (CPU, warm cache) | 9.4 ms (p95 10.9 ms) |

| Query type | Accuracy |
| --- | --- |
| Direct | 8/8 (100%) |
| Paraphrase | 7/10 (70%) |
| Typo | 6/6 (100%) |
| Ambiguous | 3/4 (75%) |
| Out of scope | 8/8 (100%) |

Not one out-of-scope query got an answer. All four errors are in-scope questions: three were rejected because they scored just under the threshold, and one went to the wrong entry, though the correct entry was still in the top 3.

## Key features

- **Knowledge base:** 60 realistic Q&A pairs (10 per category), each with alternate phrasings, keywords and a `last_updated` date. Schema validation catches missing fields, bad categories, empty strings, duplicate IDs and duplicate questions.
- **Extend it without touching code:** add Q&As from the Streamlit form, by bulk JSON/CSV upload, from the CLI (`python -m src.kb_manager add ...`), or by editing `data/knowledge_base.json` by hand. The index and embedding cache rebuild automatically when the content changes.
- **NLP pipeline:** Unicode/case normalisation that keeps domain tokens (`75%`, `a+`, `wi-fi`, `24/7`, `b.tech`), stopword removal that keeps question words and negations, rapidfuzz typo correction against a vocabulary built from the knowledge base (including swapped letters such as `hostle` → `hostel`), and WordNet lemmatisation. A full trace of each step is returned.
- **Hybrid retrieval:** `score = α · semantic + (1 − α) · tfidf`. The semantic score is the best cosine similarity over the question *and* each of its alternate phrasings. TF-IDF uses unigrams and bigrams.
- **Confidence and fallback:** below the threshold the assistant says it doesn't know (and suggests close topics if there are any). When the best answer from another category scores within the ambiguity margin, the query is flagged as ambiguous and the top 3 are shown for clarification.
- **Streamlit app, two pages (top navigation):**
  - *Helpdesk (students):* a warm, uncluttered chat. Topic cards and popular questions to start, chat bubbles, and under each answer just the category and match score the brief asks for. Typos show a search-engine style "Showing results for…" line. Related questions (the other top-3 matches) and "did you mean" options are one tap away, off-topic questions get a polite refusal with the helpdesk office's details, and thumbs up/down feedback is logged for review.
  - *Staff console → Knowledge base:* category filters, search, a row-detail view, a validated add form, bulk JSON/CSV upload with a template, and export.
  - *Staff console → Evaluation:* KPI cards, accuracy by type, threshold and α sweeps, a spelling ablation, and the error analysis.
  - *Staff console → Matching settings:* threshold, α, ambiguity margin and spelling correction, changed live with a one-click reset to the calibrated defaults, plus a switch that shows a "matching details" panel (top-3 scores, spelling fixes, lemmas) under every answer in the student chat.
  - *Staff console → How it works:* the architecture diagram, formulas and decision rules.
- **Evaluation:** overall accuracy, top-1, Recall@3, MRR, out-of-scope precision/recall/F1, accuracy per query type, a threshold sweep from 0.35 to 0.65, an α sweep, a spelling-correction ablation, and an automatic error analysis.
- **Tests:** 43 pytest tests covering preprocessing, KB validation and persistence, import/export, retrieval ranking, threshold/ambiguity logic, hot reload, the out-of-scope fallback and the metric maths.

## Architecture

```mermaid
flowchart LR
    U[Student query] --> P[TextPreprocessor<br/>normalise → spell-correct →<br/>stopwords → lemmatise]
    P -- corrected text --> E[MiniLM-L6-v2<br/>query embedding]
    P -- lemmatised text --> T[TF-IDF 1-2 grams]
    KB[(knowledge_base.json)] --> M[KnowledgeBaseManager<br/>validate · add · import/export]
    M --> I[Index builder<br/>phrasing embeddings + TF-IDF matrix<br/>cached by content hash]
    I --> E
    I --> T
    E --> S[Hybrid fusion<br/>α·semantic + 1-α·tfidf]
    T --> S
    S --> D{Decision}
    D -- score < threshold --> F[Fallback / closest topics]
    D -- other category within margin --> A[Answer + ambiguity flag + top 3]
    D -- otherwise --> C[Confident answer]
```

ASCII version:

```
query ─► TextPreprocessor ─┬─ corrected text ──► MiniLM embedding ─► max cosine over phrasings ─┐
                           └─ lemmatised text ─► TF-IDF (1,2)-grams ─► cosine ───────────────────┤
                                                                                                 ▼
knowledge_base.json ─► KnowledgeBaseManager ─► index (cached) ──────────────► α·sem + (1-α)·tfidf
                                                                                                 │
                         fallback ◄── top < threshold │ ambiguous ◄── cross-category gap < margin │ answer
```

## Project structure

```
vidhya-college-helpdesk/
├── data/
│   ├── knowledge_base.json     # 60 Q&A pairs, 6 categories
│   └── test_queries.json       # 36 labelled evaluation queries, 5 buckets
├── src/
│   ├── config.py               # paths, model, thresholds, weights, NLP settings
│   ├── kb_manager.py           # load/validate/search/add/import/export (+ CLI)
│   ├── preprocessor.py         # TextPreprocessor and PreprocessingTrace
│   ├── retriever.py            # HybridRetriever and RetrievalResult
│   ├── evaluator.py            # benchmark, sweeps, error analysis (+ CLI)
│   ├── student_ui.py           # look and feel of the student Helpdesk page
│   └── ui_components.py        # CSS and HTML helpers for the Staff console
├── tests/test_pipeline.py      # pytest suite
├── docs/
│   ├── TECHNICAL_REPORT.md
│   ├── DEMO_SCRIPT.md
│   ├── images/                 # screenshots
│   └── demo/ask_vidhya_demo.mp4
├── .streamlit/config.toml      # theme (colours, fonts)
├── outputs/                    # evaluation_summary.json, error_analysis.md
├── app.py                      # Streamlit app
├── run.bat / run.sh            # one-step setup and start
├── requirements.txt            # minimum versions
└── requirements-lock.txt       # exact tested versions
```

## Setup

You need **Python 3.10 or newer** (3.12 recommended) and an internet connection for the first start.

**Quickest way.** Download or clone the repository, then:

- **Windows:** double-click `run.bat`
- **macOS / Linux:** run `./run.sh` in a terminal

The first run creates a virtual environment and installs the dependencies, which takes a few minutes. Later runs start in seconds. Then open http://localhost:8501.

**Manual setup**, if you prefer:

```bash
git clone https://github.com/S44V4/vidhya-college-helpdesk.git
cd vidhya-college-helpdesk
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` lists minimum versions so it installs on any recent Python. `requirements-lock.txt` has the exact versions the results were measured with (Python 3.12+).

On Linux, pip installs the CUDA build of PyTorch by default, which is a large download. The app only needs the CPU build: `pip install torch --index-url https://download.pytorch.org/whl/cpu` before installing the rest.

On first run the app downloads `sentence-transformers/all-MiniLM-L6-v2` (about 90 MB) from Hugging Face, plus four small NLTK corpora (`stopwords`, `wordnet`, `omw-1.4`, `words`). After that it runs offline. If NLTK can't download automatically (for example behind a proxy), run this once:

```bash
python -m nltk.downloader stopwords wordnet omw-1.4 words
```

On a machine with no internet access, copy the model folder over and point the app at it: `export VIDHYA_EMBEDDING_MODEL=/path/to/all-MiniLM-L6-v2`. If the model can't be loaded at all, the app falls back to a weaker character n-gram encoder and shows a warning in Staff console → Matching settings rather than crashing.

## Running

```bash
streamlit run app.py          # web app on http://localhost:8501
python -m src.evaluator       # 36-query benchmark, writes outputs/
pytest                        # test suite (about 10 s once the model is cached)
```

Evaluator options: `--threshold 0.45`, `--alpha 1.0`, `--no-spell`, `--no-write`.

## Extending the knowledge base (no code changes)

All four routes validate the entry first. Saves are all-or-nothing and atomic, and IDs such as `ACA-011` are generated automatically.

1. **Streamlit:** Staff console → Knowledge base → *Add a new Q&A pair* (Validate, save and re-index), or *Bulk upload* a JSON/CSV file.
2. **CLI:**
   ```bash
   python -m src.kb_manager add --category Academics \
       --question "Is there a dress code for students?" \
       --answer "Formal attire on weekdays; lab coats in laboratories." \
       --alt "Do I need to wear a uniform?" --keyword "dress code"
   python -m src.kb_manager import new_entries.csv   # columns: category,question,answer[,alternate_phrasings,keywords]
   python -m src.kb_manager export backup.csv
   python -m src.kb_manager validate
   ```
3. **Edit the JSON** directly. The running app notices the file has changed (via its mtime and a content hash) and rebuilds the index on the next query.

CSV list columns use `|` to separate items, e.g. `Where can I buy notebooks?|Photocopy shop on campus`.

## Configuration

All tunables are in [`src/config.py`](src/config.py):

| Setting | Default | Meaning |
| --- | --- | --- |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | overridable with `VIDHYA_EMBEDDING_MODEL` |
| `HYBRID_ALPHA` | 0.75 | semantic weight in the hybrid score |
| `CONFIDENCE_THRESHOLD` | 0.40 | minimum hybrid score to answer (calibrated, see below) |
| `AMBIGUITY_MARGIN` | 0.05 | cross-category gap that triggers the ambiguity flag |
| `SUGGESTION_FLOOR` | 0.30 | rejected queries above this get "closest topics" |
| `SPELL_SIMILARITY_THRESHOLD` | 84 | minimum rapidfuzz ratio for a correction |
| `SPELL_MIN_TOKEN_LENGTH` | 4 | shorter tokens are never corrected |
| `STOPWORD_EXCEPTIONS` | what, when, where, who, why, how, which, not, no, without, minimum, maximum, before, after, ... | never removed |

**Why 0.40 and not 0.48?** The brief suggested 0.48 as a starting point. At 0.48 the benchmark rejects 7 valid questions (80.6% overall accuracy). The threshold sweep shows 0.40 is the most accurate setting that still rejects every out-of-scope query (88.9%). The highest-scoring out-of-scope query, "Can you book a flight ticket for me?", reaches 0.361 because of the word "ticket". At 0.35 that query would be answered with hall-ticket information. See section 5.4 of the technical report.

## AI & External References Disclosure

- **AI assistance:** Claude (Anthropic) was used to help with initial code scaffolding, boilerplate structure, and generating the synthetic college Q&A pairs and test queries. System architecture, the hybrid retrieval design, threshold calibration and the evaluation analysis were directed and verified by the student.
- **Knowledge base content** is synthetic. It is modelled on typical Indian B.Tech university policies (in the style of institutions such as Amrita Vishwa Vidyapeetham) but describes a fictional university. Figures, fees, dates and contact details are illustrative and are not official information about any real institution. The anti-ragging helpline number is the national UGC helpline.
- **Open-source libraries:** sentence-transformers and the `all-MiniLM-L6-v2` model (Apache 2.0), Hugging Face transformers, PyTorch, scikit-learn, NLTK (WordNet, stopwords and words corpora), RapidFuzz, pandas, NumPy, Streamlit, Plotly and pytest.
- **References:** Reimers & Gurevych (2019), *Sentence-BERT*; Wang et al. (2020), *MiniLM*; Manning, Raghavan & Schütze, *Introduction to Information Retrieval* (TF-IDF, cosine similarity, evaluation metrics); the UGC fee-refund notification, which the refund policy wording is modelled on.
