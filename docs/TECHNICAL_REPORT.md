# Technical Report: Intelligent College Helpdesk Assistant

**Assignment 1, Farm to Plate | VIDHYA 2026–2027 B.Tech Technical Screening**

All numbers in this report come from `python -m src.evaluator`, run with the default configuration (`outputs/evaluation_summary.json`). The run used `sentence-transformers/all-MiniLM-L6-v2` on CPU (Linux, 4 vCPU, Python 3.13), with confidence threshold 0.40, α = 0.75, ambiguity margin 0.05 and spelling correction on.

---

## 1. Problem statement and objectives

Students ask the same questions again and again: attendance rules, CGPA, scholarship renewal, hall tickets, hostel timings. They also phrase them in unpredictable ways, often with spelling mistakes. A keyword FAQ search misses paraphrases. A generative chatbot can make up policies, and it needs paid APIs.

The goal was to build a **retrieval-based** helpdesk that:

1. answers only from a curated, editable knowledge base, so every answer can be traced to a source entry;
2. understands paraphrases and typo-heavy input;
3. knows when it doesn't know: it rejects out-of-scope questions and flags ambiguous ones;
4. runs locally on free, open-source libraries, explains every decision (scores and preprocessing trace), and can be extended without code changes;
5. comes with a reproducible evaluation that justifies its parameters.

## 2. Knowledge base design and extensibility

### 2.1 Content

`data/knowledge_base.json` holds **60 Q&A pairs, 10 in each of 6 categories**: Admissions, Academics, Placements, Scholarships, Examinations and Campus Facilities. The topics follow the brief, for example lateral entry, the UGC-style refund schedule, the 75% attendance rule with condonation, dream/super-dream placement tiers, NSP scholarships, the O/A+/A grading scale, and the 24/7 health centre. The answers are specific: numbers, deadlines, offices and procedures, because a vague answer is not useful to a student.

### 2.2 Schema

```json
{
  "id": "ACA-002",
  "category": "Academics",
  "question": "What is the minimum attendance requirement?",
  "alternate_phrasings": ["How many classes must I attend to write the exams?", "Is 75% attendance compulsory?", "..."],
  "answer": "A minimum of 75% attendance in every course is mandatory ...",
  "keywords": ["attendance", "75%", "minimum attendance", "condonation", "debarred", "shortage"],
  "last_updated": "2026-12-15"
}
```

Each field does a job in retrieval:

- `question` and `alternate_phrasings` are embedded **separately**, giving 240 phrasing vectors for 60 entries. A query only needs to resemble *one* of the ways a question can be asked.
- `keywords` feed only the TF-IDF document, where they add exact domain terms (`nsp`, `ppo`, `tc`, `dbt`).
- `category` drives the ambiguity rule and the UI badge. `id` gives a stable reference for evaluation labels.

### 2.3 Validation and persistence (`src/kb_manager.py`)

- Validation checks required fields, valid categories, non-empty strings, list types, the ID format (`ABC-000`), minimum lengths, ISO dates, **duplicate IDs** and **duplicate questions**.
- `add_entries` is **all-or-nothing**. Entries are validated against a staged copy, and the file is written atomically (temporary file, then `os.replace`), so a bad bulk upload can't corrupt the knowledge base.
- IDs are generated per category (`ACA-011`, `CMP-012`, ...), including during bulk imports.
- A **content fingerprint** (SHA-256 of id, category, question, alternates and keywords) tells the retriever when to rebuild. Answer-only edits don't trigger re-embedding. The file's mtime is checked on every query, so **hand edits to the JSON are hot-reloaded**.
- Import and export work in JSON and CSV (list fields joined with `|`), from the UI or the CLI (`python -m src.kb_manager add|import|export|validate|stats`).

## 3. NLP preprocessing pipeline (`src/preprocessor.py`)

| Step | What it does | Why |
| --- | --- | --- |
| 1. Normalise | Unicode NFKC, smart-quote mapping, lower-case, then keep tokens matching `[a-z0-9]+([-/.][a-z0-9]+)*[%+]?` | removes noise but keeps `75%`, `a+`, `wi-fi`, `24/7`, `b.tech` intact |
| 2. Spell-correct | rapidfuzz `extractOne` with the normalised Levenshtein (Indel) ratio against a **domain vocabulary**: every KB token plus common college terms. Corrects only tokens of length ≥ 4 that are unknown to the domain vocabulary, the stopword list and the NLTK English word list, at similarity ≥ 84. Words of 5+ letters that miss the ratio cut-off are still corrected when they are exactly one edit or one adjacent-letter swap (optimal string alignment distance 1) from a domain word, because swaps such as `hostle → hostel` score only 83.3 | corrections can only move *towards* words the system can match, and valid English words are never "fixed" |
| 3. Stopwords | NLTK English stopwords **minus** `what, when, where, who, why, how, which, not, no, without, minimum, maximum, before, after, during, above, below` | keeps question intent and polarity ("minimum CGPA", "not allowed") |
| 4. Lemmatise | WordNet, noun then verb, skipping tokens of 3 characters or fewer and tokens containing digits or symbols | `companies → company`, `calculated → calculate`, while `24/7` and `wi-fi` stay as they are |

The two signals get different inputs. The **transformer receives the spell-corrected text with stopwords kept**, because MiniLM was trained on natural sentences and uses function words. **TF-IDF receives the lemmatised, stopword-free text.**

Missing NLTK corpora are downloaded on first use. If the download fails, the pipeline falls back to a built-in stopword list and skips lemmatisation instead of crashing.

### 3.1 Examples (actual traces)

**Typo correction:**

```
original   : wat is minimun atendnce requird for exms?
normalised : wat is minimun atendnce requird for exms
corrected  : wat is minimum attendance required for exams
corrections: minimun→minimum (85.7), atendnce→attendance (88.9), requird→required (93.3), exms→exams (88.9)
lemmatised : wat minimum attendance required exam
```

`wat` is left alone because it is shorter than 4 characters, and the embedding model copes with it anyway.

**Domain tokens and stopword preservation:**

```
original   : What is NOT allowed in the exam hall without a hall ticket?
tokens     : what, not, allowed, exam, hall, without, hall, ticket      (removed: is, in, the, a)
lemmatised : what not allow exam hall without hall ticket

original   : Is Wi-Fi available 24/7 in the hostel?
lemmatised : wi-fi available 24/7 hostel
```

A standard NLTK pipeline would delete `what`, `not` and `without`, and it would split `wi-fi` and `24/7`.

**Out-of-scope input is not forced into the domain:** `What is the weather in Tokyo?` gets no corrections, because `weather` is a valid English word, and `tokyo` is not close enough (similarity < 84) to any domain word.

## 4. Hybrid retrieval architecture (`src/retriever.py`)

### 4.1 Signals

For a query $q$ and an entry $d$ with phrasings $P(d)$ (its question plus its alternates):

**Dense semantic similarity.** $E(\cdot)$ is `all-MiniLM-L6-v2`: 6 layers, 384 dimensions, mean pooling, L2 normalisation. Because the vectors are unit length, the dot product is the cosine similarity:

$$\text{Sim}_{\text{semantic}}(q,d) = \max_{p \in P(d)} \; E(q)^\top E(p)$$

**Sparse lexical similarity.** A `TfidfVectorizer` with `ngram_range=(1,2)` and `sublinear_tf=True` is fitted on one preprocessed document per entry (question + alternates + keywords):

$$\text{tfidf}(t,d) = (1+\log \text{tf}_{t,d}) \cdot \left(\log\frac{1+N}{1+\text{df}_t}+1\right), \qquad \text{Sim}_{\text{tfidf}}(q,d)=\frac{\vec q\cdot\vec d}{\lVert\vec q\rVert\,\lVert\vec d\rVert}$$

**Fusion.**

$$\text{Score}_{\text{hybrid}}(q,d) = \alpha \cdot \text{Sim}_{\text{semantic}} + (1-\alpha)\cdot \text{Sim}_{\text{tfidf}}, \qquad \alpha = 0.75$$

Both signals are cosines in [0, 1] (negative semantic cosines are clipped), so they can be mixed linearly without rescaling.

### 4.2 Decision rules

Let $s_1$ be the best hybrid score and $s_{\neg c}$ the best score among entries in a **different category** from the top match.

1. $s_1 < \tau$ (τ = 0.40): **fallback**. The answer is a polite refusal with a reason. If some candidates score above 0.30, they are shown as "closest topics" (labelled *Low confidence*); otherwise the label is *Out of scope*.
2. $s_1 \ge \tau$ and $s_1 - s_{\neg c} < m$ (m = 0.05): **answer, but flag as ambiguous**. The student chat offers the other top matches as "Did you mean one of these instead?" buttons, so one tap asks the right question. Comparing against the best entry from another category, rather than simply the second-ranked entry, means two neighbouring entries of the *same* topic (for example the two revaluation entries) don't trigger a clarification on their own.
3. Otherwise: **confident answer**.

The result is a `RetrievalResult` dataclass holding `is_answered, is_ambiguous, answer, category, confidence_score, semantic_score, tfidf_score, matched_question_id, matched_question, top_3_matches, preprocessing_trace`, plus `fallback_reason`, `suggestions` and `latency_ms`.

### 4.3 Performance engineering

- **KB embeddings are cached on disk** in `.cache/kb_embeddings_<hash>.npy`. The key is a hash of the model name and every phrasing, so a restart skips re-encoding, and any change to a question or phrasing invalidates the cache automatically.
- **Query embeddings use an in-memory LRU cache** (512 entries), so repeated demo queries cost almost nothing.
- Scoring is two matrix-vector products: 240 × 384 dense, plus the sparse TF-IDF. **Mean latency is 9.4 ms per query (p95 10.9 ms)** including preprocessing, measured on CPU after warm-up. The first query of a session takes about 100 ms while PyTorch warms up.
- `score()` returns the raw per-entry arrays and `decide()` applies α, τ and m. The Streamlit sliders and the evaluator sweeps therefore re-decide **without re-encoding**.
- If the transformer can't be loaded (no internet on first run), a character n-gram LSA encoder takes over and the UI shows a warning. The app keeps working in a degraded mode instead of crashing.

### Application interface (`app.py`, `src/student_ui.py`)

The Streamlit app is split into two pages so each audience sees only what it needs.

- **Helpdesk (students).** A chat with a friendly welcome, six topic cards and popular questions. Each answer shows the answer text, the **category** and the **match score** (the hybrid score), as the brief requires. When typos were fixed, a "Showing results for …" line shows the corrected question. The other top-3 matches appear as one-tap "Related questions", or "Did you mean one of these instead?" when the query is ambiguous. Rejected questions get the brief's fallback wording ("I am unable to answer this question. Please ask a question related to college services …") plus the helpdesk office's details, and any related college topics above the suggestion floor.
- **Staff console (helpdesk staff and reviewers).** Knowledge base explorer and editor, the evaluation dashboard, the matching settings (τ, α, m, spelling correction) and a "How it works" tab. A switch adds a *matching details* panel under every chat answer with the top-3 semantic, TF-IDF and hybrid scores, the spelling fixes and the lemmas, so the decision can be inspected without cluttering the student view.

## 5. Evaluation methodology and results

### 5.1 Test set

`data/test_queries.json` contains **36 labelled queries** in 5 buckets. Each has `expected_ids`, the KB entries that count as correct.

| Bucket | n | Example |
| --- | --- | --- |
| direct | 8 | "How do I download my hall ticket?" |
| paraphrase | 10 | "If I skip too many lectures, will I be stopped from sitting the finals?" |
| typo | 6 | "placemnt compnies visting camups" |
| ambiguous | 4 | "fee refund", "medical certificate", "timings", "minimum percentage" |
| out_of_scope | 8 | "Write a Python binary search script" |

The paraphrases were written to avoid the KB's wording ("firms" for companies, "lift weights or swim" for gym and pool, "retest" for make-up exam).

**Correctness rules:** a direct, paraphrase or typo query is correct only if it is *answered* **and** its top-1 entry is expected. An ambiguous query is correct if it is answered with an expected entry, or flagged ambiguous with an expected entry in the top 3. An out-of-scope query is correct if it is *rejected*. Out-of-scope detection is scored as a binary classifier where "rejected" is the positive class.

### 5.2 Headline results

| Metric | Value |
| --- | --- |
| Overall accuracy | **88.9%** (32/36) |
| In-scope end-to-end accuracy | 85.7% (24/28) |
| In-scope top-1 retrieval accuracy (ranking only) | **96.4%** (27/28) |
| In-scope Recall@3 | **100%** (28/28) |
| In-scope MRR@3 | 0.982 |
| Out-of-scope rejection precision | 72.7% (8 of 11 rejections were truly out of scope) |
| Out-of-scope rejection recall | **100%** (8/8) |
| Out-of-scope rejection F1 | 0.842 |
| Mean / median / p95 latency | 9.4 / 9.2 / 10.9 ms |

| Query type | Correct | Accuracy |
| --- | --- | --- |
| direct | 8/8 | 100% |
| paraphrase | 7/10 | 70% |
| typo | 6/6 | 100% |
| ambiguous | 3/4 | 75% |
| out_of_scope | 8/8 | 100% |

How to read this: retrieval itself is strong. The right entry is ranked first for 27 of 28 in-scope questions and appears in the top 3 for all 28. The remaining errors come from the **confidence gate**, which is deliberately conservative: no out-of-scope question received an answer, at the cost of 3 valid questions getting the fallback.

### 5.3 Score separation

| | Top hybrid score |
| --- | --- |
| In-scope, mean | 0.627 |
| In-scope, minimum | 0.348 |
| Out-of-scope, mean | 0.187 |
| Out-of-scope, maximum | 0.361 ("Can you book a flight ticket for me?", matched to hall tickets via "ticket") |

The two distributions overlap only in the 0.35–0.36 band. Any threshold therefore trades a few hard paraphrases against out-of-scope safety.

### 5.4 Threshold sensitivity and calibration

| τ | Overall acc | In-scope acc | OOS precision | OOS recall | OOS F1 | False accepts | False rejects |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.35 | 91.7% | 92.9% | 87.5% | 87.5% | 0.875 | 1 | 1 |
| **0.40** | **88.9%** | **85.7%** | **72.7%** | **100%** | **0.842** | **0** | **3** |
| 0.45 | 83.3% | 78.6% | 61.5% | 100% | 0.762 | 0 | 5 |
| 0.50 | 77.8% | 71.4% | 50.0% | 100% | 0.667 | 0 | 8 |
| 0.55 | 63.9% | 53.6% | 38.1% | 100% | 0.552 | 0 | 13 |
| 0.60 | 58.3% | 46.4% | 34.8% | 100% | 0.516 | 0 | 15 |
| 0.65 | 52.8% | 39.3% | 32.0% | 100% | 0.485 | 0 | 17 |

(False accepts = out-of-scope queries that got an answer. False rejects = in-scope queries that got the fallback.)

**Calibration rule: the most accurate threshold with zero false accepts.** In a helpdesk, a confident wrong answer (telling a student the hall-ticket procedure when they asked to book a flight) is worse than "I'm not sure, please rephrase". τ = 0.35 is 2.8 points more accurate on paper, but it answers one out-of-scope query. **τ = 0.40 is the highest-accuracy setting with no false accepts**, and it sits about 0.04 above the highest out-of-scope score. The evaluator applies this rule automatically (`recommend_threshold`).

The brief's starting value of 0.48 rejects 7 valid queries (80.6% overall accuracy). Since the brief asks for a data-justified default, `config.py` ships 0.40, and the threshold slider in Staff console → Matching settings can still be set to 0.48 for comparison.

### 5.5 Fusion weight α

Measured at τ = 0.40:

| α | Overall acc | Top-1 acc | MRR@3 | OOS F1 |
| --- | --- | --- | --- | --- |
| 0.0 (TF-IDF only) | 58.3% | 85.7% | 0.899 | 0.516 |
| 0.25 | 63.9% | 92.9% | 0.958 | 0.552 |
| 0.5 | 75.0% | **100%** | **1.000** | 0.640 |
| **0.75 (default)** | 88.9% | 96.4% | 0.982 | 0.842 |
| 1.0 (embeddings only) | 94.4% | 92.9% | 0.964 | 0.933 |

Two effects show up here, and they are worth separating:

- **Ranking quality** (top-1, MRR) is best when the signals are blended. TF-IDF fixes cases where the embedding confuses close topics. At α = 0.5, every in-scope query ranks its correct entry first. Pure embeddings (α = 1) mis-rank 2 of 28.
- **End-to-end accuracy at a fixed τ** rises with α, because TF-IDF cosines are numerically small for short queries and pull every hybrid score down. A τ tuned for one α is not fair to another. When τ is re-calibrated **for each α** with the same zero-false-accept rule (1-point grid), the results are: α = 0.5 → 91.7% (τ 0.32), α = 0.75 → 91.7% (τ 0.37), α = 0.9 → 94.4% (τ 0.40), α = 1.0 → 94.4% (τ 0.42).

**Decision:** keep α = 0.75. It keeps most of the ranking gain from lexical matching (exact terms such as `NSP`, `PPO`, `TC` and rule numbers matter in a helpdesk) while keeping scores high enough to gate cleanly. On this small benchmark, a more semantic weighting (α ≈ 0.9) would gain one more query. That difference is within the noise of a 36-query set, so it is recorded as an option to re-check on a larger validation set (section 6) rather than tuned onto the test set.

### 5.6 Spelling-correction ablation (typo bucket)

| Setting | Accuracy | Top-1 | Mean top score |
| --- | --- | --- | --- |
| Correction on | **100%** (6/6) | 100% | 0.638 |
| Correction off | 33.3% (2/6) | 33.3% | 0.317 |

Spelling correction doubles the confidence on typo queries and is what makes them answerable. Without it, WordPiece splits `atendnce` into meaningless sub-tokens and TF-IDF finds no overlap at all. The spelling toggle in Staff console → Matching settings shows this live.

## 6. Error analysis and future improvements

`outputs/error_analysis.md` lists every miss. All 4 errors are in-scope:

| Query | Outcome | Diagnosis |
| --- | --- | --- |
| TQ-09 "If I skip too many lectures, will I be stopped from sitting the finals?" | rejected (0.351) | Correct entry ranked first. The idiomatic wording ("skip lectures", "sitting the finals") shares no tokens with the KB (TF-IDF 0.075), so the semantic score of 0.44 alone can't clear τ. |
| TQ-13 "I quit the course before classes started. Do I get my money back?" | wrong entry (ACA-010 course drop, 0.494), flagged ambiguous | "quit the course" is semantically closer to *dropping a course* than to *cancelling admission*. The correct ADM-006 is in the top 3, and because the query was flagged ambiguous, the chat offers it as a one-tap "did you mean" option. |
| TQ-16 "Can I study a second discipline alongside my main branch?" | rejected (0.390) | Correct entry (minor/honours) ranked first, 0.01 below τ. |
| TQ-28 "minimum percentage" | rejected (0.348) | A two-word query with four plausible intents (eligibility, placement cutoff, attendance, pass mark). Rejecting it with "closest topics" is arguably the right behaviour. |

Borderline but correct: TQ-15 (MS abroad, 0.445), TQ-26 "medical certificate" (answered with make-up exams and flagged ambiguous), TQ-24 (revaluation fees, flagged ambiguous against the revaluation process entry), and the "flight ticket" out-of-scope query at 0.361.

**Patterns:** (1) the gate fails on informal paraphrases with no lexical overlap, never on typos or direct questions; (2) the only ranking error is a true semantic near-miss between categories, and the ambiguity flag catches it.

**Improvements, in order of expected impact:**

1. **Cross-encoder re-ranking** (for example `cross-encoder/ms-marco-MiniLM-L-6-v2`) over the top 5. It would judge "quit the course before classes" against the full refund answer, not just the question, and give better-calibrated confidence for the gate.
2. **Active learning from low-confidence logs.** Log rejected and ambiguous queries, have staff map them to entries, and append them as `alternate_phrasings` through the existing import path. TQ-09 and TQ-16 would be fixed by exactly this, with no code change.
3. **Separate validation set for calibration.** τ and α were chosen on the same 36 queries they are reported on, so the numbers are optimistic. A held-out set of real student queries should be used for calibration.
4. **Multi-turn context.** Keep the last category and entities so follow-ups such as "and what about for NRI students?" resolve correctly.
5. **Score calibration.** Fit a logistic model on [semantic, tfidf, gap-to-second] to output a probability instead of a raw blended cosine.
6. **Answer-text retrieval.** Index answer passages too, for questions about details that appear only in the answer (for example "Casio fx-991").

## 7. Limitations

- **Small, synthetic benchmark.** With 36 queries, one query is 2.8 percentage points. The queries were written by the same process as the KB, so real students will be messier.
- **Synthetic knowledge base.** The policies are realistic but fictional. A deployment would need official content and an owner for each entry, which the `last_updated` field supports.
- **Thresholds are absolute cosine values**, so they depend on the model and on α. Changing either means re-running the sweep, which the evaluator automates.
- **The spelling corrector works on single tokens.** It can't fix split or merged words ("hall ticket" vs "hallticket") or real-word errors ("form" vs "from"), and on 4-letter words it only accepts corrections at ≥ 84 similarity, so a swap such as `fess → fees` is left alone. (Longer swapped-letter typos such as `hostle` and `camups` are caught by the one-edit rule.)
- **English only.** Hinglish or regional-language queries are not handled; a multilingual MiniLM would be needed.
- **Single-turn and stateless.** There is no conversation memory and no personalisation (a student's branch, year or quota).
- **Concurrent edits:** writes are atomic and locked within one process, but two separate app processes editing the same file can still race.

## 8. AI & External References Disclosure

- **AI assistance:** Claude (Anthropic) was used to help with initial code scaffolding, boilerplate structure, and generating the synthetic college Q&A pairs and test queries. System architecture, the hybrid retrieval design, threshold calibration and the evaluation analysis were directed and verified by the student.
- **Data:** the knowledge base is synthetic. It is modelled on typical Indian B.Tech university policies (in the style of institutions such as Amrita Vishwa Vidyapeetham) and does not represent any real institution's official rules. The anti-ragging number is the national UGC helpline.
- **Models and libraries:** `sentence-transformers/all-MiniLM-L6-v2` (Apache 2.0), sentence-transformers, Hugging Face transformers, PyTorch, scikit-learn, NLTK with WordNet, stopwords and words corpora, RapidFuzz, pandas, NumPy, Streamlit, Plotly and pytest. No paid or cloud APIs are used at runtime.
- **References:**
  - N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," EMNLP 2019.
  - W. Wang et al., "MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers," NeurIPS 2020.
  - C. D. Manning, P. Raghavan and H. Schütze, *Introduction to Information Retrieval*, Cambridge University Press, 2008 (TF-IDF, cosine similarity, MRR and precision/recall).
  - G. A. Miller, "WordNet: A Lexical Database for English," *Communications of the ACM*, 1995.
  - University Grants Commission, notifications on fee refunds on withdrawal of admission (the model for the refund schedule).

---

## Appendix: interview talking points

- **Why retrieval and not a generative LLM?** Every answer traces back to a curated entry, nothing can be invented, there is no API cost, latency is under 10 ms, and it works offline.
- **Why max over phrasings instead of averaging them?** Averaging blurs distinct ways of asking into one centroid. Max means "matches at least one known phrasing", which is how students actually vary their wording.
- **Why hybrid?** Embeddings handle meaning; TF-IDF handles exact domain tokens and acronyms. The α sweep shows blending gives the best ranking (MRR 1.000 at α = 0.5), and section 5.5 explains why end-to-end accuracy must be compared at a re-calibrated τ.
- **How was 0.40 chosen?** It is the most accurate threshold with zero false accepts on the sweep. It is about 0.04 above the worst out-of-scope score, and 0.48 would have rejected 7 valid questions.
- **Why compare against a different category for ambiguity?** Two close entries in the same category are usually both relevant. Clarification is only needed when the student's *intent* is unclear.
- **What would you build next?** Cross-encoder re-ranking, plus a feedback loop that turns rejected queries into new alternate phrasings.
