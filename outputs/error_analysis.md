# Error Analysis

Generated 2026-12-15T10:59:23+00:00 by `python -m src.evaluator`.

Settings: model `sentence-transformers/all-MiniLM-L6-v2`, threshold 0.4, alpha 0.75, ambiguity margin 0.05, spelling correction on.

## Summary

Model: sentence-transformers/all-MiniLM-L6-v2 | threshold=0.4 | alpha=0.75 | margin=0.05 | spell_correction=True | KB entries=60

Headline metrics
| Metric                            | Value  |
| --------------------------------- | ------ |
| Overall accuracy (36 queries)     | 88.9%  |
| In-scope end-to-end accuracy      | 85.7%  |
| In-scope top-1 retrieval accuracy | 96.4%  |
| In-scope Recall@3                 | 100.0% |
| In-scope MRR@3                    | 0.982  |
| Out-of-scope rejection precision  | 72.7%  |
| Out-of-scope rejection recall     | 100.0% |
| Out-of-scope rejection F1         | 0.842  |
| Mean latency (ms/query)           | 9.43   |
| p95 latency (ms/query)            | 10.94  |

Accuracy by query type
| Type         | Correct | Total | Accuracy |
| ------------ | ------- | ----- | -------- |
| direct       | 8       | 8     | 100.0%   |
| paraphrase   | 7       | 10    | 70.0%    |
| typo         | 6       | 6     | 100.0%   |
| ambiguous    | 3       | 4     | 75.0%    |
| out_of_scope | 8       | 8     | 100.0%   |

Threshold sensitivity
| Threshold | Overall acc | In-scope acc | OOS precision | OOS recall | OOS F1 | False accepts | False rejects |
| --------- | ----------- | ------------ | ------------- | ---------- | ------ | ------------- | ------------- |
| 0.35      | 91.7%       | 92.9%        | 87.5%         | 87.5%      | 0.875  | 1             | 1             |
| 0.40      | 88.9%       | 85.7%        | 72.7%         | 100.0%     | 0.842  | 0             | 3             |
| 0.45      | 83.3%       | 78.6%        | 61.5%         | 100.0%     | 0.762  | 0             | 5             |
| 0.50      | 77.8%       | 71.4%        | 50.0%         | 100.0%     | 0.667  | 0             | 8             |
| 0.55      | 63.9%       | 53.6%        | 38.1%         | 100.0%     | 0.552  | 0             | 13            |
| 0.60      | 58.3%       | 46.4%        | 34.8%         | 100.0%     | 0.516  | 0             | 15            |
| 0.65      | 52.8%       | 39.3%        | 32.0%         | 100.0%     | 0.485  | 0             | 17            |
Recommended threshold (max accuracy with zero false accepts): 0.40 (overall accuracy 88.9%)

Fusion weight (alpha) sensitivity at the chosen threshold
| alpha | Overall acc | Top-1 acc | MRR@3 | OOS F1 |
| ----- | ----------- | --------- | ----- | ------ |
| 0.0   | 58.3%       | 85.7%     | 0.899 | 0.516  |
| 0.25  | 63.9%       | 92.9%     | 0.958 | 0.552  |
| 0.5   | 75.0%       | 100.0%    | 1.000 | 0.640  |
| 0.75  | 88.9%       | 96.4%     | 0.982 | 0.842  |
| 1.0   | 94.4%       | 92.9%     | 0.964 | 0.933  |

Spelling correction ablation (typo queries)
| Setting                  | Accuracy | Top-1 acc | Mean top score |
| ------------------------ | -------- | --------- | -------------- |
| with_spell_correction    | 100.0%   | 100.0%    | 0.638          |
| without_spell_correction | 33.3%    | 33.3%     | 0.3174         |

## Incorrect predictions (4)

### TQ-09 (paraphrase): "If I skip too many lectures, will I be stopped from sitting the finals?"

- Expected: ACA-002
- Predicted: rejected (answered=False, ambiguous=False)
- Top score 0.351 (semantic 0.442, TF-IDF 0.075)
- Top 3: ACA-002 (0.351), PLC-010 (0.305), EXM-004 (0.303)
- Cleaned query: `if i skip too many lecture will i be stopped from sitting the final`
- Diagnosis: False reject: correct entry ranked first but its score 0.351 is below the threshold 0.40.

### TQ-13 (paraphrase): "I quit the course before classes started. Do I get my money back?"

- Expected: ADM-006
- Predicted: ACA-010 (answered=True, ambiguous=True)
- Top score 0.494 (semantic 0.622, TF-IDF 0.109)
- Top 3: ACA-010 (0.494), ADM-006 (0.484), SCH-002 (0.366)
- Cleaned query: `i quit the course before classes started do i get my money back`
- Diagnosis: Wrong entry: answered with ACA-010 (0.494); expected ADM-006 was in the top 3.

### TQ-16 (paraphrase): "Can I study a second discipline alongside my main branch?"

- Expected: ACA-005
- Predicted: rejected (answered=False, ambiguous=False)
- Top score 0.390 (semantic 0.501, TF-IDF 0.054)
- Top 3: ACA-005 (0.390), ADM-003 (0.355), ADM-004 (0.308)
- Cleaned query: `can i study a second discipline alongside my main branch`
- Diagnosis: False reject: correct entry ranked first but its score 0.390 is below the threshold 0.40.

### TQ-28 (ambiguous): "minimum percentage"

- Expected: ADM-002, PLC-002, ACA-002, EXM-001
- Predicted: rejected (answered=False, ambiguous=False)
- Top score 0.348 (semantic 0.419, TF-IDF 0.133)
- Top 3: ACA-002 (0.348), PLC-002 (0.319), ADM-002 (0.274)
- Cleaned query: `minimum percentage`
- Diagnosis: False reject: correct entry ranked first but its score 0.348 is below the threshold 0.40.

## Borderline correct predictions (4)

Correct, but within 0.05 of the threshold or flagged as ambiguous.

| Id    | Type         | Query                                                                                                              | Predicted | Score | Ambiguous |
| ----- | ------------ | ------------------------------------------------------------------------------------------------------------------ | --------- | ----- | --------- |
| TQ-15 | paraphrase   | I want to pursue a master's degree overseas instead of taking a job. Do I still have to attend recruitment drives? | PLC-010   | 0.445 | False     |
| TQ-24 | typo         | revalution fees for answr scrpt                                                                                    | EXM-010   | 0.630 | True      |
| TQ-26 | ambiguous    | medical certificate                                                                                                | EXM-004   | 0.422 | True      |
| TQ-29 | out_of_scope | Can you book a flight ticket for me?                                                                               | rejected  | 0.361 | False     |
