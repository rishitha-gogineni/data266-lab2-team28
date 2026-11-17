# Frozen Part 1 evaluation, Nov 16 2026

Source unchanged from e211dc7, scored Kaggle notebook 239f25f. Question set committed at 6cdea1b before this evaluation. AI-assisted draft: both members must verify original questions and reference answers; written after development, not a pre-development holdout. No teammate golden set was opened. No answer source was tuned on these results.

Laptop RTX 5080, float16, process 14 GiB cap; the same warm cached ingestion/figure descriptions from nb_r3 for both variants. This is not a Kaggle timing benchmark and descriptions need not equal the scored Kaggle run. Models and generation are held fixed; retrieval differs. Dense mode uses only dense ranking, even though the common builder initializes an unused BM25 index. SQL/figure/answer-graph tools remain the same in both modes.

| Measurement | Dense only | Final hybrid+rerank |
|---|---:|---:|
| Questions | 25 | 25 |
| Inference errors | 0 | 0 |
| Recorded top-5 evidence page/label hit rate | 0.875 | 1.0 |
| Citation source-overlap PROXY, not entailment | 0.9 | 0.94 |
| Numeric-magnitude + status PROXY correct count, not semantic correctness | 21 | 22 |
| Median seconds per question, warm cache | 7.4 | 9.01 |
| Total answer seconds | 220.9 | 265.3 |
| Peak allocated GPU GiB | 10.9 | 10.9 |

## Important limitations
The legacy scorer tests whether expected numbers occur anywhere in an answer and ignores their sign. It can count a contradictory answer as correct. For example, the final steel/car answer incorrectly calls total output 300 dollars while also mentioning 200; its automatic fact check passes. Therefore 22/25 is a numeric/status proxy, NOT 22 semantically correct answers. Citation source-overlap checks source identity, not claim entailment. Recorded Recall@5 uses graph-final evidence, not a separately captured first-stage ranking. Do not label these as official Kaggle scores or human judgments.

Observed source-grounding problems (not human ratings): the steel/car total double counts intermediates; real 2006 GDP is reported as 240000 instead of 312000; a follow-up can drop its session revenue override; a historical revised outturn is described as a forecast. The held-frozen pipeline was not changed to repair them during evaluation.

## Human evaluation
The two uploaded 25-row CSVs are saved unchanged in `results/golden_v1/ratings_Dhruv.csv` and `ratings_Rishitha.csv`. Both contain all 25 groundedness scores; model answers and reference fields match the original templates. Rater labels are reproduced as supplied. Aggregation is in `results/golden_v1/human_ratings_summary.json` and is reproducible with `tools/aggregate_human_ratings.py`.

| Measurement | Dhruv | Rishitha |
|---|---:|---:|
| Groundedness ratings completed | 25/25 | 25/25 |
| Mean groundedness (1–5) | 4.24 | 4.40 |
| Answers marked correct, as supplied | 20/25 | 20/25 |
| Citations marked supporting, as supplied | 41/43 | 42/43 |

Pooled mean groundedness: **4.32/5** across 50 ratings. Agreement within one point: **25/25 (100%)**. Exact groundedness agreement: **19/25 (76%)**. Correctness markings agree on all 25 answers. Citation support counts are source-level judgments, not a guarantee that every claim is entailed.

**Unresolved G25 status:** both raters marked the answer correct. The generated status is `false_premise`, while the frozen draft reference says `answered`. As-supplied correctness remains 20/25 per rater; requiring the frozen expected status yields 19/25 per rater. No rating, reference answer, status or model output was altered to resolve this ambiguity.

These ratings concern the final system only. Human semantic correctness of the dense baseline remains pending. Automatic baseline/final numeric scores above remain proxies. The questions were AI-assisted drafts created after development, not a pre-development holdout. Use `docs/HUMAN_EVALUATION.md` for the rubric. Original course PDFs remain in the private review packet, not Git.

## Kaggle evidence
Kaggle v2 (scored): 40 rows, 0 errors, 21.5 minutes, 10.9 GiB peak on a Tesla T4, public score 0.923, shown on the signed-in Kaggle v2 page. The original executed notebook was downloaded through the Kaggle UI and is archived unchanged as `notebooks/p1_rag.kaggle_v2.executed.ipynb` (37/37 code cells executed, 53 outputs, 0 error cells, every cell source matches the scored notebook); receipt in `results/kaggle_v2/notebook_export_receipt.json`. The API pull returns source only, so it is not used as the executed record.

Kaggle v4 (private check of the inline notebook, not submitted): 40 rows, 0 errors, 20.6 minutes, median 15.6 s per question, 10.9 GB peak on a Tesla T4. Its row digest equals v2 (`a4399d34…`) and its `submission.csv` is byte-identical to v2. The executed notebook downloaded through the Kaggle UI is archived unchanged as `notebooks/p1_rag.kaggle_v4.executed.ipynb` (20/20 code cells executed, 28 outputs, 0 error cells, every cell source matches the pushed notebook); receipts in `results/kaggle_v4/`. Version 3 failed during figure descriptions because of a builder bug (an inlined function-level import bound a parameter instead of the module function); it was fixed before v4 and produced no submission. No model rerun was used to reconstruct any output, and no tags or merges were made.
