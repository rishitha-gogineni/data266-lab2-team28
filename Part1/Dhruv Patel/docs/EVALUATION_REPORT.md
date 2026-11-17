# Frozen Part 1 evaluation, Nov 16 2026

Source unchanged from e211dc7, scored Kaggle notebook239f25f. Question set committed at6cdea1b before this evaluation. AI-assisted draft: both members must verify original questions and reference answers; written after development, not a pre-development holdout. No teammate golden set was opened. No answer source was tuned on these results.

Laptop RTX5080, float16, process14GiBcap; the same warm cached ingestion/figure descriptions from nb_r3 for both variants. This is not a Kaggle timing benchmark and descriptions need not equal the scored Kaggle run. Models and generation are held fixed; retrieval differs. Dense mode uses only dense ranking, even though the common builder initializes an unused BM25 index. SQL/figure/answer-graph tools remain the same in both modes.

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
The legacy scorer tests whether expected numbers occur anywhere in an answer and ignores their sign. It can count a contradictory answer as correct. For example, the final steel/car answer incorrectly calls total output300 dollars while also mentioning200; its automatic fact check passes. Therefore22/25 is a numeric/status proxy, NOT22 semantically correct answers. Citation source-overlap checks source identity, not claim entailment. Recorded Recall@5 uses graph-final evidence, not a separately captured first-stage ranking. Do not label these as official Kaggle scores or human judgments.

Observed source-grounding problems (not human ratings): the steel/car total double counts intermediates; real2006GDP is reported as240000 instead of312000; a follow-up can drop its session revenue override; a historical revised outturn is described as a forecast. The held-frozen pipeline was not changed to repair them during evaluation.

## Human evaluation
Two independent25row forms are in results/golden_v1/ratings_Dhruv.csv and ratings_Rishitha.csv. All rating fields remain blank. Required: groundedness_1to5 for all final answers, both members. Optional semantic correctness and citation-support counts help replace proxy scores with actual judgments. Use docs/HUMAN_EVALUATION.md and the private review packet. The packet includes the original course PDFs, so it stays in private Storage, not Git.

After upload, tools/aggregate_human_ratings.py checks identity, unedited model answers and valid scores; it computes mean groundedness and fraction of paired ratings within one point without imputing missing values. Human-verified semantic correctness of both variants remains pending, not complete from automatic proxies.

## Kaggle evidence
Kaggle v2:40rows,0errors,21.5minutes,10.9GiB,0.923public score reported byDhruv. Raw artifacts and executed CPU audit are archived. API pull returns source-only; original executed Kaggle notebook export via UI is still pending. No tags or merges performed.
