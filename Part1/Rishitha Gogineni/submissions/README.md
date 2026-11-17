# Submissions

Kaggle submissions kept as a record of what was measured, not as deliverables. The selected
best scored run of this implementation is produced by `notebooks/p1_rag.ipynb` at tag `p1-v1.0`.
The team's final submission on the competition page is Dhruv Patel's version 4, at 0.923, under
`Part1/Dhruv Patel/`.

| File | Public score | Notes |
|---|---|---|
| `submission_run8.csv` | 0.850 | Baseline before the answer-completeness work |
| `submission_run10.csv` | 0.858 | Adds code-completed table values, informative not_found answers, longer "after YEAR" spans |
| `submission_run11.csv` | 0.879, best of these runs | Final run. Definition-aware retrieval, figure answers given their label and caption, a code-written ordering sentence for same-period comparisons, and conflict answers that name both sources |
| `submission_run10_cites_strict.csv` | not submitted | Run 10 with citations trimmed to the labelled source only; answers, statuses and figure references identical |
| `submission_run10_cites_moderate.csv` | not submitted | Run 10 with a lighter citation trim, same isolation |
| `submission_run6_*.csv`, `submission_run8_*.csv` | not submitted | Earlier citation variants |

The `cites_strict` and `cites_moderate` files exist to isolate the citation component: only the
citations column differs from their base run, so the score difference measures that column alone.
Generate them with `python tools/trim_citations.py <submission.csv> submissions <tag>`.
