# Lab 2 report

`Pair_Programming_Team_28_Report.pdf` is the IEEE-format report for all three parts (two-column IEEEtran, 17 pages). Part 1 takes about 5.5 pages, Part 2 about 6 and Part 3 about 4.5, under the course limit of 12 pages per part.

Each part describes both members' implementations: System A (Rishitha Gogineni) and System B (Dhruv Patel). Each part covers the task, both designs with architecture diagrams, the evaluation design, results tables (baseline vs final), an error analysis, and the safety analysis. Part 3 includes the system cards.

## Where the numbers come from
Every number is copied from an executed notebook output in this repository, or quoted from the committed golden sets, rating sheets and traces:

| Part | System A | System B |
|---|---|---|
| 1 | `Part1/Rishitha Gogineni/notebooks/p1_evaluation.ipynb`, `p1_rag.ipynb`, `evidence/answer_reviews_filled.csv` | `Part1/Dhruv Patel/notebooks/p1_results_and_safety.executed.ipynb`, `p1_rag.kaggle_v4.executed.ipynb`, `results/golden_v1/ratings_*.csv` |
| 2 | `Part2/Rishitha Gogineni/notebooks/p2_data.ipynb`, `p2_finetune.ipynb`, `p2_evaluate.ipynb` | `Part2/Dhruv Patel/notebooks/p2_pokemon_lora.ipynb` |
| 3 | `Part3/Rishitha Gogineni/notebooks/DATA266_Lab2_Part3_Saved_Results_Evaluation.ipynb`, `results/run_41/ratings/` | `Part3/Dhruv Patel/notebooks/p3_image_agents.ipynb`, `results/run/ratings/`, `results/run/results/` |

Kaggle scores come from the public leaderboard. Figures other than the architecture diagrams are images taken from the executed notebooks, with one exception: `latex/fig/p3a_edits.jpg` is a contact sheet built from six files in `Part3/Rishitha Gogineni/`, being the three edit inputs in `data/images/` (village_rooftop, photo_portrait, blurry_landscape) beside the three accepted outputs in `results/run_41/images/` (edt01, edt02 and edt03, with critique). The images are unaltered apart from being scaled to a common tile size.

## Open items before submission
- Part 1, System B: the dense-baseline correctness and citation accuracy cells read "pending" until both members' baseline rating files are added and `p1_results_and_safety.ipynb` is rerun.
- The System B prose is still as first drafted. C3.1 asks for each member's own words, so Dhruv's half needs the same pass the System A passages have had.
- Section V refers to `CONTRIBUTIONS.md` for the meeting recordings, which are not yet listed.

The PDF was rebuilt on 17 November from the current `latex/report.tex` and is 18 pages. The Word
file has been removed rather than left to disagree with it; `latex/` is the source of truth.

## Rebuilding
`latex/report.tex` builds with `pdflatex` (run it twice) on a TeX Live installation that includes IEEEtran. The architecture diagrams are Graphviz sources (`latex/fig/*.dot`, rendered with `dot -Tpdf` and `dot -Tpng`).
