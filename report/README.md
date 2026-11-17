# Lab 2 report

`Pair_Programming_Team_28_Report.pdf` is the IEEE-format report for all three parts (two-column IEEEtran, 11 pages). `Pair_Programming_Team_28_Report.docx` is the same text as an editable Word file.

Each part describes both members' implementations: System A (Rishitha Gogineni) and System B (Dhruv Patel).

## Where the numbers come from
Every number is copied from an executed notebook output in this repository:

| Part | System A | System B |
|---|---|---|
| 1 | `Part1/Rishitha Gogineni/notebooks/p1_evaluation.ipynb`, `p1_rag.ipynb` | `Part1/Dhruv Patel/notebooks/p1_results_and_safety.executed.ipynb`, `p1_rag.kaggle_v4.executed.ipynb` |
| 2 | `Part2/Rishitha Gogineni/notebooks/p2_data.ipynb`, `p2_finetune.ipynb`, `p2_evaluate.ipynb` | `Part2/Dhruv Patel/notebooks/p2_pokemon_lora.ipynb` |
| 3 | `Part3/Rishitha Gogineni/notebooks/DATA266_Lab2_Part3_Saved_Results_Evaluation.ipynb` | `Part3/Dhruv Patel/notebooks/p3_image_agents.ipynb` |

Kaggle scores come from the public leaderboard.

## Open items before submission
- Part 1, System B: the dense-baseline correctness and citation accuracy cells read "pending" until both members' baseline rating files are added and `p1_results_and_safety.ipynb` is rerun.
- Section V refers to `CONTRIBUTIONS.md` (meeting recordings) and `AI_USAGE.md` (tools used), which still need to be completed.
- The prose must be reviewed and edited by both members before submission (the course requires the report in our own words).

## Rebuilding
`latex/report.tex` builds with `pdflatex` (run it twice) on a TeX Live installation that includes IEEEtran. The architecture diagrams are Graphviz sources (`latex/fig/*.dot`, rendered with `dot -Tpdf` and `dot -Tpng`). The other figures are images taken from the executed Part 2 notebooks.
