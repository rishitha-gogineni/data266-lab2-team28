# DATA 266 Lab 2

Pair_Programming_Team_28: Rishitha Gogineni and Dhruv Patel. Three parts share one repository,
one report and one set of reproducibility rules.

| Part | Task | Folder | State |
|---|---|---|---|
| 1 | Multimodal RAG over three economics PDFs, with a Kaggle class competition | `Part1/` | Complete, tagged `p1-v1.0` |
| 2 | Fine-tuning a diffusion model for domain-specific image generation | `Part2/` | Not started |
| 3 | A multimodal multi-agent system for image understanding and generation | `Part3/` | Not started |

`report/` holds the IEEE-format PDF covering all three parts. `CONTRIBUTIONS.md` records who did
what and lists the meeting recordings. `AI_USAGE.md` declares the AI coding assistants used.

## Part 1 results

Public leaderboard score 0.879, the selected final submission, standing seventh of the
class on 11 November. That board is computed on about 48% of the test data and moves as
other teams submit, so it is not the final standing; Tasks 1.3 and 1.5 are marked from a
hidden set run after the deadline. Measured on the 25-case golden set, held out from
tuning:

| System | Correct out of 25 | Recall at 5 | Citation accuracy | Groundedness |
|---|---|---|---|---|
| Dense retrieval only | 16 | 0.96 | 0.63 | 3.88 |
| Hybrid | 18 | 0.96 | 0.83 | 4.48 |
| Hybrid with reranker | 19 | 1.00 | 0.82 | 4.64 |

The graded run answers 40 questions in 7.8 minutes on a Kaggle T4, peaking at 12.23 GB of the
16 GB budget. `Part1/Rishitha Gogineni/README.md` has the full numbers and how to reproduce them.

## Reproducibility

Every part fixes `SEED = 266`, prints its Git commit, library versions and GPU in the first
notebook cell, and pins its dependencies. Model weights and generated images go to Hugging Face,
never into this repository. Build artefacts under `build/` are regenerated from the source PDFs
and are not committed, and neither are the course PDFs themselves.

Each part is tagged before the deadline. Graders run the tagged commit.

| Tag | Covers |
|---|---|
| `p1-v1.0` | Part 1, the commit the hidden question set is run through |
| `p2-v1.0` | Part 2 |
| `p3-v1.0` | Part 3 |

## Running Part 1

Each member has their own implementation folder under `Part1/`. From inside one of them:

```sh
cd "Part1/Rishitha Gogineni"
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m part1.build_pipeline     # ingest, describe, index, verify
python -m part1.run_questions      # writes submission.csv
```

The model work, meaning the Qwen2.5-VL descriptions, the BGE index, the reranker and the graded
run, needs one 16 GB GPU. Use `notebooks/p1_rag.ipynb` from your folder on a Kaggle T4 or P100.
That notebook bundles the source, so it runs without this checkout.

## Executed notebooks

The course requires notebooks submitted with their outputs saved, so the committed notebooks are
the executed copies downloaded from Kaggle, not freshly generated ones.

`tools/create_notebooks.py` writes a clean notebook for upload and must be run after every source
edit, or the notebook will run stale code. It refuses to overwrite a notebook that already carries
saved outputs; pass `OVERWRITE_EXECUTED=1` when you genuinely want to replace an executed copy.

## Working as a team

Both members implement and run the complete pipeline for all three parts. Each part contains one
folder per member, holding that member's own implementation. Set your own identity in each clone
before your first commit so the history shows who did what:

```sh
git config user.name "<your github username>"
git config user.email "<your github email>"
```

Use `git pull --rebase` before pushing to keep the history linear.
