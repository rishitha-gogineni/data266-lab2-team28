# DATA 266 Lab 2

Pair_Programming_Team_28. Three parts share one repository, one report and one set of
reproducibility rules.

| Part | Task | Folder |
|---|---|---|
| 1 | Multimodal RAG over three economics PDFs, with a Kaggle class competition | `Part1/` |
| 2 | Fine tuning a diffusion model for domain specific image generation | `Part2/` |
| 3 | A multimodal multi agent system for image understanding and generation | `Part3/` |

`report/` holds the IEEE format PDF covering all three parts. `CONTRIBUTIONS.md` records who did
what and lists the meeting recordings. `AI_USAGE.md` declares the AI coding assistants used.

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

Parts 2 and 3 follow once their folders are populated.

## Executed notebooks

The course requires notebooks submitted with their outputs saved. `tools/create_notebooks.py`
writes a clean notebook for upload. After the final run, download the executed copy and commit it
over the clean one so the committed notebook carries its outputs. Run the generator after every
source edit, or the notebook will run stale code.

## Working as a team

Both members implement and run the complete pipeline for all three parts. Each part contains one
folder per member, holding that member's own implementation. Set your own identity in each clone
before your first commit so the history shows who did what:

```sh
git config user.name "<your github username>"
git config user.email "<your github email>"
```

Use `git pull --rebase` before pushing to keep the history linear.
