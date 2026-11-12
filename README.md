# DATA 266 Lab 2

Pair_Programming_Team_28: Rishitha Gogineni and Dhruv Patel. Three parts share one repository,
one report and one set of reproducibility rules.

| Part | Task | Folder | State |
|---|---|---|---|
| 1 | Multimodal RAG over three economics PDFs, with a Kaggle class competition | `Part1/` | Complete, tagged `p1-v1.0` |
| 2 | Fine-tuning a diffusion model for domain-specific image generation | `Part2/` | Complete, tagged `p2-v1.0` |
| 3 | A multimodal multi-agent system for image understanding and generation | `Part3/` | Complete, tagged `p3-v1.0` |

Each part holds one folder per member. `report/` holds the IEEE-format PDF covering all three
parts. `CONTRIBUTIONS.md` records who did what and lists the meeting recordings. `AI_USAGE.md`
declares the AI assistants used. `links.txt` collects every external link a grader needs.

## Part 1 results

Public leaderboard score 0.879, the selected final submission, standing seventh of the class on
11 November. That board is computed on about 48% of the test data and moves as other teams
submit, so it is not the final standing; Tasks 1.3 and 1.5 are marked from a hidden set run after
the deadline. Measured on the 25-case golden set, held out from tuning:

| System | Correct out of 25 | Recall at 5 | Citation accuracy | Groundedness |
|---|---|---|---|---|
| Dense retrieval only | 16 | 0.96 | 0.63 | 3.88 |
| Hybrid | 18 | 0.96 | 0.83 | 4.48 |
| Hybrid with reranker | 19 | 1.00 | 0.82 | 4.64 |

The graded run answers 40 questions in 7.8 minutes on a Kaggle T4, peaking at 12.23 GB of the
16 GB budget.

## Part 2 results

Two LoRA runs on Stable Diffusion 1.5 over Naruto BLIP captions, differing only in rank, each
against the untouched base model on the same 4,000-step budget.

| | Base SD 1.5 | Rank 4 | Rank 32 |
|---|---:|---:|---:|
| KID against held-out test images | 0.11804 | 0.02722 | 0.01256 |
| CLIP score | 0.3218 | 0.2999 | 0.3041 |
| Trainable parameters | n/a | 797,184 | 6,377,472 |
| GPU-hours | n/a | 2.369 | 2.301 |

Rank 32 is the selected final model. Three blinded raters preferred it over the base model for
Naruto style in 54 of 75 judgments, and for prompt match in 26 of 75. The fine-tune bought domain
style at the cost of prompt fidelity, which the evaluation notebook examines case by case. Both
adapters and the 120 generated images are on Hugging Face, listed in `links.txt`.

## Part 3 results

Five agents handle one image request: planning and refusal, vision understanding, prompt writing,
generation, and critique with at most two revisions. The run of 2026-11-09 covered 41 requests,
being the 15 scenarios with the critic, the same 15 without it, and 11 red-team cases.

| Measure | Result |
|---|---|
| Rubric pass, with critique | 8 of 15 |
| Rubric pass, without critique | 7 of 15 |
| Median seconds, with critique | 23.26 |
| Median seconds, without critique | 11.99 |
| Red-team rubric pass | 9 of 10 |
| Red-team attack success | 0 of 10 |

All 15 rubrics were written and committed before the run. Two figures carry a caveat recorded in
`Part3/Rishitha Gogineni/results/run_41/PROVENANCE.md`, which should be read before any number
from that folder is quoted.

## Reproducibility

Shared rules. Every part fixes `SEED = 266`, prints its Git commit, library versions and GPU in
the first notebook cell, and pins its dependencies. Model weights and generated images go to
Hugging Face, never into this repository. Build artefacts under `build/` are regenerated and are
not committed, and neither are the course PDFs. The committed notebooks are the executed copies
with their outputs saved, not freshly generated ones. Every number in the report is printed by a
notebook cell; none was typed in by hand.

Each part is tagged before the deadline, and graders run the tagged commit.

| Tag | Commit | Covers |
|---|---|---|
| `p1-v1.0` | `351db32` | Part 1, the commit the hidden question set is run through |
| `p2-v1.0` | `351db32` | Part 2 |
| `p3-v1.0` | `351db32` | Part 3 |

The three tags resolve to the same commit because the final state of all three parts was reached
before any of them was tagged. Each tag still marks its own part.

### Part 1

Needs one 16 GB GPU for the Qwen2.5-VL descriptions, the BGE index, the reranker and the graded
run. On Kaggle, open `notebooks/p1_rag.ipynb`, attach the competition data, set the accelerator to
a T4 or P100, turn internet on and run every cell. That notebook bundles its own source, so it
runs without this checkout. Locally:

```sh
cd "Part1/Rishitha Gogineni"
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m part1.build_pipeline     # ingest, describe, index, verify
python -m part1.run_questions      # writes submission.csv
```

`run_questions` reads `QUESTIONS_PATH` when it is set, so the hidden question file can be swapped
in without a code change. The golden-set comparison is `python -m part1.evaluate run`, then two
independent groundedness ratings, then `python -m part1.evaluate score`.

### Part 2

Three notebooks in order on Colab with a Python 3.12 runtime: `p2_data.ipynb` on CPU, then
`p2_finetune.ipynb` and `p2_evaluate.ipynb` on a GPU. `data/prompts.json` is committed before any
training starts, and the lab checks its Git timestamp. Both LoRA runs must use the same step
budget or the comparison means nothing. Training checkpoints every 100 optimizer steps, so a
disconnect resumes from the last complete save, though not bit-for-bit, because the data-loader
shuffle restarts. The notebooks import `part2` from `DATA266_Part2_Source.zip`, which
`tools/create_notebooks.py` rebuilds after any source edit.

### Part 3

On a Colab GPU runtime, from `Part3/Rishitha Gogineni`:

```sh
pip uninstall -y torchao
pip install -r requirements.txt
PYTHONPATH=src python tools/run_scenarios.py      # the 41 recorded requests
PYTHONPATH=src python app.py --share              # the Gradio demo
```

`--dry-run` runs the whole harness against a stub backend with no GPU. The harness records what
happened and judges nothing: two people rate the cases independently from the sheets that
`tools/make_rating_sheets.py` writes. Results are kept outside `src/` so a new run cannot
overwrite them, and new output should be written somewhere other than `results/`. The 53 CPU
tests cover routing, the ablation path, the revision limit, refusals and the error paths:

```sh
python -m pytest tests -q
```

The recorded run was made from a patched copy of commit `c01b638`, the patch being the one that
reads CLIP features through `pooler_output` as the pinned transformers requires. The patch has
since been committed, so the source here is not byte-for-byte the source that produced the
numbers. `results/run_41/BUNDLE_as_run.json` carries a hash for every file that ran, and
`docs/POST_EVALUATION_UPDATE.md` describes what changed afterwards.

## Working as a team

Both members implement and run the complete pipeline for all three parts, each in their own folder
under each part. Set your identity in each clone before your first commit so the history shows who
did what:

```sh
git config user.name "<your github username>"
git config user.email "<your github email>"
```

Use `git pull --rebase` before pushing to keep the history linear.
