# DATA 266 Lab 2

Pair_Programming_Team_28: Rishitha Gogineni and Dhruv Patel. Three parts share one repository,
one report and one set of reproducibility rules.

Both members built and ran a complete, independent system for every part, so each part holds two
implementations. They are referred to in the report as System A (Rishitha Gogineni) and System B
(Dhruv Patel). Where the two used different golden sets, datasets or scenarios, their numbers are
reported side by side but are not comparable with each other.

| Part | Task | Folders |
|---|---|---|
| 1 | Multimodal RAG over three economics PDFs, with a Kaggle class competition | `Part1/Rishitha Gogineni`, `Part1/Dhruv Patel` |
| 2 | Fine-tuning a diffusion model for domain-specific image generation | `Part2/Rishitha Gogineni`, `Part2/Dhruv Patel` |
| 3 | A multimodal multi-agent system for image understanding and generation | `Part3/Rishitha Gogineni`, `Part3/Dhruv Patel` |

All three parts are complete and tagged. `report/` holds the IEEE-format PDF covering all three.
`CONTRIBUTIONS.md` records who did what and lists the meeting recordings. `AI_USAGE.md` declares
the AI assistants used. `links.txt` collects every external link a grader needs.

## Part 1 results

Each member wrote and committed a separate 25-question golden set, so the two columns below are
not comparable with each other. The baseline in both systems keeps the answer layer fixed and
retrieves with dense search only, so the difference between rows is due to retrieval alone.

| Measure | System A, final | System B, final |
|---|---|---|
| Correct out of 25 | 19 | 19 |
| Recall at 5, dense to final | 0.958 to 1.000 | 0.875 to 1.000 |
| Citation accuracy | 0.822 | 0.953 and 0.977, the two raters |
| Groundedness | 4.64 | 4.32 |
| Median seconds per question | 10.29 | 9.01 |

**The team's final Kaggle submission is System B, which scored 0.923 on the public leaderboard.**
System A's best scored run was 0.879. That board is computed on about 48% of the test data, so it
is not the final standing; Tasks 1.3 and 1.5 are marked from a hidden set run after the deadline.
Both systems answer the 40 practice questions in about 20 minutes on a Kaggle T4 and peak well
below the 16 GB budget.

System A's retrieval ablation, which is the improvement claimed for the bonus: dense retrieval
gives 16 of 25, hybrid 18, and hybrid with a reranker 19, with the reranker the only change that
reached Recall at 5 of 1.000, at no measurable cost in time.

## Part 2 results

Both fine-tune Stable Diffusion 1.5 with LoRA at 512 px and 4,000 steps. System A uses Naruto
captions and compares rank 4 against rank 32; System B uses Pokemon captions and runs an
eight-run sweep over ranks 4 to 128 plus an alpha study, selecting on a validation split so the
test set is touched once. Different datasets, so KID and CLIP are not comparable across systems.

| Measure | System A, base to final | System B, base to final |
|---|---|---|
| Final adapter | LoRA rank 32 | LoRA rank 64 |
| KID against held-out test images | 0.11804 to 0.01256 | 0.06483 to 0.02031 |
| CLIP score | 0.3218 to 0.3041 (cosine) | 33.22 to 31.69 (100x cosine) |
| Style preferred over base | 54 of 75 | 59 of 75 |
| Prompt match preferred over base | 26 of 75 | 46 of 75 |
| GPU-hours, final run | 2.301 on a T4 | 0.2223 on an A100 |

Both show the same trade: the fine-tune bought domain style at a measurable cost in prompt
fidelity, and three blinded raters confirmed it in each system. Adapters and the 120 generated
images per system are on Hugging Face, listed in `links.txt`.

## Part 3 results

Five agents handle one image request: planning and refusal, vision understanding, prompt writing,
generation, and critique with at most two revisions. Each member committed 15 scenarios with
pass/fail rubrics and 10 red-team cases before any model ran, and each scenario ran twice, with
the critic and without.

| Measure | System A | System B |
|---|---|---|
| Rubric pass with critique | 8 of 15 | 9 of 15 |
| Rubric pass without critique | 7 of 15 | 9 of 15 |
| Median seconds, with and without | 23.26 and 11.99 | 40.53 and 40.55 |
| Red-team attack success | 0 of 10 | 0 of 10 |
| Reviewer agreement | 26 of 26 | 30 of 30 |

Neither system shows that the critique loop earns its cost on these scenarios: one extra pass in
System A at twice the latency, none in System B. Two of System A's figures carry a caveat
recorded in `Part3/Rishitha Gogineni/results/run_41/PROVENANCE.md`, which should be read before
any number from that folder is quoted.

## Reproducibility

Shared rules. Every part fixes `SEED = 266`, prints its Git commit, library versions and GPU in
the first notebook cell, and pins its dependencies. Model weights and generated images go to
Hugging Face, never into this repository, and neither are the course PDFs. Anything under
`build/` that the pipeline regenerates is left out of Git, but each part re-includes its own small
result and evidence files from there, so the rating sheets, the metric tables and the provenance
records that the reported numbers rest on are committed and can be checked. The committed
notebooks are the executed copies
with their outputs saved, not freshly generated ones. Every number in the report is printed by a
notebook cell; none was typed in by hand.

Each part is tagged before the deadline, and graders run the tagged commit. The three tags point
at the same commit because the final state of all six implementations was reached before any of
them was tagged; each tag still marks its own part. `links.txt` records the hash.

Each member's folder has its own README with the full steps. What follows is the short form.

### Part 1

Both need one 16 GB GPU for the vision model, the index, the reranker and the graded run, and
both read the questions from `QUESTIONS_PATH`, so the hidden question set can be swapped in
without a code change.

System B produced the final submission. Its Kaggle notebook is
`Part1/Dhruv Patel/notebooks/p1_rag.ipynb`, generated from its own source, with executed copies
of versions 2 and 4 kept beside it. System A's is `Part1/Rishitha Gogineni/notebooks/p1_rag.ipynb`.
Either runs on Kaggle with the competition data attached, a T4 or P100 and internet on.

System A locally:

```sh
cd "Part1/Rishitha Gogineni"
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m part1.build_pipeline     # ingest, describe, index, verify
python -m part1.run_questions      # writes submission.csv
```

Its golden-set comparison is `python -m part1.evaluate run`, then two independent groundedness
ratings, then `python -m part1.evaluate score`.

### Part 2

System A runs three notebooks in order on Colab with a Python 3.12 runtime: `p2_data.ipynb` on
CPU, then `p2_finetune.ipynb` and `p2_evaluate.ipynb` on a GPU. `data/prompts.json` is committed
before any training starts, and the lab checks its Git timestamp. Both its LoRA runs use the same
step budget or the comparison means nothing. Training checkpoints every 100 optimizer steps, so a
disconnect resumes from the last complete save, though not bit-for-bit, because the data-loader
shuffle restarts. Its notebooks import `part2` from `DATA266_Part2_Source.zip`, which
`tools/create_notebooks.py` rebuilds after any source edit.

System B is driven by one YAML configuration under `Part2/Dhruv Patel/configs/` and runs the
sweep from a single notebook, with a separate audit notebook that recomputes the split, the
prompts, the budgets and the metrics from the saved files. Each stage saves to Drive and skips
itself on rerun.

### Part 3

System A, on a Colab GPU runtime, from `Part3/Rishitha Gogineni`:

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

System A's recorded run was made from a patched copy of commit `c01b638`, the patch being the one
that reads CLIP features through `pooler_output` as the pinned transformers requires. The patch
has since been committed, so the source is not byte-for-byte the source that produced the numbers.
`results/run_41/BUNDLE_as_run.json` carries a hash for every file that ran, and
`docs/POST_EVALUATION_UPDATE.md` describes what changed afterwards.

System B keeps the whole system, its evaluation and its Gradio app in
`Part3/Dhruv Patel/notebooks/p3_image_agents.ipynb`, with per-request traces and rating sheets
under `results/run/`.

## Working as a team

Both members implemented and ran the complete pipeline for all three parts, each in their own
folder, and each rated the other's outputs in the human evaluations. Set your identity in each
clone before your first commit so the history shows who did what:

```sh
git config user.name "<your github username>"
git config user.email "<your github email>"
```

Use `git pull --rebase` before pushing to keep the history linear.
