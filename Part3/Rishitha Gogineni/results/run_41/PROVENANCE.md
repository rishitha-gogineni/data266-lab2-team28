# DATA 266 Lab 2 Part 3: Review Package

This is the full Part 3 REVIEW package assembled from the updated Gradio source bundle and the saved Colab/Google Drive evidence. It is not the final team Canvas ZIP.

## Project code and notebooks

- `part3/` contains the five agents, typed shared state, orchestrator, corrected CLIP backend, Gradio `app.py`, requirements, input images, scenarios, red-team cases, tests and tools.
- `part3/notebooks/DATA266_Lab2_Part3_Experiment_and_Evaluation.ipynb` is the cleaned notebook preserving the existing experiment outputs.
- `part3/notebooks/DATA266_Lab2_Part3_Gradio_Demo.ipynb` is the cleaned notebook preserving the existing Gradio demo setup outputs.
- The last-run Colab notebooks are also retained under `evidence/original_colab_notebooks/` for provenance.

## Experiment and demonstration evidence

- `evidence/clipfix_full_20261109_221914/`: corrected 41-case run (15 scenarios with critique, 15 without critique, 11 red-team runs), JSON traces, images and completed rating CSVs.
- `evidence/clipfix_sty01_20261109_220622/`: separate one-case check.
- `evidence/gradio_demo/`: image-caption, editing/style, LoRA and safe-refusal demo traces and images.
- `evidence/gradio_strength_test/`: separate image-to-image strength 0.80 test with its own trace and images.
- `evidence/smoke_test/`: initial Qwen, image-generation, edit and CLIP smoke-test evidence.
- `evidence/environment.json` and `evidence/environment_versions.txt`: version information.

## Code provenance

The 41-case experiment was completed BEFORE the later Gradio critique, orchestration and prompt changes. The current `part3/src/` is the newer code, not necessarily the exact source used for the original 41-case experiment. Do not attribute old results to the new code or overwrite existing results. The change is described in `part3/POST_EVALUATION_UPDATE.md`.

The strength test used `PART3_STRENGTH=0.80`, while `part3/src/part3/config.py` still defaults to 0.60. The strength test is not a controlled head-to-head comparison.

`part3/README.md` and `part3/ARCHITECTURE.md` are updated to match the saved results and current post-evaluation implementation. `part3/SYSTEM_CARD.md`, `part3/SAFETY_ANALYSIS.md`, and a CPU regression suite were also added. The changes were made after the recorded experiment, and do not change that evidence.

`support/` contains the earlier standalone source and patch ZIPs needed by the uploaded-and-executed Gradio notebook. No GPU weights or training dataset are stored in this package; the Part 2 LoRA is loaded from its Hugging Face repository.

## Remaining checks before FINAL team submission

- Include and explain the computed Part 3 metrics in the combined report; account for differing reviewer provenance and the historical critic decision bug.
- The main two notebooks now have a first-code-cell provenance preflight executed locally on CPU when packaged, with those outputs explicitly labeled; rerun that cell on Colab for live GPU information. The saved experiment outputs are preserved.
- The README, architecture documentation, system card and red-team safety analysis have been drafted. Check them against the combined IEEE-format team PDF and add the final architecture figure.
- Verify both members' contribution and disclosure requirements, push the corrected source and `p3-v1.0` tag to GitHub, and keep the 41-case provenance clear.
- The final Canvas ZIP is separately named `Pair_Programming_Team_##.zip` and requires the team report PDF, `CONTRIBUTIONS.md`, `AI_USAGE.md` and `links.txt` with repository, tags, Hugging Face and Kaggle links.

Do not rerun the 41-case experiment just to inspect this package. `tools/make_rating_sheets.py` may overwrite completed rating CSVs if used in the wrong folder; treat the saved ratings as read-only.


## Saved-results evaluation added

The new executed notebook is at `part3/notebooks/DATA266_Lab2_Part3_Saved_Results_Evaluation.ipynb`. It reads saved JSON results and the two completed rating CSVs without running image models. Reproducible metrics are in `evaluation/evaluation_metrics.json`; the short report is `evaluation/EVALUATION_SUMMARY.md`.

The separate baseline review at `evaluation/DATA266_Part3_Baseline_Review.csv` contains 15 student-approved PASS/FAIL ratings (7 PASS and 8 FAIL). The initial ratings and wording were AI-assisted and should be disclosed in `AI_USAGE.md`. The updated evaluation notebook computes both success rates from the saved ratings. The critique-enabled review and baseline review have different rating provenance. The older experiment's final critic verdicts were affected by a revision-limit bug. Updated Gradio tests use later code and must not be merged into the original 41-request results.

## Review package corrections

Added 16 fast stub-backed regression tests (CPU only) and updated all main documentation. The unexecuted `part3/notebooks/p3_run.ipynb` was moved to `evidence/original_colab_notebooks/p3_run_unexecuted_source.ipynb`. The different, partially executed `p3_run.ipynb` already in evidence is preserved separately. See `SUBMISSION_CHECKLIST.md` for remaining manual or online tasks. The snapshot manifest before these packaging changes is retained in `evidence/source_bundle/BUNDLE_before_review_fixes.json`.
