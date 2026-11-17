# Part 2: Pokémon LoRA for Stable Diffusion 1.5 (Dhruv Patel)

Independent implementation for DATA 266 Lab 2, Part 2. Everything is in one notebook, with a second notebook that audits the saved run.

| File | What it is |
|---|---|
| `notebooks/p2_pokemon_lora.ipynb` | The whole part, executed with all outputs: data cleaning and split, fixed prompts, LoRA sweep, 120 images, KID / CLIP / LPIPS, safety and memorization checks, failure modes, human-evaluation sheet, versioned Hugging Face release |
| `notebooks/p2_audit.ipynb` | Re-checks the saved run with separate code (split, prompts, equal budgets, logs, images, recomputed metrics, release). Historical run: 51 PASS, 1 PENDING; later executed CPU appendix validates the received human ratings |
| `configs/pokemon_sweep.yaml` | The experiment config used for the run (it is also embedded in the notebook) |
| `configs/smoke.yaml` | 30-step version used to test the notebook end to end before the long run |
| `configs/evaluation_prompts.json` | The 20 prompts fixed before training (sha256 f5c23d07...) |
| `scripts/run_notebook.py` | Runs a notebook headless and saves outputs after every cell |
| `results/` | Tables copied from the run: sweep, test results, selection, release record, audit report |
| `archive_v1/` | First attempt (ranks 4 and 16, 1,500 steps), kept for comparison |

## How to run
On a GPU runtime with Google Drive mounted, open `notebooks/p2_pokemon_lora.ipynb` and run all cells. To run another experiment, edit the YAML in section 2 or set `P2_CONFIG=/path/to/config.yaml`. Every stage saves to Drive (`output_root` in the config) and skips itself when rerun, so a disconnected runtime resumes from its last checkpoint. Set `HF_TOKEN` to publish; without it the release cell is skipped. Run `notebooks/p2_audit.ipynb` afterwards.

## Setup
- Data: `reach-vb/pokemon-blip-captions` (revision 3790f29), 833 images, 0 removed. Split with seed 266: 685 train, 64 validation, 84 test. Recoloured copies of the same artwork stay on one side of the split.
- Base: `stable-diffusion-v1-5/stable-diffusion-v1-5` (revision 451f4fe), 512 px.
- Every run: 4,000 steps, batch 4, AdamW, learning rate 1e-4 with cosine decay after 200 warm-up steps, EMA 0.999, min-SNR weighting (gamma 5), caption dropout 0.1, horizontal flips.
- Sweep: ranks 4, 8, 16, 32, 64, 128 (alpha = rank), then alpha x0.5 and x2 at the best rank. Ranked on validation images only; the test set was used once, for the two finalists.
- Sampling: DDIM, 30 steps, guidance 7.5, seeds 0 and 1, safety checker on. Images the checker blacks out are counted and left out of every metric.

## Results (test set, from the notebook outputs)
| Model | KID | CLIP | LPIPS | Flagged |
|---|---|---|---|---|
| Base | 0.0648 | 33.22 | 0.841 | 0 / 40 |
| Rank 128 | 0.0236 | 32.02 | 0.750 | 5 / 40 |
| Rank 64 (final) | 0.0203 | 31.69 | 0.749 | 6 / 40 |

Final run: rank 64, alpha 64 (lower test KID of the two finalists). Peak GPU memory of any run was 7.44 GiB, measured on an A100 with PyTorch capped at 15 GiB; a run on an actual 16 GB card has not been done.

## Hugging Face
- Model: https://huggingface.co/dhruv1672/data266-pokemon-lora (tag `v2.1`; all sweep adapters, rank 64 loads by default)
- Images: https://huggingface.co/datasets/dhruv1672/data266-pokemon-generations (tag `v2.1`)
- Earlier tags: `v2.0` (same sweep, but blacked-out images were scored, which distorted the ranking), `v1.0` (first attempt).

## Still open
- Human ratings are complete: three submitted files, 25 blinded pairs each. Final-model preference: **59/75 (78.7%) for domain style**, **46/75 (61.3%) for prompt match**. Third rater anonymous. See [human evaluation](docs/HUMAN_EVALUATION.md), the original CSVs and receipts under `results/human_evaluation/`, and the executed CPU appendix in both notebooks.
- An actual 16 GB GPU validation remains pending; no GPU rerun was made for the human-rating update.
- Why halving alpha makes the safety checker fire much more often is not investigated.

## Licenses
Dataset card: CC-BY-NC-SA-4.0; Pokémon characters belong to their owners, so this is non-commercial coursework only. Base model and adapters: CreativeML OpenRAIL-M.
