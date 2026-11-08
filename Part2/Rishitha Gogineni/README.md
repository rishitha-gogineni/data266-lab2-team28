# DATA 266 Lab 2, Part 2: Diffusion Fine-Tuning

Rishitha Gogineni, Pair_Programming_Team_28.

Fine-tunes Stable Diffusion 1.5 on Naruto BLIP captions with two LoRA runs that differ only
in rank, and compares both against the untouched base model.

| | Base SD 1.5 | Run 1, LoRA rank 4 | Run 2, LoRA rank 32 |
|---|---:|---:|---:|
| KID vs held-out test images | 0.11804 | 0.02722 | 0.01256 |
| KID on a matched 12-image set | 0.11245 | 0.02670 | 0.01391 |
| CLIP score | 0.3218 | 0.2999 | 0.3041 |
| LPIPS between seeds | 0.6993 | 0.6941 | 0.6820 |
| Trainable parameters | n/a | 797,184 (0.093%) | 6,377,472 (0.737%) |
| GPU-hours | n/a | 2.369 | 2.301 |
| Peak GPU memory | n/a | 4.38 GB | 4.47 GB |

Run 2 is the selected final model. Three blinded raters preferred it over the base model for
Naruto style in 54 of 75 judgments (72%), and for prompt match in 26 of 75 (34.67%). The
fine-tune bought domain style at the cost of prompt fidelity; section 7 of the evaluation
notebook sets out the failure modes behind that number.

Every figure above is printed by a notebook cell. None was typed in by hand.

## Published

| | |
|---|---|
| Run 1 adapter, rank 4 | https://huggingface.co/Rishitha05479/data266-lab2-sd15-lora-run1 |
| Run 2 adapter, rank 32, final | https://huggingface.co/Rishitha05479/data266-lab2-sd15-lora-run2 |
| The 120 generated images | https://huggingface.co/datasets/Rishitha05479/data266-lab2-part2-generations |

The model card is on the run 2 repository. The Naruto characters are copyrighted, so both
adapters are for non-commercial research and coursework only. `PART2_SAFETY.md` covers the
license, the NSFW filter and the memorization check.

## Layout

```
data/        the 20 evaluation prompts, fixed and committed before training
src/part2/   data, prompts, train, generate, evaluate, matched_kid, publish
notebooks/   p2_data, p2_finetune, p2_evaluate, with their outputs saved
tests/       CPU unit tests for the data and prompt layers
tools/       notebook generator
build/       dataset, images, adapters and results; mostly outside Git
```

The executed notebooks are the deliverable. Read `p2_evaluate.ipynb` first: it carries the
grids, the metrics, the human evaluation and the failure analysis.

## Reproducing the run

1. `notebooks/p2_data.ipynb` on a CPU runtime. Cleans the dataset, splits it 90/10 with seed
   266, resizes to 512x512 and fixes the 20 prompts. Commit `data/prompts.json` before any
   training starts; the lab checks its Git timestamp.
2. `notebooks/p2_finetune.ipynb` on a GPU runtime. Run the 100-step calibration first and set
   `STEPS` from its measured rate. Both runs must use the same budget or the comparison is
   meaningless. We used 4,000.
3. `notebooks/p2_evaluate.ipynb`. Generates 20 prompts x 2 seeds x 3 models, then computes
   the metrics, the memorization check and the blinded evaluation packet.
4. Three raters fill the 25-pair sheet independently. Save each as
   `build/human_eval_<name>_filled.csv` and rerun the evaluation cell.

The notebooks import `part2` from `DATA266_Part2_Source.zip` rather than carrying the source
in a cell. Copy that ZIP to the root of My Drive once; the setup cell unpacks it to
`/content/part2_runtime` and points `build/` at `MyDrive/data266_part2_build`. Rebuild the ZIP
with `python tools/create_notebooks.py` after any source change, or the notebooks run stale
code.

Colab needs a Python 3.12 runtime (Runtime, then Change runtime type, then Runtime Version
`2026.07` or `2026.04`). The dependency lock has not been qualified against 3.13, and the
first cell checks this.

Training checkpoints every 100 optimizer steps under
`build/models/<run>_checkpoint/step_XXXXXXX`, each with optimizer and scaler state. Rerunning
the same command after a disconnect resumes from the latest complete save. Resume is not
bit-for-bit identical, because the data-loader shuffle restarts.

## Running the code directly

```bash
export PYTHONPATH=src
python -m part2.data
python -m part2.prompts
python -m part2.train --rank 4 --steps 100 --name calibration
```

```bash
PYTHONPATH=src python -m pytest -q tests
```

`requirements.txt` pins everything except torch and torchvision, which come from the platform.
Replacing Colab's CUDA build is the fastest way to break the runtime.

## Publishing

```bash
python -m part2.publish models --owner YOUR_HF_USERNAME
```

```bash
python -m part2.publish images --owner YOUR_HF_USERNAME
```

```bash
python -m part2.publish card --owner YOUR_HF_USERNAME
```

Authentication comes from `huggingface-cli login` or `HF_TOKEN`, never from a file in the
repo. The `card` command uses whichever run `part2.evaluate.finalize()` recorded, so it
cannot quietly assume rank 32 was best.

`ARCHITECTURE.md` has the processing flow. `CHANGES.md` records what was revised during the
Colab run and what the local tests do not cover.
