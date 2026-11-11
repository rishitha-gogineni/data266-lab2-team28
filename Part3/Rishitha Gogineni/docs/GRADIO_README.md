# Part 3 Gradio demo

The app runs the same five-agent pipeline as the harness. It trains nothing and does not
touch the frozen scenarios.

## Running it in Colab

Open `../notebooks/DATA266_Lab2_Part3_Gradio_Demo.ipynb` on a T4 or L4 runtime and run
the cells in order. It installs the pinned packages, checks the GPU and starts Gradio.

Demo output goes to a separate folder from the recorded run, so it cannot overwrite it.

## From the command line

From the project root, after installing and removing any preinstalled `torchao`:

```bash
PYTHONPATH=src python app.py --share
```

## What it shows

Pick a sample, press Load example, then Run agents. The app covers captioning, style
change, editing and domain-style generation with the Part 2 Rank 32 LoRA. The refusal
example is rejected by the Planner before any generation model loads.

The interface shows the Planner route, the description, the two vision answers, the
generated prompt, the model settings, the critique decisions, the run time, the revision
count and the full JSON trace. A refusal shows the reason and no image.

## Notes

The backend unloads one model before loading the next to keep peak memory within a T4.
That costs time. Live image quality can only be checked on a GPU, since the local tests
use a stub backend.

`--share` opens a temporary public URL, so personal or confidential images do not belong
in it.

The app and the patched CLIP backend are not the code that produced the recorded run. See
`POST_EVALUATION_UPDATE.md`.
