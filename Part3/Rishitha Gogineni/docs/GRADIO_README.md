# Part 3 Gradio Demo

This app uses the five-agent pipeline. It does not train models or change the frozen scenarios. The app is an addition to the original `part3_colab.zip`; the CLIP embedding calls in `backends.py` have the same three compatibility fixes used in the corrected 41-case run.

## Run in Google Colab

Open `notebooks/DATA266_Lab2_Part3_Gradio_Demo.ipynb`, use a T4 or L4 GPU, and run the cells in order. The notebook uploads the included ZIP, installs the pinned packages, checks the GPU, and starts Gradio.

The demo stores images and JSON traces under `MyDrive/DATA266_Part3_build/gradio_demo` so it cannot overwrite the corrected 41-case experiment.

## Demo examples

Select a sample and click Load example, then Run agents. The app supports image captioning, style change, editing, and domain-style generation using the Part 2 Rank 32 LoRA. The safe-refusal example is rejected by the Planner before a generation model is loaded.

The interface displays the Planner route, image description, answers to two vision questions, generated prompt, model information, critique decisions, run time, revision count, and JSON trace. A refusal displays a clear explanation and no output image.

The model backend unloads other models before loading the next one to reduce peak GPU memory on a T4. This may increase latency. Live image inference has to be verified on Colab because the local smoke tests use a stub backend.

`--share` creates a temporary public Gradio URL. Do not upload personal or confidential images to a publicly shared demo.

## Command-line launch

From the project root, after installation and removing any incompatible preinstalled `torchao`:

```bash
PYTHONPATH=src python app.py --share
```

## Provenance

The original source snapshot reported Git commit `c01b638`. The existing notebook also records later patch steps that have already been merged into this package. Do not apply those patches again to the packaged source. The existing notebook also records later patch steps that have already been merged into this package. Do not apply those patches again to the packaged source. This derived package has a patched CLIP backend and an added Gradio app; it is not identical to that commit. Create a new Git commit for the finished app and tag that actual commit when preparing the submission.
