"""Push the trained adapters and the generated images to Hugging Face.

The lab puts model weights and generated images on Hugging Face rather than in git, and asks for
a model card on the run chosen as final. Nothing here reads a token from the repository: log in
first with `huggingface-cli login`, or set HF_TOKEN in the environment.

    python -m part2.publish models --owner <your-hf-username>
    python -m part2.publish images --owner <your-hf-username>
    python -m part2.publish card   --owner <your-hf-username> --final run2
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
IMAGES = BUILD / "images"
BASE_MODEL = os.environ.get("BASE_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5")
from .data import DATASET, DATASETS
DATASET_REPO = DATASETS[DATASET]["repo"]


def summary(name):
    path = BUILD / "models" / f"{name}_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; train {name} first")
    return json.loads(path.read_text(encoding="utf-8"))


def results():
    path = BUILD / "results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def model_card(name, owner, final):
    """Half a page: base model, data, training settings, results, limitations, license."""
    run = summary(name)
    measured = results()
    if measured.get("selected_final") != final or final != name:
        raise ValueError("Choose the final model through part2.evaluate.finalize() first")
    kid = measured.get("kid", {}).get(name, {})
    clip = measured.get("clip_score", {}).get(name)
    lpips_score = measured.get("diversity_lpips", {}).get(name)
    memorized = measured.get("safety", {}).get("memorization", {}).get("max_similarity")

    def row(label, value):
        return f"| {label} | {value} |" if value is not None else ""

    return f"""---
base_model: {BASE_MODEL}
tags:
- stable-diffusion
- lora
- text-to-image
license: creativeml-openrail-m
datasets:
- {DATASET_REPO}
---

# {name}: LoRA fine-tune of Stable Diffusion 1.5

Produced for DATA 266 Lab 2 (SJSU, Fall 2026) by Pair_Programming_Team_28.

## Base model and data

Fine-tuned from `{BASE_MODEL}` at {run['resolution']}x{run['resolution']} on
`{DATASET_REPO}`. Images that could not be decoded and images duplicating one already kept were
removed, and the remainder split 90/10 with seed {run['seed']}. Only the training split was used;
the test split is held back for evaluation.

## Training settings

| Setting | Value |
|---|---|
| LoRA rank | {run['lora_rank']} |
| LoRA alpha | {run['lora_alpha']} |
| Trainable parameters | {run['trainable_parameters']:,} ({run['trainable_percent']}% of the UNet) |
| Learning rate | {run['learning_rate']} |
| Steps | {run['steps']} |
| Batch size | {run['batch_size']} (effective {run['effective_batch_size']}) |
| Epochs | {run['epochs']} |
| Precision | {run['precision']} |
| Peak GPU memory | {run['peak_gpu_gb']} GB |
| Training time | {run['training_seconds'] / 60:.1f} min ({run['gpu_hours']} GPU-hours) |
| Seed | {run['seed']} |

## Results

Measured against the base model on 20 fixed prompts, two seeds each.

| Measure | Value |
|---|---|
{row('KID vs held-out test images (lower is better)', kid.get('kid_mean'))}
{row('CLIP score, prompt against image', clip)}
{row('Diversity, mean LPIPS between seeds', lpips_score)}

## Limitations

The dataset is small and narrow, so the adapter imposes its style on prompts that have nothing to
do with the domain; out-of-domain prompts are where it visibly fails. Compositional prompts that
bind an attribute to one of several subjects are unreliable, as they are for the base model.
Captions are machine-generated and inherit whatever the captioner emphasised.

A memorization check compared ten in-domain generations with their nearest training image by CLIP
similarity{f'; the highest was {memorized}' if memorized is not None else ''}.

## License and intended use

The base model is released under CreativeML OpenRAIL-M. The training images depict copyrighted
characters, so **this adapter is for non-commercial research and coursework only** and must not
be used to produce or distribute material commercially.
"""


def push_models(owner, names=("run1", "run2")):
    from huggingface_hub import HfApi
    api = HfApi()
    for name in names:
        folder = BUILD / "models" / name
        if not folder.exists():
            print(f"  {folder} is missing; skipping {name}")
            continue
        repo = f"{owner}/data266-lab2-sd15-lora-{name}"
        api.create_repo(repo, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type="model")
        print(f"  pushed {name} to https://huggingface.co/{repo}")


def push_card(owner, final):
    from huggingface_hub import HfApi
    repo = f"{owner}/data266-lab2-sd15-lora-{final}"
    card = model_card(final, owner, final)
    path = BUILD / "models" / f"{final}_README.md"
    path.write_text(card, encoding="utf-8")
    HfApi().upload_file(path_or_fileobj=str(path), path_in_repo="README.md",
                        repo_id=repo, repo_type="model")
    print(f"  model card on https://huggingface.co/{repo}")


def push_images(owner):
    """Upload every generated image with its prompt, seed and model in the metadata."""
    from huggingface_hub import HfApi
    metadata = IMAGES / "metadata.jsonl"
    if not metadata.exists():
        raise FileNotFoundError(f"{metadata} is missing; run python -m part2.generate first")
    repo = f"{owner}/data266-lab2-part2-generations"
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", exist_ok=True, private=False)
    api.upload_folder(folder_path=str(IMAGES), repo_id=repo, repo_type="dataset")
    rows = sum(1 for line in metadata.read_text(encoding="utf-8").splitlines() if line)
    print(f"  pushed {rows} images to https://huggingface.co/datasets/{repo}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["models", "images", "card"])
    parser.add_argument("--owner", required=True, help="your Hugging Face username")
    parser.add_argument("--final", default=None, help="the final model chosen after evaluation")
    args = parser.parse_args()
    if args.what == "models":
        push_models(args.owner)
    elif args.what == "images":
        push_images(args.owner)
    else:
        selected = results().get("selected_final")
        if args.final is not None and args.final != selected:
            parser.error("--final differs from the selected model in build/results.json")
        if selected not in ("run1", "run2"):
            parser.error("select the final model through part2.evaluate.finalize before publishing a card")
        push_card(args.owner, selected)
