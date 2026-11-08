"""Generate the evaluation images and the side-by-side grids.

Every model answers the same 20 prompts at the same two seeds with the same sampler settings, so
differences between the grids come from the fine-tuning and nothing else. That is 40 images per
model and 120 in total across the base model and the two runs.

    python -m part2.generate                 # all three models
    python -m part2.generate --models base   # one of them

Images land in build/images/<model>/<prompt_id>_seed<n>.png and every one is recorded in
build/images/metadata.jsonl with its prompt, seed and model, which is the form the Hugging Face
dataset needs.
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
IMAGES = BUILD / "images"
PROMPTS = ROOT / "data" / "prompts.json"
BASE_MODEL = os.environ.get("BASE_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5")
SEEDS = (0, 1)
# Fixed for every model so the comparison is fair.
STEPS = int(os.environ.get("INFERENCE_STEPS", "30"))
GUIDANCE = float(os.environ.get("GUIDANCE_SCALE", "7.5"))
GRID_PROMPTS = 8


def load_prompts():
    persistent = BUILD / "prompts.json"
    if PROMPTS.exists() and persistent.exists() and PROMPTS.read_bytes() != persistent.read_bytes():
        raise RuntimeError("The local prompts do not match the fixed prompts saved in build/.")
    source = persistent if persistent.exists() else PROMPTS
    if not source.exists():
        raise FileNotFoundError("No prompts found. Run part2.prompts after data preparation.")
    return json.loads(source.read_text(encoding="utf-8"))


def pipeline_for(model, device, dtype):
    """The base pipeline, with a run's LoRA adapter loaded when one is named."""
    from diffusers import StableDiffusionPipeline

    # Keep the pipeline's built-in safety checker enabled so flagged imagery is masked
    # before it can be written to disk or published.
    pipe = StableDiffusionPipeline.from_pretrained(BASE_MODEL, torch_dtype=dtype)
    if pipe.safety_checker is None:
        raise RuntimeError("The loaded diffusion pipeline has no safety checker. "
                           "Generation is disabled rather than saving unchecked outputs.")
    if model != "base":
        adapter = BUILD / "models" / model
        if not adapter.exists():
            raise FileNotFoundError(f"{adapter} is missing; train {model} first")
        from peft import PeftModel
        pipe.unet = PeftModel.from_pretrained(
            pipe.unet, str(adapter), is_trainable=False
        )
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _read_records(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def generate(models=("base", "run1", "run2")):
    """Resume at the next missing image; append each completed result immediately."""
    import torch

    prompts = load_prompts()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    IMAGES.mkdir(parents=True, exist_ok=True)
    metadata_path = IMAGES / "metadata.jsonl"
    previous = _read_records(metadata_path)
    done = {(r["model"], r["prompt_id"], r["seed"]): r for r in previous
            if (IMAGES / r["file_name"]).is_file()}
    # If an image was lost but its metadata survived, remove its stale record.
    if len(done) != len(previous):
        metadata_path.write_text("".join(json.dumps(r) + "\n" for r in done.values()),
                                 encoding="utf-8")

    for model in models:
        pipe = pipeline_for(model, device, dtype)
        folder = IMAGES / model
        folder.mkdir(parents=True, exist_ok=True)
        for prompt in prompts:
            for seed in SEEDS:
                key = (model, prompt["id"], seed)
                if key in done:
                    continue
                generator = torch.Generator(device=device).manual_seed(seed)
                result = pipe(prompt["text"], num_inference_steps=STEPS,
                              guidance_scale=GUIDANCE, generator=generator)
                blocked = bool(result.nsfw_content_detected and
                               result.nsfw_content_detected[0])
                # If flagged, the pipeline substitutes a black image. Never save the original.
                picture = result.images[0]
                name = f"{prompt['id']}_seed{seed}.png"
                target = folder / name
                temporary = folder / (name + ".incomplete")
                picture.save(temporary, format="PNG")
                os.replace(temporary, target)
                record = {"file_name": f"{model}/{name}", "model": model,
                          "prompt_id": prompt["id"], "kind": prompt["kind"],
                          "prompt": prompt["text"], "seed": seed,
                          "inference_steps": STEPS, "guidance_scale": GUIDANCE,
                          "blocked_nsfw": blocked}
                with metadata_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                done[key] = record
            print(f"  {model} {prompt['id']} complete", flush=True)
        del pipe
        if device == "cuda":
            torch.cuda.empty_cache()

    records = list(done.values())
    counts = {m: sum(r["model"] == m for r in records) for m in models}
    blocked = sum(r.get("blocked_nsfw", False) for r in records)
    print(f"Saved {len(records)} records: {counts}; {blocked} safety-blocked images")
    return records


def grids(count=GRID_PROMPTS, models=("base", "run1", "run2"), seed=0):
    """One row per prompt, one column per model, so the three can be compared at a glance."""
    from PIL import Image, ImageDraw

    prompts = load_prompts()
    # Spread the rows across the three prompt kinds rather than taking the first eight.
    by_kind = {}
    for prompt in prompts:
        by_kind.setdefault(prompt["kind"], []).append(prompt)
    chosen, index = [], 0
    while len(chosen) < count:
        for kind in ("in_domain", "compositional", "out_of_domain"):
            if index < len(by_kind.get(kind, [])) and len(chosen) < count:
                chosen.append(by_kind[kind][index])
        index += 1

    cell, label = 256, 28
    sheet = Image.new("RGB", (cell * len(models), (cell + label) * len(chosen) + label), "white")
    draw = ImageDraw.Draw(sheet)
    for column, model in enumerate(models):
        draw.text((column * cell + 8, 8), model, fill="black")
    for row, prompt in enumerate(chosen):
        top = label + row * (cell + label)
        draw.text((8, top + cell + 6), f"{prompt['id']}: {prompt['text'][:80]}", fill="black")
        for column, model in enumerate(models):
            path = IMAGES / model / f"{prompt['id']}_seed{seed}.png"
            if path.exists():
                sheet.paste(Image.open(path).resize((cell, cell)), (column * cell, top))
    output = BUILD / "grids.png"
    sheet.save(output)
    print(f"Wrote {output} comparing {len(models)} models on {len(chosen)} prompts")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=["base", "run1", "run2"])
    parser.add_argument("--grids-only", action="store_true")
    args = parser.parse_args()
    if not args.grids_only:
        generate(tuple(args.models))
    grids(models=tuple(args.models))
