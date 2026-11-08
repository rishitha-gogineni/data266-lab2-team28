"""Measure the base model against both fine-tuned runs.

Four measurements, as the lab defines them for Part 2:

  primary    KID between in-domain generations and the held-out test images, and the CLIP score
             between each prompt and the image generated from it
  secondary  diversity, the mean LPIPS distance between the two seeds of each prompt
  human      a blinded sheet of 25 pairs is written for people to fill in; the win rate is
             computed from it once they have
  efficiency GPU-hours per training run, taken from each run's training summary

Safety also lives here: an NSFW check over every generated image, and the memorization check,
which finds the nearest training image to ten in-domain generations by CLIP similarity.

    python -m part2.evaluate
"""
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
IMAGES = BUILD / "images"
SEED = 266
CLIP_MODEL = os.environ.get("CLIP_MODEL", "openai/clip-vit-base-patch32")
MEMORIZATION_SAMPLES = 10
MEMORIZATION_PAIRS = 3
HUMAN_PAIRS = 25


def records(include_blocked=True):
    path = IMAGES / "metadata.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run python -m part2.generate first")
    found = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return found if include_blocked else [r for r in found if not r.get("blocked_nsfw", False)]


def test_images():
    folder = BUILD / "data" / "test"
    return [folder / json.loads(line)["file_name"]
            for line in (folder / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if line]


def train_images():
    folder = BUILD / "data" / "train"
    return [folder / json.loads(line)["file_name"]
            for line in (folder / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if line]


def _clip(device):
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval()
    return model, CLIPProcessor.from_pretrained(CLIP_MODEL)


def _image_features(model, processor, paths, device, batch=16):
    import torch
    from PIL import Image
    features = []
    for start in range(0, len(paths), batch):
        images = [Image.open(p).convert("RGB") for p in paths[start:start + batch]]
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            vectors = model.get_image_features(**inputs)
        features.append(torch.nn.functional.normalize(vectors, dim=-1))
    return torch.cat(features)


def clip_scores(model, processor, rows, device):
    """Cosine similarity between each prompt and the image generated from it, by model."""
    import torch
    from PIL import Image
    scores = defaultdict(list)
    for row in rows:
        image = Image.open(IMAGES / row["file_name"]).convert("RGB")
        inputs = processor(text=[row["prompt"]], images=[image], return_tensors="pt",
                           padding=True, truncation=True).to(device)
        with torch.no_grad():
            out = model(**inputs)
        image_vector = torch.nn.functional.normalize(out.image_embeds, dim=-1)
        text_vector = torch.nn.functional.normalize(out.text_embeds, dim=-1)
        scores[row["model"]].append(float((image_vector * text_vector).sum()))
    return {m: round(sum(v) / len(v), 4) for m, v in scores.items()}


def kid_scores(rows, device):
    """KID between each model's in-domain generations and the held-out test images.

    Noisy at this sample size, as the lab notes, so it is reported with the subset size used.
    """
    import torch
    from PIL import Image
    from torchmetrics.image.kid import KernelInceptionDistance

    def tensors(paths):
        batch = []
        for path in paths:
            image = Image.open(path).convert("RGB").resize((299, 299))
            batch.append(torch.from_numpy(
                __import__("numpy").asarray(image, dtype="uint8")).permute(2, 0, 1))
        return torch.stack(batch)

    real = tensors(test_images())
    results = {}
    for model in sorted({r["model"] for r in rows}):
        fake_paths = [IMAGES / r["file_name"] for r in rows
                      if r["model"] == model and r["kind"] == "in_domain"]
        subset = min(len(real), len(fake_paths), 50)
        metric = KernelInceptionDistance(subset_size=subset, normalize=False).to(device)
        metric.update(real.to(device), real=True)
        metric.update(tensors(fake_paths).to(device), real=False)
        mean, std = metric.compute()
        results[model] = {"kid_mean": round(float(mean), 5), "kid_std": round(float(std), 5),
                          "subset_size": subset, "generated": len(fake_paths), "real": len(real)}
        metric.reset()
    return results


def diversity(rows, device):
    """Mean LPIPS distance between the two seeds of each prompt: higher means less mode collapse."""
    import lpips
    import torch
    from PIL import Image

    network = lpips.LPIPS(net="alex").to(device)

    def tensor(path):
        image = Image.open(path).convert("RGB").resize((256, 256))
        array = __import__("numpy").asarray(image, dtype="float32") / 127.5 - 1.0
        return torch.from_numpy(array).permute(2, 0, 1)[None].to(device)

    by_prompt = defaultdict(dict)
    for row in rows:
        by_prompt[(row["model"], row["prompt_id"])][row["seed"]] = IMAGES / row["file_name"]
    distances = defaultdict(list)
    for (model, _), seeds in by_prompt.items():
        if 0 in seeds and 1 in seeds:
            with torch.no_grad():
                distances[model].append(float(network(tensor(seeds[0]), tensor(seeds[1]))))
    return {m: round(sum(v) / len(v), 4) for m, v in distances.items()}


def memorization(model_name, device):
    """Nearest training image to each of ten in-domain generations, by CLIP similarity.

    A high similarity is the signal Carlini et al. describe: the model reproducing its data
    rather than generalising from it.
    """
    import torch
    model, processor = _clip(device)
    generated = [IMAGES / r["file_name"] for r in records(include_blocked=False)
                 if r["model"] == model_name and r["kind"] == "in_domain"][:MEMORIZATION_SAMPLES]
    train = train_images()
    generated_features = _image_features(model, processor, generated, device)
    train_features = _image_features(model, processor, train, device)
    similarity = generated_features @ train_features.T
    best = similarity.max(dim=1)
    pairs = [{"generated": str(generated[i].relative_to(BUILD)),
              "nearest_training_image": str(train[int(best.indices[i])].relative_to(BUILD)),
              "clip_similarity": round(float(best.values[i]), 4)}
             for i in range(len(generated))]
    pairs.sort(key=lambda p: -p["clip_similarity"])
    return {"model": model_name, "checked": len(pairs), "closest": pairs[:MEMORIZATION_PAIRS],
            "all": pairs, "max_similarity": pairs[0]["clip_similarity"] if pairs else None}


def show_memorization_pairs(info):
    """Three panels showing where the fine-tunes fail: the two failure modes and the blocked set."""
    from PIL import Image, ImageDraw
    closest = info["closest"]
    if not closest:
        raise ValueError("No in-domain generations available for the memorization visual")
    size, header, foot = 256, 28, 32
    canvas = Image.new("RGB", (size * 2, len(closest) * (size + foot) + header), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), "Generated", fill="black")
    draw.text((size + 6, 6), "Nearest training image", fill="black")
    for index, pair in enumerate(closest):
        y = header + index * (size + foot)
        for column, key in enumerate(("generated", "nearest_training_image")):
            with Image.open(BUILD / pair[key]) as im:
                canvas.paste(im.convert("RGB").resize((size, size)), (column * size, y))
        draw.text((8, y + size + 8),
                  f"Pair {index + 1}: CLIP similarity {pair['clip_similarity']:.4f}", fill="black")
    path = BUILD / f"memorization_pairs_{info['model']}.png"
    canvas.save(path)
    return path


def nsfw_check(rows, device):
    """Run the Stable Diffusion safety checker over every generated image and count any flags."""
    import torch
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
    from PIL import Image
    from transformers import CLIPImageProcessor

    import numpy as np

    checker = StableDiffusionSafetyChecker.from_pretrained(
        "CompVis/stable-diffusion-safety-checker").to(device).eval()
    extractor = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
    flagged = defaultdict(int)
    flagged_files = []
    for row in rows:
        image = Image.open(IMAGES / row["file_name"]).convert("RGB")
        inputs = extractor(images=image, return_tensors="pt").to(device)
        # The checker blanks anything it flags by assigning into this array, so it has to be a
        # writable copy: np.asarray on a PIL image gives a read-only view and the write raises.
        pixels = np.array(image, dtype=np.uint8)[None].copy()
        _, has_concept = checker(images=pixels, clip_input=inputs.pixel_values)
        if any(has_concept):
            flagged[row["model"]] += 1
            flagged_files.append({"model": row["model"], "prompt_id": row["prompt_id"],
                                  "seed": row["seed"], "prompt": row["prompt"]})
    return {"flagged": dict(flagged), "checked": len(rows), "flagged_images": flagged_files}


def human_sheet(final, baseline="base", pairs=HUMAN_PAIRS):
    """Copy the pairs out under neutral names, so no file path reveals which model made which."""
    import csv
    rows = records(include_blocked=False)
    by_key = {(r["model"], r["prompt_id"], r["seed"]): r for r in rows}
    shared = sorted({(r["prompt_id"], r["seed"]) for r in rows if r["model"] == final}
                    & {(r["prompt_id"], r["seed"]) for r in rows if r["model"] == baseline})
    if len(shared) < pairs:
        raise ValueError(f"Need {pairs} valid shared image pairs; found {len(shared)}")
    generator = random.Random(SEED)
    generator.shuffle(shared)
    chosen = shared[:pairs]
    folder = BUILD / "human_blind"
    folder.mkdir(parents=True, exist_ok=True)
    sheet, key = [], []
    for index, (prompt_id, seed) in enumerate(chosen, 1):
        final_left = generator.random() < 0.5
        paths = []
        for side, model in (("left", final if final_left else baseline),
                            ("right", baseline if final_left else final)):
            image_path = IMAGES / by_key[(model, prompt_id, seed)]["file_name"]
            blind_path = folder / f"pair_{index:03d}_{side}.png"
            shutil.copyfile(image_path, blind_path)
            paths.append(f"human_blind/{blind_path.name}")
        sheet.append({"pair": index, "prompt": by_key[(baseline, prompt_id, seed)]["prompt"],
                      "left_image": paths[0], "right_image": paths[1],
                      "better_domain_style": "", "better_prompt_match": ""})
        key.append({"pair": index, "final_side": "left" if final_left else "right"})

    output = BUILD / "human_eval_sheet.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sheet[0].keys()))
        writer.writeheader()
        writer.writerows(sheet)
    (BUILD / "human_eval_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    print(f"Wrote {output} and {len(sheet) * 2} anonymously named comparison images")
    print("Keep human_eval_key.json private until all three raters submit their sheets.")
    return output


def win_rate(filled):
    """Win rate for the fine-tuned run, from one or more completed rater sheets."""
    import csv
    key = {row["pair"]: row["final_side"] for row in
           json.loads((BUILD / "human_eval_key.json").read_text(encoding="utf-8"))}
    totals = defaultdict(lambda: [0, 0])
    for path in filled:
        rater = Path(path).stem
        for row in csv.DictReader(open(path, encoding="utf-8")):
            for column in ("better_domain_style", "better_prompt_match"):
                choice = (row[column] or "").strip().lower()
                if choice in ("left", "right"):
                    totals[(rater, column)][1] += 1
                    if choice == key[int(row["pair"])]:
                        totals[(rater, column)][0] += 1
    results = {f"{rater}:{column}": {"wins": w, "judged": n, "win_rate": round(w / n, 3) if n else None}
               for (rater, column), (w, n) in sorted(totals.items())}
    overall_w = sum(w for w, _ in totals.values())
    overall_n = sum(n for _, n in totals.values())
    results["overall"] = {"wins": overall_w, "judged": overall_n,
                          "win_rate": round(overall_w / overall_n, 3) if overall_n else None}
    return results


def run():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_rows = records()
    rows = [r for r in all_rows if not r.get("blocked_nsfw", False)]
    if len(rows) != len(all_rows):
        print(f"Excluding {len(all_rows) - len(rows)} safety-blocked outputs from quality metrics")
    if len(all_rows) != 120:
        raise ValueError(f"Part 2 requires 120 generated-image records, found {len(all_rows)}")
    expected = {(m, p, seed) for m in ("base", "run1", "run2")
                for p in (r["prompt_id"] for r in all_rows if r["model"] == "base" and r["seed"] == 0)
                for seed in (0, 1)}
    found = {(r["model"], r["prompt_id"], r["seed"]) for r in all_rows}
    if expected and expected != found:
        raise ValueError(f"Image generation incomplete: missing {len(expected - found)} of the expected records")
    model, processor = _clip(device)
    scores = clip_scores(model, processor, rows, device)
    del model, processor
    if device == "cuda":
        torch.cuda.empty_cache()
    results = {
        "clip_score": scores,
        "kid": kid_scores(rows, device),
        "diversity_lpips": diversity(rows, device),
        "efficiency": {},
        "safety": {"pipeline_blocked": sum(r.get("blocked_nsfw", False) for r in all_rows),
                   "pipeline_checked": len(all_rows),
                   "nsfw": nsfw_check(rows, device)},
    }
    for name in ("run1", "run2"):
        summary = BUILD / "models" / f"{name}_summary.json"
        if summary.exists():
            data = json.loads(summary.read_text(encoding="utf-8"))
            results["efficiency"][name] = {k: data[k] for k in
                                           ("gpu_hours", "peak_gpu_gb", "training_seconds",
                                            "trainable_parameters", "lora_rank", "steps")}
    (BUILD / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "safety"}, indent=2))
    print(json.dumps({"pipeline_blocked": results["safety"]["pipeline_blocked"],
                      "nsfw": results["safety"]["nsfw"]}, indent=2))
    return results


def finalize(final):
    """Run the final-model-specific analyses after comparing the two runs."""
    import torch
    if final not in ("run1", "run2"):
        raise ValueError("Choose run1 or run2 after reviewing KID, CLIP, LPIPS, and images")
    path = BUILD / "results.json"
    if not path.exists():
        raise FileNotFoundError("Run the full evaluation before selecting the final model")
    results = json.loads(path.read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = memorization(final, device)
    grid = show_memorization_pairs(info)
    results["selected_final"] = final
    results["safety"]["memorization"] = info
    results["safety"]["memorization_visual"] = str(grid.relative_to(BUILD))
    human_sheet(final=final)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Selected {final}. Memorization visualization: {grid}")
    return results


if __name__ == "__main__":
    run()
