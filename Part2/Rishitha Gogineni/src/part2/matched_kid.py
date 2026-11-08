"""Compute KID on identical, unblocked in-domain prompt/seed pairs for all models.

Does not regenerate or overwrite images, or modify results.json.
Writes kid_matched.json into the experiment build directory.

Usage from the project environment:
    python -m part2.matched_kid

Alternatively, run this file from Colab (with Drive mounted) using runpy.run_path.
Use PART2_BUILD_DIR to override the automatic build directory selection.
"""

import json
import os
from pathlib import Path

MODELS = ("base", "run1", "run2")
ROOT = Path(__file__).resolve().parents[2]


def find_build():
    candidates = []
    override = os.environ.get("PART2_BUILD_DIR")
    if override:
        candidates.append(Path(override).expanduser())
    candidates.extend([
        ROOT / "build",
        Path("/content/drive/MyDrive/data266_part2_build"),
    ])
    for candidate in candidates:
        if (candidate / "images" / "metadata.jsonl").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate build/images/metadata.jsonl. Mount Google Drive "
        "or set PART2_BUILD_DIR to your saved data266_part2_build folder."
    )


BUILD = find_build()
IMAGES = BUILD / "images"


def records():
    source = IMAGES / "metadata.jsonl"
    return [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]


def usable(row):
    """Exclude any generation flagged by the built-in or secondary checker."""
    return not row.get("blocked_nsfw", False) and not row.get("safety_checker_flagged", False)


def matched_pairs(rows):
    """Return in-domain prompt/seed pairs usable across every model."""
    per_model = {
        model: {
            (row["prompt_id"], int(row["seed"]))
            for row in rows
            if row["model"] == model and row["kind"] == "in_domain" and usable(row)
        }
        for model in MODELS
    }
    shared = sorted(set.intersection(*(per_model[model] for model in MODELS)))
    return shared, per_model


def test_images():
    folder = BUILD / "data" / "test"
    lines = (folder / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    return [folder / json.loads(line)["file_name"] for line in lines if line.strip()]


def compute():
    import numpy as np
    import torch
    from PIL import Image
    from torchmetrics.image.kid import KernelInceptionDistance

    rows = records()
    shared, per_model = matched_pairs(rows)
    if len(shared) < 2:
        raise ValueError(f"Only {len(shared)} usable matched pairs; KID requires at least two")

    print(f"Matched set: {len(shared)} in-domain prompt/seed pairs usable in every model")
    for model in MODELS:
        excluded = per_model[model] - set(shared)
        print(f"  {model:5} had {len(per_model[model]):>2} usable, "
              f"{len(shared):>2} kept, {len(excluded):>2} dropped to match")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def tensors(paths):
        images = []
        for path in paths:
            with Image.open(path) as image:
                rgb = image.convert("RGB").resize((299, 299))
                pixels = np.array(rgb, dtype=np.uint8, copy=True)
                images.append(torch.from_numpy(pixels).permute(2, 0, 1))
        return torch.stack(images)

    real = tensors(test_images()).to(device)
    by_key = {(r["model"], r["prompt_id"], int(r["seed"])): r for r in rows}
    results = {}

    for model in MODELS:
        paths = [
            IMAGES / by_key[(model, prompt_id, seed)]["file_name"]
            for prompt_id, seed in shared
        ]
        subset_size = min(len(real), len(paths), 50)
        metric = KernelInceptionDistance(subset_size=subset_size, normalize=False).to(device)
        metric.update(real, real=True)
        metric.update(tensors(paths).to(device), real=False)
        # Fix TorchMetrics' random subset selection for a reproducible comparison.
        torch.manual_seed(266)
        if device == "cuda":
            torch.cuda.manual_seed_all(266)
        mean, std = metric.compute()
        results[model] = {
            "kid_mean": round(float(mean), 5),
            "kid_std": round(float(std), 5),
            "subset_size": subset_size,
            "generated": len(paths),
            "real": len(real),
        }
        print(f"  {model:5} KID {results[model]['kid_mean']:.5f} "
              f"(+/- {results[model]['kid_std']:.5f}) over {len(paths)} images")
        metric.reset()
        del metric

    output = {
        "method": "KID over identical unblocked in-domain prompt/seed pairs across all three models",
        "seed": 266,
        "matched_pairs": [{"prompt_id": p, "seed": s} for p, s in shared],
        "pairs": len(shared),
        "kid": results,
    }
    destination = BUILD / "kid_matched.json"
    destination.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved {destination}; results.json and all images are unchanged")
    return output


def report():
    """Display original usable-image KID beside the matched-image analysis."""
    original_path = BUILD / "results.json"
    original = json.loads(original_path.read_text(encoding="utf-8")).get("kid", {})
    matched_path = BUILD / "kid_matched.json"
    matched = json.loads(matched_path.read_text(encoding="utf-8")).get("kid", {}) if matched_path.exists() else {}
    print(f"{'model':8} {'Original usable-image KID':>28} {'Matched-image KID':>25}")
    for model in MODELS:
        a, b = original.get(model, {}), matched.get(model, {})
        left = f"{a.get('kid_mean')} (n={a.get('generated')})" if a else "-"
        right = f"{b.get('kid_mean')} (n={b.get('generated')})" if b else "-"
        print(f"{model:8} {left:>28} {right:>25}")


if __name__ == "__main__":
    compute()
    print()
    report()
