"""Prepare the captioned image dataset for fine-tuning.

Loads a captioned set from the Hugging Face hub, drops images that cannot be decoded and images
that duplicate one already kept, splits 90/10 with seed 266, resizes to the model's resolution and
writes both splits as image folders with a metadata file, which is the layout the diffusers
training script reads.

    python -m part2.data

Counts of what was removed are printed, because the lab asks for them.
"""
import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
SEED = 266
TEST_FRACTION = 0.10
RESOLUTION = int(os.environ.get("RESOLUTION", "512"))

# Each entry names the caption column and the word the compositional prompts use for a subject,
# so the same pipeline runs on either permitted dataset.
DATASETS = {
    "naruto": {"repo": "lambdalabs/naruto-blip-captions", "caption": "text", "subject": "character"},
    "pokemon": {"repo": "reach-vb/pokemon-blip-captions", "caption": "text", "subject": "creature"},
}
DATASET = os.environ.get("DATASET", "naruto")


def difference_hash(image, size=8):
    """A 64-bit perceptual hash: one bit per horizontally adjacent pixel pair that increases.

    Two images with the same hash are the same picture for our purposes, including re-encodings
    that differ byte for byte. Exact byte comparison would miss those.
    """
    small = image.convert("L").resize((size + 1, size), 3)
    pixels = list(small.getdata())
    bits = 0
    for row in range(size):
        offset = row * (size + 1)
        for column in range(size):
            bits = (bits << 1) | int(pixels[offset + column + 1] > pixels[offset + column])
    return bits


def prepare(limit=None):
    from datasets import load_dataset
    from PIL import Image

    spec = DATASETS[DATASET]
    print(f"Loading {spec['repo']}", flush=True)
    rows = load_dataset(spec["repo"], split="train")
    if limit:
        rows = rows.select(range(min(limit, len(rows))))
    total = len(rows)

    kept, seen, corrupt, duplicate, captionless = [], {}, 0, 0, 0
    for index in range(total):
        row = rows[index]
        caption = (row.get(spec["caption"]) or "").strip()
        try:
            image = row["image"]
            image.load()
            image = image.convert("RGB")
        except Exception:
            corrupt += 1
            continue
        if not caption:
            captionless += 1
            continue
        digest = difference_hash(image)
        if digest in seen:
            duplicate += 1
            continue
        seen[digest] = index
        kept.append((image, caption))

    print(f"Loaded {total}; removed {corrupt} unreadable, {duplicate} duplicate, "
          f"{captionless} without a caption; kept {len(kept)}", flush=True)
    if len(kept) < 500:
        raise ValueError(f"The lab requires at least 500 usable images; {len(kept)} remain")

    order = list(range(len(kept)))
    random.Random(SEED).shuffle(order)
    cut = round(len(order) * TEST_FRACTION)
    splits = {"test": order[:cut], "train": order[cut:]}

    for name, indexes in splits.items():
        folder = BUILD / "data" / name
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "metadata.jsonl").open("w", encoding="utf-8") as stream:
            for position, index in enumerate(indexes):
                image, caption = kept[index]
                # Square-crop first so resizing does not distort the subject.
                side = min(image.size)
                left, top = (image.width - side) // 2, (image.height - side) // 2
                square = image.crop((left, top, left + side, top + side))
                square = square.resize((RESOLUTION, RESOLUTION), Image.LANCZOS)
                file_name = f"{position:05d}.png"
                square.save(folder / file_name)
                stream.write(json.dumps({"file_name": file_name, "text": caption}) + "\n")
        print(f"  {name}: {len(indexes)} images at {RESOLUTION}x{RESOLUTION} in {folder}")

    summary = {
        "dataset": spec["repo"],
        "loaded": total,
        "removed_unreadable": corrupt,
        "removed_duplicate": duplicate,
        "removed_without_caption": captionless,
        "kept": len(kept),
        "train": len(splits["train"]),
        "test": len(splits["test"]),
        "resolution": RESOLUTION,
        "seed": SEED,
        "caption_words_mean": round(
            sum(len(caption.split()) for _, caption in kept) / len(kept), 1),
        "most_common_caption_words": Counter(
            word.lower() for _, caption in kept for word in caption.split()
            if len(word) > 3).most_common(15),
    }
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "most_common_caption_words"}, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None,
                        help="use only the first N rows, for a quick check")
    prepare(parser.parse_args().limit)
