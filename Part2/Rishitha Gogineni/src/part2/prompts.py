"""Build the fixed set of 20 evaluation prompts.

The lab requires the prompts to be settled before training ends, so this runs straight after the
data step and its output is committed. Ten come from test-set captions, which the training never
sees; five are out of domain; five are compositional.

    python -m part2.prompts
"""
import json
import random
import hashlib
from pathlib import Path

from .data import BUILD, DATASET, DATASETS, SEED

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "data" / "prompts.json"
IN_DOMAIN = 10

# Deliberately outside the dataset's subject matter, to show whether fine-tuning has cost the
# model its general ability.
OUT_OF_DOMAIN = [
    "a photograph of a rain-soaked city street at night, neon reflections on the pavement",
    "a wooden table with a bowl of fresh strawberries beside a folded newspaper",
    "an aerial view of a snow-covered mountain range under a clear sky",
    "a vintage typewriter on a desk next to an open notebook and a cup of coffee",
    "a close-up of a honeybee resting on a sunflower in bright daylight",
]

# Each names more than one subject or binds an attribute to a particular one, which is where
# text-to-image models usually fail.
COMPOSITIONAL = [
    "two {subject}s standing side by side, the one on the left in red and the one on the right in blue",
    "a {subject} holding a lantern in one hand and an open scroll in the other",
    "three {subject}s in a row, the tallest in the middle and the shortest on the right",
    "a {subject} sitting under a tree while another {subject} stands on a bridge behind it",
    "a {subject} in a green cloak over orange clothing, turned away from the viewer",
]


def test_captions():
    path = BUILD / "data" / "test" / "metadata.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run python -m part2.data first")
    return [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines() if line]


def choose_in_domain(captions, count=IN_DOMAIN):
    """Distinct test captions, chosen deterministically.

    Picking the longest distinct captions first favours prompts with enough detail to judge
    prompt alignment; the seeded shuffle keeps the choice reproducible rather than alphabetical.
    """
    unique = list(dict.fromkeys(caption.strip() for caption in captions if caption.strip()))
    unique.sort(key=lambda caption: (-len(caption.split()), caption))
    pool = unique[: count * 3]
    random.Random(SEED).shuffle(pool)
    return pool[:count]


def build():
    subject = DATASETS[DATASET]["subject"]
    prompts = (
        [{"id": f"in{index + 1:02d}", "kind": "in_domain", "text": text}
         for index, text in enumerate(choose_in_domain(test_captions()))]
        + [{"id": f"ood{index + 1:02d}", "kind": "out_of_domain", "text": text}
           for index, text in enumerate(OUT_OF_DOMAIN)]
        + [{"id": f"comp{index + 1:02d}", "kind": "compositional", "text": text.format(subject=subject)}
           for index, text in enumerate(COMPOSITIONAL)]
    )
    if len(prompts) != 20:
        raise ValueError(f"Expected 20 prompts, built {len(prompts)}")
    content = json.dumps(prompts, indent=2) + "\n"
    persistent = BUILD / "prompts.json"
    if persistent.exists() and persistent.read_text(encoding="utf-8") != content:
        raise RuntimeError("An earlier fixed prompt set exists in build/prompts.json. "
                           "Do not overwrite prompts after starting training.")
    PROMPTS.parent.mkdir(parents=True, exist_ok=True)
    PROMPTS.write_text(content, encoding="utf-8")
    BUILD.mkdir(parents=True, exist_ok=True)
    persistent.write_text(content, encoding="utf-8")
    (BUILD / "prompts.sha256").write_text(hashlib.sha256(content.encode()).hexdigest() + "\n")
    counts = {kind: sum(1 for p in prompts if p["kind"] == kind)
              for kind in ("in_domain", "out_of_domain", "compositional")}
    print(f"Wrote {PROMPTS} with {counts}")
    for prompt in prompts:
        print(f"  {prompt['id']:>7}  {prompt['text'][:96]}")
    return prompts


if __name__ == "__main__":
    build()
