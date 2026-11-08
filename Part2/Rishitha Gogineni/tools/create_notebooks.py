"""Create small Part 2 notebooks that load source code from a separate ZIP.

The source ZIP is copied into My Drive once for use across Colab sessions. Rebuild the ZIP
and notebooks together whenever source changes, otherwise notebooks will run stale code.

A notebook that already holds saved outputs is left alone, because the executed copy is the
deliverable and is what the release tag points at. Set OVERWRITE_EXECUTED=1 to replace one.

p2_evaluate.ipynb was extended by hand during the Colab run, so the executed copy there is
longer than what this file would generate and is the version to read. This generator only
scaffolds a fresh run.
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def source_commit():
    """The commit of the source being bundled, recorded here because the GPU machine has no checkout."""
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True)
    if result.returncode != 0:
        return "no-git"
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "requirements.txt", "data"],
                           cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return result.stdout.strip() + ("-dirty" if dirty else "")


def code(source):
    return {"cell_type": "code", "id": hashlib.sha256(("code:" + source).encode()).hexdigest()[:12],
            "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(True)}


def markdown(source):
    return {"cell_type": "markdown", "id": hashlib.sha256(("md:" + source).encode()).hexdigest()[:12],
            "metadata": {}, "source": source.splitlines(True)}


def has_outputs(path):
    if not path.exists():
        return False
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return any(cell.get("outputs") for cell in notebook.get("cells", []))


def save(name, cells):
    NOTEBOOKS.mkdir(exist_ok=True)
    path = NOTEBOOKS / name
    if has_outputs(path) and os.environ.get("OVERWRITE_EXECUTED") != "1":
        print(f"{path} keeps its saved outputs; set OVERWRITE_EXECUTED=1 to replace it")
        return
    path.write_text(json.dumps({
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                    "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(path)


RUN_INFO = '''import os, subprocess, sys, random, numpy as np
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
SEED = 266
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
SOURCE_COMMIT = "__SOURCE_COMMIT__"
live = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
print({"commit": live or SOURCE_COMMIT, "python": sys.version.split()[0], "numpy": np.__version__,
       "torch": torch.__version__, "cuda": torch.version.cuda,
       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
       "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else None,
       "seed": SEED})
if (live or SOURCE_COMMIT) in ("no-git", ""):
    print("WARNING: No source Git commit is recorded. Commit and regenerate before final submission.")
if "google.colab" in sys.modules and sys.version_info >= (3, 13):
    raise RuntimeError("This pinned environment targets Python 3.12. In Colab use "
                       "Runtime > Change runtime type > Runtime Version: 2026.07 or 2026.04, "
                       "then reconnect and restart from the first cell.")'''


def bundled_files(extra=()):
    """Retained for checking what ships in the separate source ZIP, not embedding in cells."""
    files = list((ROOT / "src" / "part2").glob("*.py")) + [ROOT / "requirements.txt"]
    files += [ROOT / name for name in extra if (ROOT / name).exists()]
    return {str(path.relative_to(ROOT)): path.read_text(encoding="utf-8") for path in sorted(files)}


PERSIST = '''# On a free Colab session the filesystem is wiped when the session ends, so build/ lives on
# Google Drive: the prepared images survive into the training session, and the training
# checkpoints survive a disconnect. Elsewhere this cell does nothing.
from pathlib import Path
import os, sys
if "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")
    store = Path("/content/drive/MyDrive/data266_part2_build")
    store.mkdir(parents=True, exist_ok=True)
    print(f"build/ will live in {store}")
    PERSISTENT_BUILD = str(store)
else:
    PERSISTENT_BUILD = None
    print("Not on Colab; build/ stays local")'''

INSTALL = '''# torch and torchvision are left alone: the platform's build has to keep matching its driver.
import subprocess, sys
packages = [line.strip() for line in open("requirements.txt", encoding="utf-8")
            if line.strip() and not line.startswith("#")]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])
import torch
print({"torch": torch.__version__, "cuda": torch.version.cuda,
       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})'''


def link_build():
    return '''# Point build/ at the Drive folder when there is one, so nothing is lost with the session.
import os
from pathlib import Path
target = Path("build")
if PERSISTENT_BUILD and not target.is_symlink():
    if target.exists():
        # Never silently delete local files when switching to Drive persistence.
        if target.is_dir() and not any(target.iterdir()):
            target.rmdir()
        else:
            raise RuntimeError("Existing build/ contains files. Copy them to Drive before linking.")
    os.symlink(PERSISTENT_BUILD, target)
print(f"build -> {os.path.realpath('build') if target.exists() else 'not created yet'}")'''


BOOTSTRAP = '''from pathlib import Path
import hashlib, importlib, os, shutil, sys, zipfile

# The source code is a small separate ZIP, not thousands of embedded notebook lines.
SOURCE_NAME = "DATA266_Part2_Source.zip"
RUNTIME = Path(os.environ.get(
    "PART2_RUNTIME_DIR",
    "/content/part2_runtime" if "google.colab" in sys.modules
    else str(Path.home() / "data266_part2_runtime")
))
locations = [Path("/content/drive/MyDrive") / SOURCE_NAME,
             Path("/content") / SOURCE_NAME, Path.cwd() / SOURCE_NAME,
             RUNTIME / SOURCE_NAME]
source_zip = next((p for p in locations if p.is_file()), None)
if source_zip is None and "google.colab" in sys.modules:
    from google.colab import files as colab_files
    print(f"Upload {SOURCE_NAME} (included with the revised project).")
    uploaded = colab_files.upload()
    if SOURCE_NAME in uploaded:
        source_zip = Path.cwd() / SOURCE_NAME
if source_zip is None or not source_zip.is_file():
    raise FileNotFoundError(
        f"Missing {SOURCE_NAME}. Place it in My Drive (root), or upload it when prompted."
    )
RUNTIME.mkdir(parents=True, exist_ok=True)
# Keep a local copy so the setup cell is safe to rerun after os.chdir(RUNTIME).
local_copy = RUNTIME / SOURCE_NAME
if source_zip.resolve() != local_copy.resolve():
    shutil.copy2(source_zip, local_copy)
with zipfile.ZipFile(local_copy) as archive:
    for member in archive.infolist():
        if member.is_dir():
            continue
        destination = (RUNTIME / member.filename).resolve()
        if not destination.is_relative_to(RUNTIME.resolve()):
            raise ValueError(f"Unexpected ZIP entry: {member.filename}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, destination.open("wb") as target:
            shutil.copyfileobj(source, target)
assert (RUNTIME / "requirements.txt").is_file()
assert (RUNTIME / "src/part2/train.py").is_file()
if str(RUNTIME / "src") not in sys.path:
    sys.path.insert(0, str(RUNTIME / "src"))
for name in list(sys.modules):
    if name == "part2" or name.startswith("part2."):
        del sys.modules[name]
importlib.invalidate_caches()
os.chdir(RUNTIME)
print(f"Loaded source from {source_zip}")
print(f"Source SHA256: {hashlib.sha256(source_zip.read_bytes()).hexdigest()}")
print(f"Runtime: {RUNTIME}")
'''


def unpack(bundle=None):
    return BOOTSTRAP


def link_build():
    return '''# Save outputs/checkpoints in Drive, not in Colab's temporary runtime.
from pathlib import Path
import os
output_dir = RUNTIME / "build"
if PERSISTENT_BUILD:
    persistent = Path(PERSISTENT_BUILD).resolve()
    if output_dir.is_symlink():
        if output_dir.resolve() != persistent:
            raise RuntimeError(f"build/ points to {output_dir.resolve()}, expected {persistent}")
    else:
        if output_dir.exists():
            if output_dir.is_dir() and not any(output_dir.iterdir()):
                output_dir.rmdir()
            else:
                raise RuntimeError("Existing build/ contains files. Preserve them before linking to Drive.")
        os.symlink(persistent, output_dir, target_is_directory=True)
else:
    output_dir.mkdir(parents=True, exist_ok=True)
print(f"build -> {output_dir.resolve()}")
print("Existing training images:", (output_dir / "data/train/metadata.jsonl").exists())
print("Existing test images:", (output_dir / "data/test/metadata.jsonl").exists())
print("Fixed prompts:", (output_dir / "prompts.json").exists())
'''


CHECK_DATA = 'from pathlib import Path\nimport json\nfrom part2.data import prepare, SEED, RESOLUTION, DATASET, DATASETS\n\nbuild_dir = Path("build")\nsummary_file = build_dir / "data_summary.json"\ntrain_dir = build_dir / "data" / "train"\ntest_dir = build_dir / "data" / "test"\n\ndef validate_existing_data(summary):\n    expected_dataset = DATASETS[DATASET]["repo"]\n    if summary.get("dataset") != expected_dataset:\n        raise ValueError(f"Saved dataset {summary.get(\'dataset\')} differs from selected {expected_dataset}")\n    if summary.get("seed") != SEED or summary.get("resolution") != RESOLUTION:\n        raise ValueError("Existing data uses a different seed or resolution; do not mix experiments")\n    if summary.get("kept", 0) < 500:\n        raise ValueError("The assignment requires at least 500 usable images")\n    if summary["train"] + summary["test"] != summary["kept"]:\n        raise ValueError("Dataset summary has inconsistent split counts")\n    for name, folder in (("train", train_dir), ("test", test_dir)):\n        metadata = folder / "metadata.jsonl"\n        if not metadata.is_file():\n            raise FileNotFoundError(f"Missing {metadata}; stop rather than overwrite an incomplete dataset")\n        records = [json.loads(line) for line in metadata.read_text(encoding="utf-8").splitlines() if line.strip()]\n        if len(records) != summary[name]:\n            raise ValueError(f"{name} metadata has {len(records)} records; expected {summary[name]}")\n        image_files = {p.name for p in folder.glob("*.png")}\n        referenced = {record["file_name"] for record in records}\n        if len(referenced) != len(records) or not referenced.issubset(image_files):\n            raise ValueError(f"{name} has duplicated names or missing image files; stop before training")\n    print(f"Verified {summary[\'train\']} train and {summary[\'test\']} test images; seed {SEED}, {RESOLUTION}x{RESOLUTION}.")\n\nif summary_file.is_file():\n    # Existing outputs are valuable evidence. Never re-split or rewrite them just to run setup again.\n    summary = json.loads(summary_file.read_text(encoding="utf-8"))\n    validate_existing_data(summary)\n    print("Reusing the completed data preparation in Google Drive; no dataset regenerated.")\nelse:\n    if any((p.exists() for p in (train_dir, test_dir, build_dir / "prompts.json"))):\n        raise RuntimeError("Some prepared files exist but data_summary.json is missing. "\n                           "Inspect the Drive folder before attempting another preparation run.")\n    summary = prepare()\n    validate_existing_data(summary)\n'

CHECK_PROMPTS = 'from pathlib import Path\nfrom collections import Counter\nimport hashlib, json, shutil\nfrom part2.prompts import build as build_prompts, test_captions\n\nsaved_prompts = Path("build/prompts.json")\nlocal_prompts = Path("data/prompts.json")\nif saved_prompts.exists():\n    if local_prompts.is_file() and local_prompts.read_bytes() != saved_prompts.read_bytes():\n        raise RuntimeError("Local prompts differ from the fixed Drive prompts; do not modify test prompts")\n    local_prompts.parent.mkdir(parents=True, exist_ok=True)\n    shutil.copyfile(saved_prompts, local_prompts)\n    prompts = json.loads(saved_prompts.read_text(encoding="utf-8"))\n    print("Reused frozen prompts from Google Drive; no prompts regenerated.")\nelif local_prompts.is_file():\n    saved_prompts.parent.mkdir(parents=True, exist_ok=True)\n    shutil.copyfile(local_prompts, saved_prompts)\n    prompts = json.loads(saved_prompts.read_text(encoding="utf-8"))\n    print("Restored fixed prompts from local data/prompts.json to build/prompts.json.")\nelse:\n    prompts = build_prompts()\n\nkinds = Counter(p["kind"] for p in prompts)\nexpected = {"in_domain": 10, "out_of_domain": 5, "compositional": 5}\nif len(prompts) != 20 or dict(kinds) != expected:\n    raise ValueError(f"Wrong prompt breakdown: {dict(kinds)}")\nif len({p["id"] for p in prompts}) != 20 or any(not p["text"].strip() for p in prompts):\n    raise ValueError("Prompt IDs must be unique and every prompt must contain text")\ntest_set = set(test_captions())\nif not all(p["text"] in test_set for p in prompts if p["kind"] == "in_domain"):\n    raise ValueError("All 10 in-domain prompts must come from the held-out test captions")\ndigest = hashlib.sha256(saved_prompts.read_bytes()).hexdigest()\nchecksum = Path("build/prompts.sha256")\nif checksum.is_file() and checksum.read_text(encoding="utf-8").strip() != digest:\n    raise RuntimeError("The saved prompt SHA256 differs from the original fixed prompt set")\nchecksum.write_text(digest + "\\n", encoding="utf-8")\nprint(f"Verified {len(prompts)} prompts: {dict(kinds)}")\nprint(f"Fixed prompt SHA256: {digest}")\nprint("Keep the Git-committed data/prompts.json and this Drive copy unchanged for both runs.")\nfrom IPython.display import FileLink, display\ndisplay(FileLink("data/prompts.json"))\n'

def make_data():
    save("p2_data.ipynb", [
        code(RUN_INFO.replace("__SOURCE_COMMIT__", source_commit())),
        markdown("# Part 2 data preparation\n\nCleans Naruto BLIP Captions, splits it 90/10 with seed 266, resizes to 512x512, and freezes\nthe 20 evaluation prompts. CPU is enough for all of it.\n\nRerunning is safe. Where an output already exists this checks it instead of overwriting it,\nso a second run cannot quietly change the split.\n"),
        markdown("## Drive and the source archive\n\nThis needs the same `DATA266_Part2_Source.zip` that the training notebook uses. Put it in the\nroot of My Drive, or upload it when the cell asks. The runtime unpacks to\n`/content/part2_runtime` and `build/` points at `MyDrive/data266_part2_build/`, so images and\nJSON written by an earlier session are picked up again rather than rebuilt.\n"),
        code(PERSIST),
        code(unpack()),
        code(link_build()),
        markdown("## Dependencies\n\nThe same pinned versions the training notebook uses.\n"),
        code(INSTALL),
        markdown("## Prepare or check the dataset\n\nOn a first run this cleans and splits the data. If `data_summary.json` is already present it\ncounts the images and compares the metadata instead, leaving the 1,099 training and 122 test\nimages alone. Partial or contradictory data raises an error rather than silently changing the\nsplit.\n"),
        code(CHECK_DATA),
        markdown("## Fix the 20 evaluation prompts\n\nTen come from held-out test captions, five are out of domain and five are compositional. An\nexisting set is reused and verified, then copied to `data/prompts.json`. Commit that file\nbefore training starts, since the lab checks its Git timestamp.\n"),
        code(CHECK_PROMPTS),
        markdown("## What is in the dataset, and what is wrong with it\n\nNaruto BLIP Captions is a narrow slice of a single anime, so nothing learned here should be\nexpected to carry over to photographs or to other art styles.\n\nTwo limitations are worth naming. The captions are written by BLIP rather than by people and\naverage about 8.9 words, too short to describe how characters relate to each other, so the\nmodel gets almost no supervision on composition. And the set is dominated by single-character\nportraits, which is the likely reason multi-subject prompts fail later on.\n\nThe cleaning and split counts printed below are the ones the report quotes.\n"),
        code("import json\n"
             "print(json.dumps(summary, indent=2))\n"
             "print('IMPORTANT: Keep the original executed notebook as evidence of the completed CPU run.')\n"
             "print('No need to rerun data preparation before GPU calibration.')"),
    ])


def make_finetune():
    save("p2_finetune.ipynb", [
        code(RUN_INFO.replace("__SOURCE_COMMIT__", source_commit())),
        markdown("# Part 2 fine-tuning\n\nTwo LoRA runs over the same data and the same step budget. Rank is the only thing that\ndiffers between them. Run the data notebook first.\n"),
        markdown("## Storage and source\n\nPrepared images and checkpoints live in `MyDrive/data266_part2_build/`. Copy\n`DATA266_Part2_Source.zip` into the root of My Drive once; otherwise the setup cell opens an\nupload picker.\n\nRun setup and calibration first. Do not start both training cells yet.\n"),
        code(PERSIST),
        code(unpack()),
        code(link_build()),
        markdown("## Dependencies\n\nThe same pinned versions the training notebook uses.\n"),
        code(INSTALL),
        markdown("## Calibration\n\nA short run measures steps per second and peak memory on whichever GPU Colab handed out, so\nthe step budget comes from a measurement rather than a guess.\n"),
        code("""import torch
assert torch.cuda.is_available(), "Select a GPU runtime before starting training."
from pathlib import Path
assert Path("build/prompts.json").exists(), "Prepare and Git-commit the fixed prompts first."
from part2.train import train
calibration = train(rank=4, steps=100, name="calibration", accumulate=4)"""),
        markdown("## Choose the step budget\n\nSet `STEPS` from the calibration figure and the time available. Both runs take the same\nnumber, otherwise the comparison between them means nothing.\n"),
        code("""STEPS = 4000   # set deliberately, then left alone for both runs
rate = calibration["steps"] / calibration["training_seconds"]
print({"steps_per_second": round(rate, 3),
       "projected_minutes_per_run": round(STEPS / rate / 60, 1),
       "projected_for_both_runs": round(2 * STEPS / rate / 60, 1),
       "peak_gpu_gb_at_rank_4": calibration["peak_gpu_gb"]})"""),
        markdown("## Run 1: LoRA rank 4\n"),
        code("""run1 = train(rank=4, steps=STEPS, name="run1", accumulate=4)"""),
        markdown("## Run 2: LoRA rank 32\n\nSame data, same step budget. Only the rank changes.\n"),
        code("""run2 = train(rank=32, steps=STEPS, name="run2", accumulate=4)"""),
        markdown("## Training cost\n\nTrainable parameters, learning rate, steps, batch size, peak GPU memory and wall-clock time\nfor both runs, which is the table Task 2.2.2 asks for.\n"),
        code("""import pandas as pd
columns = ["run", "lora_rank", "trainable_parameters", "trainable_percent", "learning_rate",
           "steps", "batch_size", "effective_batch_size", "epochs", "peak_gpu_gb",
           "training_seconds", "gpu_hours", "final_loss"]
table = pd.DataFrame([run1, run2])[columns]
display(table)
table.to_csv("build/training_table.csv", index=False)"""),
    ])


def make_evaluate():
    save("p2_evaluate.ipynb", [
        code(RUN_INFO.replace("__SOURCE_COMMIT__", source_commit())),
        markdown("# Part 2 generation and evaluation\n\nGenerates the 120 images, builds the "
                 "comparison grid, and measures KID, CLIP score, diversity, safety and "
                 "memorization. Needs both runs to have finished.\n"),
        markdown("## Storage\n"),
        code(PERSIST),
        code(unpack()),
        code(link_build()),
        markdown("## Dependencies\n\nThe same pinned versions the training notebook uses.\n"),
        code(INSTALL),
        markdown("## Generate\n\n20 prompts, seeds 0 and 1, identical sampler settings for every "
                 "model: 40 images each, 120 in total.\n"),
        code("""from part2.generate import generate, grids
records = generate()"""),
        markdown("## Side-by-side grids\n\nBase against both runs on eight prompts, spread across "
                 "the three prompt kinds.\n"),
        code("""from IPython.display import Image as Show
path = grids()
Show(filename=str(path))"""),
        markdown("## Measure\n\nKID and CLIP score are the primary measures, LPIPS diversity the "
                 "secondary, GPU-hours the efficiency measure. The NSFW check and the memorization "
                 "check are the safety analysis.\n"),
        code("""from part2.evaluate import run
results = run()"""),
        markdown("## Results table\n\nBaseline against both runs, as C2 requires.\n"),
        code("""import pandas as pd
rows = []
for model in ("base", "run1", "run2"):
    rows.append({"model": model,
                 "kid": results["kid"].get(model, {}).get("kid_mean"),
                 "clip_score": results["clip_score"].get(model),
                 "diversity_lpips": results["diversity_lpips"].get(model),
                 "gpu_hours": results["efficiency"].get(model, {}).get("gpu_hours"),
                 "peak_gpu_gb": results["efficiency"].get(model, {}).get("peak_gpu_gb")})
table = pd.DataFrame(rows)
display(table)
table.to_csv("build/results_table.csv", index=False)"""),
        markdown("## Choose the final model and create the blind evaluation\n\nReview the metrics "
                 "and side-by-side images above before choosing. This is not a predefined winner.\n"),
        code("""from part2.evaluate import finalize
FINAL_RUN = None  # After reviewing results, set explicitly to 'run1' or 'run2'
if FINAL_RUN not in ('run1', 'run2'):
    print("Set FINAL_RUN to run1 or run2, then rerun this cell to generate the safety visual and blinded pairs.")
else:
    final_results = finalize(FINAL_RUN)
    display(Show(filename=f"build/{final_results['safety']['memorization_visual']}"))"""),
        markdown("## Human evaluation\n\n`build/human_eval_sheet.csv` holds 25 blinded pairs with "
                 "the sides randomised. Each rater fills it separately, including one person "
                 "outside the team. Rerun the cell below once the sheets come back.\n"),
        code("""from part2.evaluate import win_rate
import glob, json
from pathlib import Path
sheets = sorted(glob.glob("build/human_eval_*_filled.csv"))
if len(sheets) >= 3:
    human_results = win_rate(sheets)
    print(json.dumps(human_results, indent=2))
    measured_path = Path("build/results.json")
    measured = json.loads(measured_path.read_text(encoding="utf-8"))
    measured["human_evaluation"] = human_results
    measured_path.write_text(json.dumps(measured, indent=2), encoding="utf-8")
else:
    print(f"Need at least three independently completed rater sheets; have {len(sheets)}.")"""),
        markdown("## Failure modes\n\nPick at least two with example images: prompts ignored out of "
                 "domain, overfitting, repeated outputs. Say which run you would choose and why.\n"),
        code("""if FINAL_RUN not in ("run1", "run2"):
    raise ValueError("Choose FINAL_RUN above before reviewing final-model failure modes")
for kind in ("out_of_domain", "compositional"):
    examples = [r for r in records if r["kind"] == kind and r["model"] == FINAL_RUN
                and not r.get("blocked_nsfw", False)][:2]
    for r in examples:
        print(r["prompt_id"], "|", r["prompt"][:90])
        display(Show(filename=f"build/images/{r['file_name']}", width=256))"""),
    ])


if __name__ == "__main__":
    make_data()
    make_finetune()
    make_evaluate()
