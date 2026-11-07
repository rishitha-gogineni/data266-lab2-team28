import json
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def source_commit():
    """Commit of the source being bundled, recorded at generation time because Kaggle has no Git checkout."""
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        return "no-git"
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "requirements.txt", "data"],
                           cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return result.stdout.strip() + ("-dirty" if dirty else "")


def code(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.splitlines(True)}


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def save(name, cells):
    NOTEBOOKS.mkdir(exist_ok=True)
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = NOTEBOOKS / name
    if has_outputs(path) and os.environ.get("OVERWRITE_EXECUTED") != "1":
        print(f"{path} keeps its saved outputs; set OVERWRITE_EXECUTED=1 to replace it")
        return
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(path)


def has_outputs(path):
    """True when the notebook on disk is an executed copy.

    The executed notebook is a deliverable and is what a release tag points at, so regenerating
    the source bundle must not silently discard its outputs.
    """
    if not path.exists():
        return False
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return any(cell.get("outputs") for cell in notebook.get("cells", []))


RUN_INFO = '''import os, subprocess, sys, random, numpy as np
# One 16 GB GPU, as the lab requires; set before torch initializes CUDA.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# Reuse fragmented GPU memory between questions of different lengths.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
SEED = 266
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
SOURCE_COMMIT = "__SOURCE_COMMIT__"
live = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
commit = live or SOURCE_COMMIT
print({"commit": commit, "python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "gpu_count": torch.cuda.device_count(), "seed": SEED})'''


def bundled_files():
    files = list((ROOT / "src" / "part1").glob("*.py"))
    files += [ROOT / "requirements.txt", ROOT / "data" / "asset_regions.json", ROOT / "data" / "asset_captions.json"]
    return {str(path.relative_to(ROOT)): path.read_text(encoding="utf-8") for path in sorted(files)}


def evaluation_files():
    """The evaluation bundle: the source, the golden set, and the descriptions already generated.

    Seeding `build/` lets `describe()` skip every asset it already has, which saves the Qwen
    description pass. The seeds come from a completed run, so the index is the same one the
    graded answers were produced from.
    """
    bundle = dict(bundled_files())
    extra = [ROOT / "data" / "golden_set.json", ROOT / "build" / "descriptions.json",
             ROOT / "build" / "chart_values.json",
             # Once both members have rated, the filled forms travel with the notebook so the
             # scorer runs on Kaggle and the results table appears as a saved output.
             ROOT / "build" / "evaluation" / "answer_reviews.csv",
             ROOT / "build" / "evaluation" / "citation_reviews.csv"]
    for path in extra:
        if path.exists():
            bundle[str(path.relative_to(ROOT))] = path.read_text(encoding="utf-8")
    return bundle


def make_rag():
    bundle = bundled_files()
    cells = [
        code(RUN_INFO.replace("__SOURCE_COMMIT__", source_commit())),
        markdown("# Part 1 multimodal RAG\n\nThis notebook builds the index from the three course PDFs and writes `submission.csv` from `QUESTIONS_PATH`. It does not use question-specific answer rules.\n"),
        code("""from pathlib import Path
import os, sys, json, shutil, subprocess
RUNTIME = Path.cwd() / "part1_runtime"
files = """ + repr(bundle) + """
for relative, content in files.items():
    destination = RUNTIME / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
sys.path.insert(0, str(RUNTIME / "src"))
# A re-run in the same Kaggle session would otherwise keep the previously imported (old) part1 code.
for name in [module for module in sys.modules if module == "part1" or module.startswith("part1.")]:
    del sys.modules[name]
import importlib
importlib.invalidate_caches()
os.environ["EMBEDDING_BACKEND"] = "bge"
# Cross-encoder reranking of the fused candidates (BAAI/bge-reranker-base); set to "off" to compare.
os.environ.setdefault("RERANKER", "on")
print(f"Prepared {len(files)} source files")"""),
        markdown("## Setup\n\nUse a 16 GB GPU. Set `VISION_MODEL` and `EMBEDDING_MODEL` to attached local model directories if internet downloads are unavailable. The first cell records the actual runtime and seed.\n"),
        code("""if os.environ.get("INSTALL_DEPS", "1") == "1":
    requirements = (RUNTIME / "requirements.txt").read_text(encoding="utf-8").splitlines()
    packages = [line for line in requirements if line and not line.startswith(("torch==", "numpy==", "pandas=="))]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])
print("Dependencies ready")"""),
        markdown("## Data\n\nFind the competition data or the local `data` directory. The source PDFs remain unchanged.\n"),
        code("""required = ["Document.pdf", "Document2_Supplement_A_Outturns_2011-2013.pdf", "Document3_Briefing_B_Labour_Prices_Policy.pdf", "kb_manifest.json", "Questions.csv", "validate_submission.py"]
search_roots = [Path.cwd() / "data", Path("/kaggle/input"), Path.cwd()]
source_dir = None
for search_root in search_roots:
    if not search_root.exists():
        continue
    candidates = [search_root] + [path.parent for path in search_root.rglob("kb_manifest.json")]
    source_dir = next((path for path in candidates if all((path / name).exists() for name in required)), None)
    if source_dir:
        break
if source_dir is None:
    raise FileNotFoundError("Attach the Part 1 competition data or put the six required files in data/")
for name in required:
    shutil.copy2(source_dir / name, RUNTIME / "data" / name)
questions_path = Path(os.environ.get("QUESTIONS_PATH", str(RUNTIME / "data" / "Questions.csv")))
if not questions_path.exists():
    raise FileNotFoundError(questions_path)
print({"data_source": str(source_dir), "questions_path": str(questions_path)})"""),
        markdown("## Build and check\n\nExtract page text and images, describe trusted assets, then create the BGE and BM25 index.\n"),
        code("""import time, torch
build_started = time.perf_counter()
from part1.build_pipeline import build
build()
print({"build_seconds": round(time.perf_counter() - build_started, 1),
       "peak_gpu_gb_after_build": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None})"""),
        markdown("## Answer questions\n\nEach `conversation_id` starts with empty memory. Outputs are restored to the input row order.\n"),
        code("""answer_started = time.perf_counter()
from part1.run_questions import run
submission = run(questions_path=questions_path, output_path=Path.cwd() / "submission.csv")
subprocess.check_call([sys.executable, str(RUNTIME / "data" / "validate_submission.py"), "submission.csv", str(questions_path)])
print({"answer_seconds": round(time.perf_counter() - answer_started, 1),
       "peak_gpu_gb_after_answering": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None})
display(submission.head(5))"""),
        markdown("## Checks\n\nReview answers and exact citations before selecting a final Kaggle submission. Model outputs and runtime measurements appear above after running all cells.\n"),
        code("""import statistics, importlib.metadata as metadata
times = json.loads(Path("submission.timings.json").read_text(encoding="utf-8"))
seconds = sorted(item["seconds"] for item in times)
print({"questions": len(submission), "median_seconds": statistics.median(seconds),
       "p95_seconds": seconds[int(0.95 * (len(seconds) - 1))], "submission": str(Path("submission.csv").resolve())})
print({"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
       **{name: metadata.version(name) for name in ["transformers", "sentence-transformers", "chromadb", "accelerate"]},
       "reranker": os.environ.get("RERANKER")})"""),
    ]
    save("p1_rag.ipynb", cells)


def make_evaluation():
    bundle = evaluation_files()
    cells = [
        code(RUN_INFO.replace("__SOURCE_COMMIT__", source_commit())),
        markdown("# Part 1 evaluation\n\nScores the 25 golden cases through three systems: a dense-only baseline, the hybrid system, and the hybrid system with the cross-encoder reranker. Runs on one 16 GB GPU with the competition data attached, and needs no checkout.\n"),
        code("""from pathlib import Path
import os, sys, json, shutil, subprocess
RUNTIME = Path.cwd() / "part1_runtime"
files = """ + repr(bundle) + """
for relative, content in files.items():
    destination = RUNTIME / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
sys.path.insert(0, str(RUNTIME / "src"))
# A re-run in the same session would otherwise keep the previously imported (old) part1 code.
for name in [module for module in sys.modules if module == "part1" or module.startswith("part1.")]:
    del sys.modules[name]
import importlib
importlib.invalidate_caches()
os.environ["EMBEDDING_BACKEND"] = "bge"
os.environ.setdefault("RERANKER", "off")   # the reranked system switches this on per run
seeded = sorted(name for name in files if name.startswith("build/"))
print(f"Prepared {len(files)} files; seeded {seeded}")"""),
        markdown("## Dependencies\n\nKaggle already provides torch, numpy and pandas; the rest come from the pinned requirements.\n"),
        code("""if os.environ.get("INSTALL_DEPS", "1") == "1":
    requirements = (RUNTIME / "requirements.txt").read_text(encoding="utf-8").splitlines()
    packages = [line for line in requirements if line and not line.startswith(("torch==", "numpy==", "pandas=="))]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])
print("Dependencies ready")"""),
        markdown("## Data\n\nThe three PDFs and the manifest come from the attached competition data. The golden set travels with this notebook.\n"),
        code("""required = ["Document.pdf", "Document2_Supplement_A_Outturns_2011-2013.pdf", "Document3_Briefing_B_Labour_Prices_Policy.pdf", "kb_manifest.json"]
search_roots = [Path.cwd() / "data", Path("/kaggle/input"), Path.cwd()]
source_dir = None
for search_root in search_roots:
    if not search_root.exists():
        continue
    candidates = [search_root] + [path.parent for path in search_root.rglob("kb_manifest.json")]
    source_dir = next((path for path in candidates if all((path / name).exists() for name in required)), None)
    if source_dir:
        break
if source_dir is None:
    raise FileNotFoundError("Attach the Part 1 competition data")
for name in required:
    shutil.copy2(source_dir / name, RUNTIME / "data" / name)
print({"data_source": str(source_dir), "golden_cases": len(json.loads((RUNTIME / "data" / "golden_set.json").read_text()))})"""),
        markdown("## Build the index\n\nThe seeded descriptions and chart transcriptions come from the graded run, so this step extracts the text and crops and builds the BGE index without repeating the Qwen description pass.\n"),
        code("""import time, torch
build_started = time.perf_counter()
from part1.build_pipeline import build
build()
print({"build_seconds": round(time.perf_counter() - build_started, 1),
       "peak_gpu_gb_after_build": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None})"""),
        markdown("## Run the three systems\n\n25 cases through baseline, final and final_rerank. The run writes predictions and the blank review forms.\n"),
        code("""eval_started = time.perf_counter()
from part1.evaluate import run_evaluation, EVAL_DIR
# Seeded review forms are kept: run_evaluation writes blank ones only when none are present.
run_evaluation()
print({"evaluation_seconds": round(time.perf_counter() - eval_started, 1),
       "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None})"""),
        markdown("## Human review\n\nBoth team members independently score groundedness from 1 to 5 for each answer. Fill `answer_reviews.csv` with correctness (0 or 1) and both ratings. For each cited source, fill `citation_reviews.csv` with whether it supports the claim (0 or 1). Check numerical answers within 1%. Do not type result numbers into the report.\n"),
        code("""import pandas as pd
display(pd.read_csv(EVAL_DIR / "predictions.csv").head(10))
# Download these three, fill the review columns, then upload them back to rerun the scorer.
for name in ("predictions.csv", "answer_reviews.csv", "citation_reviews.csv"):
    print(EVAL_DIR / name)"""),
        markdown("## Results\n\nAfter both review forms are complete, rerun this cell to compute the required baseline and final table.\n"),
        code("""from part1.evaluate import score_evaluation
try:
    results = score_evaluation()
    display(results)
except ValueError as error:
    print(f"Human review pending: {error}")"""),
    ]
    save("p1_evaluation.ipynb", cells)


if __name__ == "__main__":
    make_rag()
    make_evaluation()
