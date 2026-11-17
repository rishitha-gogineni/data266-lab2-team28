"""Build notebooks/p1_rag.ipynb, the Kaggle run notebook, from the source in src/part1.

  python tools/build_notebook.py [--commit <sha>]

The notebook is self-contained, so it runs where the repository is not available (Kaggle). Section 3 holds the
code of src/part1 directly in its cells, grouped by stage; nothing is written to disk and no package is imported.
Because every cell shares one namespace, inline() makes four mechanical edits and nothing else:
  * relative imports between the modules are removed (the names are already defined above); one inside a function
    becomes the equivalent local binding, e.g. `get_vlm = globals()["vlm"]` for `from .models import vlm as get_vlm`;
  * a top-level name defined in two modules keeps its name in the module the others import it from and is
    renamed in the other (RENAMES lists every case, so nothing is silently shadowed);
  * the `if __name__ == "__main__":` command-line blocks are left out (in a notebook that test is true);
  * runinfo locates Git from the working folder instead of from its own file.
tests/test_notebook.py fails when the notebook and src/part1 differ, so the notebook is never edited by hand:
change the source, then rebuild.
"""
import argparse
import ast
import hashlib
import io
import json
import re
import subprocess
import symtable
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "part1"
OUT = ROOT / "notebooks" / "p1_rag.ipynb"

# modules in the order a reader meets them; variants that the Kaggle run does not use are left out
MODULES = ["contracts.py", "guard.py", "labels.py", "models.py", "ingest.py", "describe.py", "track_a/__init__.py",
           "track_a/retriever.py", "retrievers.py", "memory.py", "checks.py", "resolve.py", "needs.py", "concepts.py",
           "provenance.py", "sources.py", "mathtool.py", "tablestore.py", "sqlagent.py", "complete.py", "polish.py",
           "graph.py", "runinfo.py"]
# Section 3 cells: one per stage, in the order the run uses them. Each module keeps its own order inside a cell.
STAGES = [
    ("3.1 Settings, guards and labels",
     "The shared evidence record and model names, the offline guard that keeps every model local and every GPU "
     "byte for PyTorch, and the rules for figure and table labels.",
     ["contracts.py", "guard.py", "labels.py"]),
    ("3.2 Models",
     "Loading the three open-weight models once each, with the memory settings for a 16 GB GPU.",
     ["models.py"]),
    ("3.3 Parsing and figure descriptions",
     "PDFs to one evidence registry (text chunks, tables, figure crops, table cells), with DOC3 Appendix C "
     "quarantined; then a Qwen3-VL description of every trusted figure crop for search.",
     ["ingest.py", "describe.py"]),
    ("3.4 Hybrid retrieval and conversation memory",
     "Dense (Qwen3-Embedding in Chroma) plus BM25 through LlamaIndex, fused, with exact label lookup and the "
     "Qwen3 reranker; and the per-conversation memory that keeps user-supplied values out of the index.",
     ["track_a/__init__.py", "track_a/retriever.py", "retrievers.py", "memory.py"]),
    ("3.5 Evidence rules",
     "Answer format checks, revisions and outturns over forecasts, conflicts by trust level, what a question needs, "
     "concept passages, claim-level source attribution and figure citations.",
     ["checks.py", "resolve.py", "needs.py", "concepts.py", "provenance.py", "sources.py"]),
    ("3.6 Calculator and table tools",
     "Arithmetic done in code from planned operands, the read-only SQLite store of every table cell, and the "
     "SQL agent that queries it.",
     ["mathtool.py", "tablestore.py", "sqlagent.py"]),
    ("3.7 Answer completion and the LangGraph answer graph",
     "Values the question asks for are added from the referenced tables when a draft omits them; then the state "
     "graph: classify, retrieve, inspect figures, resolve, look up tables, calculate, write, check, bounded retry.",
     ["complete.py", "polish.py", "graph.py"]),
    ("3.8 Run manifest",
     "Ties submission.csv to this run: commit, models, switches and a digest of the rows.",
     ["runinfo.py"]),
]
assert [m for _, _, mods in STAGES for m in mods] == MODULES

# Top-level names defined in two modules. The first module in each pair keeps the name (the other modules import
# it from there); the second is renamed. build() checks that this list is complete.
RENAMES = {
    "ingest.py": {"_norm": "_ingest_norm"},
    "provenance.py": {"NUM": "PROVENANCE_NUM", "_is_year": "_provenance_is_year", "YEAR": "PROVENANCE_YEAR"},
    "complete.py": {"MAX_WORDS": "COMPLETE_MAX_WORDS", "_YEAR": "_COMPLETE_YEAR"},
    "sqlagent.py": {"TRUST_RANK": "SQL_TRUST_RANK"},
    "mathtool.py": {"YEAR": "MATH_YEAR"},
    "tablestore.py": {"KIND_RANK": "TABLE_KIND_RANK", "COLUMNS": "TABLE_COLUMNS"},
}
# modules the Kaggle run never reaches (other retrieval variants); a branch that asks for one raises instead
NOT_CARRIED = {"blog_rag", "track_b.retriever"}


# packages the run imports; the machine's own build of the others (torch, numpy, pandas, pillow) is kept
RUNTIME = ["transformers", "accelerate", "sentence-transformers", "llama-index-core", "llama-index-retrievers-bm25",
           "llama-index-vector-stores-chroma", "llama-index-embeddings-huggingface", "chromadb", "langgraph", "pymupdf",
           "pdfplumber"]
# model snapshots the results were produced with (Hugging Face revisions)
REVISIONS = {"Qwen/Qwen3-Embedding-0.6B": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
             "Qwen/Qwen3-Reranker-0.6B": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
             "Qwen/Qwen3-VL-4B-Instruct": "ebb281ec70b05090aa6165b016eac8ec08e71b17"}


def source_digest(files: dict) -> str:
    """sha256 over the module paths and their text, independent of line endings."""
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(rel.encode("utf-8"))
        h.update(files[rel].replace("\r\n", "\n").strip().encode("utf-8"))
    return h.hexdigest()


def pinned() -> dict:
    out = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, ver = line.split("==")
            if name in RUNTIME:
                out[name] = ver
    missing = [n for n in RUNTIME if n not in out]
    assert not missing, f"not pinned in requirements.txt: {missing}"
    return out


INTRO = """# DATA 266 Lab 2, Part 1: multimodal RAG over a read-only knowledge base

Team 28, Dhruv Patel. This is the Kaggle run notebook. It reads the questions file named by `QUESTIONS_PATH`,
answers every conversation turn by turn from empty memory, and writes `submission.csv`. No step is manual and
no answer is typed in: every row is produced by the code below when it runs.

**How to run on Kaggle**

1. New notebook, accelerator *GPU T4* (one GPU is used).
2. *Add Input*: the competition data (three PDFs, `kb_manifest.json`, `Questions.csv`).
3. Internet on. The run installs the pinned packages and downloads three open-weight models from Hugging Face.
   Without internet, attach them as datasets and set `P1_WHEELS_DIR` and `P1_MODEL_DIR`.
4. *Run All*. The output is `submission.csv` in the working folder.

**What the system is**

| Step | How |
|---|---|
| Parsing | pdfplumber text and table grids, PyMuPDF figure crops; DOC3 Appendix C is quarantined and never used as evidence |
| Figures | each crop is described once by Qwen3-VL-4B for search; an answer re-reads the crop itself |
| Retrieval | hybrid: dense (Qwen3-Embedding-0.6B, Chroma, through LlamaIndex) + BM25, reciprocal-rank fusion, exact label lookup, Qwen3-Reranker-0.6B |
| Answering | a LangGraph state graph: classify, retrieve, inspect figures, resolve revisions and outturns, table lookup in SQLite, arithmetic in code, write, check, bounded retry |
| Memory | one conversation object per `conversation_id`; assumed values never reach the index |

All models are open-weight (Apache-2.0) and run on the notebook's GPU. No hosted API is called.

Sections: 1 run information, 2 settings and packages, 3 source code (the whole pipeline, cell by cell), 4 models,
5 knowledge base, 6 answers, 7 validation and run summary."""

CELL_INFO = """# Cell 1 - run information (required)
import os, subprocess, sys, random, numpy as np, torch
SEED = 266; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# Section 3 holds the source code of this run. SOURCE_COMMIT is the Git commit of that source and SOURCE_SHA256 a
# digest of it, both recorded when the notebook was built. Kaggle has no Git checkout, so the recorded commit is
# printed there.
SOURCE_COMMIT = "@@SOURCE_COMMIT@@"
SOURCE_SHA256 = "@@SOURCE_SHA256@@"
try:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
except OSError:
    commit = ""
print({"commit": commit or SOURCE_COMMIT[:7], "source_commit": SOURCE_COMMIT[:7], "python": sys.version.split()[0],
       "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
       "seed": SEED})"""

CELL_SETTINGS = """# Settings. Paths are relative to the working folder (/kaggle/working on Kaggle).
import json, time
from pathlib import Path

RUN_START = time.time()


def find_data_dir() -> Path:
    \"\"\"The folder with kb_manifest.json and the three PDFs: P1_DATA_DIR, else the attached Kaggle input, else ./data.\"\"\"
    if os.environ.get("P1_DATA_DIR"):
        return Path(os.environ["P1_DATA_DIR"])
    kaggle_input = Path("/kaggle/input")
    hits = sorted(kaggle_input.rglob("kb_manifest.json")) if kaggle_input.exists() else []
    return hits[0].parent if hits else Path("data")


DATA_DIR = find_data_dir()
WORK_DIR = Path(os.environ.get("P1_WORK_DIR", "part1_runtime"))   # crops, index and table store, rebuilt by every run

# graders swap in the hidden set through QUESTIONS_PATH
default_questions = "Questions.csv" if Path("Questions.csv").exists() else str(DATA_DIR / "Questions.csv")
QUESTIONS_PATH = os.environ.get("QUESTIONS_PATH", default_questions)

# Precision: bfloat16 where the GPU has it natively (compute capability 8 and above), float16 on a T4 or P100.
gpu_total_gb = 0.0
if torch.cuda.is_available():
    gpu_total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    if "P1_DTYPE" not in os.environ:
        os.environ["P1_DTYPE"] = "bfloat16" if torch.cuda.get_device_capability(0)[0] >= 8 else "float16"
    # P1_GPU_CAP_GB limits this process to less memory than the card has, to rehearse a smaller GPU
    if os.environ.get("P1_GPU_CAP_GB"):
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ["P1_GPU_CAP_GB"]) / gpu_total_gb), 0)

# Only PyTorch may hold GPU memory: JAX (used by the BM25 library when it is installed) would otherwise reserve
# most of the free GPU memory on its first call. This must be set before JAX is imported.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

# the source code reads its settings from the environment
os.environ["P1_DATA_DIR"] = str(DATA_DIR)
os.environ["P1_WORK_DIR"] = str(WORK_DIR)
os.environ["P1_COMMIT"] = SOURCE_COMMIT
os.environ.setdefault("P1_SQL", "1")     # exact table values through a SQL query over the parsed tables
os.environ.setdefault("P1_JUDGE", "1")   # one targeted retry when a judge finds the evidence insufficient

# The run must finish within 90 minutes. After SOFT_LIMIT_MIN the judge and the retries are switched off for
# the questions that are left; after HARD_LIMIT_MIN the remaining questions get the "not found" row.
SOFT_LIMIT_MIN = float(os.environ.get("P1_SOFT_LIMIT_MIN", "65"))
HARD_LIMIT_MIN = float(os.environ.get("P1_HARD_LIMIT_MIN", "82"))

print({"data_dir": str(DATA_DIR), "questions": QUESTIONS_PATH, "work_dir": str(WORK_DIR),
       "dtype": os.environ.get("P1_DTYPE"), "gpu_total_gb": round(gpu_total_gb, 2),
       "gpu_cap_gb": os.environ.get("P1_GPU_CAP_GB"), "sql_agent": os.environ["P1_SQL"], "judge": os.environ["P1_JUDGE"],
       "soft_limit_min": SOFT_LIMIT_MIN, "hard_limit_min": HARD_LIMIT_MIN})
assert (DATA_DIR / "kb_manifest.json").exists(), "attach the competition data, or set P1_DATA_DIR"
assert Path(QUESTIONS_PATH).exists(), f"questions file not found: {QUESTIONS_PATH}"
"""

CELL_PACKAGES = """# Packages. The pinned versions are the ones in requirements.txt. A package is installed only when the
# machine does not already have that version; torch, numpy, pandas and pillow stay as the machine provides them.
import importlib.metadata as md

PINNED = @@PINNED@@

to_install = []
for name, version in PINNED.items():
    try:
        have = md.version(name)
    except md.PackageNotFoundError:
        have = None
    if have != version:
        to_install.append(f"{name}=={version}")

if to_install:
    command = [sys.executable, "-m", "pip", "install", "-q"]
    if os.environ.get("P1_WHEELS_DIR"):          # no internet: install from an attached folder of wheels
        command += ["--no-index", "--find-links", os.environ["P1_WHEELS_DIR"]]
    print("installing:", to_install)
    done = subprocess.run(command + to_install, capture_output=True, text=True)
    print(done.stdout[-1500:], done.stderr[-1500:])
    assert done.returncode == 0, "package installation failed"

versions = {name: md.version(name) for name in PINNED}
versions.update({name: md.version(name) for name in ("torch", "numpy", "pandas", "pillow")})
print(versions)
"""

SOURCE_INTRO = """## 3. Source code

The whole pipeline, in @@N_CELLS@@ cells, one per stage. This is the code of `src/part1` in the repository at the
commit printed by the first cell (@@N_FILES@@ modules), placed directly in the notebook so it runs on Kaggle without
the repository. A banner names the file each block comes from; a test in the repository fails if the two differ.

Running a cell only defines functions and settings; the work happens in sections 4 to 7. Because all cells share
one namespace, four mechanical edits were made when the notebook was built (`tools/build_notebook.py`):

* imports between the modules are left out, since the names are already defined above; an import inside a function
  becomes the same local binding written as `name = globals()["name"]`;
* a name defined in two modules is renamed in one of them, as noted in that module's banner;
* the `if __name__ == "__main__":` command-line blocks are left out;
* the run manifest finds Git from the working folder instead of from its own file.

Comparison variants and the evaluation script are not needed for this run and are not included."""

CELL_MODELS = """# The three open-weight models (all Apache-2.0). A model is taken from P1_MODEL_DIR or an attached Kaggle
# dataset when it is there, else from the Hugging Face cache, else it is downloaded at the pinned revision.
from huggingface_hub import snapshot_download

MODEL_REVISIONS = @@REVISIONS@@

kaggle_input = Path("/kaggle/input")
attached = sorted(kaggle_input.glob("*/" + VLM_MODEL.split("/")[-1])) + sorted(kaggle_input.glob("*/*/" + VLM_MODEL.split("/")[-1]))
download_dir = Path("/kaggle/temp/p1_models") if Path("/kaggle").exists() else Path("p1_models")
model_dirs = [os.environ.get("P1_MODEL_DIR"), str(attached[0].parent) if attached else None, str(download_dir)]
os.environ["P1_MODEL_DIR"] = os.pathsep.join(d for d in model_dirs if d)

t0 = time.time()
for repo in (EMBED_MODEL, RERANK_MODEL, VLM_MODEL):
    path = local_model_path(repo)
    if not os.path.isdir(path):
        snapshot_download(repo, revision=MODEL_REVISIONS.get(repo), local_dir=download_dir / repo.split("/")[-1])
        path = local_model_path(repo)
    assert os.path.isdir(path), f"model not available: {repo}"
    print(repo, "->", path)
print("models ready in", round(time.time() - t0, 1), "s")
"""

CELL_PARSE = """# Step 1 of 4: parse the PDFs into one evidence registry (text chunks, tables, figure crops) and a fact registry
# of table cells. Pages marked low-trust in kb_manifest.json (DOC3 Appendix C) go to a separate quarantine file.
import pandas as pd

seed_everything(SEED)
stage_seconds, stage_peak_gb = {}, {}


def stage_done(name: str, t0: float) -> None:
    \"\"\"Record how long a step took and its peak GPU memory, then reset the peak counter.\"\"\"
    stage_seconds[name] = round(time.time() - t0, 1)
    if torch.cuda.is_available():
        stage_peak_gb[name] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        torch.cuda.reset_peak_memory_stats()
    print({"step": name, "seconds": stage_seconds[name], "peak_gpu_gb": stage_peak_gb.get(name)})


t0 = time.time()
if not (WORK_DIR / "registry.jsonl").exists():
    ingest(DATA_DIR, WORK_DIR)
registry = load_registry(WORK_DIR)
quarantined = load_registry(WORK_DIR, "quarantine.jsonl")
facts = load_facts(WORK_DIR)
stage_done("parse", t0)

counts = pd.DataFrame([{"document": e.doc_id, "kind": e.kind} for e in registry]).value_counts().unstack(fill_value=0)
print(counts)
print({"evidence_items": len(registry), "quarantined_items": len(quarantined), "table_facts": len(facts)})
"""

CELL_DESCRIBE = """# Step 2 of 4: Qwen3-VL writes a short description of every trusted figure crop, so figures can be found by
# meaning. The description is a search aid only: when a question needs a figure, the answer graph reads the crop.
t0 = time.time()
print(describe_all(WORK_DIR))
stage_done("describe_figures", t0)

descriptions = load_descriptions(WORK_DIR)
example = sorted(descriptions)[0]
print(example, "->", descriptions[example][:300])
"""

CELL_INDEX = """# Step 3 of 4: hybrid retrieval. Dense vectors (Qwen3-Embedding in Chroma) and BM25 are built over the same
# nodes through LlamaIndex; a query fuses both rankings, adds exact label matches and reranks with Qwen3-Reranker.
t0 = time.time()
retriever = get_retriever("hybrid_rerank")
retriever.build(DATA_DIR, WORK_DIR)
stage_done("build_index", t0)
print({"retriever": retriever.name, "evidence_items": len(retriever.all_evidence())})
"""

CELL_GRAPH = """# Step 4 of 4: the table store (every table cell in SQLite, read-only for queries) and the answer graph.
build_table_store = build                          # tablestore.build, section 3.6

t0 = time.time()
table_db = build_table_store(WORK_DIR, retriever.all_evidence(), facts) if os.environ["P1_SQL"] == "1" else None
graph = AnswerGraph(retriever, facts=facts, table_db=table_db, judge=os.environ["P1_JUDGE"] == "1")
stage_done("table_store_and_graph", t0)
print({"table_db": str(table_db), "build_minutes": round((time.time() - RUN_START) / 60, 1)})
"""

CELL_ANSWER = """# Answer every conversation turn by turn. Each conversation starts with empty memory.
q = pd.read_csv(QUESTIONS_PATH, dtype=str, keep_default_na=False)
FALLBACK = {"answer": "Not in the knowledge base.", "status": "not_found", "citations": [], "figure_references": []}

rows, details = [], []
for conv_id, turns in q.groupby("conversation_id", sort=False):
    chat = Conversation(graph, conv_id)
    for _, r in turns.sort_values("turn", key=lambda t: t.astype(int)).iterrows():
        minutes = (time.time() - RUN_START) / 60
        if minutes > SOFT_LIMIT_MIN and (graph.judge or graph.max_retries):
            graph.judge, graph.max_retries = False, 0      # running late: one pass per question from here on
            print(f"soft time limit reached at {minutes:.1f} min: judge and retries are off for the rest")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0, error = time.time(), ""
        try:
            if minutes > HARD_LIMIT_MIN:
                raise TimeoutError("time limit of the run reached")
            a = chat.answer(r["question"])
        except Exception as e:                             # one bad question must not stop the run
            a, error = dict(FALLBACK), repr(e)[:300]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rows.append({"id": r["id"], "conversation_id": conv_id, "question_id": r["question_id"],
                     "answer": " ".join(a["answer"].split()) or FALLBACK["answer"],
                     "figure_references": ",".join(a["figure_references"]) or "NONE",
                     "citations": ",".join(a["citations"]) or "NONE", "status": a["status"]})
        state = chat.last_state or {}
        details.append({"id": r["id"], "seconds": round(time.time() - t0, 2),
                        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0,
                        "status": a["status"], "turn_type": state.get("turn_type"), "attempts": state.get("attempts"),
                        "error": error})
        print(f"{len(rows):>3}/{len(q)}  id {r['id']:>4}  {details[-1]['seconds']:>6.1f} s  {a['status']}" + (f"  ERROR {error}" if error else ""))

submission = pd.DataFrame(rows).set_index("id").loc[q["id"]].reset_index()
submission = submission[["id", "conversation_id", "question_id", "answer", "figure_references", "citations", "status"]]
submission.to_csv("submission.csv", index=False)
print("wrote submission.csv with", len(submission), "rows")
"""

CELL_VALIDATE = """# Validate the file with the course validator (it ships with the competition data).
validator = DATA_DIR / "validate_submission.py"
if validator.exists():
    check = subprocess.run([sys.executable, str(validator), "submission.csv", QUESTIONS_PATH], capture_output=True, text=True)
    print(check.stdout.strip(), check.stderr.strip())
    assert check.returncode == 0, "submission.csv did not pass validate_submission.py"
else:
    print("validate_submission.py is not in the data folder; skipped")
"""

CELL_SUMMARY = """# Run summary: time, memory and the run manifest that ties submission.csv to this run.
per_question = pd.DataFrame(details)
seconds = sorted(per_question["seconds"])
summary = {"questions": len(rows), "retriever": retriever.name,
           "build_seconds": round(sum(stage_seconds.values()), 1),
           "answer_seconds": round(float(per_question["seconds"].sum()), 1),
           "total_minutes": round((time.time() - RUN_START) / 60, 1),
           "median_seconds_per_question": seconds[len(seconds) // 2],
           "max_seconds_per_question": seconds[-1],
           "peak_gpu_gb": max(list(stage_peak_gb.values()) + list(per_question["peak_gpu_gb"]) + [0.0]),
           "errors": int((per_question["error"] != "").sum()),
           "dtype": os.environ.get("P1_DTYPE"), "lean_attention": getattr(graph.vlm, "lean_attention", None),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
manifest = write_manifest("submission.csv", QUESTIONS_PATH, "hybrid_rerank", {**summary, "stage_seconds": stage_seconds,
                                                                                "stage_peak_gpu_gb": stage_peak_gb})
per_question.to_json("submission.log.jsonl", orient="records", lines=True)

print(summary)
print({"stage_seconds": stage_seconds, "stage_peak_gpu_gb": stage_peak_gb})
print({"status_counts": submission["status"].value_counts().to_dict()})
print({"commit": manifest["commit"][:10], "rows_sha256": manifest["rows_sha256"][:16], "switches": manifest["switches"]})
assert summary["total_minutes"] < 90, "the run took longer than the 90-minute limit"
"""

CELL_TABLES = """# Every row of the submission, and the time and memory of each question.
pd.set_option("display.max_colwidth", 200, "display.max_rows", 500, "display.width", 250)
print(submission.drop(columns=["conversation_id", "question_id"]).to_string(index=False))
print()
print(per_question.to_string(index=False))
"""




def _rename_in_fstring(literal: str, renames: dict) -> str:
    """Rename names inside the {expressions} of an f-string, leaving its literal text alone."""
    out, i, depth, expr = [], 0, 0, []
    pattern = re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, renames)) + r")(?![\w])")
    while i < len(literal):
        ch = literal[i]
        if depth == 0:
            if literal.startswith("{{", i):
                out.append("{{"); i += 2; continue
            if ch == "{":
                depth, expr = 1, []
                out.append(ch); i += 1; continue
            out.append(ch); i += 1; continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                out.append(pattern.sub(lambda m: renames[m.group(1)], "".join(expr)))
                out.append(ch); i += 1; continue
        expr.append(ch); i += 1
    return "".join(out)


def _rename_tokens(text: str, renames: dict) -> str:
    """Rename module-level names token by token, so comments and layout stay exactly as written.

    Attribute names (`x.NUM`) and keyword arguments (`f(NUM=1)`) are left alone; f-strings that mention a renamed
    name are refused rather than guessed at."""
    if not renames:
        return text
    lines = text.splitlines(keepends=True)
    edits, prev, depth = [], None, 0
    toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    for i, tok in enumerate(toks):
        if tok.type == tokenize.OP and tok.string in "([{":
            depth += 1
        elif tok.type == tokenize.OP and tok.string in ")]}":
            depth -= 1
        if tok.type == tokenize.STRING and tok.string.lstrip("rbuRBU").lower().startswith(("f", "rf", "fr")):
            new = _rename_in_fstring(tok.string, renames)
            if new != tok.string:
                assert tok.start[0] == tok.end[0], "multi-line f-string with a renamed name; rename it by hand"
                edits.append((tok.start, tok.end, new))
        if tok.type == tokenize.NAME and tok.string in renames:
            nxt = next((t for t in toks[i + 1:] if t.type not in (tokenize.NL, tokenize.COMMENT)), None)
            is_attr = prev is not None and prev.type == tokenize.OP and prev.string == "."
            is_kwarg = depth > 0 and nxt is not None and nxt.type == tokenize.OP and nxt.string == "="
            if not is_attr and not is_kwarg:
                edits.append((tok.start, tok.end, renames[tok.string]))
        if tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT):
            prev = tok
    for (row, c0), (_, c1), new in sorted(edits, reverse=True):
        line = lines[row - 1]
        lines[row - 1] = line[:c0] + new + line[c1:]
    return "".join(lines)


def _final_name(rel: str, name: str) -> str:
    return RENAMES.get(rel, {}).get(name, name)


def _module_rel(importer: str, level: int, module) -> str:
    """The file a relative import points at, e.g. ('track_a/retriever.py', 2, 'ingest') -> 'ingest.py'."""
    pkg = importer.split("/")[:-1]
    base = pkg[:len(pkg) - (level - 1)]
    return "/".join(base + module.split(".")) + ".py" if module else "/".join(base)


def inline(rel: str, text: str) -> str:
    """The module's code as it runs in the notebook's shared namespace (see the module docstring)."""
    text = _rename_tokens(text.replace("\r\n", "\n"), RENAMES.get(rel, {}))
    tree = ast.parse(text)
    lines = text.split("\n")
    replace = {}                                          # first line -> (last line, replacement lines)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            replace[node.lineno] = (node.end_lineno, [])
        elif isinstance(node, ast.ImportFrom) and node.level:
            indent = " " * node.col_offset
            target = _module_rel(rel, node.level, node.module)
            if node.module and node.module.replace("/", ".") in NOT_CARRIED:
                out = [f'{indent}raise ImportError("the {node.module} variant is not part of this notebook")']
            elif not node.module:                         # from . import contracts -> the contracts namespace
                out = [f'{indent}{a.asname or a.name} = globals()["{a.name.upper()}"]  # from . import {a.name}'
                       for a in node.names]
            else:
                if target == "track_a.py":
                    target = "track_a/retriever.py"           # track_a/__init__.py only re-exports the retriever
                out = []
                for a in node.names:
                    local, final = a.asname or a.name, _final_name(target, a.name)
                    if node.col_offset:
                        # inside a function an import binds a local name; globals()[...] does the same and cannot be
                        # shadowed by a parameter of the same name (describe_all(..., vlm=None) imports models.vlm)
                        alias = f" as {a.asname}" if a.asname else ""
                        out.append(f'{indent}{local} = globals()["{final}"]  # from .{node.module} import {a.name}{alias}')
                    elif local != final:
                        out.append(f"{indent}{local} = {final}")
            replace[node.lineno] = (node.end_lineno, out)
    for node in tree.body:
        if (isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name)
                and node.test.left.id == "__name__"):
            replace[node.lineno] = (node.end_lineno, [])
    for first in sorted(replace, reverse=True):
        last, new = replace[first]
        lines[first - 1:last] = new
    text = "\n".join(lines)
    if rel == "runinfo.py":
        assert text.count("Path(__file__).resolve().parent") == 2
        text = text.replace("Path(__file__).resolve().parent", "Path.cwd()")
    assert "__file__" not in text, rel
    assert not any(isinstance(n, ast.ImportFrom) and n.level for n in ast.walk(ast.parse(text))), rel
    return re.sub(r"\n{3,}", "\n\n\n", text).strip("\n")


def _top_level_names(text: str) -> list:
    names = []
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                names += [n.id for n in ast.walk(target) if isinstance(n, ast.Name)]
    return names


def _bound_names(text: str) -> dict:
    """Every name a block of code binds in its global namespace (Python's own symbol table), with the source of
    each plain import, so that `import json` in two modules is not mistaken for a clash."""
    imports = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                imports[a.asname or a.name.split(".")[0]] = f"{getattr(node, 'module', None)}:{a.name}"
    out = {}
    for sym in symtable.symtable(text, "<cell>", "exec").get_symbols():
        if sym.is_assigned() or sym.is_imported() or sym.is_namespace():
            name = sym.get_name()
            out[name] = imports[name] if sym.is_imported() and not sym.is_namespace() and name in imports else None
    return out


# names the settings cell defines before section 3 and contracts.py defines again with the same value
SAME_VALUE_IN_SETTINGS = {"SEED", "DATA_DIR", "WORK_DIR"}


def check_renames(files: dict, other_cells: tuple = ((), ())) -> None:
    """Fail when two blocks of the notebook bind the same global name to different things: two modules (add the
    name to RENAMES), or a notebook cell and a module."""
    owner = {}
    for rel in MODULES:
        for name, source in _bound_names(inline(rel, files[rel])).items():
            if name in owner and not (source and owner[name][1] == source):
                raise AssertionError(f"{name} is bound in {owner[name][0]} and {rel}: add it to RENAMES")
            owner.setdefault(name, (rel, source))
    before, after = other_cells
    for when, texts in (("before", before), ("after", after)):
        for text in texts:
            for name, source in _bound_names(text).items():
                if name in owner and not (source and owner[name][1] == source):
                    assert when == "before" and name in SAME_VALUE_IN_SETTINGS, \
                        f"a notebook cell rebinds {name}, which {owner[name][0]} defines"


def stage_cell(mods: list, files: dict) -> str:
    parts = ["from __future__ import annotations   # as in every module of src/part1"]
    for rel in mods:
        body = inline(rel, files[rel])
        if not body.strip() or rel == "track_a/__init__.py":
            continue
        note = ""
        if RENAMES.get(rel):
            pairs = ", ".join(f"{a} -> {b}" for a, b in RENAMES[rel].items())
            note = f"\n# Renamed in this notebook because another module defines the same name: {pairs}"
        parts.append(f"# {'=' * 100}\n# part1/{rel}{note}\n# {'=' * 100}\n{body}")
        if rel == "contracts.py":
            names = ", ".join(_top_level_names(files[rel]))
            parts.append("# runinfo reads the model names and the seed from the contracts module as a whole\n"
                         "import types\n"
                         f"CONTRACTS = types.SimpleNamespace(**{{name: globals()[name] for name in \"{names}\".split(\", \")}})")
    return "\n\n\n".join(parts)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def build(commit: str) -> dict:
    files = {rel: (SRC / rel).read_text(encoding="utf-8") for rel in MODULES}
    assert (SRC / "__init__.py").read_text(encoding="utf-8").strip() == "", "part1/__init__.py is expected to be empty"
    before = [CELL_INFO, CELL_SETTINGS, CELL_PACKAGES.replace("@@PINNED@@", "{}")]
    after = [CELL_MODELS.replace("@@REVISIONS@@", "{}"), CELL_PARSE, CELL_DESCRIBE, CELL_INDEX, CELL_GRAPH, CELL_ANSWER, CELL_VALIDATE, CELL_SUMMARY,
             CELL_TABLES]
    check_renames(files, (before, after))
    digest = source_digest(files)
    cells = [md(INTRO), md("## 1. Run information"),
             code(CELL_INFO.replace("@@SOURCE_COMMIT@@", commit).replace("@@SOURCE_SHA256@@", digest)),
             md("## 2. Settings and packages"), code(CELL_SETTINGS),
             code(CELL_PACKAGES.replace("@@PINNED@@", json.dumps(pinned(), indent=4))),
             md(SOURCE_INTRO.replace("@@N_CELLS@@", str(len(STAGES))).replace("@@N_FILES@@", str(len(files))))]
    for title, about, mods in STAGES:
        listing = []
        for rel in mods:
            if rel == "track_a/__init__.py":
                continue
            doc = (ast.get_docstring(ast.parse(files[rel])) or "").strip().split("\n\n")[0].replace("\n", " ")
            listing.append(f"* `part1/{rel}`: {doc}")
        cells.append(md(f"### {title}\n\n{about}\n\n" + "\n".join(listing)))
        cells.append(code(stage_cell(mods, files)))
    cells += [md("## 4. Models"), code(CELL_MODELS.replace("@@REVISIONS@@", json.dumps(REVISIONS, indent=4))),
              md("## 5. Knowledge base\n\nFour steps, each timed, with its peak GPU memory."),
              code(CELL_PARSE), code(CELL_DESCRIBE), code(CELL_INDEX), code(CELL_GRAPH),
              md("## 6. Answers\n\nThe loop is the one given in the lab requirements. The time limits of section 2 are checked "
                 "before every question."),
              code(CELL_ANSWER), md("## 7. Validation and run summary"), code(CELL_VALIDATE), code(CELL_SUMMARY),
              code(CELL_TABLES)]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "p1_build": {"source_commit": commit, "source_sha256": digest, "modules": MODULES,
                                      "layout": "inline", "renames": RENAMES}}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default="")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    commit = a.commit or subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert commit, "no Git commit found; pass --commit"
    nb = build(commit)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"notebook": str(out), "cells": len(nb["cells"]), "source_commit": commit[:10],
                      "source_sha256": nb["metadata"]["p1_build"]["source_sha256"][:16]}))


if __name__ == "__main__":
    main()
