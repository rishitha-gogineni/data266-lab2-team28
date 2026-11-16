"""Run manifest: ties a submission CSV to the single pipeline run that wrote it.

run_questions writes <out>.run.json next to the CSV. It records the code commit, the models, the questions file and
two digests of the CSV. verify() recomputes the digest of any CSV and looks for a manifest that matches, so a file
that was renamed or re-saved with other line endings still verifies, and a file that was edited or assembled from
parts of several runs does not.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
import subprocess
from pathlib import Path

COLUMNS = ["id", "conversation_id", "question_id", "answer", "figure_references", "citations", "status"]


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows_digest(path) -> str:
    """sha256 over the cells of the CSV, independent of the file name and of line endings."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [[r.get(c) or "" for c in COLUMNS] for r in csv.DictReader(f)]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _git(*args) -> str:
    try:
        r = subprocess.run(["git", *args], cwd=Path(__file__).resolve().parent, capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def write_manifest(out, questions_path, retriever: str, timing: dict | None = None) -> dict:
    from . import contracts
    from .polish import switches

    src_dir = str(Path(__file__).resolve().parent)
    commit = os.environ.get("P1_COMMIT") or _git("rev-parse", "HEAD")
    with open(out, encoding="utf-8-sig", newline="") as f:
        n_rows = sum(1 for _ in csv.DictReader(f))
    manifest = {
        "what": "One run of part1.run_questions wrote this CSV. Nothing in it was typed or edited by hand.",
        "csv_name": Path(out).name,
        "csv_sha256": file_sha256(out),
        "rows_sha256": rows_digest(out),
        "rows": n_rows,
        "commit": commit or "unknown",
        # None when git is not available (for example a notebook that received the source as a dataset)
        "uncommitted_source_changes": bool(_git("status", "--porcelain", "--untracked-files=no", "--", src_dir)) if commit else None,
        "questions_file": Path(questions_path).name,
        "questions_sha256": file_sha256(questions_path),
        "retriever": retriever,
        "models": {k: v for k, v in vars(contracts).items() if k.endswith("_MODEL") and isinstance(v, str)},
        "vlm_quantization": os.environ.get("P1_VLM_QUANT", "none"),
        "sql_agent": os.environ.get("P1_SQL", "1") == "1",
        "judge": os.environ.get("P1_JUDGE", "1") == "1",
        "lean_attention": os.environ.get("P1_LEAN_ATTENTION", "1") == "1",
        "dtype": os.environ.get("P1_DTYPE", "auto"),
        "switches": switches(),
        "seed": contracts.SEED,
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "timing": timing or {},
    }
    Path(out).with_suffix(".run.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def verify(csv_path, search_dirs=None) -> dict | None:
    """The manifest of the run that wrote exactly these rows, or None."""
    digest = rows_digest(csv_path)
    for d in search_dirs or [Path(csv_path).resolve().parent]:
        for p in sorted(Path(d).glob("*.run.json")):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if m.get("rows_sha256") == digest:
                return {**m, "manifest": str(p)}
    return None
