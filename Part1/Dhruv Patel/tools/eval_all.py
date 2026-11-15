"""Run the evaluation for several retrievers on both frozen question sets in one process (models load once).

  python tools/eval_all.py OUT_DIR hybrid [dense hybrid_rerank ...]
Writes OUT_DIR/eval_<name>_<set>.json and OUT_DIR/results.json (summary table).
Sets: dev = data/dev_questions.json (30), test = data/test_questions_v2.json (frozen unseen set).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from part1.evaluate import evaluate  # noqa: E402

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
names = sys.argv[2:] or ["hybrid"]
import os  # noqa: E402

sets = {"dev": HERE / "data" / "dev_questions.json", "test": HERE / "data" / "test_questions_v2.json"}
if os.environ.get("P1_EVAL_FINAL") == "1":  # the untouched final set: score once, on the delivered version only
    sets["final"] = HERE / "data" / "final_questions.json"
summary = {}
for n in names:
    for sname, qpath in sets.items():
        if not qpath.exists():
            continue
        t0 = time.time()
        r = evaluate(n, qpath, out_dir / f"eval_{n}_{sname}.json")
        summary[f"{n}/{sname}"] = {**r["summary"], "wall_seconds": round(time.time() - t0, 1)}
        print(json.dumps({"key": f"{n}/{sname}", **summary[f"{n}/{sname}"]}), flush=True)
    d, t = summary.get(f"{n}/dev"), summary.get(f"{n}/test")
    if d and t:
        nd, nt = d["questions"], t["questions"]
        summary[f"{n}/combined"] = {"kaggle_like": round((d["kaggle_like"] * nd + t["kaggle_like"] * nt) / (nd + nt), 4),
                                    "answer_correct": d["answer_correct"] + t["answer_correct"], "questions": nd + nt}
        print(json.dumps({"key": f"{n}/combined", **summary[f"{n}/combined"]}), flush=True)
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
(out_dir / "results.json").write_text(json.dumps({"commit": commit, "summary": summary}, indent=1), encoding="utf-8")
