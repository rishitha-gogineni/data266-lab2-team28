"""Run the development evaluation for several retrievers in one process (models load once).

  python tools/eval_all.py OUT_DIR dense hybrid hybrid_rerank
Writes OUT_DIR/eval_<name>.json and OUT_DIR/results_dev.json (summary table).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from part1.evaluate import evaluate  # noqa: E402

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
names = sys.argv[2:] or ["dense", "hybrid", "hybrid_rerank"]
qpath = Path(__file__).resolve().parents[1] / "data" / "dev_questions.json"
summary = {}
for n in names:
    t0 = time.time()
    r = evaluate(n, qpath, out_dir / f"eval_{n}.json")
    summary[n] = {**r["summary"], "wall_seconds": round(time.time() - t0, 1)}
    print(json.dumps(summary[n]), flush=True)
import subprocess  # noqa: E402

commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                        cwd=Path(__file__).resolve().parents[1]).stdout.strip()
(out_dir / "results_dev.json").write_text(json.dumps({"commit": commit, "questions": str(qpath.name),
                                                     "summary": summary}, indent=1), encoding="utf-8")
