"""Retrieval-only Recall@5 on the development questions (no answer generation).

  python tools/retrieval_recall.py dense hybrid hybrid_rerank
Multi-turn questions use the same query rewriting as the answer graph
(previous turn's question prepended), approximated here without memory of answers.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from part1.contracts import DATA_DIR, WORK_DIR  # noqa: E402
from part1.ingest import load_registry  # noqa: E402
from part1.retrievers import get_retriever  # noqa: E402

import os  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
qs = []
for f in ("dev_questions.json", "test_questions_v2.json"):
    if (HERE / "data" / f).exists():
        qs += json.loads((HERE / "data" / f).read_text(encoding="utf-8"))["questions"]
TAG = os.environ.get("P1_RECALL_TAG", "")
label_page = {(e.doc_id, e.label): e.page for e in load_registry(WORK_DIR) if e.label}
out = {}
for name in sys.argv[1:] or ["dense", "hybrid"]:
    r = get_retriever(name)
    t0 = time.time()
    r.build(DATA_DIR, WORK_DIR)
    build = time.time() - t0
    hits, n, times, rows = 0, 0, [], []
    prev = {}
    for q in sorted(qs, key=lambda x: (x["conversation_id"], int(x["turn"]))):
        query = q["question"] if int(q["turn"]) == 1 else prev.get(q["conversation_id"], "") + " " + q["question"]
        if int(q["turn"]) == 1:
            prev[q["conversation_id"]] = q["question"]
        gold_l, gold_c = set(q["figure_references"]), set(q["citations"])
        if not (gold_l or gold_c):
            continue
        gp = set()
        for c in gold_c:
            d, rest = c.split(":", 1)
            gp.add((d, int(rest[1:])) if rest.startswith("p") else (d, label_page.get((d, rest), -1)))
        t1 = time.time()
        top = r.retrieve(query, k=5)[:5]
        times.append(time.time() - t1)
        hit = any((e.label in gold_l) or e.citation in gold_c or (e.doc_id, e.page) in gp for e in top)
        hits += hit
        n += 1
        rows.append({"id": q["id"], "hit": hit, "top5": [e.evidence_id for e in top]})
    from part1.models import peak_gpu_gb, embed_model_name

    out[name] = {"recall_at_5": round(hits / n, 3), "n": n, "build_seconds": round(build, 1),
                 "embed_model": embed_model_name(), "extractor": os.environ.get("P1_EXTRACTOR", "pdfplumber"),
                 "peak_gpu_gb": peak_gpu_gb(),
                 "median_query_seconds": round(sorted(times)[len(times) // 2], 3), "rows": rows}
    print(json.dumps({k: v for k, v in out[name].items() if k != "rows"} | {"retriever": name}), flush=True)
(WORK_DIR / ("retrieval_recall_" + "_".join(out) + (("_" + TAG) if TAG else "") + ".json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
