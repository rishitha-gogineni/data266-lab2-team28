"""Answer every question of QUESTIONS_PATH and write submission.csv (no manual step).

  python -m part1.run_questions [--retriever hybrid_rerank] [--out submission.csv]

Builds whatever is missing first (ingestion, figure descriptions, indexes), then
answers each conversation turn by turn with fresh memory.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

from .contracts import DATA_DIR, WORK_DIR, SEED

FALLBACK = {"answer": "Not in the knowledge base.", "status": "not_found", "citations": [], "figure_references": []}


def build_system(retriever_name: str = "hybrid_rerank", describe: bool = True):
    from .describe import describe_all
    from .graph import AnswerGraph
    from .ingest import ingest, load_facts
    from .models import seed_everything
    from .retrievers import get_retriever

    seed_everything(SEED)
    t0 = time.time()
    if not (WORK_DIR / "registry.jsonl").exists():
        ingest(DATA_DIR, WORK_DIR)
    if retriever_name == "nvidia_blog":
        # comparison variant: charts grounded to text with DePlot, dense top-5, single answer call
        from .blog_rag import BlogGraph

        retr = get_retriever(retriever_name)
        retr.build(DATA_DIR, WORK_DIR)
        return BlogGraph(retr, facts=[]), time.time() - t0
    if describe:
        describe_all(WORK_DIR)
    retr = get_retriever(retriever_name)
    retr.build(DATA_DIR, WORK_DIR)
    facts = load_facts(WORK_DIR)
    table_db = None
    if os.environ.get("P1_SQL", "1") == "1" and hasattr(retr, "all_evidence"):
        # every table cell goes into SQLite; the SQL agent queries it for exact values
        from .tablestore import build as build_table_store

        table_db = build_table_store(WORK_DIR, retr.all_evidence(), facts)
    graph = AnswerGraph(retr, facts=facts, table_db=table_db, judge=os.environ.get("P1_JUDGE", "1") == "1")
    return graph, time.time() - t0


def answer_all(q: pd.DataFrame, graph, log_path=None) -> tuple[list[dict], list[dict]]:
    from .graph import Conversation

    rows, details = [], []
    for conv_id, turns in q.groupby("conversation_id", sort=False):
        chat = Conversation(graph, conv_id)
        for _, r in turns.sort_values("turn", key=lambda t: t.astype(int)).iterrows():
            t0 = time.time()
            try:
                a = chat.answer(r["question"])
                err = ""
            except Exception as e:  # one bad question must not stop the run
                a, err = dict(FALLBACK), repr(e)[:300]
            sec = time.time() - t0
            rows.append({"id": r["id"], "conversation_id": conv_id, "question_id": r["question_id"],
                         "answer": " ".join(a["answer"].split()) or FALLBACK["answer"],
                         "figure_references": ",".join(a["figure_references"]) or "NONE",
                         "citations": ",".join(a["citations"]) or "NONE", "status": a["status"]})
            st = chat.last_state or {}
            details.append({"id": r["id"], "seconds": round(sec, 2), "error": err, "turn_type": st.get("turn_type"),
                            "attempts": st.get("attempts"), "problems": st.get("problems"),
                            "evidence": [e.evidence_id for e in st.get("evidence", [])][:10],
                            "sql": (st.get("sql") or {}).get("sql"), "table_rows": len(st.get("table_rows") or []),
                            "heal": st.get("heal") or []})
            if log_path:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({**details[-1], "status": a["status"]}) + "\n")
    return rows, details


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default=os.environ.get("P1_RETRIEVER", "hybrid_rerank"))
    ap.add_argument("--out", default="submission.csv")
    a = ap.parse_args(argv)
    t_start = time.time()
    qpath = os.environ.get("QUESTIONS_PATH", str(DATA_DIR / "Questions.csv") if (DATA_DIR / "Questions.csv").exists() else "Questions.csv")
    q = pd.read_csv(qpath, dtype=str, keep_default_na=False)
    graph, build_s = build_system(a.retriever)
    rows, details = answer_all(q, graph, log_path=Path(a.out).with_suffix(".log.jsonl"))
    sub = pd.DataFrame(rows).set_index("id").loc[q["id"]].reset_index()
    sub = sub[["id", "conversation_id", "question_id", "answer", "figure_references", "citations", "status"]]
    sub.to_csv(a.out, index=False)
    from .models import peak_gpu_gb

    secs = sorted(d["seconds"] for d in details)
    timing = {"questions": len(rows), "retriever": a.retriever, "build_seconds": round(build_s, 1),
              "total_seconds": round(time.time() - t_start, 1), "median_seconds_per_question": secs[len(secs) // 2] if secs else None,
              "peak_gpu_gb": peak_gpu_gb(), "errors": sum(1 for d in details if d["error"]), "details": details}
    Path(a.out).with_suffix(".timings.json").write_text(json.dumps(timing, indent=1), encoding="utf-8")
    summary = {k: v for k, v in timing.items() if k != "details"}
    from .runinfo import write_manifest

    manifest = write_manifest(a.out, qpath, a.retriever, summary)   # ties this CSV to this run and this commit
    print(json.dumps({**summary, "commit": manifest["commit"][:10], "rows_sha256": manifest["rows_sha256"][:16]}))


if __name__ == "__main__":
    main()
