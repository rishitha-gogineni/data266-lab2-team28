"""Evaluate a retriever + the shared answer graph on the development questions.

  python -m part1.evaluate --retriever hybrid_rerank [--questions data/dev_questions.json] [--out results.json]

Metrics
  fact_ok          every expected number appears in the answer within 1% (magnitude; the competition's
                   "required fact coverage" component, scored separately from status)
  answer_correct   fact_ok AND the status is right (strict, reported for reference)
  status_acc       status matches
  recall_at_5      a gold page/table/figure is among the top-5 retrieved items (questions with sources)
  citation_acc     share of predicted citations that match a gold source (same label, or same doc+page)
  figure_f1        F1 of figure_references against gold labels (both empty = 1)
  kaggle_like      0.4 fact_ok + 0.2 status + 0.2 figure F1 + 0.2 citation score (approximation of the
                   competition formula; citation score = half document overlap, half exact overlap)
  median_seconds   median wall time per question
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from .checks import close, numbers
from .contracts import WORK_DIR

HERE = Path(__file__).resolve().parents[2]


def _f1(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def _jacc(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def answer_ok(ans: str, expected: list) -> bool:
    got = numbers(ans)
    for x in expected:
        x = float(x)
        if not any(close(abs(g), abs(x)) for g in got):
            return False
    return True


def evaluate(retriever_name: str, questions_path: Path, out: Path | None = None, max_minutes: float = 0) -> dict:
    from .ingest import load_registry
    from .models import peak_gpu_gb
    from .run_questions import build_system
    from .graph import Conversation

    data = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    qs = data["questions"] if isinstance(data, dict) else data
    graph, build_s = build_system(retriever_name)
    label_page = {(e.doc_id, e.label): e.page for e in load_registry(WORK_DIR) if e.label}
    convs: dict[str, list] = {}
    for item in qs:
        convs.setdefault(item["conversation_id"], []).append(item)
    rows = []
    partial = Path(str(out) + ".partial.jsonl") if out else None
    done_rows = {}
    if partial and partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_rows[r["id"]] = r
    t_begin = time.time()
    stopped = False
    for cid, items in convs.items():
        if all(it["id"] in done_rows for it in items):
            rows += [done_rows[it["id"]] for it in sorted(items, key=lambda x: int(x["turn"]))]
            continue
        if max_minutes and time.time() - t_begin > max_minutes * 60:
            stopped = True
            break
        chat = Conversation(graph, cid)
        for it in sorted(items, key=lambda x: int(x["turn"])):
            t0 = time.time()
            try:
                a = chat.answer(it["question"])
                err = ""
            except Exception as e:
                a, err = {"answer": "", "status": "not_found", "citations": [], "figure_references": []}, repr(e)[:300]
            sec = time.time() - t0
            st = chat.last_state or {}
            top5 = [e for e in st.get("evidence", [])][:5]
            gold_c, gold_l = set(it.get("citations", [])), set(it.get("figure_references", []))
            gold_pages = set()
            for c in gold_c:
                d, rest = c.split(":", 1)
                gold_pages.add((d, int(rest[1:])) if rest.startswith("p") else (d, label_page.get((d, rest), -1)))
            has_src = bool(gold_c or gold_l)
            hit = any((e.label and e.label in gold_l) or e.citation in gold_c or (e.doc_id, e.page) in gold_pages for e in top5)
            pred_c = set(a["citations"])
            ok_c = 0
            for c in pred_c:
                d, rest = c.split(":", 1)
                pg = int(rest[1:]) if rest.startswith("p") else label_page.get((d, rest), -2)
                if c in gold_c or (d, pg) in gold_pages:
                    ok_c += 1
            cit_acc = ok_c / len(pred_c) if pred_c else (1.0 if not gold_c else 0.0)
            docs_p, docs_g = {c.split(":")[0] for c in pred_c}, {c.split(":")[0] for c in gold_c}
            cit_score = 0.5 * _jacc(docs_p, docs_g) + 0.5 * _jacc(pred_c, gold_c)
            status_ok = a["status"] == it["status"]
            fact_ok = answer_ok(a["answer"], it.get("expected_numbers", []))
            ans_ok = status_ok and fact_ok
            fig = _f1(set(a["figure_references"]), gold_l)
            print(json.dumps({"id": it["id"], "status": a["status"], "gold": it["status"], "seconds": round(sec, 1),
                              "attempts": st.get("attempts"), "timings": {k: round(v, 1) for k, v in (st.get("timings") or {}).items()},
                              "answer": a["answer"][:160]}), flush=True)
            rows.append({"id": it["id"], "category": it.get("category"), "question": it["question"], "pred": a,
                         "gold_status": it["status"], "expected_numbers": it.get("expected_numbers", []),
                         "answer_correct": ans_ok, "fact_ok": fact_ok, "status_ok": status_ok, "recall_at_5": hit if has_src else None,
                         "citation_acc": cit_acc, "citation_score": cit_score, "figure_f1": fig,
                         "kaggle_like": 0.4 * fact_ok + 0.2 * status_ok + 0.2 * fig + 0.2 * cit_score,
                         "seconds": round(sec, 2), "error": err, "attempts": st.get("attempts"),
                         "turn_type": st.get("turn_type"), "top5": [e.evidence_id for e in top5],
                         "readings": st.get("readings"), "notes": st.get("notes"), "problems": st.get("problems")})
            if partial:
                with open(partial, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rows[-1], ensure_ascii=False, default=str) + "\n")
    if stopped:
        print(json.dumps({"stopped_early": True, "completed": len(rows), "of": len(qs)}))
        return {"summary": {"incomplete": True, "completed": len(rows)}, "rows": rows}
    n = len(rows)
    rec = [r["recall_at_5"] for r in rows if r["recall_at_5"] is not None]
    summary = {"retriever": retriever_name, "questions": n, "build_seconds": round(build_s, 1),
               "answer_correct": sum(r["answer_correct"] for r in rows),
               "answer_correct_rate": round(sum(r["answer_correct"] for r in rows) / n, 3),
               "fact_ok": sum(r["fact_ok"] for r in rows),
               "status_acc": round(sum(r["status_ok"] for r in rows) / n, 3),
               "recall_at_5": round(sum(rec) / len(rec), 3) if rec else None,
               "citation_acc": round(statistics.mean(r["citation_acc"] for r in rows), 3),
               "figure_f1": round(statistics.mean(r["figure_f1"] for r in rows), 3),
               "kaggle_like": round(statistics.mean(r["kaggle_like"] for r in rows), 3),
               "median_seconds": statistics.median(r["seconds"] for r in rows),
               "total_answer_seconds": round(sum(r["seconds"] for r in rows), 1),
               "peak_gpu_gb": peak_gpu_gb(), "errors": sum(1 for r in rows if r["error"])}
    result = {"summary": summary, "rows": rows}
    if out:
        Path(out).write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default="hybrid_rerank")
    ap.add_argument("--questions", default=str(HERE / "data" / "dev_questions.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop after this many minutes (resume later)")
    a = ap.parse_args()
    r = evaluate(a.retriever, Path(a.questions), Path(a.out) if a.out else WORK_DIR / f"eval_{a.retriever}.json",
                 a.max_minutes)
    print(json.dumps(r["summary"]))
