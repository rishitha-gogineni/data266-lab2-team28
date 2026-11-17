"""Export the dense-only baseline answers as blank correctness forms. Never invents ratings.

The course's primary Part 1 metric (answers correct out of 25: numbers within 1 percent and the
status right) is reported for the baseline and the final system. Final answers were rated earlier;
this form covers the baseline answers. Answers are copied verbatim from one evaluation run.
"""
from pathlib import Path
import argparse, csv, json, html, re, hashlib, shutil

FILES = {"DOC1": "Document.pdf", "DOC2": "Document2_Supplement_A_Outturns_2011-2013.pdf",
         "DOC3": "Document3_Briefing_B_Labour_Prices_Policy.pdf"}
FIELDS = ["rater", "id", "category", "conversation_id", "turn", "prior_turns", "question", "answer", "status",
          "citations", "figure_references", "identical_to_final_answer", "reference_answer_draft", "expected_status",
          "correct_0or1", "supported_citations_count", "total_citations_count", "notes"]


def export(questions_path, baseline_path, final_path, registry_path, pdf_dir, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    questions = json.loads(Path(questions_path).read_text(encoding="utf-8"))["questions"]
    base = {r["id"]: r for r in json.loads(Path(baseline_path).read_text(encoding="utf-8"))["rows"]}
    final = {r["id"]: r for r in json.loads(Path(final_path).read_text(encoding="utf-8"))["rows"]}
    assert len(questions) == len(base) == 25 and set(base) == {q["id"] for q in questions}
    assert not any(r.get("error") for r in base.values()), "Do not hide failed inference rows"
    registry = [json.loads(l) for l in Path(registry_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    labelpage = {(r["doc_id"], r["label"]): r["page"] for r in registry if r.get("label")}

    def pages(cits):
        got = []
        for c in cits:
            if ":" not in c:
                continue
            doc, label = c.split(":", 1)
            p = int(label[1:]) if re.fullmatch(r"p\d+", label) else labelpage.get((doc, label))
            if p and (doc, p) not in got:
                got.append((doc, p))
        return got

    def key(p):
        return (p["answer"], p["status"], tuple(p.get("citations", [])), tuple(p.get("figure_references", [])))

    rows, prior = [], {}
    for q in questions:
        a = base[q["id"]]["pred"]; cit = a.get("citations", [])
        rows.append({"id": q["id"], "category": q["category"], "conversation_id": q["conversation_id"],
                     "turn": q["turn"], "prior_turns": "\n".join(prior.get(q["conversation_id"], [])),
                     "question": q["question"], "answer": a["answer"], "status": a["status"],
                     "citations": ",".join(cit) or "NONE", "figure_references": ",".join(a.get("figure_references", [])) or "NONE",
                     "identical_to_final_answer": "yes" if key(a) == key(final[q["id"]]["pred"]) else "no",
                     "reference_answer_draft": q["answer"], "expected_status": q["status"],
                     "total_citations_count": len(set(cit))})
        prior.setdefault(q["conversation_id"], []).append("User: " + q["question"] + "\nSystem: " + a["answer"])
    for rater in ["Dhruv", "Rishitha"]:
        with (out / f"baseline_ratings_{rater}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows({**r, "rater": rater} for r in rows)
    import pdfplumber
    texts = {}
    for doc, name in FILES.items():
        shutil.copyfile(Path(pdf_dir) / name, out / name)
        with pdfplumber.open(Path(pdf_dir) / name) as pdf:
            texts[doc] = [p.extract_text() or "" for p in pdf.pages]
    esc = html.escape

    def links(cits):
        return " · ".join(f'<a target="_blank" href="{FILES[d]}#page={p}">{d} PDF page {p}</a>' for d, p in pages(cits)) or "No resolvable cited page"
    secs = []
    for row, q in zip(rows, questions):
        cits = base[q["id"]]["pred"].get("citations", [])
        ex = "".join(f'<details><summary>{d}:p{p}, full extracted page text</summary><pre>{esc(texts[d][p-1])}</pre></details>' for d, p in pages(cits))
        pr = f'<details><summary>Prior conversation turns (baseline)</summary><pre>{esc(row["prior_turns"])}</pre></details>' if row["prior_turns"] else ""
        same = '<p class="hint">This answer is identical to the final-system answer you rated earlier.</p>' if row["identical_to_final_answer"] == "yes" else ""
        secs.append(f'<section id="{row["id"]}"><p class="eyebrow">{row["id"]} · {row["category"]} · turn {row["turn"]}</p><h2>{esc(row["question"])}</h2>{pr}<h3>Dense-only baseline answer, verbatim</h3><p class="answer">{esc(row["answer"])}</p><p>Status: {esc(row["status"])}</p><p>Citations: {esc(row["citations"])}</p><p>Figure references: {esc(row["figure_references"])}</p><p>{links(cits)}</p>{same}{ex}<details><summary>Reference answer</summary><p>{esc(q["answer"])}</p><p>Expected status: {esc(q["status"])}</p><p>{links(q["citations"])}</p></details></section>')
    nav = " ".join(f'<a href="#{r["id"]}">{r["id"]}</a>' for r in rows)
    css = "body{margin:0;background:#fafafa;color:#27272a;font:16px/1.65 system-ui,sans-serif}main{max-width:900px;margin:auto;padding:32px 24px}h1{font-size:32px;line-height:1.2}h2{font-size:22px;line-height:1.35}h3{font-size:15px;margin-top:24px}.eyebrow{font-size:12px;letter-spacing:.08em;color:#52525b}section{padding:32px 0;border-bottom:1px solid #d4d4d8;scroll-margin-top:70px}.answer{white-space:pre-wrap;font-size:18px}a{color:#13795b}nav{position:sticky;top:0;background:#fafafa;padding:12px 0;border-bottom:1px solid #d4d4d8;display:flex;flex-wrap:wrap;gap:10px}nav a{font-size:12px}details{padding:10px 0}summary{cursor:pointer}pre{font:13px/1.6 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}.hint{color:#52525b;font-size:14px}"
    intro = ('<h1>Part 1 · baseline correctness</h1><p>25 real answers from the dense-only baseline (same question set and answer layer as the final system; only retrieval differs). '
             'Each member fills their own CSV. Per answer: <b>correct_0or1</b> = 1 only if every number the reference asks for is within 1 percent, nothing it states contradicts the documents, and the status equals the expected status. '
             '<b>supported_citations_count</b> = how many of the cited sources really support the answer. Groundedness is not needed for the baseline.</p>'
             '<p><a href="baseline_ratings_Dhruv.csv" download>Dhruv CSV</a> · <a href="baseline_ratings_Rishitha.csv" download>Rishitha CSV</a></p>')
    (out / "review.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Part 1 baseline correctness</title><style>' + css + '</style><main>' + intro + '<nav>' + nav + '</nav>' + ''.join(secs) + '</main></html>', encoding="utf-8")
    manifest = {"questions_sha256": hashlib.sha256(Path(questions_path).read_bytes()).hexdigest(),
                "baseline_results_sha256": hashlib.sha256(Path(baseline_path).read_bytes()).hexdigest(),
                "questions": 25, "identical_to_final": sum(r["identical_to_final_answer"] == "yes" for r in rows),
                "ratings_complete": 0, "note": "Answers copied verbatim from the dense-only evaluation run; ratings left blank."}
    (out / "packet_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ["questions", "baseline", "final", "registry", "pdf_dir", "out"]:
        p.add_argument(a)
    a = p.parse_args()
    export(a.questions, a.baseline, a.final, a.registry, a.pdf_dir, a.out)
