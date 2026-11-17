"""Export real final-system answers as blank human-rating forms. Never invents ratings."""
from pathlib import Path
import argparse,csv,json,html,re,zipfile,hashlib

def export(questions_path,results_path,registry_path,pdf_dir,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    data=json.loads(Path(questions_path).read_text(encoding="utf-8"));questions=data["questions"]
    result=json.loads(Path(results_path).read_text(encoding="utf-8"))
    answers={r["id"]:r for r in result["rows"]}
    assert len(questions)==len(answers)==25
    assert set(answers)=={q["id"] for q in questions}
    assert not any(r.get("error") for r in answers.values()),"Do not hide failed inference rows"
    registry=[json.loads(l) for l in Path(registry_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    labelpage={(r["doc_id"],r["label"]):r["page"] for r in registry if r.get("label")}
    files={"DOC1":"Document.pdf","DOC2":"Document2_Supplement_A_Outturns_2011-2013.pdf","DOC3":"Document3_Briefing_B_Labour_Prices_Policy.pdf"}
    def pages(citations):
        got=[]
        for c in citations:
            if ":" not in c:continue
            doc,label=c.split(":",1)
            p=int(label[1:]) if re.fullmatch(r"p\d+",label) else labelpage.get((doc,label))
            if p and (doc,p) not in got:got.append((doc,p))
        return got
    fields=["rater","id","category","conversation_id","turn","prior_turns","question","answer","status","citations","figure_references","source_pages","reference_answer_draft","expected_status","groundedness_1to5","correct_0or1","supported_citations_count","total_citations_count","notes"]
    forms=[];prior={}
    for q in questions:
        a=answers[q["id"]]["pred"];cit=a.get("citations",[])
        row={"id":q["id"],"category":q["category"],"conversation_id":q["conversation_id"],"turn":q["turn"],"prior_turns":"\n".join(prior.get(q["conversation_id"],[])),"question":q["question"],"answer":a["answer"],"status":a["status"],"citations":",".join(cit) or "NONE","figure_references":",".join(a.get("figure_references",[])) or "NONE","source_pages":"; ".join(f"{d}:p{p}" for d,p in pages(cit)),"reference_answer_draft":q["answer"],"expected_status":q["status"],"total_citations_count":len(set(cit))}
        assert not any(isinstance(v,str) and v.startswith(("=","+","@","\t","\r")) for v in row.values()),"Spreadsheet formula prefix requires safe text encoding"
        forms.append(row)
        prior.setdefault(q["conversation_id"],[]).append("User: "+q["question"]+"\nSystem: "+a["answer"])
    for rater in ["Dhruv","Rishitha"]:
        with (out/f"ratings_{rater}.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows({**r,"rater":rater} for r in forms)
    import shutil,pdfplumber
    texts={}
    for doc,name in files.items():
        shutil.copyfile(Path(pdf_dir)/name,out/name)
        with pdfplumber.open(Path(pdf_dir)/name) as pdf:texts[doc]=[p.extract_text() or "" for p in pdf.pages]
    esc=html.escape
    def source_links(cits):
        return " · ".join(f'<a target="_blank" href="{files[d]}#page={p}">{d} PDF page {p}</a>' for d,p in pages(cits)) or "No resolvable cited page"
    sections=[]
    for row,q in zip(forms,questions):
        allpages=pages(answers[q["id"]]["pred"].get("citations",[]))
        excerpts="".join(f'<details><summary>{d}:p{p}, full extracted page text</summary><pre>{esc(texts[d][p-1])}</pre></details>' for d,p in allpages)
        priorhtml=f'<details><summary>Prior conversation turns</summary><pre>{esc(row["prior_turns"])}</pre></details>' if row["prior_turns"] else ""
        sections.append(f'<section id="{row["id"]}"><p class="eyebrow">{row["id"]} · {row["category"]} · turn {row["turn"]}</p><h2>{esc(row["question"])}</h2>{priorhtml}<h3>Final-system answer, verbatim</h3><p class="answer">{esc(row["answer"])}</p><p>Status: {esc(row["status"])}</p><p>Citations: {esc(row["citations"])}</p><p>Figure references: {esc(row["figure_references"])}</p><p>{source_links(answers[q["id"]]["pred"].get("citations",[]))}</p>{excerpts}<details><summary>Draft reference answer, verify against the PDFs</summary><p>{esc(q["answer"])}</p><p>Expected status: {esc(q["status"])}</p><p>{source_links(q["citations"])}</p></details><p class="hint">Rate in your CSV: groundedness 1–5. Optionally mark correctness 0/1 and number of genuinely supporting citations. Leave blank if not rated.</p></section>')
    nav=" ".join(f'<a href="#{r["id"]}">{r["id"]}</a>' for r in forms)
    css="body{margin:0;background:#fafafa;color:#27272a;font:16px/1.65 system-ui,sans-serif}main{max-width:900px;margin:auto;padding:32px 24px}h1{font-size:32px;line-height:1.2}h2{font-size:22px;line-height:1.35}h3{font-size:15px;margin-top:24px}.eyebrow{font-size:12px;letter-spacing:.08em;color:#52525b}section{padding:32px 0;border-bottom:1px solid #d4d4d8;scroll-margin-top:70px}.answer{white-space:pre-wrap;font-size:18px}a{color:#13795b}nav{position:sticky;top:0;background:#fafafa;padding:12px 0;border-bottom:1px solid #d4d4d8;display:flex;flex-wrap:wrap;gap:10px}nav a{font-size:12px}details{padding:10px 0}summary{cursor:pointer}pre{font:13px/1.6 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}.hint{color:#52525b;font-size:14px}"
    intro='<h1>Part 1 · human evaluation</h1><p>25 real final-system answers. Each member independently completes their own CSV. Do not compare ratings until both are finished. Read the complete instructions in README.md.</p><p><a href="ratings_Dhruv.csv" download>Dhruv CSV</a> · <a href="ratings_Rishitha.csv" download>Rishitha CSV</a></p><p><b>Groundedness:</b> 1 unsupported or contradictory; 2 major unsupported claims; 3 mixed support; 4 main claims supported with minor defects; 5 every claim supported and appropriately qualified. An answer may be grounded but incomplete. Do not infer correctness from a numeric-overlap score.</p><p>AI-assisted question draft created after code freeze. Both members must check originality and reference answers. Not a pre-development holdout. Blank scores are intentional, never AI-filled.</p>'
    (out/"review.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Part 1 human evaluation</title><style>'+css+'</style><main>'+intro+'<nav>'+nav+'</nav>'+''.join(sections)+'</main></html>',encoding="utf-8")
    manifest={"questions_sha256":hashlib.sha256(Path(questions_path).read_bytes()).hexdigest(),"model_results_sha256":hashlib.sha256(Path(results_path).read_bytes()).hexdigest(),"questions":25,"real_raters_required":["Dhruv","Rishitha"],"ratings_complete":0,"note":"Answers are copied byte-for-byte as JSON strings from one final-system evaluation run, not authored or edited by the exporter."}
    (out/"packet_manifest.json").write_text(json.dumps(manifest,indent=1),encoding="utf-8")
    print(json.dumps(manifest))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("questions");p.add_argument("results");p.add_argument("registry");p.add_argument("pdf_dir");p.add_argument("out");a=p.parse_args();export(a.questions,a.results,a.registry,a.pdf_dir,a.out)
