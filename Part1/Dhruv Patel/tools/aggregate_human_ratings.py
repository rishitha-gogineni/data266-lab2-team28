"""Validate two independent human-rating CSVs and summarize supplied ratings only."""
import argparse,csv,json,statistics
from pathlib import Path

def read_ratings(path, rater, expected):
    rows=list(csv.DictReader(Path(path).open(encoding="utf-8-sig",newline="")))
    assert len(rows)==25, f"{rater}: expected25 rows"
    ids=[r["id"] for r in rows]
    assert len(set(ids))==25 and set(ids)==set(expected),f"{rater}: duplicate/missing IDs"
    out={}
    for r in rows:
        assert r["rater"]==rater,f"{rater}: wrong rater name"
        assert r["answer"]==expected[r["id"]]["pred"]["answer"],f'{rater}: edited model answer at {r["id"]}'
        s=r["groundedness_1to5"].strip()
        assert not s or s in {"1","2","3","4","5"},f'{rater}: invalid groundedness at {r["id"]}'
        c=r.get("correct_0or1","").strip()
        assert not c or c in {"0","1"},f'{rater}: invalid correctness at {r["id"]}'
        n=len(set(expected[r["id"]]["pred"].get("citations",[])))
        assert int(r["total_citations_count"])==n,f'{rater}: edited citation total at {r["id"]}'
        k=r.get("supported_citations_count","").strip()
        assert not k or (k.isdigit() and 0<=int(k)<=n),f'{rater}: invalid support count at {r["id"]}'
        out[r["id"]]={"groundedness":int(s) if s else None,"correct":int(c) if c else None,"support":int(k) if k else None,"citations":n,"notes":r.get("notes","")}
    return out

def aggregate(final_results,dhruv,rishitha):
    source=json.loads(Path(final_results).read_text(encoding="utf-8"))
    expected={r["id"]:r for r in source["rows"]}
    raters={"Dhruv":read_ratings(dhruv,"Dhruv",expected),"Rishitha":read_ratings(rishitha,"Rishitha",expected)}
    summary={"required_groundedness_ratings":50,"completed_groundedness_ratings":0,"raters":{},"note":"Only supplied human scores are aggregated. Missing scores remain missing; no AI ratings are imputed."}
    pool=[]
    for name,items in raters.items():
        scores=[r["groundedness"] for r in items.values() if r["groundedness"] is not None]
        correct=[r["correct"] for r in items.values() if r["correct"] is not None]
        support=[r for r in items.values() if r["support"] is not None]
        denominator=sum(r["citations"] for r in support)
        summary["raters"][name]={"groundedness_count":len(scores),"groundedness_mean":statistics.mean(scores) if scores else None,"correctness_count":len(correct),"correct_answers":sum(correct) if correct else None,"citation_support_rows":len(support),"supported_citations":sum(r["support"] for r in support),"total_citations_on_rated_rows":denominator,"citation_micro_accuracy":sum(r["support"] for r in support)/denominator if denominator else None}
        pool+=scores
    pairs=[(raters["Dhruv"][i]["groundedness"],raters["Rishitha"][i]["groundedness"]) for i in expected if raters["Dhruv"][i]["groundedness"] is not None and raters["Rishitha"][i]["groundedness"] is not None]
    summary.update(completed_groundedness_ratings=len(pool),groundedness_pooled_mean=statistics.mean(pool) if pool else None,paired_ratings=len(pairs),agreement_within_one_point=sum(abs(a-b)<=1 for a,b in pairs)/len(pairs) if pairs else None,complete=len(pool)==50)
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("results");p.add_argument("dhruv");p.add_argument("rishitha");p.add_argument("--out");a=p.parse_args()
    s=aggregate(a.results,a.dhruv,a.rishitha);text=json.dumps(s,indent=1)
    if a.out:Path(a.out).write_text(text+"\n",encoding="utf-8")
    print(text)
