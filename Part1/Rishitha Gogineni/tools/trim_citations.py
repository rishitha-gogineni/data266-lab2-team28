"""Make citation-trimmed copies of a submission for an A/B test. Only the citations column changes."""
import csv, re, sys

LABEL = re.compile(r":(?:Figure|Table) ")
KEEP_ALL = {"conflict", "session_override", "not_found"}


def moderate(row):
    cites = [c for c in row["citations"].split(",") if c and c != "NONE"]
    if row["status"] in KEEP_ALL or not cites:
        return cites
    labelled = [c for c in cites if LABEL.search(c)]
    pages = [c for c in cites if not LABEL.search(c)]
    if labelled:
        # A figure or table holds the answer; keep a page only when the answer names its document.
        named = set(re.findall(r"\bDOC\d\b", row["answer"]))
        kept = labelled + [c for c in pages if c.split(":")[0] in named]
        # Never drop a document entirely: keep its first page if nothing else from it remains.
        for page in pages:
            if page.split(":")[0] not in {c.split(":")[0] for c in kept}:
                kept.append(page)
        return kept
    return pages[:2]


def strict(row):
    cites = [c for c in row["citations"].split(",") if c and c != "NONE"]
    if row["status"] in KEEP_ALL or not cites:
        return cites
    labelled = [c for c in cites if LABEL.search(c)]
    return labelled if labelled else cites[:1]


source, out_dir = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else "run"
rows = list(csv.DictReader(open(source, encoding="utf-8")))
for name, rule in (("moderate", moderate), ("strict", strict)):
    changed = []
    out = []
    for row in rows:
        cites = rule(row)
        new = ",".join(cites) if cites else "NONE"
        if new != row["citations"]:
            changed.append((row["id"], row["citations"], new))
        out.append({**row, "citations": new})
    path = f"{out_dir}/submission_{tag}_cites_{name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(out)
    print(f"== {name}: {len(changed)} rows changed -> {path}")
    for row_id, old, new in changed:
        print(f"  {row_id}: {old}  ->  {new}")
