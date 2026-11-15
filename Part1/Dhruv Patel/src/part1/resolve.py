"""Source resolution from structured table facts (no model involved).

For the quantities a question asks about, compare what each document reports:
  * an explicit revision replaces the earlier value,
  * an outturn replaces a forecast for the same variable and year,
  * two values from different documents with no revision note are a conflict;
    the higher-trust source is preferred.
These rules come from kb_manifest.json's precedence policy, not from questions.
"""
from __future__ import annotations

import re
from collections import defaultdict

from .ingest import ENTITIES, find_entity

TRUST_RANK = {"high": 3, "medium": 2, "low": 1}
MEASURE_WORDS = {
    "output growth": ("output growth", "gdp growth", "growth rate of output", "growth of output", "growth", "grew",
                      "grow", "gdp", "contract", "recession", "expand"),
    "unemployment": ("unemployment", "jobless"),
    "inflation": ("inflation", "price level", "deflator"),
    "revenues": ("revenue",),
    "spending": ("spending", "expenditure", "outlays"),
    "budget balance": ("budget balance", "deficit", "surplus", "budget"),
    "labour force participation": ("participation",),
}
YEAR = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")


def question_keys(text: str) -> tuple[set, set, set]:
    low = text.lower()
    ents = {e for e in ENTITIES if e.lower() in low}
    if re.search(r"\bu\.?s\.?\b|america", low):
        ents.add("United States")
    if re.search(r"\beuro ?(area|zone)\b|eurozone", low):
        ents.add("Euro area")
    if "world" in low or "global" in low:
        ents.add("World")
    if "advanced" in low:
        ents.add("Advanced economies")
    if "emerging" in low:
        ents.add("Emerging and developing economies")
    meas = set()
    for m, words in MEASURE_WORDS.items():
        if any(w in low for w in words):
            meas.add(m)
    if "output growth" in meas and ("unemployment" in meas or "inflation" in meas) and "growth" not in low.replace("output growth", ""):
        pass
    years = set(int(y) for y in YEAR.findall(text))
    return ents, meas, years


def _fmt(f: dict) -> str:
    where = f"{f['doc_id']}:{f['label']}" if f.get("label") else f"{f['doc_id']}:p{f['page']}"
    return f"{f['value']:g} ({where}, {f['kind']}, {f['trust']} trust)"


def resolution_notes(text: str, facts: list[dict]) -> tuple[list[str], list[dict]]:
    """Notes for the answer writer plus structured flags (used by the status check)."""
    ents, meas, years = question_keys(text)
    if not ents or not meas or not years:
        return [], []
    groups = defaultdict(list)
    for f in facts:
        if f["entity"] in ents and f["measure"] in meas and f["year"] in years:
            groups[(f["entity"], f["measure"], f["year"])].append(f)
    notes, flags = [], []
    for (ent, mea, yr), fs in sorted(groups.items()):
        rev = [f for f in fs if f["kind"] == "revision"]
        outs = [f for f in fs if f["kind"] == "outturn"]
        fcs = [f for f in fs if f["kind"] in ("forecast", "forecast_reported")]
        head = f"{ent}, {mea}, {yr}"
        if rev:
            r = rev[-1]
            replaced = [o for o in outs if abs(o["value"] - r.get("replaces", 1e9)) < 1e-9]
            notes.append(f"REVISION ({head}): {r['doc_id']}:p{r['page']} states a revision to {r['value']:g}, "
                         f"replacing {r.get('replaces'):g}" + (f" reported in {', '.join(_fmt(o) for o in replaced)}" if replaced else "")
                         + ". Use the revised value and mention the value it replaces.")
            flags.append({"type": "revision", "key": head, "value": r["value"], "replaces": r.get("replaces"),
                          "labels": [o["label"] for o in replaced if o.get("label")],
                          "pages": [f"{r['doc_id']}:p{r['page']}"]})
            continue
        if outs and fcs:
            o = max(outs, key=lambda f: TRUST_RANK.get(f["trust"], 0))
            fc = [f for f in fcs if abs(f["value"] - o["value"]) > 1e-9]
            if fc:
                notes.append(f"OUTTURN REPLACES FORECAST ({head}): actual {_fmt(o)} replaces the forecast "
                             f"{', '.join(_fmt(f) for f in fc)}. Report the actual value and mention the forecast it replaces.")
                flags.append({"type": "outturn", "key": head, "value": o["value"], "replaces": fc[0]["value"],
                              "labels": [o["label"]] + [f["label"] for f in fc if f.get("label") and f["kind"] == "forecast"]})
        # conflicts: different documents, both outturns, different values, no revision
        by_doc = {}
        for f in outs:
            by_doc.setdefault(f["doc_id"], f)
        vals = list(by_doc.values())
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                a, b = vals[i], vals[j]
                if abs(a["value"] - b["value"]) > 1e-9:
                    hi, lo = sorted([a, b], key=lambda f: -TRUST_RANK.get(f["trust"], 0))
                    notes.append(f"CONFLICT ({head}): {_fmt(hi)} versus {_fmt(lo)}; no revision note links them. "
                                 f"Status must be conflict: give both values and prefer {hi['value']:g} from the higher-trust source.")
                    flags.append({"type": "conflict", "key": head, "preferred": hi["value"], "other": lo["value"],
                                  "labels": [x for x in (hi.get("label"), lo.get("label")) if x],
                                  "docs": [hi["doc_id"], lo["doc_id"]]})
    return notes, flags
