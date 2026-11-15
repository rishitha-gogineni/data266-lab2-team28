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
    "unemployment": ("unemployment rate", "rate of unemployment", "unemployment", "jobless"),
    "inflation": ("inflation", "price level", "deflator", "consumer price", "cpi"),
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
    if "chinese" in low:
        ents.add("China")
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
    # "duration of unemployment", "unemployment benefits" are not the unemployment rate
    if "unemployment" in meas and "unemployment rate" not in low and \
            re.search(r"\b(duration|length|spells?|benefits?|insurance|long-term|weeks)\b", low):
        meas.discard("unemployment")
    if "output growth" in meas and ("unemployment" in meas or "inflation" in meas) and "growth" not in low.replace("output growth", ""):
        pass
    years = set(int(y) for y in YEAR.findall(text))
    return ents, meas, years


def _v(x) -> str:
    return f"{x:.1f}" if float(x).is_integer() else f"{x:g}"


def _where(f: dict) -> str:
    return f"{f['doc_id']}:{f['label']}" if f.get("label") else f"{f['doc_id']}:p{f['page']}"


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
                          "sentence": f"This revised value replaces {_v(r.get('replaces'))}" +
                                      (f" in {_where(replaced[0])}." if replaced else "."),
                          "labels": [o["label"] for o in replaced if o.get("label")],
                          "pages": [f"{r['doc_id']}:p{r['page']}"]})
            continue
        if outs and fcs:
            o = max(outs, key=lambda f: TRUST_RANK.get(f["trust"], 0))
            fc = [f for f in fcs if abs(f["value"] - o["value"]) > 1e-9]
            if fc:
                notes.append(f"OUTTURN REPLACES FORECAST ({head}): actual {_fmt(o)} replaces the forecast "
                             f"{', '.join(_fmt(f) for f in fc)}; forecast error (outturn minus forecast) = "
                             f"{o['value'] - fc[0]['value']:+.1f} points. Report the actual value and mention the forecast it replaces.")
                flags.append({"type": "outturn", "key": head, "value": o["value"], "replaces": fc[0]["value"],
                              "sentence": f"The outturn replaces the forecast of {_v(fc[0]['value'])}"
                                          f" ({_where([f for f in fc if f['kind'] == 'forecast'][0] if any(f['kind'] == 'forecast' for f in fc) else fc[0])}).",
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
                                 f"Status must be conflict: give both values and prefer {_v(hi['value'])} from the higher-trust source.")
                    flags.append({"type": "conflict", "key": head, "preferred": hi["value"], "other": lo["value"],
                                  "labels": [x for x in (hi.get("label"), lo.get("label")) if x],
                                  "docs": [hi["doc_id"], lo["doc_id"]],
                                  "pages": [_where(x) for x in (hi, lo) if not x.get("label")],
                                  "sentence": f"Sources disagree on {head}: {_where(hi)} ({hi['trust']} trust) reports "
                                              f"{_v(hi['value'])}, {_where(lo)} ({lo['trust']} trust) reports {_v(lo['value'])}; "
                                              f"prefer {_v(hi['value'])}."})
    return notes, flags


# ----------------------------------------------------------------------------- premise check
PRESUPPOSE = re.compile(r"^\s*(why|how come|what caused|what explains|explain|given that|since|how much did|by how much did|"
                        r"how far did|how sharply did|when .* (rose|fell|contracted))\b", re.I)
UP = re.compile(r"\b(rise|rose|risen|increase[ds]?|went up|go up|climb(ed)?|jump(ed)?|higher|accelerat\w*)\b", re.I)
DOWN = re.compile(r"\b(fall|fell|fallen|decrease[ds]?|decline[ds]?|went down|go down|drop(ped)?|lower|slow(ed)?)\b", re.I)
CONTRACT = re.compile(r"\b(contract(ed|ion)?|shr[ai]nk|shrunk|negative growth|recession)\b", re.I)
EXPAND = re.compile(r"\b(grow|grew|grown|expand(ed)?|positive growth)\b", re.I)
KIND_RANK = {"revision": 4, "outturn": 3, "forecast": 1, "forecast_reported": 0}


def _best(facts, ent, mea, yr):
    c = [f for f in facts if f["entity"] == ent and f["measure"] == mea and f["year"] == yr]
    if not c:
        return None
    return max(c, key=lambda f: (KIND_RANK.get(f["kind"], 0), TRUST_RANK.get(f["trust"], 0)))


def premise_check(question: str, facts: list[dict]) -> list[str]:
    """Notes when a presupposing question ("Why did X rise in 2012?") contradicts the documents."""
    if not PRESUPPOSE.search(question):
        return []
    ents, meas, years = question_keys(question)
    if len(ents) != 1 or not years:
        return []
    ent = next(iter(ents))
    out = []
    year = max(years)
    for mea in meas:
        cur = _best(facts, ent, mea, year)
        if not cur:
            continue
        where = f"{cur['doc_id']}:{cur['label']}" if cur.get("label") else f"{cur['doc_id']}:p{cur['page']}"
        if mea == "output growth" and (CONTRACT.search(question) or EXPAND.search(question)):
            says_contract = bool(CONTRACT.search(question))
            if says_contract and cur["value"] > 0:
                out.append(f"FALSE PREMISE: the question assumes {ent} output contracted in {year}, but {where} reports "
                           f"growth of {cur['value']:g}%. Status must be false_premise; correct it.")
            elif not says_contract and cur["value"] < 0:
                out.append(f"FALSE PREMISE: the question assumes {ent} output grew in {year}, but {where} reports "
                           f"{cur['value']:g}%, a contraction. Status must be false_premise; correct it.")
            continue
        up, down = bool(UP.search(question)), bool(DOWN.search(question))
        if up == down:
            continue
        prev_year = min(years) if len(years) > 1 else year - 1
        prev = _best(facts, ent, mea, prev_year)
        if not prev or prev_year == year:
            continue
        rose = cur["value"] > prev["value"]
        fell = cur["value"] < prev["value"]
        if (up and fell) or (down and rose) or ((up or down) and not rose and not fell):
            direction = "rose" if rose else ("fell" if fell else "was unchanged")
            out.append(f"FALSE PREMISE: the question assumes {ent} {mea} {'rose' if up else 'fell'} in {year}, but it "
                       f"{direction}: {prev['value']:g} in {prev_year} to {cur['value']:g} in {year} ({where}). "
                       f"Status must be false_premise; state the actual values.")
    return out
