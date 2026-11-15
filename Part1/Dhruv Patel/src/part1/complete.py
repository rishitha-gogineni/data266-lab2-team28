"""Answer completion in code (no model call).

The writer model drafts the answer. This module then makes the answer complete from the system's own parsed
data, so that required facts never depend on what the model happened to write:

* Table values. For every table the answer references, the cells the question asks about (entity, measure,
  year or year range; follow-ups are resolved with the conversation) are read from the fact registry built at
  ingestion. If the draft does not state one of them exactly, including its sign ("a deficit of 1.7%" does not
  state -1.7), one sentence listing those cells is appended. Forecast cells are marked, and a forecast printed
  in brackets next to an outturn is shown with it.
* Figure captions. A referenced figure is named with its full caption (vintage, base date, year), which is what
  tells near-identical charts apart.

Nothing is added from a source the answer does not already reference, so figure references and citations are
unchanged, and no rule depends on a particular question.
"""
from __future__ import annotations

import re

from .ingest import ENTITIES
from .resolve import KIND_RANK, question_keys

MAX_WORDS = 105          # the submission limit is 120 words; leave a margin
MAX_CELLS = 8            # a longer slice is a table dump, not an answer
DISPLAY = {"unemployment": "unemployment rate", "inflation": "inflation rate",
           "labour force participation": "labour force participation rate"}

_YEAR = r"((?:19[5-9]|20[0-4])\d)"
# a year that names a data vintage ("fall-2011 forecast", "March 2014 vintage"), not the year asked about
VINTAGE = re.compile(r"\b(?:fall|autumn|spring|summer|winter|january|february|march|april|may|june|july|august|"
                     r"september|october|november|december)[-\s]+" + _YEAR + r"\b|\b" + _YEAR + r"\s+vintage\b", re.I)
SPAN = re.compile(r"\b(?:between|from)\s+" + _YEAR + r"\s+(?:and|to|through|until)\s+" + _YEAR + r"\b|\b" + _YEAR +
                  r"\s*(?:-|\u2013|to|through)\s*" + _YEAR + r"\b", re.I)
FROM = re.compile(r"\b(?:after|since|following|from|starting in)\s+(?:the\s+)?" + _YEAR + r"\b", re.I)
# "through 2010" ends a span; "through the 2008 crisis" means during it, so it is not an end year
UNTIL = re.compile(r"\b(?:(?:before|until|up to|prior to|leading up to)\s+(?:the\s+)?|through\s+)" + _YEAR + r"\b", re.I)

# a question about a stretch of time that names no year ("before and during the crisis", "yearly", "over time")
SPAN_WORDS = re.compile(r"\b(before and during|during and after|before and after|yearly|each year|every year|year by year|"
                        r"over time|over the years|over the period|trend)\b", re.I)

_LABELS = re.compile(r"\b(?:Figure|Table)\s+(?:[12]|[A-C])-\d+(?:\s*\(corrected\))?|\bDOC[123](?::p\d+(?::c\d+)?)?|"
                     r"\bp(?:age)?\.?\s?\d+\b", re.I)
_SIGNED = re.compile(r"(?<![\w.])([-\u2212]?)(\d+(?:,\d{3})*(?:\.\d+)?)(?!\d)")


def keys(text: str) -> tuple[set, set, set]:
    """question_keys plus wording the retrieval keys do not need: "output" alone means output growth."""
    # "as a share of GDP" is a unit, not a question about GDP growth
    text = re.sub(r"\b(?:as a )?(?:share|percent(?:age)?|fraction) of (?:gdp|output)\b|% of gdp\b", " ", text, flags=re.I)
    ents, meas, years = question_keys(text)
    low = text.lower()
    if "output growth" not in meas and re.search(r"\boutput\b", low):
        meas.add("output growth")
    for m in VINTAGE.finditer(text):
        years.discard(int(m.group(1) or m.group(2)))
    return ents, meas, years


def year_span(text: str) -> tuple:
    """(first year, last year) of the range a question describes ("after 2008", "2008 to 2012"); None = open."""
    lo = hi = None
    m = SPAN.search(text)
    if m:
        a, b = [int(x) for x in m.groups() if x]
        lo, hi = min(a, b), max(a, b)
    else:
        m = FROM.search(text)
        if m:
            lo = int(m.group(1))
        m = UNTIL.search(text)
        if m:
            hi = int(m.group(1))
    return lo, hi


def year_filter(text: str, years: set):
    """Years the question asks about: the years it names, or the range it describes."""
    lo, hi = year_span(text)
    if lo is None and hi is None:
        return (lambda y: y in years), False
    return (lambda y: (lo is None or y >= lo) and (hi is None or y <= hi)), True


def conversation_keys(question: str, memory=None) -> tuple[set, set, set]:
    """Entity, measure and year of the question; a follow-up inherits what it leaves out from the most
    recent turn of the same conversation that states it."""
    ents, meas, years = keys(question)
    turns = list(getattr(memory, "turns", []) or [])
    for t in reversed(turns):
        if ents and meas and years:
            break
        e2, m2, y2 = keys(t.question)
        ents, meas, years = ents or e2, meas or m2, years or y2
    return ents, meas, years


def signed_numbers(text: str) -> list[float]:
    out = []
    for m in _SIGNED.finditer(_LABELS.sub(" ", text or "")):
        v = float(m.group(2).replace(",", ""))
        out.append(-v if m.group(1) else v)
    return out


def _printed(f: dict) -> str:
    m = re.match(r"\s*([-\u2212]?\d+(?:\.\d+)?)", str(f.get("cell", "")))
    return m.group(1).replace("\u2212", "-") if m else f"{f['value']:g}"


def _unit(evidence) -> str:
    stub = str(((getattr(evidence, "extra", None) or {}).get("table") or {}).get("stub", ""))
    return "% of GDP" if re.search(r"of GDP", stub, re.I) else "%"


def _superseded(f: dict, facts: list) -> bool:
    rank = KIND_RANK.get(f["kind"], 0)
    return any(g["entity"] == f["entity"] and g["measure"] == f["measure"] and g["year"] == f["year"]
               and KIND_RANK.get(g["kind"], 0) > rank for g in facts)


def table_cells(label: str, doc_id: str, facts: list, ents: set, meas: set, want_year, has_years: bool,
                stated: list[float], all_years: bool = False) -> list[dict]:
    """The cells of one referenced table that the question asks about. A dimension the question leaves open
    (entity, measure or year) is limited to the values the answer already uses, so nothing unrelated is added."""
    rows = [f for f in facts if f.get("label") == label and f["doc_id"] == doc_id and f["kind"] != "forecast_reported"]
    if not rows or not (ents or meas):
        return []

    def said(f):  # magnitude match: "a deficit of 1.7%" uses the -1.7 cell
        return any(abs(abs(v) - abs(float(f["value"]))) < 1e-9 for v in stated)

    for dim, wanted in (("entity", ents), ("measure", meas)):
        if wanted:
            rows = [f for f in rows if f[dim] in wanted]
            if not rows:
                return []
    if has_years:
        rows = [f for f in rows if want_year(f["year"])]
    for dim, given in (("entity", bool(ents)), ("measure", bool(meas)), ("year", has_years or all_years)):
        if not given:
            used = {f[dim] for f in rows if said(f)}
            rows = [f for f in rows if f[dim] in used]
    return rows


def _is_group_table(label: str, doc_id: str, facts: list) -> bool:
    """Rows are country groups (World, Advanced economies, ...) and every row reports the same measure."""
    rows = [f for f in facts if f.get("label") == label and f["doc_id"] == doc_id]
    return bool(rows) and all(str(f.get("row", "")).strip() in ENTITIES for f in rows) and len({f["measure"] for f in rows}) == 1


def table_statement(label: str, evidence, facts: list, cells: list[dict], periods=()) -> str:
    unit = _unit(evidence)
    doc_id = evidence.doc_id
    cells = sorted(cells, key=lambda f: (ENTITIES.index(f["entity"]) if f["entity"] in ENTITIES else 99, f["measure"], f["year"]))

    def shown(f):
        s = f"{_printed(f)}{unit}"
        if f["kind"].startswith("forecast"):
            return s + " (forecast)"
        fc = next((g for g in facts if g.get("label") == label and g["doc_id"] == doc_id and g["kind"] == "forecast_reported"
                   and g["entity"] == f["entity"] and g["measure"] == f["measure"] and g["year"] == f["year"]), None)
        return s + (f" (forecast {fc['value']:g}{unit})" if fc else "")

    ents = list(dict.fromkeys(f["entity"] for f in cells))
    meas = list(dict.fromkeys(DISPLAY.get(f["measure"], f["measure"]) for f in cells))
    years = list(dict.fromkeys(f["year"] for f in cells))
    name = lambda f: DISPLAY.get(f["measure"], f["measure"])
    if len(years) == 1 and not periods:
        if len(ents) == 1 and len(meas) == 1:
            body = f"{ents[0]} {meas[0]} in {years[0]}: {shown(cells[0])}"
        elif len(meas) == 1:
            body = f"{meas[0]} in {years[0]}: " + ", ".join(f"{f['entity']} {shown(f)}" for f in cells)
        elif len(ents) == 1:
            body = f"{ents[0]} in {years[0]}: " + ", ".join(f"{name(f)} {shown(f)}" for f in cells)
        else:
            body = f"in {years[0]}: " + ", ".join(f"{f['entity']} {name(f)} {shown(f)}" for f in cells)
    else:
        groups: dict = {}
        for f in cells:
            groups.setdefault((f["entity"], name(f)), []).append(f)

        def averages(e, m):
            return [f"{_printed(p)}{unit} on average in {p['period']}" for p in periods
                    if p["entity"] == e and DISPLAY.get(p["measure"], p["measure"]) == m]

        body = "; ".join(f"{e} {m}: " + ", ".join(averages(e, m) + [f"{shown(f)} in {f['year']}" for f in fs])
                         for (e, m), fs in groups.items())
    out = f"{doc_id}:{label} reports {body}."
    if len(years) == 1 and len(meas) == 1 and len(ents) >= 3:
        hi = max(cells, key=lambda f: f["value"])
        lo = min(cells, key=lambda f: f["value"])
        if hi["value"] != lo["value"]:
            out += f" Of these, {hi['entity']} was highest and {lo['entity']} lowest."
    return out


def period_cells(periods, label: str, doc_id: str, cells: list, span: tuple) -> list:
    """Multi-year average cells of the same table, entity and measure (they live in the SQLite table store, not in
    the single-year fact registry) that fall inside the stretch of time the question asks about."""
    wanted = {(f["entity"], f["measure"]) for f in cells}
    lo, hi = span
    out = []
    for p in periods or []:
        m = re.fullmatch(r"(\d{4})-(\d{4})", str(p.get("period") or ""))
        if not m or p.get("table_label") != label or p.get("doc_id") != doc_id or (p["entity"], p["measure"]) not in wanted:
            continue
        if (lo is not None and int(m.group(2)) < lo) or (hi is not None and int(m.group(1)) > hi):
            continue
        out.append(p)
    return sorted(out, key=lambda p: p["period"])


def caption_statement(label: str, evidence, answer: str) -> str:
    cap = " ".join(str(getattr(evidence, "caption", "") or "").split()).rstrip(".")
    if len(cap.split()) < 4:
        return ""
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    if norm(cap) in norm(answer):
        return ""
    return f'Source: {label}, "{cap}" ({evidence.doc_id}).'


def complete_answer(question: str, answer: str, figs: list, evidence: list, facts: list, memory=None,
                    max_words: int = MAX_WORDS, periods=None) -> str:
    """Append the table values and figure captions a complete answer needs; never exceeds max_words."""
    by_label = {}
    for e in evidence:
        if e.label and str(e.trust_level).lower() != "low":
            by_label.setdefault(e.label, e)
    ents, meas, years = conversation_keys(question, memory)
    want_year, ranged = year_filter(question, years)
    has_years = bool(years) or ranged
    extra = []
    for label in figs:
        e = by_label.get(label)
        if e is None or e.kind != "table":
            continue
        stated = signed_numbers(answer + " " + " ".join(extra))
        all_years = not has_years and bool(SPAN_WORDS.search(question))
        cells = table_cells(label, e.doc_id, facts, ents, meas, want_year, has_years, stated, all_years=all_years)
        # a question about a stretch of time also gets the table's period averages that fall inside that stretch
        pcs = period_cells(periods, label, e.doc_id, cells, year_span(question)) if (ranged or all_years) else []
        must = [f for f in cells if not f["kind"].startswith("forecast") and not _superseded(f, facts)] + pcs
        if not cells or all(any(abs(v - float(f["value"])) < 1e-9 for v in stated) for f in must):
            continue
        if _is_group_table(label, e.doc_id, facts) and len({f["year"] for f in cells}) == 1 and not pcs:
            yr, mea = cells[0]["year"], cells[0]["measure"]
            cells = [f for f in facts if f.get("label") == label and f["doc_id"] == e.doc_id and f["year"] == yr
                     and f["measure"] == mea and f["kind"] == cells[0]["kind"]]
        if len(cells) + len(pcs) > MAX_CELLS:
            pcs = []
        if len(cells) > MAX_CELLS:
            continue
        extra.append(table_statement(label, e, facts, cells, pcs))
    for label in figs[:2]:
        e = by_label.get(label)
        if e is not None and e.kind == "figure":
            c = caption_statement(label, e, answer)
            if c:
                extra.append(c)
    out = " ".join(answer.split())
    for add in extra:
        if len((out + " " + add).split()) <= max_words:
            out = (out.rstrip() + " " + add).strip()
    return out
