"""Claim-level provenance: which evidence supports each number in an answer.

A number in the answer is attributed to a source only when the source states that value
for the same year (and, where the answer names them, the same entity and sign). Table cells
are matched through the parsed grid (row, group, column header), figures through the
question-specific reading and printed labels, text through the sentence that contains both
the value and the year. A shared digit string alone is not support. Arithmetic results are
attributed through their operands (the model's listed calculations).

This is a deterministic check of where a stated value comes from; it does not prove that
the answer's wording is entailed by the source.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .ingest import find_entity

NUM = re.compile(r"(?<![\w.])([-\u2212]?)(\d+(?:,\d{3})*(?:\.\d+)?)(?![\d])")
YEAR = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
NEG_WORDS = re.compile(r"deficit|fell|fall|declin|contract|negative|below|minus|drop|shr[ai]nk|down|loss|lower", re.I)


@dataclass
class Claim:
    value: float          # signed as written
    text: str             # number as written
    decimals: int
    year: Optional[int]
    entity: str
    negated: bool         # the clause describes a fall/deficit, so a negative source value matches
    explicit: str = ""    # "DOC1:Table 1-4" when the answer attributes the value explicitly
    support: list = field(default_factory=list)   # [(evidence_id, score, how)]


def _is_year(s: str) -> bool:
    return bool(re.fullmatch(r"(19[5-9]\d|20[0-4]\d)", s))


EXPLICIT = re.compile(r"^[^.;]{0,40}?\(?\b(DOC\d)[:,]?\s*((?:Figure|Table)\s+[A-Z]?-?\d+(?:-\d+)?(?:\s*\(corrected\))?)")


def extract_claims(answer: str, calcs=None, exclude=()) -> list[Claim]:
    out = []
    excl = {abs(float(x)) for x in exclude}
    texts = [answer]
    for c in (calcs or [])[:6]:
        if isinstance(c, dict) and c.get("expression"):
            texts.append(str(c["expression"]))
    for ti, text in enumerate(texts):
        for m in NUM.finditer(text):
            raw = m.group(2).replace(",", "")
            if _is_year(raw) or ("." not in raw and int(raw) <= 10 and ti == 0 and not m.group(1)):
                continue
            sign = -1.0 if m.group(1) else 1.0
            val = sign * float(raw)
            if abs(val) in excl:
                continue  # the user's own values for this conversation are not document claims
            lo, hi = max(0, m.start() - 60), min(len(text), m.end() + 30)
            window = text[lo:hi]
            years = [(abs((lo + y.start()) - m.start()), int(y.group(1))) for y in YEAR.finditer(window)]
            year = min(years)[1] if years else None
            ent = find_entity(text[max(0, m.start() - 80):m.end()]) or (find_entity(text) if ti == 0 else "")
            dec = len(raw.split(".")[1]) if "." in raw else 0
            ex = EXPLICIT.match(text[m.end():m.end() + 60])
            out.append(Claim(val, m.group(0), dec, year, ent, bool(NEG_WORDS.search(window)),
                             explicit=(f"{ex.group(1)}:{' '.join(ex.group(2).split())}" if ex else "")))
    return out


def _value_match(claim: Claim, v: float) -> bool:
    tol = 0.5 * 10 ** (-claim.decimals) + 1e-9
    if abs(claim.value - v) <= tol:
        return True
    return claim.value > 0 and v < 0 and claim.negated and abs(claim.value + v) <= tol


def _cells(e) -> list[dict]:
    """Table cells with their year, entity and measure context."""
    tbl = (e.extra or {}).get("table") or {}
    out = []
    cap = (e.caption or "")
    for r in tbl.get("rows", []):
        for h, v in zip(tbl.get("header", []), r.get("cells", [])):
            if not v:
                continue
            nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", v.replace("\u2212", "-"))]
            yh, yl = YEAR.findall(h), YEAR.findall(r.get("label", ""))
            year = int(yh[0]) if len(yh) == 1 and "-" not in h else (int(yl[0]) if len(yl) == 1 else None)
            ent = find_entity(r.get("label", "")) or find_entity(r.get("group", "")) or \
                find_entity(tbl.get("stub", "")) or find_entity(cap)
            for k, x in enumerate(nums):
                out.append({"value": x, "year": year, "entity": ent, "bracket": k > 0,
                            "where": f"{r.get('group', '')} {r.get('label', '')} | {h}".strip()})
    return out


def _sentences_with(text: str, claim: Claim) -> bool:
    for sent in re.split(r"(?<=[.!?;])\s+", text):
        for m in NUM.finditer(sent):
            raw = m.group(2).replace(",", "")
            v = (-1.0 if m.group(1) else 1.0) * float(raw)
            if _value_match(claim, v) and (claim.year is None or str(claim.year) in sent):
                return True
    return False


def attribute(claims: list[Claim], evidence: list, readings: dict) -> list[Claim]:
    for c in claims:
        for rank, e in enumerate(evidence):
            score, how = 0.0, ""
            if e.kind == "table":
                for cell in _cells(e):
                    if not _value_match(c, cell["value"]):
                        continue
                    if c.year is not None and cell["year"] is not None and cell["year"] != c.year:
                        continue
                    if c.entity and cell["entity"] and cell["entity"] != c.entity:
                        continue
                    s = 2.0 + (1.0 if c.year is not None and cell["year"] == c.year else 0) + \
                        (0.5 if c.entity and cell["entity"] == c.entity else 0) - (0.3 if cell["bracket"] else 0)
                    if s > score:
                        score, how = s, "table cell " + cell["where"]
            elif e.kind == "figure":
                src = (readings.get(e.label, "") + " ") + e.text.split("Description (model-written, search aid):")[-1]
                if _sentences_with(src, c) or (c.year is None and any(_value_match(c, (-1.0 if m.group(1) else 1.0) * float(m.group(2).replace(",", ""))) for m in NUM.finditer(readings.get(e.label, "")))):
                    score, how = (2.5 if e.label in readings else 1.5), "figure reading" if e.label in readings else "figure description"
            else:
                if _sentences_with(e.text, c):
                    score, how = 2.0, "text sentence"
            if score > 0:
                if c.explicit and c.explicit in (e.evidence_id, e.citation):
                    score += 2.0  # the answer names this source for the value
                c.support.append((e.evidence_id, score - 0.01 * rank, how))
        c.support.sort(key=lambda x: -x[1])
    return claims


def select_sources(claims: list[Claim], evidence: list, preferred_ids: list[str],
                   prefer_kind: str = "") -> tuple[list[str], dict]:
    """One source per claim: the model's own cited source if it supports the claim, else the best supporter.

    Returns (evidence ids in answer order, {claim text: (evidence id, how)}).
    """
    chosen, why = [], {}
    pref = set(preferred_ids)
    kind = {e.evidence_id: e.kind for e in evidence}
    for c in claims:
        if not c.support:
            continue
        if prefer_kind:  # the question points at a chart (or a table): prefer that kind of source
            c.support = sorted(((i, s + (1.5 if kind.get(i) == prefer_kind else 0.0), h) for i, s, h in c.support),
                               key=lambda x: -x[1])
        best_score = c.support[0][1]
        best_kind = kind.get(c.support[0][0])
        # the model's own choice wins near-ties, but never swaps a table/text value for a chart estimate
        # unless the question points at a chart
        pick = next((s for s in c.support if s[0] in pref and s[1] >= best_score - 1.0
                     and (kind.get(s[0]) == best_kind or kind.get(s[0]) != "figure" or prefer_kind == "figure")),
                    c.support[0])
        why[c.text] = (pick[0], pick[2])
        if pick[0] not in chosen:
            chosen.append(pick[0])
    return chosen, why
