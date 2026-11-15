"""Question decomposition: the evidence a question needs, derived from its wording only.

A need is (entity, measure, year/period, vintage) plus the requested operation and the kind of
source the question points at (chart/figure, table, text). Needs drive extra retrieval queries,
source preference and the coverage check; they never change the question's premise.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .resolve import question_keys

OPS = (
    ("difference", r"\bhow (?:much|many) (?:higher|lower|more|less|worse|better|bigger|smaller)|by how (?:much|many)|\bgap\b|"
                   r"\bdifference\b|\bchange(?:d)? (?:from|between)|\bworse than\b|\bbetter than\b|\bcompare|\bcompared?\b|\brise from\b|\bfall from\b"),
    ("ratio", r"\bratio\b|\btimes (?:as|larger|higher)\b"),
    ("rank", r"\bhighest\b|\blowest\b|\blargest\b|\bsmallest\b|\bsecond[- ]\w+est\b|\brank"),
    ("explain", r"^\s*why\b|\bexplain\b|\breason\b"),
)
KINDS = (("forecast", r"\bforecast|\bprojected|\bprojection|\bexpected\b|\boutlook\b"),
         ("actual", r"\bactual|\boutturn|\brealized|\brecorded\b"),
         ("revision", r"\brevis|\berratum|\bcorrect(?:ed|ion)?\b|\bwrong|\berror|\bmistak"),
         ("original", r"\boriginal\b|\buncorrected\b|\bbefore (?:the )?correction"))
SYNONYMS = {"output growth": "output growth GDP growth rate", "unemployment": "unemployment rate",
            "inflation": "inflation rate consumer prices", "budget balance": "federal budget balance deficit share of GDP",
            "spending": "federal spending outlays share of GDP", "revenues": "federal revenues share of GDP",
            "labour force participation": "labour force participation rate"}


@dataclass
class Needs:
    entities: list = field(default_factory=list)
    measures: list = field(default_factory=list)
    years: list = field(default_factory=list)
    kinds: list = field(default_factory=list)
    operation: str = "lookup"
    source_kind: str = ""          # "figure" | "table" | ""

    def queries(self, original: str) -> list[str]:
        """The original query first, then canonical rewrites built only from words already in the question."""
        out = [original]
        if self.measures and (self.entities or self.years):
            ys = " ".join(str(y) for y in self.years)
            for m in self.measures[:2]:
                out.append(" ".join(x for x in [" ".join(self.entities), SYNONYMS.get(m, m), ys,
                                                 " ".join(k for k in self.kinds if k != "original")] if x).strip())
        seen, uniq = set(), []
        for q in out:
            if q and q.lower() not in seen:
                seen.add(q.lower())
                uniq.append(q)
        return uniq[:3]


def decompose(question: str, context: str = "") -> Needs:
    """Needs of `question`; `context` (earlier turns of the same conversation) fills entity/measure gaps only."""
    ents, meas, years = question_keys(question)
    if context and (not ents or not meas):
        e2, m2, _ = question_keys(context)
        ents = ents or e2
        meas = meas or m2
    low = question.lower()
    op = next((name for name, pat in OPS if re.search(pat, low)), "lookup")
    kinds = [name for name, pat in KINDS if re.search(pat, low)]
    src = "figure" if re.search(r"\b(chart|figure|graph|plot|bar|line|panel|drawn|plotted)\b", low) else \
        ("table" if re.search(r"\btable\b", low) else "")
    return Needs(sorted(ents), sorted(meas), sorted(years), kinds, op, src)
