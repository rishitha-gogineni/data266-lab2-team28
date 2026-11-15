"""Small deterministic rules applied to a written answer, and the citation-convention switches.

Rules (always on):
  * rounded_note: a calculated result with more decimal places than its operands is also given at their precision;
  * trim_after_values: a false-premise answer states what the documents show and stops;
  * drop_uncited_pointers: a sentence that only points at documents and pages must agree with the citations.
Switches (environment variables, each off by default; a run records them in its manifest):
  * P1_EXPLAIN_REFS=none    an explanation ("why ...", "how did ...") carries no figure/table reference, pages only;
  * P1_FORECAST_SOURCE=1    when an actual replaces a forecast, the forecast's table is referenced and cited too;
  * P1_LABEL_PAGES=1        every cited figure/table label is followed by the page it is printed on;
  * P1_TEXT_PAGES=2         an answer that rests on text only cites at most this many pages (default 3).
"""
from __future__ import annotations

import os
import re
from decimal import ROUND_HALF_UP, Decimal

from .checks import numbers

SWITCHES = {"P1_EXPLAIN_REFS": "sources", "P1_FORECAST_SOURCE": "0", "P1_LABEL_PAGES": "0", "P1_TEXT_PAGES": "3"}


def switch(name: str) -> str:
    return os.environ.get(name, SWITCHES[name])


def switches() -> dict:
    return {k: switch(k) for k in SWITCHES}


def _decimals(x: float) -> int:
    s = f"{round(float(x), 2):.2f}".rstrip("0").rstrip(".")
    return len(s.split(".")[1]) if "." in s else 0


def rounded_note(calc: dict) -> str:
    """" (about 0.3)" for a result such as 0.28 computed from operands printed with one decimal; "" otherwise.
    Sums, differences and products only: a ratio has no operand precision to round to."""
    vals = [v for v in (calc.get("values") or {}).values() if isinstance(v, (int, float))]
    if not vals or "/" in str(calc.get("expression", "")):
        return ""
    d = max(_decimals(v) for v in vals)
    r = float(calc["result"])
    if d < 1 or _decimals(r) <= d:
        return ""
    q = Decimal(f"{round(r, 2):.2f}").quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)   # half up, not float rounding
    return "" if q == 0 else f" (about {q})"


_NOT_VALUES = re.compile(r"\bDOC[123](?::p\d+(?::c\d+)?)?|\b(?:Figure|Table)\s+(?:[12]|[A-C])-\d+|\bpages?\s+\d+(?:\s*(?:,|and)\s*\d+)*", re.I)
_SENT = re.compile(r"(?<![A-Z]\.[A-Z]\.)(?<=[.!?])\s+(?=[A-Z])")


def _values(text: str) -> list:
    return [v for v in numbers(_NOT_VALUES.sub(" ", text or "")) if not (float(v).is_integer() and 1900 <= abs(v) <= 2099)]


def trim_after_values(answer: str) -> str:
    """Keep the answer up to its last sentence that states a document value. Used for false-premise answers: once
    the documents' value is stated, a following sentence without any value only explains something that the
    documents say did not happen."""
    sents = _SENT.split(answer or "")
    has = [bool(_values(x)) for x in sents]
    if not any(has):
        return answer
    return " ".join(sents[:max(i for i, h in enumerate(has) if h) + 1])


_POINTER = re.compile(r"^(?:This|These|It|That|They)\s+(?:is|are|was|were)\s+(?:also\s+)?(?:documented|shown|confirmed|reported|"
                      r"stated|supported|described|noted|given|found)\b", re.I)
_PAGES = re.compile(r"\b(DOC[123])\b[^.;]*?\bpages?\s+(\d+(?:\s*(?:,|and)\s*\d+)*)", re.I)


def drop_uncited_pointers(answer: str, citations: list, evidence: list) -> str:
    """Remove a sentence of the form "This is documented in DOCn, page x (and DOCm, page y)" when it names a page
    that is not among the citations (cited pages, and the pages of cited figures and tables). A sentence that also
    states a value is kept."""
    allowed = {c for c in citations if re.fullmatch(r"DOC\d:p\d+", c)}
    for e in evidence:
        if e.label and f"{e.doc_id}:{e.label}" in citations:
            allowed.add(f"{e.doc_id}:p{e.page}")
    keep = []
    for sent in _SENT.split(answer or ""):
        named = {f"{m.group(1).upper()}:p{n}" for m in _PAGES.finditer(sent) for n in re.findall(r"\d+", m.group(2))}
        if _POINTER.match(sent) and named and not _values(sent) and not named <= allowed:
            continue
        keep.append(sent)
    return " ".join(keep) if keep else answer


_HOW = re.compile(r"^\s*how\s+(?:did|do|does|has|have|can|could)\b", re.I)


def is_explanation(question: str, operation: str = "") -> bool:
    """A question that asks for a reason or a mechanism, not for a quantity or a comparison."""
    return operation == "explain" or (operation in ("", "lookup") and bool(_HOW.match(question or "")))
