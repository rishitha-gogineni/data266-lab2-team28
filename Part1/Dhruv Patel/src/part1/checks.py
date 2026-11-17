"""Deterministic answer checks: schema, status, labels, citations, number tracing."""
from __future__ import annotations

import re
from itertools import combinations

from .contracts import STATUSES
from .labels import VALID_LABEL

NUM = re.compile(r"(?<![\w.])[-\u2212]?\d+(?:,\d{3})*(?:\.\d+)?")
CITATION = re.compile(r"^DOC[1-3]:(p\d+|(Figure|Table) ([12]|[A-C])-\d+( \(corrected\))?)$")
MAX_WORDS = 120


def numbers(text: str) -> list[float]:
    out = []
    for m in NUM.finditer(text or ""):
        s = m.group(0).replace("\u2212", "-").replace(",", "")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def _is_year(v: float) -> bool:
    return v.is_integer() and 1900 <= v <= 2099


def close(a: float, b: float, tol: float = 0.01) -> bool:
    if a == b:
        return True
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-9) or abs(a - b) < 0.051 and max(abs(a), abs(b)) < 1


def untraceable_numbers(answer: str, sources: list[str]) -> list[float]:
    """Numbers in the answer that are not in any source, nor a sum/difference/ratio of two source numbers."""
    pool = set()
    strip = re.compile(r"\b(?:Figure|Table|Fig\.?)\s*(?:[12]|[A-C])-\d+|\bDOC\d(?::p\d+)?|\bp\.?\s?\d+\b|\d{4}-\d{2}\b")
    for s in sources:
        for v in numbers(strip.sub(" ", s)):
            pool.add(v)
            pool.add(abs(v))
    pool_l = [v for v in pool if not _is_year(v)][:400]
    bad = []
    for v in numbers(answer):
        if _is_year(v) or (v.is_integer() and abs(v) <= 10):
            continue  # years and small counts ("two sources", "1.0" base) are not data claims
        if any(close(v, p) for p in pool):
            continue
        derived = False
        for a, b in combinations(pool_l, 2):
            cands = [a - b, b - a, a + b, (a / b if b else None), (b / a if a else None)]
            if 0.1 < abs(a) < 5 and 0.1 < abs(b) < 5:  # index levels: percentage change between two readings
                cands += [(a - b) / b * 100, (b - a) / a * 100]
            for d in cands:
                if d is not None and close(abs(v), abs(d)):
                    derived = True
                    break
            if derived:
                break
        if not derived:
            bad.append(v)
    return bad


def truncate_words(text: str, n: int = MAX_WORDS) -> str:
    w = " ".join((text or "").split()).split(" ")
    if len(w) <= n:
        return " ".join(w)
    cut = " ".join(w[:n])
    dot = cut.rfind(". ")
    return cut[:dot + 1] if dot > len(cut) * 0.6 else cut


def check_answer(ans: dict, evidence_labels: set[str], evidence_citations: set[str], sources: list[str]) -> list[str]:
    problems = []
    for k in ("answer", "status", "citations", "figure_references"):
        if k not in ans:
            problems.append(f"missing field {k}")
    if problems:
        return problems
    if not str(ans["answer"]).strip():
        problems.append("empty answer")
    if ans["status"] not in STATUSES:
        problems.append(f"invalid status {ans['status']!r}")
    if len(str(ans["answer"]).split()) > MAX_WORDS:
        problems.append("answer longer than 120 words")
    for lab in ans["figure_references"]:
        if not VALID_LABEL.match(lab):
            problems.append(f"invalid label {lab!r}")
        elif lab not in evidence_labels:
            problems.append(f"label {lab} not in retrieved evidence")
    for c in ans["citations"]:
        if not CITATION.match(c):
            problems.append(f"invalid citation {c!r}")
        elif c not in evidence_citations:
            problems.append(f"citation {c} not in retrieved evidence")
    if ans["status"] in ("answered", "conflict") and not ans["citations"]:
        problems.append("answered without citations")
    bad = untraceable_numbers(str(ans["answer"]), sources)
    if bad:
        problems.append("numbers not found in the evidence: " + ", ".join(f"{v:g}" for v in bad[:5]))
    return problems
