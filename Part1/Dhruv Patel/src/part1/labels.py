"""Figure/table label handling shared by retrieval, answering and checks."""
from __future__ import annotations

import re

LABEL_IN_TEXT = re.compile(
    r"\b(Figure|Fig\.?|Table)\s*((?:[12]|[A-Ca-c]))\s*[-\u2013\u2011]\s*(\d+)(\s*\(\s*corrected\s*\)|\s+corrected)?",
    re.I)
VALID_LABEL = re.compile(r"^(Figure|Table) ([12]|[A-C])-\d+( \(corrected\))?$")


def canonical(kind: str, part: str, num: str, corrected: bool) -> str:
    kind = "Table" if kind.lower().startswith("t") else "Figure"
    return f"{kind} {part.upper()}-{int(num)}" + (" (corrected)" if corrected else "")


def labels_in(text: str) -> list[str]:
    out = []
    for m in LABEL_IN_TEXT.finditer(text or ""):
        lab = canonical(m.group(1), m.group(2), m.group(3), bool(m.group(4)))
        if lab not in out:
            out.append(lab)
    return out


def base_label(label: str) -> str:
    return label.replace(" (corrected)", "")
