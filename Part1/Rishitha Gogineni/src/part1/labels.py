import re


_KIND = r"(?:figures?|figs?\.?|tables?|tabs?\.?)"
_ITEM = r"\b(?:[12]|[A-C])\s*[-‐-—]\s*\d+\b(?:\s*\(\s*corrected\s*\))?"
_SEP = r"\s*(?:,\s*(?:and|or)?|;|/|&|\band\b|\bor\b|\bvs\.?|\bversus\b)\s*(?:the\s+)?"
# A label group is a keyword followed by one or more ids, so "Figures B-3 and B-4"
# and "Figure 1-2 and Table A-3" are read as complete lists.
_GROUP = re.compile(rf"\b{_KIND}\s*{_ITEM}(?:{_SEP}(?:{_KIND}\s*)?{_ITEM})*", re.IGNORECASE)
_PIECE = re.compile(
    rf"(?P<kind>{_KIND})?\s*(?P<prefix>[12]|[A-C])\s*[-‐-—]\s*(?P<number>\d+)"
    r"(?P<corrected>\s*\(\s*corrected\s*\))?",
    re.IGNORECASE,
)
_CITATION = re.compile(r"^\s*(?:doc(?:ument)?\s*)([1-3])\s*[:,\-]?\s*(.*?)\s*$", re.IGNORECASE)
_PAGE = re.compile(r"^(?:p|pg|page)\.?\s*(\d+)$", re.IGNORECASE)


def find_labels(text):
    """Return canonical figure and table labels named in text, in order."""
    labels = []
    for group in _GROUP.finditer(text or ""):
        kind = None
        for piece in _PIECE.finditer(group.group()):
            if piece.group("kind"):
                kind = "Figure" if piece.group("kind").lower().startswith("fig") else "Table"
            if kind is None:
                continue
            label = f"{kind} {piece.group('prefix').upper()}-{piece.group('number')}"
            if piece.group("corrected"):
                label += " (corrected)"
            labels.append(label)
    return list(dict.fromkeys(labels))


def canonical_label(text):
    labels = find_labels(text)
    return labels[0] if len(labels) == 1 else None


def base_label(label):
    return label[:-len(" (corrected)")] if label.endswith(" (corrected)") else label


def normalize_citation(text):
    """Map variants such as "DOC 2: page 4" or "Document 1, Table 1-2" to the required form."""
    match = _CITATION.match(str(text))
    if not match:
        return None
    doc_id, rest = f"DOC{match.group(1)}", match.group(2)
    page = _PAGE.match(rest)
    if page:
        return f"{doc_id}:p{int(page.group(1))}"
    label = canonical_label(rest)
    return f"{doc_id}:{label}" if label else None
