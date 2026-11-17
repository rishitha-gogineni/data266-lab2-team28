"""Named-concept retrieval: the passage that states a law, curve or rule the question names.

A question such as "Using X's law as stated in Document 1 ..." needs the passage that gives the law's numbers
(a slope, a threshold). Text search often ranks the passages that introduce the concept above the one that
states it, because the statement continues in the next chunk without repeating the name. So the chunks that
name the concept, and their direct neighbours in reading order, are candidates, and the ones that state the
most quantities are added to the evidence. Driven only by the wording of the question and the documents.
"""
from __future__ import annotations

import re

CONCEPT = re.compile(r"\b([A-Z][A-Za-z]+(?:['\u2019]s)?\s+(?:law|curve|rule|equation|effect|relation|multiplier|model))\b")
QUANTITY = re.compile(r"[-\u2212]?\d+(?:\.\d+)?\s?%|(?<![\w.])[-\u2212]\d+(?:\.\d+)?")
_ID = re.compile(r"^(DOC\d):p(\d+):c(\d+)$")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\u2019", "'").lower())


def concepts_in(question: str) -> list[str]:
    return list(dict.fromkeys(_norm(c) for c in CONCEPT.findall(question or "")))


def concept_passages(question: str, items: list, doc_id: str = "", limit: int = 2, min_quantities: int = 2) -> list:
    """Text chunks (of doc_id when the question names a document) that state the named concept's quantities."""
    names = concepts_in(question)
    if not names:
        return []
    chunks = []
    for e in items:
        m = _ID.match(e.evidence_id)
        # exercise and review-question passages ask about a law, they do not state it
        if e.kind == "text" and m and str(e.trust_level).lower() != "low" and (not doc_id or e.doc_id == doc_id) \
                and e.text.count("?") < 2:
            chunks.append(((m.group(1), int(m.group(2)), int(m.group(3))), e))
    chunks.sort(key=lambda x: x[0])
    # words of the question (other than the concept's own name) that the stating passage should share
    stop = {"using", "stated", "document", "would", "which", "what", "about", "according", "there", "their", "predict",
            "actually", "happened", "change", "state", "states"}
    qwords = {w for w in re.findall(r"[a-z]{5,}", _norm(question))} - stop - set(" ".join(names).replace("'s", "").split())
    out = []
    for name in names:
        hits = [i for i, (_, e) in enumerate(chunks) if name in _norm(e.text)]
        cand = set()
        for i in hits:
            # the statement of a law follows its introduction: the chunk itself, the one before, the three after
            for j in (i - 1, i, i + 1, i + 2, i + 3):
                if 0 <= j < len(chunks) and chunks[j][0][0] == chunks[i][0][0] and abs(chunks[j][0][1] - chunks[i][0][1]) <= 1:
                    cand.add(j)
        scored = []
        for j in cand:
            text = _norm(chunks[j][1].text)
            n = len(QUANTITY.findall(chunks[j][1].text))
            near = sum(1 for i in hits if chunks[i][0][0] == chunks[j][0][0] and abs(chunks[i][0][1] - chunks[j][0][1]) <= 1)
            share = len(qwords & set(re.findall(r"[a-z]{5,}", text)))
            scored.append((min(n, 4) + share + min(near, 4), -j, n))
        for _, negj, n in sorted(scored, reverse=True)[:limit]:
            if n >= min_quantities and chunks[-negj][1] not in out:
                out.append(chunks[-negj][1])
    return out
