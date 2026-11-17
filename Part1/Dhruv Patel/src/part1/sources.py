
"""Figure finder and citation agent: deterministic, source-driven selection after the answer is written.

Figure finder (figure_references):
  * a question that names a figure/table -> that label (its corrected version when an erratum exists,
    the original too when the question asks about the original); no padding with related tables;
  * otherwise -> the label of every table/figure that supplies a value stated in the answer (claim-level
    provenance, one source per value, so near-identical charts are never mixed), the sources of calculator
    operands, both sides of a conflict, and every existing label the answer text itself mentions;
  * explanation answers with no table/figure value -> NONE.
Citation agent (citations):
  * one label citation per figure reference, plus the page citations of text passages that state an answer
    value or (for prose answers) that the writer used;
  * the page holding the object is added when the answer rests on objects printed on a single page and no
    other page is cited (the format of the sample submission); conflicts cite both documents;
  * Appendix C (low trust) is never cited.
"""
from __future__ import annotations

import re

from .labels import base_label, labels_in

ORIGINAL = re.compile(r"\boriginal\b|\buncorrected\b|before (?:the )?correction", re.I)


def find_figures(question: str, answer: str, status: str, evidence: list, chosen_ids: list, model_ids: list,
                 calc_sources: list, conflict_labels: list, injection: bool) -> list[str]:
    if status == "not_found":
        return []
    by_label = {}
    for e in evidence:
        if e.label and e.trust_level.lower() != "low":
            by_label.setdefault(e.label, e)
    ev = {e.evidence_id: e for e in evidence}
    named = [] if injection else [l for l in labels_in(question)
                                  if l in by_label or base_label(l) + " (corrected)" in by_label]
    if named:
        out = []
        for l in named:
            corr = base_label(l) + " (corrected)"
            if ORIGINAL.search(question) and l == base_label(l) and l in by_label:
                out.append(l)
            out.append(corr if corr in by_label and l == base_label(l) else l)
        return [l for l in dict.fromkeys(out) if l in by_label][:4]
    out = []
    for i in chosen_ids:
        e = ev.get(i)
        if e is not None and e.label and e.kind in ("table", "figure"):
            out.append(e.label)
    for src in calc_sources:
        for l in labels_in(src):
            if l in by_label:
                out.append(l)
    if status == "conflict":
        out += [l for l in conflict_labels if l in by_label]
    for l in labels_in(answer):
        if l in by_label:
            out.append(l)
    # a corrected object supersedes its original unless the answer discusses the original explicitly
    final = []
    for l in dict.fromkeys(out):
        corr = base_label(l) + " (corrected)"
        if l == base_label(l) and corr in by_label and not ORIGINAL.search(question + " " + answer):
            l = corr
        if l not in final:
            final.append(l)
    return final[:4]


def cite(figs: list[str], status: str, evidence: list, chosen_ids: list, model_ids: list, answer: str,
         extra_pages: list[str], pair_pages: bool = False, max_text_pages: int = 3) -> list[str]:
    if status == "not_found":
        return []
    ev = {e.evidence_id: e for e in evidence if e.trust_level.lower() != "low"}
    by_label = {}
    for e in ev.values():
        if e.label:
            by_label.setdefault(e.label, e)
    cites = [f"{by_label[l].doc_id}:{l}" for l in figs if l in by_label]
    pages = []
    for i in chosen_ids:
        e = ev.get(i)
        if e is not None and e.kind == "text":
            pages.append(f"{e.doc_id}:p{e.page}")
    if not figs and not pages:
        # prose answer: the passages the writer used, most relevant first, at most three pages
        words = set(re.findall(r"[a-z]{5,}", answer.lower()))
        scored = []
        for i in model_ids:
            e = ev.get(i)
            if e is not None and e.kind == "text":
                ov = len(words & set(re.findall(r"[a-z]{5,}", e.text.lower())))
                scored.append((-ov, model_ids.index(i), f"{e.doc_id}:p{e.page}"))
        pages = [p for _, _, p in sorted(scored)]
    pages += [p for p in extra_pages if re.fullmatch(r"DOC\d:p\d+", p)]
    pages = list(dict.fromkeys(pages))[:3 if figs else max_text_pages]
    if figs and not pages and status in ("answered",):
        locs = {(by_label[l].doc_id, by_label[l].page) for l in figs if l in by_label}
        if len(locs) == 1:
            d, p = next(iter(locs))
            pages = [f"{d}:p{p}"]
    if pair_pages and figs:
        paired = []
        for l in figs:
            if l in by_label:
                paired += [f"{by_label[l].doc_id}:{l}", f"{by_label[l].doc_id}:p{by_label[l].page}"]
        return list(dict.fromkeys(paired + pages))[:6]
    return list(dict.fromkeys(cites + pages))[:6]
