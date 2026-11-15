"""Ingestion: PDFs -> one evidence registry of contracts.Evidence records.

Everything here is derived from the PDF layout and kb_manifest.json; nothing
refers to particular questions. Output (under WORK_DIR):
  registry.jsonl      trusted evidence (text chunks, tables, figures)
  quarantine.jsonl    low-trust content (DOC3 Appendix C), never indexed
  crops/*.png         one image per numbered figure and table
  facts.jsonl         table cells as structured facts, used by the answer checks
"""
from __future__ import annotations

import json
import os
import re
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Optional

try:
    import pymupdf as fitz
except ImportError:  # older PyMuPDF
    import fitz

from .contracts import DATA_DIR, WORK_DIR, Evidence

LABEL_RE = re.compile(r"^\s*(Figure|Table)\s+((?:[12]|[A-C])-\d+)(\s*\(corrected\))?")
NUM_RE = re.compile(r"^\(?[-−–]?\$?\d[\d,]*(?:\.\d+)?%?\)?\*?$")
YEAR_RE = re.compile(r"(?<!\d)(19[5-9]\d|20[0-4]\d)(?!\d)")
CROP_DPI = 150
CHUNK_WORDS = 170
CHUNK_OVERLAP = 40


# ----------------------------------------------------------------------------- manifest
def load_manifest(data_dir: Path) -> dict:
    return json.loads((Path(data_dir) / "kb_manifest.json").read_text(encoding="utf-8"))


def page_trust(doc_meta: dict, page: int) -> str:
    for ov in doc_meta.get("section_trust_overrides", []) or []:
        if page in ov.get("pages", []):
            return ov["trust_level"]
    return doc_meta["trust_level"]


def is_quarantined(trust: str) -> bool:
    return trust.lower() == "low"


# ----------------------------------------------------------------------------- helpers
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\u2212", "-").replace("\u2013", "-")).strip()


def _blocks(page: fitz.Page) -> list[dict]:
    """Text blocks with bbox, text and largest font size."""
    out = []
    d = page.get_text("dict")
    for b in d["blocks"]:
        if b.get("type") != 0:
            continue
        lines, size = [], 0.0
        for ln in b["lines"]:
            t = "".join(sp["text"] for sp in ln["spans"])
            if t.strip():
                lines.append(t)
            for sp in ln["spans"]:
                if sp["text"].strip():
                    size = max(size, sp["size"])
        text = "\n".join(lines).strip()
        if text:
            out.append({"bbox": fitz.Rect(b["bbox"]), "text": text, "size": size})
    return out


def _body_size(blocks: list[dict]) -> float:
    sizes = [b["size"] for b in blocks if len(b["text"]) > 150]
    return statistics.median(sizes) if sizes else 10.0


def _is_running_header(b: dict, page: fitz.Page) -> bool:
    r = b["bbox"]
    h = page.rect.height
    t = b["text"]
    if r.y0 > h - 60 and len(t) < 120:
        return True  # footers: "DOC2 | ... Page 4", "Chapter 1 A Tour of the World 5"
    if re.match(r"^DOC\d\s+\|", t):
        return True
    return False


def _is_body_paragraph(b: dict) -> bool:
    r = b["bbox"]
    return r.width > 250 and len(b["text"]) > 180


def _label_of(text: str) -> Optional[str]:
    m = LABEL_RE.match(text)
    if not m:
        return None
    return f"{m.group(1)} {m.group(2)}" + (" (corrected)" if m.group(3) else "")


# ----------------------------------------------------------------------------- object regions
def _caption_blocks(blocks: list[dict]) -> list[dict]:
    """Blocks that *are* a caption: they start with a label and are not running prose."""
    caps = []
    for b in blocks:
        lab = _label_of(b["text"])
        if not lab:
            continue
        rest = LABEL_RE.sub("", b["text"], count=1).strip()
        # Prose that merely mentions a table ("Table 1-1 gives you ...") is long and wide.
        if len(b["text"]) > 220:
            continue
        if re.match(r"^(gives|shows|plots|sets|reports|extends|and|presents)\b", rest):
            continue
        caps.append({**b, "label": lab, "title": rest})
    return caps


def _figure_region(page, blocks, cap, captions, body_size) -> fitz.Rect:
    """Region of a figure from its caption.

    Two layouts occur: (a) caption above a raster image with a 'Source:' line
    under it; (b) a short label block in the page margin next to a vector chart
    that fills the space between body paragraphs.
    """
    pr = page.rect
    cb = cap["bbox"]
    imgs = []
    for img in page.get_images(full=True):
        for r in page.get_image_rects(img[0]):
            imgs.append(r)
    below = [r for r in imgs if r.y0 >= cb.y0 - 5 and r.y0 - cb.y1 < 40]
    if below and cap["title"]:
        img = min(below, key=lambda r: r.y0)
        bottom = img.y1
        for b in blocks:
            if b["text"].startswith("Source") and 0 <= b["bbox"].y0 - img.y1 < 25:
                bottom = max(bottom, b["bbox"].y1)
        return fitz.Rect(min(cb.x0, img.x0) - 4, cb.y0 - 4, max(cb.x1, img.x1) + 4, bottom + 4)
    # Layout (b): vertical band bounded by body paragraphs, other captions and the footer.
    top, bottom = 18.0, pr.height - 45
    for b in blocks:
        if _is_running_header(b, page):
            bottom = min(bottom, b["bbox"].y0 - 2) if b["bbox"].y0 > pr.height / 2 else bottom
            continue
        r = b["bbox"]
        if _is_body_paragraph(b) or b["size"] > body_size + 1.5:
            if r.y1 <= cb.y0 + 2:
                top = max(top, r.y1 + 2)
            elif r.y0 >= cb.y0 + 10:
                bottom = min(bottom, r.y0 - 2)
    for other in captions:
        if other is cap:
            continue
        r = other["bbox"]
        if r.y0 > cb.y0 + 10 and other["label"].startswith("Table"):
            bottom = min(bottom, r.y0 - 2)
        if r.y1 < cb.y0 - 2 and other["label"].startswith("Table"):
            # a table above on the same page ends at its source line; keep below it
            pass
    # Exclude table rows above (tables are separate objects)
    return fitz.Rect(18, top, pr.width - 18, bottom)


def _table_blocks(blocks, cap, body_size) -> list[dict]:
    """Blocks that make up a table: from the caption down to its source/footnote."""
    cb = cap["bbox"]
    below = sorted([b for b in blocks if b["bbox"].y0 >= cb.y1 - 2 and b is not cap], key=lambda b: b["bbox"].y0)
    rows = []
    for b in below:
        t = b["text"]
        if LABEL_RE.match(t) and _label_of(t) and len(t) < 220:
            break
        if b["size"] > body_size + 1.5 or _is_body_paragraph(b):
            break
        if b["bbox"].x1 < cb.x0 - 5:  # margin notes
            continue
        rows.append(b)
        if t.startswith("Source"):
            break
        if len(rows) > 40:
            break
    # drop trailing prose that is not a footnote (long, no numbers) but keep notes
    return rows


# ----------------------------------------------------------------------------- table parsing
def _is_num(tok: str) -> bool:
    return bool(NUM_RE.match(tok.replace("\u2212", "-")))


def _clean_num(tok: str) -> str:
    return tok.replace("\u2212", "-").replace("\u2013", "-")


def parse_table(page, rows: list[dict], words: Optional[list] = None) -> dict:
    """Turn table blocks into a header + cell grid using word positions.

    Returns {"header": [...], "stub": str, "rows": [{"group", "label", "cells": [...]}], "notes": [...]}.
    Header blocks are the blocks above the first data row; their numeric tokens are
    only years. Blocks after the last data row (sources, footnotes) are notes.
    """
    words = words if words is not None else page.get_text("words")

    def words_in(r):
        return sorted([w for w in words if not fitz.Rect(w[:4]).is_empty
                       and r.contains(fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))], key=lambda w: (round(w[1]), w[0]))

    def is_year(tok):
        return bool(re.fullmatch(r"(?:19|20)\d\d\*?", tok))

    parsed = []
    for b in rows:
        ws = words_in(b["bbox"])
        cells, label = [], []
        i = 0
        while i < len(ws):
            w = ws[i]
            tok = w[4]
            if _is_num(tok):
                x0, x1, txt = w[0], w[2], _clean_num(tok)
                if i + 1 < len(ws) and ws[i + 1][4].startswith("(") and _is_num(ws[i + 1][4]) and ws[i + 1][0] - w[2] < 15:
                    txt += " " + _clean_num(ws[i + 1][4])
                    x1 = ws[i + 1][2]
                    i += 1
                cells.append({"x": (x0 + x1) / 2, "x0": x0, "x1": x1, "text": txt})
            else:
                label.append(w)
            i += 1
        t = b["text"]
        noteish = t.startswith(("Source", "*", "Note")) or len(_norm(t)) > 90
        nonyear = [c for c in cells if not is_year(c["text"].split()[0])]
        parsed.append({"block": b, "cells": cells, "label_words": label, "noteish": noteish,
                       "data": bool(nonyear) and not noteish})
    data_idx = [i for i, p in enumerate(parsed) if p["data"]]
    if not data_idx:
        return {"header": [], "stub": "", "rows": [], "notes": [_norm(p["block"]["text"]) for p in parsed]}
    first, last = data_idx[0], data_idx[-1]
    head = parsed[:first]
    data = [p for p in parsed[first:last + 1] if p["data"]]
    notes = [_norm(p["block"]["text"]) for p in parsed[last + 1:]]
    groups_between = [p for p in parsed[first:last + 1] if not p["data"]]

    # rows labelled by a year (years down the side): move the leading year into the label
    if all(p["cells"] and is_year(p["cells"][0]["text"]) for p in data) and \
            all(len(p["cells"]) >= 2 for p in data) and \
            max(p["cells"][0]["x1"] for p in data) < min(c["x0"] for p in data for c in p["cells"][1:]) - 10:
        for p in data:
            f = p["cells"].pop(0)
            p["label_words"] = [(f["x0"], 0, f["x1"], 0, f["text"])] + p["label_words"]
    xs = sorted(c["x"] for p in data for c in p["cells"])
    cols: list[list[float]] = []
    for x in xs:
        if cols and x - statistics.mean(cols[-1]) < 22:
            cols[-1].append(x)
        else:
            cols.append([x])
    centres = [statistics.mean(c) for c in cols]
    first_col_left = min((c["x0"] for p in data for c in p["cells"]), default=1e9)

    header = [""] * len(centres)
    stub_words = []
    hw = sorted([w for p in head for w in words_in(p["block"]["bbox"])], key=lambda w: (round(w[1]), w[0]))
    # join words into phrases (same line, small gap) before assigning them to columns
    phrases: list[list] = []
    for w in hw:
        if phrases and abs(round(phrases[-1][-1][1]) - round(w[1])) <= 2 and w[0] - phrases[-1][-1][2] < 8:
            phrases[-1].append(w)
        else:
            phrases.append([w])
    for ph in phrases:
        x0, x1 = ph[0][0], ph[-1][2]
        cx = (x0 + x1) / 2
        txt = " ".join(w[4] for w in ph)
        if x1 < first_col_left - 4 and cx < centres[0] - 25:
            stub_words.append((x0, ph[0][1], x1, ph[0][3], txt))
            continue
        j = min(range(len(centres)), key=lambda k: abs(centres[k] - cx))
        header[j] = (header[j] + " " + txt).strip()
    header = [_norm(h) for h in header]

    def split_label(lw):
        """Group + row when the first line has a wide gap between words."""
        if not lw:
            return "", ""
        y0 = min(round(w[1]) for w in lw)
        line1 = sorted([w for w in lw if abs(round(w[1]) - y0) <= 2], key=lambda w: w[0])
        for a, b in zip(line1, line1[1:]):
            if b[0] - a[2] > 25:
                g = [w for w in lw if w[0] < b[0] - 2 and abs(round(w[1]) - y0) <= 2]
                r = [w for w in lw if w not in g]
                return _norm(" ".join(w[4] for w in g)), _norm(" ".join(w[4] for w in sorted(r, key=lambda w: (round(w[1]), w[0]))))
        return "", _norm(" ".join(w[4] for w in sorted(lw, key=lambda w: (round(w[1]), w[0]))))

    out_rows = []
    group = ""
    for p in parsed[first:last + 1]:
        if not p["data"]:
            group = _norm(" ".join(w[4] for w in p["label_words"])) or group
            continue
        g, label = split_label(p["label_words"])
        if g:
            group = g
        cells = [""] * len(centres)
        for c in p["cells"]:
            j = min(range(len(centres)), key=lambda k: abs(centres[k] - c["x"]))
            cells[j] = (cells[j] + " " + c["text"]).strip()
        out_rows.append({"group": group, "label": label, "cells": cells})
    return {"header": header, "stub": _norm(" ".join(w[4] for w in stub_words)), "rows": out_rows, "notes": notes}


def table_to_text(label: str, title: str, tbl: dict) -> str:
    lines = [f"{label} {title}".strip()]
    if tbl["stub"]:
        lines.append(f"Units/stub: {tbl['stub']}")
    if tbl["header"]:
        lines.append("Columns: " + " | ".join(tbl["header"]))
    for r in tbl["rows"]:
        name = (r["group"] + " - " if r["group"] else "") + r["label"]
        pairs = "; ".join(f"{h or 'col'+str(i+1)} = {v}" for i, (h, v) in enumerate(zip(tbl["header"], r["cells"])) if v)
        lines.append(f"{name}: {pairs}")
    lines += tbl["notes"]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- facts from tables
FORECAST_NOTE_RE = re.compile(r"(?:numbers|values|figures) for ((?:19|20)\d\d)(?: and ((?:19|20)\d\d))? are (?:forecasts|estimates)", re.I)
ENTITIES = ("United States", "Euro area", "China", "World", "Advanced economies",
            "Emerging and developing economies")
ALIASES = {"u.s.": "United States", "us ": "United States", "euro zone": "Euro area", "eurozone": "Euro area",
           "america": "United States", "chinese": "China", "global ": "World", "worldwide": "World"}


def find_entity(text: str) -> str:
    low = " " + text.lower() + " "
    for e in sorted(ENTITIES, key=len, reverse=True):
        if e.lower() in low:
            return e
    for a, e in ALIASES.items():
        if a in low:
            return e
    return ""


def measure_from_title(title: str) -> str:
    t = re.split(r":| since | in | for |,", title)[0]
    for e in ENTITIES:
        t = re.sub(re.escape(e), " ", t, flags=re.I)
    t = re.sub(r"U\.S\.", " ", t)
    return t


def _measure(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\(%\)|\(percent\)|\brate\b", " ", s)
    s = re.sub(r"[^a-z ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def table_facts(doc_id, page, label, title, tbl, trust, doc_text_forecast_years=()) -> list[dict]:
    facts = []
    cap_entity = find_entity(title)
    stub_entity = find_entity(tbl["stub"])
    title_measure = measure_from_title(title)
    forecast_years = set(doc_text_forecast_years)
    for n in tbl["notes"]:
        for m in FORECAST_NOTE_RE.finditer(n):
            forecast_years.update(y for y in m.groups() if y)
    for r in tbl["rows"]:
        for h, v in zip(tbl["header"], r["cells"]):
            if not v:
                continue
            m = re.match(r"^\(?(-?\$?[\d,]+(?:\.\d+)?)\)?\*?\s*(?:\((-?[\d.]+)\))?", v)
            if not m:
                continue
            val = float(m.group(1).replace(",", "").replace("$", ""))
            yh = YEAR_RE.findall(h)
            yl = YEAR_RE.findall(r["label"])
            row_entity = find_entity(r["label"]) if find_entity(r["label"]).lower() == r["label"].lower().strip() else ""
            if len(yh) == 1 and "-" not in h:
                year = yh[0]
                if row_entity:
                    entity, measure_src = row_entity, title_measure
                else:
                    entity = find_entity(r["group"]) or stub_entity or cap_entity
                    measure_src = r["label"]
            elif len(yl) == 1 and not yh:
                year, measure_src = yl[0], h
                entity = find_entity(r["group"]) or stub_entity or cap_entity
            else:
                continue  # period averages and samples are not single-year facts
            kind = "outturn"
            if "*" in h or "forecast" in h.lower() or year in forecast_years:
                kind = "forecast"
            facts.append({"doc_id": doc_id, "page": page, "label": label, "trust": trust, "entity": entity,
                          "measure": _measure(measure_src), "measure_text": measure_src, "year": int(year),
                          "value": val, "kind": kind, "cell": v, "column": h, "row": r["label"]})
            if m.group(2) is not None:
                facts.append({"doc_id": doc_id, "page": page, "label": label, "trust": trust, "entity": entity,
                              "measure": _measure(measure_src), "measure_text": measure_src, "year": int(year),
                              "value": float(m.group(2)), "kind": "forecast_reported", "cell": v, "column": h,
                              "row": r["label"]})
    return facts


REVISION_RE = re.compile(
    r"(?P<what>(?:[A-Z]\.)+\s*[^.]*?|[A-Z][^.]*?) for (?P<year>(?:19|20)\d\d) has been revised from (?P<old>-?\d+(?:\.\d+)?)%?"
    r"(?: \((?P<oldsrc>[^)]*)\))? to (?P<new>-?\d+(?:\.\d+)?)%?", re.S)


def revision_facts(doc_id, page, text, trust) -> list[dict]:
    out = []
    for m in REVISION_RE.finditer(_norm(text)):
        what = m.group("what")
        entity = next((e for e in ENTITIES if e.lower() in what.lower() or
                       ("u.s." in what.lower() and e == "United States")), "")
        out.append({"doc_id": doc_id, "page": page, "label": None, "trust": trust, "entity": entity,
                    "measure": _measure(re.sub(r"U\.S\.|United States|Euro area|China", "", what)),
                    "measure_text": what, "year": int(m.group("year")), "value": float(m.group("new")),
                    "replaces": float(m.group("old")), "replaces_source": m.group("oldsrc") or "",
                    "kind": "revision", "cell": m.group(0), "column": "", "row": ""})
    return out


TEXT_FACT_RE = re.compile(r"(-?\d+\.\d+)\s*%?\s+in\s+((?:19|20)\d\d)\b")
HEDGE_RE = re.compile(r"\b(forecasts?|expected|projected|estimate[ds]?|about|around|roughly|approximately|average|needed|"
                      r"would|could|may|might|investment|share|per cent of gdp|% of gdp|slope|intercept)\b", re.I)


def text_facts(doc_id, page, text, trust) -> list[dict]:
    """Precise statements of the form "<entity> <measure> ... 7.8% in 2012" in running text.

    Hedged sentences (forecasts, approximations, averages, shares of GDP) are skipped, so only
    stated values become facts that can reveal a disagreement with a table elsewhere.
    """
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", _norm(text)):
        if HEDGE_RE.search(sent):
            continue
        ent = find_entity(sent)
        if not ent and re.search(r"\bChina's|\bChinese\b", sent):
            ent = "China"
        if not ent:
            continue
        for m in TEXT_FACT_RE.finditer(sent):
            meas = _measure_kind(sent[max(0, m.start() - 70):m.start()])  # the measure named just before the value
            if not meas:
                continue
            out.append({"doc_id": doc_id, "page": page, "label": None, "trust": trust, "entity": ent, "measure": meas,
                        "measure_text": sent[:160], "year": int(m.group(2)), "value": float(m.group(1)),
                        "kind": "outturn", "cell": m.group(0), "column": "", "row": "", "source_kind": "text"})
    return out


def _measure_kind(window: str) -> str:
    """The measure whose keyword appears closest to the end of the window (just before the value)."""
    low = window.lower()
    best, pos = "", -1
    for meas, pat in (("unemployment", r"unemployment rate|unemployment(?! duration)"), ("inflation", r"inflation"),
                      ("output growth", r"output growth|gdp growth|growth of output|output grew|economy grew")):
        for m in re.finditer(pat, low):
            if m.start() > pos:
                best, pos = meas, m.start()
    return best


# ----------------------------------------------------------------------------- pdfplumber extraction
EXTRACTOR = os.environ.get("P1_EXTRACTOR", "pdfplumber")  # "pdfplumber" | "pymupdf"
PL_X_TOL = float(os.environ.get("P1_PL_X_TOL", "1.5"))
PL_Y_TOL = float(os.environ.get("P1_PL_Y_TOL", "3"))


def plumber_words(ppage) -> list[tuple]:
    """pdfplumber words as (x0, top, x1, bottom, text) tuples (same top-left coordinates as PyMuPDF)."""
    ws = ppage.extract_words(x_tolerance=PL_X_TOL, y_tolerance=PL_Y_TOL, keep_blank_chars=False,
                             use_text_flow=False, extra_attrs=["size"])
    out = []
    for w in ws:
        t = re.sub(r"\(cid:\d+\)|[\u25a0\u25aa\u2022]", "", w["text"]).strip()
        if t:
            out.append((w["x0"], w["top"], w["x1"], w["bottom"], t, w.get("size", 0.0)))
    return out


def plumber_blocks(words: list[tuple]) -> list[dict]:
    """Paragraph blocks in reading order from pdfplumber words: words -> lines (same baseline band,
    horizontally adjacent) -> blocks (consecutive lines with a normal line gap, overlapping columns,
    similar font size). Block dicts match _blocks(): bbox, text, size."""
    lines = []
    for w in sorted(words, key=lambda w: (round(w[1] / PL_Y_TOL), w[0])):
        for ln in lines:
            if abs(ln["top"] - w[1]) <= PL_Y_TOL and w[0] - ln["x1"] < 3 * max(w[5], 6) and w[0] >= ln["x0"] - 1:
                ln["words"].append(w)
                ln["x1"] = max(ln["x1"], w[2])
                ln["bottom"] = max(ln["bottom"], w[3])
                break
        else:
            lines.append({"top": w[1], "bottom": w[3], "x0": w[0], "x1": w[2], "words": [w]})
    lines.sort(key=lambda l: (l["top"], l["x0"]))
    blocks = []
    for ln in lines:
        size = max(x[5] for x in ln["words"])
        text = " ".join(x[4] for x in sorted(ln["words"], key=lambda x: x[0]))
        if all(len(x[4]) == 1 and x[4].isalpha() for x in ln["words"]):
            continue  # rotated axis titles come out one letter per line
        h = ln["bottom"] - ln["top"]
        for b in reversed(blocks[-4:]):
            r = b["bbox"]
            if 0 <= ln["top"] - r.y1 <= 0.9 * max(h, 6) and abs(b["size"] - size) < 1.2 and \
                    min(r.x1, ln["x1"]) - max(r.x0, ln["x0"]) > 0.3 * min(r.x1 - r.x0, ln["x1"] - ln["x0"]):
                b["bbox"] = fitz.Rect(min(r.x0, ln["x0"]), r.y0, max(r.x1, ln["x1"]), ln["bottom"])
                b["text"] += "\n" + text
                break
        else:
            blocks.append({"bbox": fitz.Rect(ln["x0"], ln["top"], ln["x1"], ln["bottom"]), "text": text, "size": size})
    return blocks


# ----------------------------------------------------------------------------- text chunks
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"“])")


def sentence_chunks(text: str, max_words: int = 200, overlap_sentences: int = 1) -> list[str]:
    """Structure-aware prose chunks: whole sentences packed up to ~max_words (never split mid-sentence),
    with one sentence of overlap so a statement is never cut from its context. Paragraph breaks
    (blank lines) end a chunk early once it holds at least half the budget."""
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    sents = []
    for pi, p in enumerate(paras):
        for s in SENT_SPLIT.split(" ".join(p.split())):
            if s.strip():
                sents.append((pi, s.strip()))
    out, cur, n, para = [], [], 0, None
    for pi, s in sents:
        w = len(s.split())
        if cur and (n + w > max_words or (pi != para and n >= max_words // 2)):
            out.append(" ".join(cur))
            cur = cur[-overlap_sentences:] if overlap_sentences and len(" ".join(cur[-overlap_sentences:]).split()) < max_words // 2 else []
            n = len(" ".join(cur).split())
        cur.append(s)
        n += w
        para = pi
    if cur:
        tail = " ".join(cur)
        if not out or tail not in out[-1]:
            out.append(tail)
    return out


def _chunks(words: list[str]) -> list[str]:
    if len(words) <= CHUNK_WORDS:
        return [" ".join(words)] if words else []
    out, i = [], 0
    while i < len(words):
        out.append(" ".join(words[i:i + CHUNK_WORDS]))
        if i + CHUNK_WORDS >= len(words):
            break
        i += CHUNK_WORDS - CHUNK_OVERLAP
    return out


# ----------------------------------------------------------------------------- main
def ingest(data_dir: Path = DATA_DIR, work_dir: Path = WORK_DIR, render: bool = True) -> dict:
    data_dir, work_dir = Path(data_dir), Path(work_dir)
    (work_dir / "crops").mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(data_dir)
    evidence: list[Evidence] = []
    quarantine: list[Evidence] = []
    facts: list[dict] = []
    objects_per_doc = {}
    doc_forecast_years: dict[str, set] = {}
    for meta in manifest["documents"]:
        doc_id = meta["doc_id"]
        pdf = fitz.open(data_dir / meta["file"])
        ppdf = None
        if EXTRACTOR == "pdfplumber":
            import pdfplumber

            ppdf = pdfplumber.open(str(data_dir / meta["file"]))
        objects_per_doc[doc_id] = {"pages": pdf.page_count, "figures": [], "tables": []}
        for pi, page in enumerate(pdf):
            pno = pi + 1
            # pdfplumber supplies words (tables) and reading-order paragraphs (prose); PyMuPDF block
            # geometry still locates captions/figure regions and renders crops
            pwords = plumber_words(ppdf.pages[pi]) if ppdf is not None else None
            trust = page_trust(meta, pno)
            sink = quarantine if is_quarantined(trust) else evidence
            blocks = _blocks(page)
            body_size = _body_size(blocks)
            captions = _caption_blocks(blocks)
            regions = []
            # tables first, so figure bands never swallow a table
            for cap in [c for c in captions if c["label"].startswith("Table")]:
                rows = _table_blocks(blocks, cap, body_size)
                tbl = parse_table(page, rows, words=pwords)
                r = fitz.Rect(cap["bbox"])
                for b in rows:
                    r |= b["bbox"]
                r = fitz.Rect(r.x0 - 6, r.y0 - 4, r.x1 + 6, r.y1 + 4)
                regions.append(r)
                text = table_to_text(cap["label"], cap["title"], tbl)
                crop = f"crops/{doc_id}_p{pno}_{cap['label'].replace(' ', '_').replace('(', '').replace(')', '')}.png"
                if render:
                    page.get_pixmap(dpi=CROP_DPI, clip=r).save(work_dir / crop)
                sink.append(Evidence(evidence_id=f"{doc_id}:{cap['label']}", doc_id=doc_id, page=pno, kind="table",
                                     text=text, trust_level=trust, label=cap["label"], caption=_norm(cap["title"]),
                                     image_path=crop, extra={"bbox": list(r), "table": tbl}))
                objects_per_doc[doc_id]["tables"].append(cap["label"])
                if not is_quarantined(trust):
                    facts += table_facts(doc_id, pno, cap["label"], cap["title"], tbl, trust)
            for cap in [c for c in captions if c["label"].startswith("Figure")]:
                r = _figure_region(page, blocks, cap, captions, body_size)
                for tr in regions:  # do not overlap a table region
                    if r.intersects(tr):
                        if tr.y1 <= cap["bbox"].y0 + 2:
                            r.y0 = max(r.y0, tr.y1 + 2)
                        elif tr.y0 >= cap["bbox"].y1:
                            r.y1 = min(r.y1, tr.y0 - 2)
                regions.append(r)
                inside = [b for b in blocks if r.contains(b["bbox"].tl) and b is not cap and not _is_running_header(b, page)]
                # caption title for margin labels is the next small block under the label
                title = cap["title"]
                if not title:
                    under = sorted([b for b in inside if 0 <= b["bbox"].y0 - cap["bbox"].y1 < 20
                                    and abs(b["bbox"].x0 - cap["bbox"].x0) < 15], key=lambda b: b["bbox"].y0)
                    if under:
                        title = under[0]["text"]
                    else:  # title merged into a nearby text block: take its first line
                        near = sorted([b for b in inside if 0 <= b["bbox"].y0 - cap["bbox"].y1 < 25],
                                      key=lambda b: b["bbox"].y0)
                        if near:
                            title = near[0]["text"].split("\n")[0]
                fig_text = _norm(" ".join(b["text"] for b in inside if len(b["text"]) < 400))
                crop = f"crops/{doc_id}_p{pno}_{cap['label'].replace(' ', '_').replace('(', '').replace(')', '')}.png"
                if render:
                    page.get_pixmap(dpi=CROP_DPI, clip=r).save(work_dir / crop)
                text = f"{cap['label']} {_norm(title)}\nText printed in the figure: {fig_text[:1500]}"
                sink.append(Evidence(evidence_id=f"{doc_id}:{cap['label']}", doc_id=doc_id, page=pno, kind="figure",
                                     text=text, trust_level=trust, label=cap["label"], caption=_norm(title),
                                     image_path=crop, extra={"bbox": list(r)}))
                objects_per_doc[doc_id]["figures"].append(cap["label"])
            # text: everything outside object regions, in reading order
            text_blocks = plumber_blocks(pwords) if pwords is not None else blocks
            rest = [b for b in text_blocks if not _is_running_header(b, page)
                    and not any(reg.contains(fitz.Point((b["bbox"].x0 + b["bbox"].x1) / 2, (b["bbox"].y0 + b["bbox"].y1) / 2)) for reg in regions)]
            rest.sort(key=lambda b: (b["bbox"].x0 > page.rect.width * 0.7 or b["bbox"].x1 < page.rect.width * 0.27, b["bbox"].y0, b["bbox"].x0))
            paras = [_norm(b["text"].replace("-\n", "")) for b in rest]
            page_text = _norm(" ".join(paras))
            if not is_quarantined(trust):
                facts += revision_facts(doc_id, pno, page_text, trust)
                facts += text_facts(doc_id, pno, page_text, trust)
                for sent in re.split(r"(?<=[.!?])\s+", page_text + " " + " ".join(
                        n for e in sink if e.doc_id == doc_id and e.page == pno and e.kind == "table"
                        for n in (e.extra.get("table") or {}).get("notes", []))):
                    if "Figure" in sent:
                        continue  # statements about one figure stay with that figure
                    for m in FORECAST_NOTE_RE.finditer(sent):
                        doc_forecast_years.setdefault(doc_id, set()).update(y for y in m.groups() if y)
            for ci, ch in enumerate(sentence_chunks("\n\n".join(p for p in paras if p))):
                sink.append(Evidence(evidence_id=f"{doc_id}:p{pno}:c{ci}", doc_id=doc_id, page=pno, kind="text",
                                     text=ch, trust_level=trust))
    # A document-level statement such as "the numbers for 2011 and 2012 are forecasts"
    # applies to every table of that document that does not label forecasts and
    # outturns itself.
    tables = {e.evidence_id: e for e in evidence if e.kind == "table"}
    for f in facts:
        years = doc_forecast_years.get(f["doc_id"], set())
        e = tables.get(f"{f['doc_id']}:{f['label']}") if f.get("label") else None
        if not e or f["kind"] != "outturn" or str(f["year"]) not in years:
            continue
        hdr = " ".join((e.extra.get("table") or {}).get("header", [])).lower() + " " + (e.caption or "").lower()
        if "outturn" in hdr or "forecast" in hdr:
            continue
        f["kind"] = "forecast"
    _write(work_dir / "registry.jsonl", evidence)
    _write(work_dir / "quarantine.jsonl", quarantine)
    (work_dir / "facts.jsonl").write_text("\n".join(json.dumps(f) for f in facts) + "\n", encoding="utf-8")
    summary = {"evidence": len(evidence), "quarantined": len(quarantine), "facts": len(facts), "objects": objects_per_doc,
               "quarantined_labels": [e.label for e in quarantine if e.label]}
    (work_dir / "ingest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _write(path: Path, items: list[Evidence]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for e in items:
            f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")


def load_registry(work_dir: Path = WORK_DIR, name: str = "registry.jsonl") -> list[Evidence]:
    out = []
    p = Path(work_dir) / name
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(Evidence(**d))
    return out


def load_facts(work_dir: Path = WORK_DIR) -> list[dict]:
    p = Path(work_dir) / "facts.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


if __name__ == "__main__":
    import sys
    s = ingest(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR, Path(sys.argv[2]) if len(sys.argv) > 2 else WORK_DIR)
    print(json.dumps(s, indent=2))
