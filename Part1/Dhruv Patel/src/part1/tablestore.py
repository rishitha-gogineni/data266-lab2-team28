"""SQLite store of every table cell (and every precise value stated in text).

Built at start-up from the registry (raw table grids parsed at ingestion) and the fact registry. One row per
printed value, with its source (document, table label, page, row, column) and, where the cell could be
interpreted, the entity, measure, year or period, kind (outturn / forecast / revision) and whether a later
outturn or revision has replaced it. A cell "2.3 (1.8)" gives two rows: the outturn and the bracketed forecast.
Appendix C is quarantined at ingestion and never reaches this store. The database is opened read-only for queries.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from .ingest import _measure, find_entity, measure_from_title

DB_NAME = "tables.sqlite"
COLUMNS = ["doc_id", "table_label", "page", "trust", "caption", "source", "row_group", "row_label", "column_label",
           "entity", "measure", "year", "period", "value", "kind", "is_current", "note", "cell"]
KIND_RANK = {"revision": 4, "outturn": 3, "forecast": 1}
BRACKET_NOTE = "forecast printed in brackets beside the outturn"
_NUM = re.compile(r"^\(?(-?\$?[\d,]+(?:\.\d+)?)\)?\*?\s*(?:\((-?[\d.]+)\))?")
_RANGE = re.compile(r"((?:19|20)\d\d)\s*[-\u2013]\s*((?:19|20)\d\d)")
_YEAR = re.compile(r"\b((?:19|20)\d\d)\b")


def _row(e, **kw) -> dict:
    base = {"doc_id": e["doc_id"], "table_label": e.get("label") or "", "page": int(e["page"]), "trust": e["trust"],
            "caption": e.get("caption") or "", "source": "table", "row_group": "", "row_label": "", "column_label": "",
            "entity": "", "measure": "", "year": None, "period": "", "value": None, "kind": "outturn", "is_current": 1,
            "note": "", "cell": ""}
    base.update(kw)
    return base


def rows_from(items: list, facts: list) -> list[dict]:
    """items: registry Evidence objects (tables carry extra['table']); facts: the fact registry."""
    out = []
    for it in items:
        tbl = (getattr(it, "extra", None) or {}).get("table") if it.kind == "table" else None
        if not tbl or str(it.trust_level).lower() == "low":
            continue
        src = {"doc_id": it.doc_id, "label": it.label, "page": it.page, "trust": it.trust_level, "caption": it.caption}
        tf = [f for f in facts if f.get("label") == it.label and f["doc_id"] == it.doc_id]
        cap_entity = find_entity(it.caption or "") or find_entity(tbl.get("stub", ""))
        for r in tbl.get("rows", []):
            g_ent = find_entity(r.get("group", "") or "")
            in_row = [f for f in tf if f.get("row") == r["label"] and (not g_ent or f["entity"] == g_ent)]
            for h, v in zip(tbl.get("header", []), r.get("cells", [])):
                m = _NUM.match(v or "")
                if not m:
                    continue
                common = {"row_group": r.get("group", "") or "", "row_label": r["label"], "column_label": h, "cell": v}
                hit = [f for f in in_row if f.get("column") == h]
                if hit:
                    for f in hit:
                        bracket = f["kind"] == "forecast_reported"
                        out.append(_row(src, **common, entity=f["entity"], measure=f["measure"], year=int(f["year"]),
                                        period=str(f["year"]), value=float(f["value"]),
                                        kind="forecast" if bracket else f["kind"], note=BRACKET_NOTE if bracket else ""))
                    continue
                # a cell the fact parser does not interpret: a multi-year average, or a row that is a sample
                rng = _RANGE.search(h) or _RANGE.search(r["label"])
                yr = _YEAR.findall(h) if not rng else []
                row_ent = find_entity(r["label"])
                if in_row:                       # same row as interpreted cells: same entity and measure
                    ent, mea = in_row[0]["entity"], in_row[0]["measure"]
                elif _YEAR.search(h):            # columns are years or periods: the row names the measure or the entity
                    ent = row_ent or g_ent or cap_entity
                    mea = _measure(measure_from_title(it.caption or "")) if row_ent and row_ent.lower() == r["label"].lower().strip() \
                        else _measure(r["label"])
                else:                            # rows are entities or samples: the column names the measure
                    ent, mea = row_ent or g_ent or cap_entity, _measure(h)
                out.append(_row(src, **common, entity=ent, measure=mea, year=int(yr[0]) if len(yr) == 1 else None,
                                period=f"{rng.group(1)}-{rng.group(2)}" if rng else (yr[0] if len(yr) == 1 else ""),
                                value=float(m.group(1).replace(",", "").replace("$", "")),
                                note="average over the period" if "average" in h.lower() else ""))
    for f in facts:                              # values stated in running text (revision notices, precise statements)
        if f.get("label"):
            continue
        note = f"replaces {f['replaces']:g}" + (f" ({f['replaces_source']})" if f.get("replaces_source") else "") \
            if f.get("replaces") is not None else ""
        out.append(_row({"doc_id": f["doc_id"], "label": "", "page": f["page"], "trust": f["trust"], "caption": ""},
                        source="text", entity=f["entity"], measure=f["measure"], year=int(f["year"]), period=str(f["year"]),
                        value=float(f["value"]), kind=f["kind"], note=note, cell=str(f.get("cell", ""))[:200]))
    best = {}
    for r in out:
        if r["year"] is not None and r["entity"] and r["measure"]:
            k = (r["entity"], r["measure"], r["year"])
            best[k] = max(best.get(k, 0), KIND_RANK.get(r["kind"], 0))
    for r in out:
        k = (r["entity"], r["measure"], r["year"])
        if r["year"] is not None and k in best and KIND_RANK.get(r["kind"], 0) < best[k]:
            r["is_current"] = 0
    return out


def build(work_dir, items: list, facts: list) -> Path:
    """(Re)create <work_dir>/tables.sqlite. Cheap (a few hundred rows), so it is rebuilt on every start."""
    path = Path(work_dir) / DB_NAME
    con = sqlite3.connect(str(path))
    try:
        con.execute("DROP TABLE IF EXISTS cells")
        con.execute("CREATE TABLE cells (doc_id TEXT, table_label TEXT, page INTEGER, trust TEXT, caption TEXT, source TEXT, "
                    "row_group TEXT, row_label TEXT, column_label TEXT, entity TEXT, measure TEXT, year INTEGER, period TEXT, "
                    "value REAL, kind TEXT, is_current INTEGER, note TEXT, cell TEXT)")
        rows = rows_from(items, facts)
        con.executemany(f"INSERT INTO cells VALUES ({','.join('?' * len(COLUMNS))})", [[r[c] for c in COLUMNS] for r in rows])
        con.execute("CREATE INDEX IF NOT EXISTS cells_key ON cells (entity, measure, year)")
        con.commit()
    finally:
        con.close()
    return path


def connect_readonly(path) -> sqlite3.Connection:
    """Read-only connection on which only SELECT can run (authorizer), with a step limit."""
    con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    ok = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    con.set_authorizer(lambda action, *a: sqlite3.SQLITE_OK if action in ok else sqlite3.SQLITE_DENY)
    steps = {"n": 0}

    def tick():
        steps["n"] += 1
        return 1 if steps["n"] > 200 else 0      # abort a runaway query

    con.set_progress_handler(tick, 10000)
    return con
