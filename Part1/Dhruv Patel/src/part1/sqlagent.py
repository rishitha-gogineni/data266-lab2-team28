"""SQL agent: exact values for table questions come from a SQL query over the SQLite table store.

1. When retrieval ranks a table among the top evidence, or the question names a quantity, the model
   (Qwen3-VL in text mode) writes ONE SELECT over `cells` from a schema card listing every table, row and column.
2. Code checks the query (a single SELECT on a read-only connection; whole rows so each value keeps its source;
   a bounded number of rows), runs it, and gives the error back to the model once if it fails.
3. When the question itself names entity, measure and year, the rows for exactly those keys are also fetched with
   a parametrised query, so a quantity the question asks for is never missing because of a weak query.
The rows go to the calculator and the writer as exact values, and the tables (or pages) of the rows the answer
states are cited. The model never supplies a value here: it only writes the query.
"""
from __future__ import annotations

import json
import re
import sqlite3
from typing import Optional

from .tablestore import BRACKET_NOTE, connect_readonly

MAX_ROWS = 18          # rows handed to the calculator and the writer
MAX_SQL_ROWS = 40      # rows a model-written query may return before duplicates are pruned
TOP_EVIDENCE = 6
TRUST_RANK = {"high": 3, "medium": 2, "low": 1}

SQL_SYSTEM = ("You write SQLite queries over a table of values parsed from three economics documents. You never state "
              "values yourself. Output one JSON object only.")
SQL_PROMPT = """The table `cells` has one row per value printed in the documents' tables (and per precise value stated in their text).
Columns: doc_id, table_label ('' when the value is stated in text), page, trust, row_group, row_label, column_label,
entity, measure, year (integer; NULL for a multi-year period), period (one year 'YYYY' or a range 'YYYY-YYYY', never other words), value (number),
kind ('outturn' = actual, 'forecast', 'revision'), is_current (1 = not replaced by a later outturn or revision), note, cell.

{card}

Write ONE query that returns the rows needed to answer the QUESTION.
Rules:
- Always SELECT * FROM cells WHERE ... (whole rows, so that every value keeps its source). No aggregates and no arithmetic.
- Use entity, measure, table_label, row_label and column_label values exactly as listed above.
- Do not filter on kind or is_current: return every vintage (forecast, outturn, revision) of the requested quantity from
  every document, so that replaced values and disagreements between documents stay visible.
- A question about a span ("before the crisis", "after <year>", "since <year>") selects that span with year and/or period.
- "that year", "then", "it" refer to: {year_context}.
- If the question cannot be answered from table values (an explanation, a definition, a date), return {{"sql": null}}.
Return {{"sql": "SELECT * FROM cells WHERE ..."}}

{context}QUESTION: {question}
JSON:"""


def schema_card(db_path) -> str:
    """What the query writer may filter on: every table with its rows and columns, and the entity/measure values."""
    con = connect_readonly(db_path)
    try:
        lines = ["TABLES (table_label | doc_id, page | caption | row_group values | row_label values | column_label values | period values):"]
        for t in con.execute("SELECT DISTINCT table_label, doc_id, page, caption FROM cells WHERE source='table' ORDER BY doc_id, page"):
            def vals(col):
                return "; ".join(r[0] for r in con.execute(
                    f"SELECT DISTINCT {col} FROM cells WHERE table_label=? AND doc_id=? AND {col}<>'' ORDER BY rowid",
                    (t["table_label"], t["doc_id"])))
            lines.append(f"{t['table_label']} | {t['doc_id']}, p{t['page']} | {t['caption']} | {vals('row_group') or '-'} | "
                         f"{vals('row_label')} | {vals('column_label')} | period values: {vals('period')}")
        ents = [r[0] for r in con.execute("SELECT DISTINCT entity FROM cells WHERE entity<>'' ORDER BY entity")]
        meas = [r[0] for r in con.execute("SELECT DISTINCT measure FROM cells WHERE measure<>'' ORDER BY measure")]
        lines.append("entity values: " + "; ".join(ents))
        lines.append("measure values: " + "; ".join(meas))
        return "\n".join(lines)
    finally:
        con.close()


def wants_tables(question: str, evidence: list, named_labels: list, keys: tuple) -> bool:
    """Retrieval suggests table data (a table among the top evidence), or the question names a quantity.
    A question about named figures only is answered from those charts, not from tables."""
    if named_labels and all(l.startswith("Figure") for l in named_labels):
        return False
    if any(l.startswith("Table") for l in named_labels):
        return True
    ents, meas, _ = keys
    return any(e.kind == "table" for e in evidence[:TOP_EVIDENCE]) or bool(ents and meas)


def extract_sql(raw: str) -> Optional[str]:
    raw = re.sub(r"^```(?:json|sql)?|```$", "", (raw or "").strip(), flags=re.M).strip()
    m = re.search(r'"sql"\s*:\s*(null|"((?:[^"\\]|\\.)*)")', raw, re.S)
    if m:
        if m.group(1) == "null":
            return None
        try:
            return json.loads('"' + m.group(2) + '"').strip()
        except json.JSONDecodeError:
            return m.group(2).strip()
    m = re.search(r"\bSELECT\b.*", raw, re.I | re.S)
    return m.group(0).strip() if m else None


def run_sql(db_path, sql: str, max_rows: int = MAX_SQL_ROWS) -> tuple[list[dict], str]:
    """(rows, "") or ([], reason). Only one SELECT returning whole rows of `cells` is accepted."""
    sql = (sql or "").strip().rstrip(";").strip()
    if not re.match(r"(?is)^select\b", sql) or ";" in sql:
        return [], "the query must be a single SELECT statement"
    con = connect_readonly(db_path)
    try:
        cur = con.execute(f"SELECT * FROM ({sql}) LIMIT {max_rows + 1}")
        rows = [dict(r) for r in cur.fetchall()]
    except sqlite3.Error as e:
        return [], f"SQLite error: {e}"
    finally:
        con.close()
    if rows and not {"doc_id", "table_label", "page", "value"} <= set(rows[0]):
        return [], "select whole rows (SELECT * FROM cells WHERE ...), not aggregates or single columns"
    if len(rows) > max_rows:
        return [], (f"more than {max_rows} rows; add conditions on entity, measure, year, period or table_label so that "
                    "only the requested quantity is returned")
    return rows, ""


def key_rows(db_path, ents: set, meas: set, years: set, span: tuple = (None, None)) -> list[dict]:
    """Rows for exactly the entity, measure and year(s) the question names; a span such as "after 2008" selects
    the years of the span (parametrised query, no model)."""
    lo, hi = span
    if not (ents and meas and (years or lo is not None or hi is not None)):
        return []
    cond, args = [], [*sorted(ents), *sorted(meas)]
    if lo is not None or hi is not None:
        if lo is not None:
            cond.append("year >= ?")
            args.append(int(lo))
        if hi is not None:
            cond.append("year <= ?")
            args.append(int(hi))
    else:
        cond.append(f"year IN ({','.join('?' * len(years))})")
        args += sorted(years)
    con = connect_readonly(db_path)
    try:
        q = (f"SELECT * FROM cells WHERE entity IN ({','.join('?' * len(ents))}) AND measure IN ({','.join('?' * len(meas))}) "
             f"AND {' AND '.join(cond)} ORDER BY year, is_current DESC LIMIT {MAX_SQL_ROWS}")
        return [dict(r) for r in con.execute(q, args)]
    finally:
        con.close()


def series_rows(db_path, rows: list[dict]) -> list[dict]:
    """Every cell of the table series (same table, entity and measure) the given rows belong to. A question about a
    stretch of time with no year needs the whole series, whichever periods the model-written query happened to list."""
    groups = list(dict.fromkeys((r["doc_id"], r["table_label"], r["entity"], r["measure"]) for r in rows
                                if r["table_label"] and r["entity"] and r["measure"]))[:3]
    if not groups:
        return []
    con = connect_readonly(db_path)
    try:
        out = []
        for g in groups:
            out += [dict(r) for r in con.execute(
                "SELECT * FROM cells WHERE doc_id=? AND table_label=? AND entity=? AND measure=? ORDER BY rowid LIMIT ?",
                (*g, MAX_SQL_ROWS))]
        return out
    finally:
        con.close()


def _start(r: dict) -> int:
    """First year a row covers (a multi-year average sorts at the start of its period)."""
    if r["year"] is not None:
        return int(r["year"])
    m = re.match(r"(\d{4})", str(r.get("period") or ""))
    return int(m.group(1)) if m else 9999


def _ident(r: dict) -> tuple:
    return (r["doc_id"], r["table_label"], r["page"], r["row_group"], r["row_label"], r["column_label"], r["kind"], r["value"])


def prune(rows: list[dict]) -> list[dict]:
    """One preferred row per quantity, with what it replaces and what disagrees with it.

    For each (entity, measure, year): the current row from the highest-trust source is preferred. A replaced value
    (a forecast, a revised figure) is kept once: the bracketed copy of a forecast is dropped when the original table
    row is present. A lower-trust row that repeats the preferred value is dropped. A lower-trust row that differs is
    tagged as a disagreement for a single-year result and dropped from a multi-year series, which reports the
    preferred values only."""
    groups: dict = {}
    for r in rows:
        k = (r["entity"], r["measure"], r["year"]) if r["year"] is not None and r["entity"] and r["measure"] else ("row", _ident(r))
        groups.setdefault(k, []).append(r)
    series: dict = {}
    for k in groups:
        if k[0] != "row":
            series.setdefault(k[:2], set()).add(k[2])
    out = []
    for k, rs in groups.items():
        if k[0] == "row":
            out += [dict(r, tag="") for r in rs]
            continue
        cur = sorted([r for r in rs if r["is_current"]], key=lambda r: (-TRUST_RANK.get(str(r["trust"]).lower(), 0), r["source"] != "table"))
        old = [r for r in rs if not r["is_current"]]
        if cur:
            out.append(dict(cur[0], tag="current"))
            for r in cur[1:]:
                if abs(float(r["value"]) - float(cur[0]["value"])) < 1e-9:
                    continue
                if len(series.get(k[:2], ())) == 1:
                    out.append(dict(r, tag=f"another source, differs from {where(cur[0])}"))
        seen = set()
        for r in sorted(old, key=lambda r: r["note"] == BRACKET_NOTE):
            v = (r["kind"], round(float(r["value"]), 9))
            if v not in seen:
                seen.add(v)
                out.append(dict(r, tag="replaced by a later value"))
    # chronological within a series, so a period average stands before the years that follow it
    out.sort(key=lambda r: (r["entity"], r["measure"], _start(r), r["year"] is None, r.get("tag") != "current"))
    return out


def query_tables(vlm, db_path, question: str, keys: tuple, context: str = "", year_context: str = "", card: str = "",
                 log: Optional[list] = None, span: tuple = (None, None), whole_series: bool = False) -> dict:
    """Model-written SQL (one retry with the error), plus the keyed rows the question itself names."""
    card = card or schema_card(db_path)
    ctx = f"CONVERSATION SO FAR:\n{context}\n\n" if context else ""
    prompt = SQL_PROMPT.format(card=card, context=ctx, question=question,
                               year_context=year_context or "the year named in the question")
    sql, rows, err, tries = None, [], "", 0
    for attempt in range(2):
        tries += 1
        raw = vlm.generate(prompt if attempt == 0 else prompt + f"\nYour previous query\n{sql}\nfailed: {err}\nCorrected JSON:",
                           images=None, system=SQL_SYSTEM, max_new_tokens=200)
        sql = extract_sql(raw)
        if log is not None:
            log.append({"attempt": attempt, "raw": (raw or "")[:800], "sql": sql})
        if not sql:
            err = ""
            break
        rows, err = run_sql(db_path, sql)
        if not err:
            break
    if whole_series and rows:
        have = {_ident(r) for r in rows}
        rows = rows + [r for r in series_rows(db_path, rows) if _ident(r) not in have]
    ents, meas, years = keys
    keyed = key_rows(db_path, ents, meas, years, span)
    seen = {_ident(r) for r in rows}
    added = [r for r in keyed if _ident(r) not in seen]
    # the rows the question itself names come first, so the cap never removes them
    rows = prune(keyed + [r for r in rows if _ident(r) not in {_ident(k) for k in keyed}])[:MAX_ROWS]
    return {"sql": sql, "error": err, "tries": tries, "rows": rows, "keyed_added": len(added)}


def where(r: dict) -> str:
    return f"{r['doc_id']}:{r['table_label']}" if r["table_label"] else f"{r['doc_id']}:p{r['page']}"


def _val(x) -> str:
    x = float(x)
    return f"{x:.1f}" if x.is_integer() else f"{x:g}"


def rows_note(rows: list[dict]) -> list[str]:
    """One line per row for the calculator and the writer."""
    out = []
    for r in rows:
        what = " ".join(x for x in (r["entity"], r["measure"], r["period"]) if x) or f"{r['row_label']} / {r['column_label']}"
        tags = [r["kind"]]
        if r["note"]:
            tags.append(r["note"])
        if r.get("tag"):
            tags.append(r["tag"])
        elif r["year"] is not None:
            tags.append("current" if r["is_current"] else "replaced by a later value")
        loc = f"{where(r)}, page {r['page']}" + (f", row \"{r['row_label']}\", column \"{r['column_label']}\"" if r["table_label"] else "")
        out.append(f"{what} = {_val(r['value'])} ({'; '.join(tags)}) [{loc}, {r['trust']} trust]")
    return out


def stated_sources(rows: list[dict], stated: list[float], cited_labels: list, exclude: tuple = (),
                   include_replaced: bool = False) -> tuple[list, list]:
    """Sources to cite for the row values the answer states: (table labels, page citations).

    One source per value: nothing is added when a table already cited holds the value; otherwise the current,
    non-bracketed, higher-trust row is chosen. Values the user supplied are not document values."""
    mags = {round(abs(v), 9) for v in stated if not (float(v).is_integer() and 1900 <= abs(v) <= 2099)}
    mags -= {round(abs(float(x)), 9) for x in exclude}
    cited = set(cited_labels)
    labels, pages = [], []
    by_val: dict = {}
    for r in rows:
        if r["value"] is not None:
            by_val.setdefault(round(abs(float(r["value"])), 9), []).append(r)
    for mag, rs in by_val.items():
        if not include_replaced:
            rs = [r for r in rs if r["is_current"]]  # a replaced forecast is mentioned, it is not a source of the answer
        if not rs or mag not in mags or any(r["table_label"] in cited for r in rs):
            continue
        best = sorted(rs, key=lambda r: (-int(r["is_current"] or 0), r["note"] == BRACKET_NOTE, -TRUST_RANK.get(str(r["trust"]).lower(), 0)))[0]
        if best["table_label"]:
            labels.append(best["table_label"])
            cited.add(best["table_label"])
        elif f"{best['doc_id']}:p{best['page']}" not in pages:
            pages.append(f"{best['doc_id']}:p{best['page']}")
    return labels, pages
