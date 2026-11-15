"""SQLite table store and SQL agent (no GPU; the model is a stub that returns a query)."""
import sqlite3

import pytest

from part1.contracts import Evidence
from part1.sqlagent import (extract_sql, key_rows, prune, query_tables, rows_note, run_sql, schema_card, stated_sources,
                            wants_tables)
from part1.tablestore import build, connect_readonly

TABLE = Evidence("DOC2:Table X-2", "DOC2", 3, "table", "t", "high", label="Table X-2", caption="Growth and unemployment: outturns",
                 extra={"table": {"stub": "Percent", "header": ["2000-2007 (average)", "2011", "2012"], "notes": [],
                                  "rows": [{"group": "Euro area", "label": "Output growth", "cells": ["2.2", "1.6 (1.6)", "-0.7 (1.1)"]},
                                           {"group": "Euro area", "label": "Unemployment rate", "cells": ["8.5", "10.2 (9.9)", "11.4 (9.9)"]}]}})
LOW = Evidence("DOC3:Table C-1", "DOC3", 7, "table", "t", "low", label="Table C-1", caption="Untrusted",
               extra={"table": {"stub": "", "header": ["2012"], "notes": [], "rows": [{"group": "", "label": "Output growth", "cells": ["99"]}]}})


def f(ent, mea, year, value, kind, cell, row, label="Table X-2", doc="DOC2", **kw):
    return {"doc_id": doc, "page": 3, "label": label, "trust": "high", "entity": ent, "measure": mea, "year": year,
            "value": value, "kind": kind, "cell": cell, "column": str(year), "row": row, **kw}


FACTS = [f("Euro area", "output growth", 2012, -0.7, "outturn", "-0.7 (1.1)", "Output growth"),
         f("Euro area", "output growth", 2012, 1.1, "forecast_reported", "-0.7 (1.1)", "Output growth"),
         f("Euro area", "unemployment", 2012, 11.4, "outturn", "11.4 (9.9)", "Unemployment rate"),
         f("Euro area", "unemployment", 2012, 9.9, "forecast_reported", "11.4 (9.9)", "Unemployment rate"),
         f("Euro area", "unemployment", 2011, 10.2, "outturn", "10.2 (9.9)", "Unemployment rate"),
         f("United States", "output growth", 2010, 2.4, "revision", "revised from 3.0% to 2.4%", "", label=None, replaces=3.0,
           replaces_source="Document 1, Table 1-2")]


@pytest.fixture()
def db(tmp_path):
    return build(tmp_path, [TABLE, LOW], FACTS)


class SQLStub:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def generate(self, prompt, images=None, system=None, max_new_tokens=200):
        self.calls.append(prompt)
        return self.replies.pop(0) if self.replies else '{"sql": null}'


def test_store_keeps_every_cell_with_its_source_and_vintage(db):
    con = sqlite3.connect(db)
    rows = con.execute("SELECT value, kind, is_current, note FROM cells WHERE entity='Euro area' AND measure='output growth' "
                       "AND year=2012 ORDER BY value").fetchall()
    assert rows == [(-0.7, "outturn", 1, ""), (1.1, "forecast", 0, "forecast printed in brackets beside the outturn")]
    assert con.execute("SELECT value, period, year FROM cells WHERE column_label LIKE '%average%' AND measure='unemployment'").fetchall() == [(8.5, "2000-2007", None)]
    assert con.execute("SELECT table_label, source, note FROM cells WHERE kind='revision'").fetchall() == [("", "text", "replaces 3 (Document 1, Table 1-2)")]
    assert con.execute("SELECT count(*) FROM cells WHERE trust='low' OR table_label='Table C-1'").fetchone()[0] == 0   # Appendix C never stored


def test_only_single_selects_of_whole_rows_run(db):
    rows, err = run_sql(db, "SELECT * FROM cells WHERE entity = 'Euro area' AND measure = 'unemployment' AND year = 2012;")
    assert not err and sorted(r["value"] for r in rows) == [9.9, 11.4]
    for bad in ("DELETE FROM cells", "SELECT * FROM cells; DROP TABLE cells", "UPDATE cells SET value = 1"):
        assert run_sql(db, bad)[1]
    assert "whole rows" in run_sql(db, "SELECT avg(value) FROM cells")[1]
    assert "more than" in run_sql(db, "SELECT * FROM cells", max_rows=3)[1]
    assert "SQLite error" in run_sql(db, "SELECT * FROM cells WHERE nope = 1")[1]
    con = connect_readonly(db)
    with pytest.raises(sqlite3.DatabaseError):
        con.execute("INSERT INTO cells (doc_id) VALUES ('x')")
    assert sqlite3.connect(db).execute("SELECT count(*) FROM cells").fetchone()[0] == 9      # unchanged by the refused writes


def test_model_query_is_retried_with_the_error_and_keyed_rows_fill_gaps(db):
    vlm = SQLStub('{"sql": "SELECT * FROM cells WHERE entitty = 1"}',
                  '{"sql": "SELECT * FROM cells WHERE entity = \'Euro area\' AND measure = \'unemployment\' AND year = 2011"}')
    res = query_tables(vlm, db, "How did Euro area unemployment change in 2012?", ({"Euro area"}, {"unemployment"}, {2012}))
    assert res["tries"] == 2 and "failed: SQLite error" in vlm.calls[1]
    assert [(r["year"], r["value"], r["tag"]) for r in res["rows"]] == [(2011, 10.2, "current"), (2012, 11.4, "current"), (2012, 9.9, "replaced by a later value")]
    assert res["keyed_added"] == 2
    note = rows_note(res["rows"])
    assert 'Euro area unemployment 2012 = 11.4 (outturn; current) [DOC2:Table X-2, page 3, row "Unemployment rate", column "2012", high trust]' in note
    assert any("replaced by a later value" in n and "= 9.9" in n for n in note)
    assert "period values: 2000-2007; 2011; 2012" in schema_card(db)
    none = query_tables(SQLStub('{"sql": null}'), db, "What is a recession?", (set(), set(), set()))
    assert none["rows"] == [] and none["sql"] is None


def test_extract_sql_and_schema_card(db):
    assert extract_sql('```json\n{"sql": "SELECT * FROM cells WHERE year = 2012"}\n```') == "SELECT * FROM cells WHERE year = 2012"
    assert extract_sql('{"sql": null}') is None and extract_sql("no query") is None
    assert extract_sql("SELECT * FROM cells WHERE row_label = 'Output growth'").startswith("SELECT")
    card = schema_card(db)
    assert "Table X-2 | DOC2, p3 | Growth and unemployment: outturns | Euro area | Output growth; Unemployment rate | 2000-2007 (average); 2011; 2012" in card
    assert "measure values: output growth; unemployment" in card


def test_tables_are_used_when_retrieval_or_the_question_points_at_them():
    text = Evidence("DOC1:p1:c0", "DOC1", 1, "text", "x", "high")
    assert wants_tables("anything", [text, TABLE], [], (set(), set(), set()))                    # a table in the top evidence
    assert wants_tables("Euro area unemployment?", [text], [], ({"Euro area"}, {"unemployment"}, set()))
    assert not wants_tables("What is a recession?", [text], [], (set(), set(), set()))
    assert not wants_tables("In Figure A-4, what was the index?", [text, TABLE], ["Figure A-4"], (set(), set(), set()))
    assert wants_tables("What does Table X-2 report?", [text], ["Table X-2"], (set(), set(), set()))


def test_stated_values_are_cited_to_one_source_each(db):
    rows = key_rows(db, {"Euro area"}, {"unemployment"}, {2012}) + key_rows(db, {"United States"}, {"output growth"}, {2010})
    assert stated_sources(rows, [11.4, 2012.0], []) == (["Table X-2"], [])
    assert stated_sources(rows, [11.4], ["Table X-2"]) == ([], [])                               # already cited
    assert stated_sources(rows, [2.4], []) == ([], ["DOC2:p3"])                                  # value stated in text: its page
    assert stated_sources(rows, [11.4], [], exclude=(11.4,)) == ([], [])                         # a value the user supplied
    assert stated_sources(rows, [7.0], []) == ([], [])
    assert stated_sources(rows, [9.9], []) == ([], [])                                            # a replaced forecast adds no reference


def cell(table, doc, year, value, trust="high", kind="outturn", current=1, note="", source="table", ent="United States", mea="unemployment"):
    return {"doc_id": doc, "table_label": table, "page": 1, "trust": trust, "caption": "", "source": source, "row_group": "",
            "row_label": mea, "column_label": str(year), "entity": ent, "measure": mea, "year": year, "period": str(year),
            "value": value, "kind": kind, "is_current": current, "note": note, "cell": str(value)}


def test_prune_gives_one_preferred_value_per_year_and_keeps_single_year_disagreements():
    series = [cell("Table 1", "DOC1", 2010, 9.6), cell("Table B", "DOC3", 2010, 9.8, trust="medium"),
              cell("Table 1", "DOC1", 2009, 9.3), cell("Table B", "DOC3", 2009, 9.3, trust="medium"),
              cell("Table A", "DOC2", 2012, 8.1), cell("Table 1", "DOC1", 2012, 9.0, kind="forecast", current=0),
              cell("Table A", "DOC2", 2012, 9.0, kind="forecast", current=0, note="forecast printed in brackets beside the outturn")]
    got = [(r["year"], r["table_label"], r["value"], r["tag"]) for r in prune(series)]
    assert got == [(2009, "Table 1", 9.3, "current"), (2010, "Table 1", 9.6, "current"), (2012, "Table A", 8.1, "current"),
                   (2012, "Table 1", 9.0, "replaced by a later value")]
    one = prune(series[:2])
    assert [(r["table_label"], r["tag"]) for r in one] == [("Table 1", "current"), ("Table B", "another source, differs from DOC1:Table 1")]
    assert "9.0 (forecast; replaced by a later value)" in rows_note(prune(series))[-1]


def test_keyed_rows_follow_a_year_span(db):
    rows = key_rows(db, {"Euro area"}, {"unemployment"}, set(), span=(2011, None))
    assert sorted({r["year"] for r in rows}) == [2011, 2012]
    assert key_rows(db, {"Euro area"}, {"unemployment"}, set()) == []


def test_span_question_gets_the_whole_series_in_time_order(tmp_path):
    db = build(tmp_path, [TABLE], FACTS)

    class Stub:
        def generate(self, *a, **k):
            return '{"sql": "SELECT * FROM cells WHERE entity = \'Euro area\' AND measure = \'unemployment\' AND period IN (\'2012\')"}'

    part = query_tables(Stub(), db, "q", (set(), set(), set()))["rows"]
    full = query_tables(Stub(), db, "q", (set(), set(), set()), whole_series=True)["rows"]
    assert {r["period"] for r in part} == {"2012"}
    cur = [r["period"] for r in full if r.get("tag") != "replaced by a later value"]
    assert cur == sorted(cur) and "2000-2007" in cur and "2011" in cur and cur[0] == "2000-2007"


def test_replaced_forecast_can_be_a_cited_source_when_asked():
    rows = [{"value": 9.9, "is_current": 0, "table_label": "Table X-9", "doc_id": "DOC1", "page": 7, "note": "", "trust": "high"},
            {"value": 11.4, "is_current": 1, "table_label": "Table X-2", "doc_id": "DOC2", "page": 3, "note": "", "trust": "high"}]
    assert stated_sources(rows, [11.4, 9.9], []) == (["Table X-2"], [])
    assert stated_sources(rows, [11.4, 9.9], [], include_replaced=True) == (["Table X-9", "Table X-2"], []) or \
        stated_sources(rows, [11.4, 9.9], [], include_replaced=True) == (["Table X-2", "Table X-9"], [])
