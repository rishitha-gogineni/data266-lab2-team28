"""Claim-level provenance: numbers are attributed by value + year (+ entity, sign), not by coincidence."""
from part1.contracts import Evidence
from part1.provenance import attribute, extract_claims, select_sources


def table(eid, doc, label, caption, header, rows, stub=""):
    tbl = {"header": header, "stub": stub, "notes": [],
           "rows": [{"group": g, "label": l, "cells": c} for g, l, c in rows]}
    return Evidence(eid, doc, 5, "table", caption, "high", label=label, caption=caption, extra={"table": tbl})


T12 = table("DOC1:Table 1-2", "DOC1", "Table 1-2", "Growth, Unemployment, and Inflation in the United States",
            ["2009", "2010", "2012"], [("", "Unemployment rate", ["9.3", "9.6", "9.0"])])
TB2 = table("DOC3:Table B-2", "DOC3", "Table B-2", "U.S. unemployment and labour force participation",
            ["Unemployment rate (%)"], [("", "2010", ["9.8"]), ("", "2012", ["9.6"])], stub="United States")
TA3 = table("DOC2:Table A-3", "DOC2", "Table A-3", "U.S. federal revenues, spending and budget balance",
            ["Revenues", "Budget balance"], [("", "2009", ["15.1", "-10.1"]), ("", "2012", ["16.4", "-6.8"])])
CHN = table("DOC1:Table 1-4", "DOC1", "Table 1-4", "Growth and Inflation in China",
            ["2010", "2012"], [("", "Unemployment rate", ["4.1", "4.0"])])
FIG = Evidence("DOC1:Figure 1-2", "DOC1", 3, "figure", "Figure 1-2 Unemployment rates", "high", label="Figure 1-2",
               image_path="x.png")
EV = [FIG, TB2, T12, TA3, CHN]


def run(answer, readings=None, preferred=(), calcs=None):
    claims = attribute(extract_claims(answer, calcs), EV, readings or {})
    return select_sources(claims, EV, list(preferred))


def test_year_must_match():
    ids, why = run("U.S. unemployment was 9.6% in 2010.")
    assert ids == ["DOC1:Table 1-2"]  # Table B-2 also prints 9.6, but for 2012


def test_value_alone_is_not_support():
    ids, _ = run("China's registered unemployment was 9.6% in 2010.")
    assert ids == []  # 9.6 exists only for another entity


def test_deficit_sign():
    ids, why = run("The deficit was 10.1% of GDP in 2009.")
    assert ids == ["DOC2:Table A-3"]


def test_figure_reading_supports_when_year_present():
    ids, _ = run("The figure shows 9.1% in 2011.", readings={"Figure 1-2": "United States 2011: 9.1 (dashed forecast)"})
    assert ids == ["DOC1:Figure 1-2"]


def test_model_choice_kept_when_it_supports():
    ids, _ = run("Unemployment was 9.6% in 2010 and 9.8% in 2010 per the briefing.", preferred=["DOC3:Table B-2"])
    assert set(ids) == {"DOC1:Table 1-2", "DOC3:Table B-2"}


def test_calculation_operands_are_attributed():
    ids, _ = run("Revenues would rise by 1.6 points.", calcs=[{"expression": "16.4 - 14.8", "result": 1.6}])
    assert ids == ["DOC2:Table A-3"]


def test_explicit_attribution_wins():
    ids, _ = run("7.8% in 2010. The outturn replaces the forecast of 9.6 (DOC1:Table 1-2).", preferred=["DOC3:Table B-2"])
    assert "DOC1:Table 1-2" in ids


def test_override_values_are_not_claims():
    from part1.provenance import extract_claims
    assert [c.value for c in extract_claims("Assuming 9.6% in 2010, the documents report 9.8%.", exclude=["9.6"])] == [9.8]


def test_model_cannot_swap_table_value_for_chart():
    ids, _ = run("U.S. unemployment was 9.6% in 2010.", readings={"Figure 1-2": "United States 2010: 9.6"},
                 preferred=["DOC1:Figure 1-2"])
    assert ids == ["DOC1:Table 1-2"]
