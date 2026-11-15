
"""Math tool: operands verified in code, results computed in code."""
from types import SimpleNamespace

import pytest

from part1.mathtool import check_operand, run_calculations, safe_eval, year_context

FACTS = [
    {"doc_id": "DOC2", "page": 3, "label": "Table A-2", "trust": "high", "entity": "Euro area", "measure": "output growth",
     "year": 2012, "value": -0.7, "kind": "outturn"},
    {"doc_id": "DOC1", "page": 7, "label": "Table 1-3", "trust": "high", "entity": "Euro area", "measure": "output growth",
     "year": 2012, "value": 1.1, "kind": "forecast"},
    {"doc_id": "DOC1", "page": 1, "label": "Table 1-1", "trust": "high", "entity": "Advanced economies",
     "measure": "output growth", "year": 2009, "value": -3.7, "kind": "outturn"},
    {"doc_id": "DOC2", "page": 7, "label": "Table A-3", "trust": "high", "entity": "United States", "measure": "revenues",
     "year": 2013, "value": 17.5, "kind": "outturn"},
    {"doc_id": "DOC2", "page": 7, "label": "Table A-3", "trust": "high", "entity": "United States", "measure": "spending",
     "year": 2013, "value": 21.6, "kind": "outturn"},
]


def op(name, entity, metric, year, value, source="DOC2:Table A-2"):
    return {"name": name, "entity": entity, "metric": metric, "year": year, "value": value, "source": source}


def test_forecast_error_sign_outturn_minus_forecast():
    plan = {"calculations": [{"description": "forecast error", "expression": "a - b", "result_unit": "percentage points",
                              "operands": [op("a", "Euro area", "output growth", "2012", -1.0),
                                           op("b", "Euro area", "output growth forecast", "2012", 1.1, "DOC1:Table 1-3")]}]}
    c = run_calculations(plan, FACTS, [], [], "2012")[0]
    assert round(c["result"], 2) == -1.8  # the registry corrects the model's -1.0 to the outturn -0.7
    assert c["unit"] == "percentage points" and "(-0.7) - (1.1) = -1.8" == c["working"]


def test_user_assumption_replaces_only_that_quantity():
    overrides = [{"statement": "assume Euro area output fell by 6.0% in 2009", "numbers": ["6.0", "2009"]}]
    plan = {"calculations": [{"expression": "a - b", "result_unit": "percentage points",
                              "operands": [op("a", "Euro area", "output growth", "2009", -6.0, "user assumption"),
                                           op("b", "Advanced economies", "output growth", "2009", -4.0, "DOC1:Table 1-1")]}]}
    c = run_calculations(plan, FACTS, [], overrides, "2009")[0]
    assert round(c["result"], 2) == -2.3


def test_user_value_from_another_conversation_is_rejected():
    v, why = check_operand(op("a", "Euro area", "output growth", "2009", -6.0, "user assumption"), FACTS, [], [], "")
    assert v is None


def test_conversation_year_carryover():
    mem = SimpleNamespace(turns=[SimpleNamespace(question="What was the deficit in 2007?", answer={"answer": "1.7%"}),
                                 SimpleNamespace(question="And in 2013?", answer={"answer": "4.1% of GDP"})])
    y = year_context(mem)
    assert y == "2013"
    plan = {"calculations": [{"expression": "s - r", "result_unit": "percentage points of GDP",
                              "operands": [op("s", "United States", "federal spending", "", 0, "DOC2:Table A-3"),
                                           op("r", "United States", "federal revenues", "", 0, "DOC2:Table A-3")]}]}
    c = run_calculations(plan, FACTS, [], [], y)[0]
    assert round(c["result"], 2) == 4.1


def test_percentage_points_vs_percent():
    # a change of a rate is a difference in points; a percent change is a ratio
    assert safe_eval("(b - a) / a * 100", {"a": 8.0, "b": 10.0}) == pytest.approx(25.0)
    assert safe_eval("b - a", {"a": 8.0, "b": 10.0}) == pytest.approx(2.0)


def test_formula_constants_must_appear_in_evidence():
    texts = ["The slope of the line is -0.4. It takes a growth rate of about 3% to keep unemployment constant."]
    plan = {"calculations": [{"expression": "s * (g - t)", "result_unit": "percentage points",
                              "operands": [op("s", "", "Okun slope", "", -0.4, "DOC1:p29"),
                                           op("t", "", "threshold growth", "", 3, "DOC1:p29"),
                                           op("g", "United States", "output growth", "2012", 2.3, "DOC2:Table A-2")]}]}
    facts = FACTS + [{"doc_id": "DOC2", "page": 3, "label": "Table A-2", "trust": "high", "entity": "United States",
                      "measure": "output growth", "year": 2012, "value": 2.3, "kind": "outturn"}]
    c = run_calculations(plan, facts, texts, [], "")[0]
    assert round(c["result"], 2) == 0.28
    bad = {"calculations": [{"expression": "s * g", "operands": [op("s", "", "slope", "", -0.5, "DOC1:p29"),
                                                                 op("g", "", "x", "", 2.3, "DOC1:p29")]}]}
    assert run_calculations(bad, facts, texts, [], "") == []


def test_unsafe_expressions_rejected():
    with pytest.raises(Exception):
        safe_eval("__import__('os').system('x')", {})


def _okun_plan(slope_source):
    return {"needed": True, "calculations": [{"description": "law", "expression": "s*(g-t)", "operands": [
        {"name": "s", "entity": "United States", "metric": "slope", "value": -0.4, "source": slope_source},
        {"name": "t", "entity": "United States", "metric": "growth needed to keep unemployment constant", "value": 3, "source": "DOC1:p29"},
        {"name": "g", "entity": "United States", "metric": "output growth outturn", "year": "2012", "value": 1.8, "source": "DOC2:Table A-2"}]}]}


_FACTS = [dict(entity="United States", measure="output growth", year=2012, value=2.3, kind="outturn", trust="high", doc_id="DOC2", label="Table A-2", page=3),
          dict(entity="United States", measure="output growth", year=2012, value=1.8, kind="forecast", trust="high", doc_id="DOC2", label="Table A-2", page=3)]
_Q = "Using the law as stated in Document 1 and the 2012 outturn, what change would you predict?"


def test_formula_constants_come_from_the_named_document_and_outturn_replaces_bracketed_forecast():
    from part1.mathtool import run_calculations
    out = run_calculations(_okun_plan("DOC1:p29"), _FACTS, ["slope -0.4", "growth of about 3%"], [], "2012", _Q)
    assert len(out) == 1 and abs(out[0]["result"] - 0.28) < 1e-9
    assert run_calculations(_okun_plan("DOC3:Table B-1"), _FACTS, ["-0.4", "3"], [], "2012", _Q) == []


def test_same_value_for_two_quantities_is_rejected():
    from part1.mathtool import run_calculations
    plan = {"needed": True, "calculations": [{"description": "gap", "expression": "a - b", "operands": [
        {"name": "a", "entity": "United States", "metric": "x", "year": "2013", "value": 2.2, "source": "DOC2:Table A-3"},
        {"name": "b", "entity": "United States", "metric": "y", "year": "2013", "value": 2.2, "source": "DOC2:Table A-3"}]}]}
    assert run_calculations(plan, [], ["2.2"], [], "2013", "which was larger") == []


def test_single_value_is_not_a_calculation():
    from part1.mathtool import run_calculations
    facts = [dict(entity="Euro area", measure="output growth", year=2009, value=-4.2, kind="outturn", trust="high", doc_id="DOC1", label="Table 1-3", page=7)]
    plan = {"needed": True, "calculations": [{"expression": "a", "operands": [
        {"name": "a", "entity": "Euro area", "metric": "output growth", "year": "2009", "value": -4.2, "source": "DOC1:Table 1-3"}]}]}
    assert run_calculations(plan, facts, ["-4.2"], [], "2009", "How much did output change in 2009?") == []
