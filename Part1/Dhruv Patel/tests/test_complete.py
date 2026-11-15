"""Answer completion, named-concept retrieval and cut-off calculation plans (no model, no GPU)."""
from part1.complete import complete_answer, conversation_keys, signed_numbers, year_filter, keys
from part1.concepts import concept_passages, concepts_in
from part1.contracts import Evidence
from part1.mathtool import needs_math, plan_json, registry_changes, run_calculations, stated_zero_level
from part1.memory import ConversationMemory, Turn


def fact(label, doc, entity, measure, year, value, kind="outturn", cell=None, row=""):
    return {"doc_id": doc, "page": 1, "label": label, "trust": "high", "entity": entity, "measure": measure,
            "year": year, "value": value, "kind": kind, "cell": cell or f"{value}", "column": str(year), "row": row or measure}


def table(label, doc, stub="Percent"):
    return Evidence(f"{doc}:{label}", doc, 1, "table", "t", "high", label=label, caption="A table",
                    extra={"table": {"stub": stub, "header": [], "rows": []}})


FACTS = [
    fact("Table X-1", "DOC2", "United States", "budget balance", 2007, -1.7),
    fact("Table X-1", "DOC2", "United States", "budget balance", 2013, -4.1),
    fact("Table X-1", "DOC2", "United States", "revenues", 2013, 17.5),
    fact("Table X-2", "DOC1", "United States", "unemployment", 2008, 5.8),
    fact("Table X-2", "DOC1", "United States", "unemployment", 2009, 9.3),
    fact("Table X-2", "DOC1", "United States", "unemployment", 2010, 9.6),
    fact("Table X-2", "DOC1", "United States", "unemployment", 2011, 9.1, kind="forecast"),
    fact("Table X-2", "DOC1", "United States", "inflation", 2009, -0.3),
    fact("Table X-3", "DOC1", "World", "output growth", 2009, -2.3, row="World"),
    fact("Table X-3", "DOC1", "Advanced economies", "output growth", 2009, -3.7, row="Advanced economies"),
    fact("Table X-3", "DOC1", "Emerging and developing economies", "output growth", 2009, 2.8, row="Emerging and developing economies"),
    fact("Table X-3", "DOC1", "World", "output growth", 2010, 4.0, row="World"),
    fact("Table X-4", "DOC2", "Euro area", "output growth", 2012, -0.7, cell="-0.7 (1.1)"),
    fact("Table X-4", "DOC2", "Euro area", "output growth", 2012, 1.1, kind="forecast_reported", cell="-0.7 (1.1)"),
]
EV = [table("Table X-1", "DOC2", "Percent of GDP"), table("Table X-2", "DOC1"), table("Table X-3", "DOC1"), table("Table X-4", "DOC2"),
      Evidence("DOC2:Figure X-9", "DOC2", 4, "figure", "f", "high", label="Figure X-9",
               caption="Unemployment rates in two regions, 2000-2013 (March 2014 vintage)")]


def test_signed_value_is_added_when_only_the_magnitude_is_stated():
    out = complete_answer("What was the U.S. federal budget deficit as a share of GDP in 2007?",
                          "The deficit was 1.7% of GDP in 2007.", ["Table X-1"], EV, FACTS)
    assert "DOC2:Table X-1 reports United States budget balance in 2007: -1.7% of GDP." in out
    assert "2013" not in out and "17.5" not in out          # only the cell that was asked


def test_complete_answer_is_left_alone():
    a = "The budget balance was -1.7% of GDP in 2007 (Table X-1)."
    assert complete_answer("What was the U.S. budget balance in 2007?", a, ["Table X-1"], EV, FACTS) == a


def test_follow_up_takes_entity_and_measure_from_the_conversation():
    mem = ConversationMemory("c")
    mem.add_turn(Turn(question="What was the U.S. federal budget deficit as a share of GDP in 2007?", answer={"answer": "x"}))
    assert conversation_keys("And in 2013?", mem) == ({"United States"}, {"budget balance"}, {2013})
    out = complete_answer("And in 2013?", "In 2013 the deficit was 4.1%.", ["Table X-1"], EV, FACTS, mem)
    assert "budget balance in 2013: -4.1% of GDP" in out and "-1.7" not in out


def test_year_range_gives_the_series_with_forecasts_marked():
    want, ranged = year_filter("What happened to U.S. unemployment after the 2008 crisis?", {2008})
    assert ranged and want(2008) and want(2012) and not want(2007)
    out = complete_answer("What happened to U.S. unemployment after the 2008 crisis?", "It peaked at 9.6% in 2010.",
                          ["Table X-2"], EV, FACTS)
    assert "5.8% in 2008, 9.3% in 2009, 9.6% in 2010, 9.1% (forecast) in 2011" in out
    assert "-0.3" not in out                                  # inflation was not asked


def test_group_table_reports_all_groups_for_the_year():
    out = complete_answer("How bad did the world economy get hit during the 2009 recession?",
                          "World output fell by 2.3% in 2009.", ["Table X-3"], EV, FACTS)
    assert "output growth in 2009: World -2.3%, Advanced economies -3.7%, Emerging and developing economies 2.8%" in out
    assert "Emerging and developing economies was highest and Advanced economies lowest" in out
    assert "4.0" not in out


def test_bracketed_forecast_is_shown_and_vintage_year_is_not_a_data_year():
    assert keys("forecast error in 2012 (outturn minus the fall-2011 forecast)")[2] == {2012}
    out = complete_answer("By how much did Euro area output shrink in 2012?", "It shrank by 0.7%.", ["Table X-4"], EV, FACTS)
    assert "Euro area output growth in 2012: -0.7% (forecast 1.1%)" in out


def test_nothing_is_added_from_an_unreferenced_or_unrelated_table():
    a = "China grew quickly."
    assert complete_answer("How fast did China grow in 2009?", a, ["Table X-3"], EV, FACTS) == a   # table has no China row
    assert complete_answer("What was the U.S. budget balance in 2007?", "It was small.", [], EV, FACTS) == "It was small."


def test_figure_caption_is_named_once_and_word_limit_is_kept():
    out = complete_answer("According to Figure X-9, what was the rate in 2012?", "It was 11.4% in 2012.", ["Figure X-9"], EV, FACTS)
    assert out.endswith('Source: Figure X-9, "Unemployment rates in two regions, 2000-2013 (March 2014 vintage)" (DOC2).')
    assert complete_answer("q", out, ["Figure X-9"], EV, FACTS) == out
    long = " ".join(["word"] * 100)
    assert complete_answer("According to Figure X-9, what was the rate?", long, ["Figure X-9"], EV, FACTS) == long


def test_signed_numbers_ignore_labels_and_ranges():
    assert signed_numbers("Table 1-2 (DOC1:p5): -3.5 in 2009, 1980-1999 average 3.0, (-6) - (-3.7)") == [-3.5, 2009, 1980, 1999, 3.0, -6, -3.7]


def chunk(i, page, text, doc="DOC1"):
    return Evidence(f"{doc}:p{page}:c{i}", doc, page, "text", text, "high")


def test_named_law_brings_the_passage_that_states_its_numbers():
    items = [chunk(0, 5, "Intuition suggests a relation, known as Smith's law, between output growth and unemployment."),
             chunk(1, 5, "A 1% increase in output growth lowers unemployment by -0.4%. Growth of 3% keeps unemployment constant."),
             chunk(2, 5, "Other topics follow here with 5% of something."),
             chunk(0, 9, "Review: does Smith's law hold if growth is 2%? What if the slope were -0.8% instead of -0.4%?"),
             chunk(0, 2, "Smith's law in another document says 9% and 8%.", doc="DOC3")]
    assert concepts_in("Using Smith's law as stated in Document 1, what change would you predict?") == ["smith's law"]
    got = concept_passages("Using Smith's law as stated in Document 1 and output growth of 2.3%, what change in unemployment would you predict?", items, "DOC1")
    assert got and got[0].evidence_id == "DOC1:p5:c1"
    assert all(e.doc_id == "DOC1" and "?" not in e.text for e in got)
    assert concept_passages("What was unemployment in 2012?", items, "") == []


def test_cut_off_plan_keeps_its_complete_calculations():
    raw = ('{"needed": true, "calculations": [{"description": "predict {x}", "operands": [{"name": "a", "value": -0.4, "source": "DOC1:p29"}, '
           '{"name": "b", "value": 2.3, "source": "DOC2:Table A-2"}], "expression": "a * (b - 3)", "result_unit": "percentage points"}, '
           '{"description": "actual change", "operands": [{"name": "c", "val')
    plan = plan_json(raw)
    assert plan["needed"] is True and [c["expression"] for c in plan["calculations"]] == ["a * (b - 3)"]
    assert plan_json('{"needed": false, "calculations": []}') == {"needed": False, "calculations": []}
    assert plan_json("no json here") == {}


def test_a_plain_lookup_does_not_call_the_calculator():
    assert not needs_math("How much did China's economy grow yearly before and during the crisis?")
    assert needs_math("By how much did core CPI inflation exceed headline CPI inflation in 2009?")


def test_actual_change_comes_from_the_registry_best_vintages():
    facts = [fact("Table X-5", "DOC2", "United States", "unemployment", 2011, 8.9), fact("Table X-5", "DOC2", "United States", "unemployment", 2012, 8.1),
             fact("Table X-6", "DOC1", "United States", "unemployment", 2012, 9.0, kind="forecast"),
             fact("Table X-5", "DOC2", "United States", "output growth", 2012, 2.3), fact("Table X-5", "DOC2", "United States", "output growth", 2011, 1.6)]
    q = "Using Smith's law as stated in Document 1, what change in U.S. unemployment would you predict for 2012, and what actually happened?"
    c = registry_changes(q, facts)
    assert len(c) == 1 and c[0]["working"] == "(8.1) - (8.9) = -0.8" and c[0]["unit"] == "percentage points"
    assert "DOC2:Table X-5" in c[0]["operands"][0]
    assert registry_changes("What was the change in U.S. output in 2012?", facts) == []      # growth is already a change
    assert registry_changes("What was U.S. unemployment in 2012?", facts) == []
    assert registry_changes("What change in unemployment would you predict for 2012?", facts) == []   # no country named


LAW_TEXT = ("The slope of the line is -0.4. This implies that an increase in the growth rate of 1% decreases the unemployment rate by "
            "roughly -0.4%. This vertical line crosses the horizontal axis at the point where output growth is roughly equal to 3%. "
            "In economic terms: It takes a growth rate of about 3% to keep unemployment constant.")


def test_a_law_stated_with_slope_and_zero_level_is_applied_in_its_stated_form():
    assert stated_zero_level([("DOC1:p29", LAW_TEXT)], "DOC1", -0.4) == (3.0, "DOC1:p29")
    assert stated_zero_level([("DOC3:p2", LAW_TEXT)], "DOC1", -0.4) is None            # another document
    assert stated_zero_level([("DOC1:p29", LAW_TEXT)], "DOC1", -0.7) is None            # not the passage that states this slope
    plan = {"needed": True, "calculations": [{"description": "predicted change", "expression": "slope * growth", "result_unit": "percentage points",
            "operands": [{"name": "slope", "entity": "Smith's law slope", "metric": "points per point", "year": "2012", "value": -0.4, "source": "DOC1:p29"},
                         {"name": "growth", "entity": "output", "metric": "percent", "year": "2012", "value": 2.3, "source": "DOC2:Table A-2"}]}]}
    q = "Using Smith's law as stated in Document 1 and output growth of 2.3%, what change would you predict?"
    c = run_calculations(plan, [], [LAW_TEXT, "growth was 2.3"], [], "2012", q, [("DOC1:p29", LAW_TEXT)])
    assert len(c) == 1 and c[0]["working"] == "(-0.4) * ((2.3) - (3)) = 0.28"
    assert any("level_for_no_change = 3" in o and "DOC1:p29" in o for o in c[0]["operands"])
    plain = run_calculations(plan, [], [LAW_TEXT, "growth was 2.3"], [], "2012", "What is the slope times growth of 2.3%?", [("DOC1:p29", LAW_TEXT)])
    assert plain[0]["working"] == "(-0.4) * (2.3) = -0.92"                               # no named document: the plan is left alone


def test_span_question_without_a_year_reports_the_whole_series():
    a = "Growth was 9.3% in 2009."
    q = "How did U.S. unemployment move yearly before and during the crisis?"
    out = complete_answer(q, a, ["Table X-2"], EV, FACTS)
    assert "5.8% in 2008, 9.3% in 2009, 9.6% in 2010, 9.1% (forecast) in 2011" in out
    assert complete_answer("What does the table say about U.S. unemployment?", "It was 9.3%.", ["Table X-2"], EV, FACTS) == "It was 9.3%."


def test_period_averages_from_the_table_store_join_a_span_answer():
    periods = [{"table_label": "Table X-2", "doc_id": "DOC1", "entity": "United States", "measure": "unemployment", "period": "2000-2007", "value": 5.0, "cell": "5.0"},
               {"table_label": "Table X-2", "doc_id": "DOC1", "entity": "United States", "measure": "inflation", "period": "2000-2007", "value": 2.8, "cell": "2.8"}]
    q = "How did U.S. unemployment move yearly before and during the crisis?"
    out = complete_answer(q, "It reached 9.3% in 2009.", ["Table X-2"], EV, FACTS, periods=periods)
    assert "United States unemployment rate: 5.0% on average in 2000-2007, 5.8% in 2008, 9.3% in 2009" in out and "2.8" not in out
    after = complete_answer("What happened to U.S. unemployment after the 2008 crisis?", "It peaked at 9.6% in 2010.", ["Table X-2"], EV, FACTS, periods=periods)
    assert "average" not in after and "5.8% in 2008" in after          # the 2000-2007 average is before the asked span
    one = complete_answer("What was U.S. unemployment in 2009?", "About nine percent.", ["Table X-2"], EV, FACTS, periods=periods)
    assert "average" not in one and "in 2009: 9.3%" in one


def test_through_the_crisis_is_not_an_end_year():
    from part1.complete import year_span
    assert year_span("How did China keep growing through the 2008 mess?") == (None, None)
    assert year_span("What happened through 2010?") == (None, 2010)
    assert year_span("What was growth before the 2008 crisis?") == (None, 2008)
