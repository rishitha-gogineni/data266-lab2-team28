
"""Figure finder and citation agent."""
from part1.contracts import Evidence
from part1.sources import cite, find_figures


def obj(label, doc, page, kind="figure"):
    return Evidence(f"{doc}:{label}", doc, page, kind, label, "high", label=label, caption=label)


EV = [obj("Figure A-3", "DOC2", 4), obj("Table A-2", "DOC2", 3, "table"), obj("Table 1-3", "DOC1", 7, "table"),
      obj("Figure B-5", "DOC3", 6), obj("Figure B-5 (corrected)", "DOC3", 6),
      Evidence("DOC1:p24:c0", "DOC1", 24, "text", "Unemployment causes suffering.", "high"),
      Evidence("DOC3:p5:c0", "DOC3", 5, "text", "China grew 7.8% in 2012.", "medium")]


def test_named_figure_only_no_padding():
    f = find_figures("According to Figure A-3, what was the Euro area unemployment rate in 2012?",
                     "11.4% in 2012 (Figure A-3), replacing the forecast of 9.9% (Table 1-3).", "answered", EV,
                     ["DOC2:Table A-2", "DOC1:Table 1-3"], [], [], [], False)
    assert f == ["Figure A-3"]
    assert cite(f, "answered", EV, [], [], "", []) == ["DOC2:Figure A-3", "DOC2:p4"]


def test_corrected_variant_replaces_original():
    f = find_figures("What does Figure B-5 show for 2012?", "4.1%", "answered", EV, [], [], [], [], False)
    assert f == ["Figure B-5 (corrected)"]
    assert cite(f, "answered", EV, [], [], "", []) == ["DOC3:Figure B-5 (corrected)", "DOC3:p6"]


def test_explanation_without_values_is_none():
    f = find_figures("Why worry about unemployment?", "Because it causes suffering.", "answered", EV, [],
                     ["DOC1:p24:c0"], [], [], False)
    assert f == []
    assert cite(f, "answered", EV, [], ["DOC1:p24:c0"], "Because unemployment causes suffering.", []) == ["DOC1:p24"]


def test_conflict_cites_both_documents():
    f = find_figures("What was China's output growth in 2012?", "Sources disagree: 7.7% vs 7.8%.", "conflict", EV,
                     ["DOC2:Table A-2", "DOC3:p5:c0"], [], [], ["Table A-2"], False)
    c = cite(f, "conflict", EV, ["DOC2:Table A-2", "DOC3:p5:c0"], [], "", ["DOC3:p5"])
    assert f == ["Table A-2"] and set(c) == {"DOC2:Table A-2", "DOC3:p5"}


def test_label_mentioned_in_answer_is_referenced():
    f = find_figures("Are the two price measures in sync?", "No; they diverged in 1979, as Figure A-3 shows.",
                     "answered", EV, [], [], [], [], False)
    assert f == ["Figure A-3"]


def test_not_found_has_nothing():
    assert find_figures("x", "Not in the knowledge base.", "not_found", EV, [], [], [], [], False) == []
    assert cite([], "not_found", EV, [], [], "", []) == []
