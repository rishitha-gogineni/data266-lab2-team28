"""Answer polish rules and the citation-convention switches (no model)."""
from part1.contracts import Evidence
from part1.polish import drop_uncited_pointers, is_explanation, rounded_note, switches, trim_after_values
from part1.sources import cite


def test_result_finer_than_its_operands_is_also_given_rounded():
    c = {"expression": "s * (g - n)", "values": {"s": -0.5, "g": 1.7, "n": 2}, "result": -0.5 * (1.7 - 2)}
    assert rounded_note(c) == " (about 0.2)"                      # 0.15 rounds half up
    assert rounded_note({"expression": "a - b", "values": {"a": 5.2, "b": 3.1}, "result": 2.1}) == ""
    assert rounded_note({"expression": "a / b", "values": {"a": 5.2, "b": 3.1}, "result": 5.2 / 3.1}) == ""
    assert rounded_note({"expression": "a * b", "values": {"a": 2, "b": 3}, "result": 6}) == ""


def test_false_premise_answer_stops_after_the_document_value():
    a = ("The question assumes output fell in 2001, but DOC1:Table 9-9 shows growth of 5.5% in 2001. "
         "The documents indicate a rebound in 2002 after a 2001 decline.")
    assert trim_after_values(a) == "The question assumes output fell in 2001, but DOC1:Table 9-9 shows growth of 5.5% in 2001."
    assert trim_after_values("The documents do not support this premise.") == "The documents do not support this premise."
    two = "Growth was 5.5% in 2001. It was 4.0% in 2002."
    assert trim_after_values(two) == two


def test_pointer_sentence_must_agree_with_the_citations():
    ev = [Evidence("DOC1:Table 9-9", "DOC1", 4, "table", "t", "high", label="Table 9-9", caption="c")]
    a = "Unemployment was high before and rose after. This is documented in DOC1, page 7 and 5, and confirmed in DOC2, page 1."
    assert drop_uncited_pointers(a, ["DOC1:p7"], ev) == "Unemployment was high before and rose after."
    assert drop_uncited_pointers(a, ["DOC1:p7", "DOC1:p5", "DOC2:p1"], ev) == a
    b = "It rose. This is shown in DOC1, page 4."
    assert drop_uncited_pointers(b, ["DOC1:Table 9-9"], ev) == b            # the page of a cited table counts
    c = "It rose. This is reported in DOC2, page 3, as 6.1% for 2001."
    assert drop_uncited_pointers(c, [], ev) == c                            # a sentence with a value is kept


def test_explanation_questions():
    assert is_explanation("Why did prices rise?", "explain")
    assert is_explanation("How did the country keep growing?", "lookup")
    assert not is_explanation("How much did output grow?", "lookup")
    assert not is_explanation("How does that compare with last year?", "difference")
    assert not is_explanation("What was the rate in 2001?", "lookup")


def test_switches_are_off_by_default(monkeypatch):
    for k in ("P1_EXPLAIN_REFS", "P1_FORECAST_SOURCE", "P1_LABEL_PAGES", "P1_TEXT_PAGES"):
        monkeypatch.delenv(k, raising=False)
    assert switches() == {"P1_EXPLAIN_REFS": "sources", "P1_FORECAST_SOURCE": "0", "P1_LABEL_PAGES": "0", "P1_TEXT_PAGES": "2"}


def test_citation_conventions():
    def obj(label, doc, page):
        return Evidence(f"{doc}:{label}", doc, page, "table", label, "high", label=label, caption=label)

    ev = [obj("Table 9-1", "DOC1", 5), obj("Table 9-2", "DOC2", 3)] + \
         [Evidence(f"DOC1:p{p}:c0", "DOC1", p, "text", "alpha beta gamma delta words here", "high") for p in (11, 12, 13)]
    figs = ["Table 9-1", "Table 9-2"]
    assert cite(figs, "answered", ev, [], [], "", []) == ["DOC1:Table 9-1", "DOC2:Table 9-2"]
    assert cite(figs, "answered", ev, [], [], "", [], pair_pages=True) == ["DOC1:Table 9-1", "DOC1:p5", "DOC2:Table 9-2", "DOC2:p3"]
    ids = ["DOC1:p11:c0", "DOC1:p12:c0", "DOC1:p13:c0"]
    assert len(cite([], "answered", ev, [], ids, "alpha gamma words", [])) == 3
    assert cite([], "answered", ev, [], ids, "alpha gamma words", [], max_text_pages=2) == ["DOC1:p11", "DOC1:p12"]
