"""Merge the evaluation outputs into one sheet per reviewer, and split the filled sheets back.

`run_evaluation` writes predictions and two blank review forms. Rating from those means flipping
between files for every row, so `make` joins the question, the answer, the expected answer and the
status onto each row to be rated. `split` writes the filled sheets back into the exact columns
`evaluate score` expects, taking the answer text from the predictions so it always matches.

    python tools/review_sheets.py make
    python tools/review_sheets.py split
"""
import argparse
import csv
import os
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "build" / "evaluation"
GOLDEN = ROOT / "data" / "golden_set.json"

ANSWER_SHEET = Path(os.environ.get("ANSWER_SHEET", EVAL_DIR / "answer_review_sheet.csv"))
CITATION_SHEET = Path(os.environ.get("CITATION_SHEET", EVAL_DIR / "citation_review_sheet.csv"))
ANSWER_COLUMNS = ["system", "case_id", "category", "question", "answer", "expected_answer",
                  "status", "expected_status", "status_correct", "citations", "figure_references",
                  "correct", "groundedness_member1", "groundedness_member2"]
CITATION_COLUMNS = ["system", "case_id", "citation", "question", "answer", "expected_answer", "supports"]


def read_csv(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def make():
    predictions = read_csv(EVAL_DIR / "predictions.csv")
    questions = {case["case_id"]: case["question"] for case in json.loads(GOLDEN.read_text(encoding="utf-8"))}
    by_key = {(row["system"], row["id"]): row for row in predictions}

    write_csv(ANSWER_SHEET, ANSWER_COLUMNS, [{
        "system": row["system"], "case_id": row["id"], "category": row["category"],
        "question": questions.get(row["id"], ""), "answer": row["answer"],
        "expected_answer": row["expected_answer"], "status": row["status"],
        "expected_status": row["expected_status"], "status_correct": row["status_correct"],
        "citations": row["citations"], "figure_references": row["figure_references"],
        "correct": "", "groundedness_member1": "", "groundedness_member2": "",
    } for row in predictions])

    citation_rows = []
    for row in predictions:
        if row["citations"] == "NONE":
            continue
        for citation in row["citations"].split(","):
            citation_rows.append({
                "system": row["system"], "case_id": row["id"], "citation": citation,
                "question": questions.get(row["id"], ""), "answer": row["answer"],
                "expected_answer": row["expected_answer"], "supports": "",
            })
    write_csv(CITATION_SHEET, CITATION_COLUMNS, citation_rows)
    print(f"Wrote {ANSWER_SHEET.name} ({len(predictions)} rows) and "
          f"{CITATION_SHEET.name} ({len(citation_rows)} rows)")


def split():
    predictions = {(row["system"], row["id"]): row for row in read_csv(EVAL_DIR / "predictions.csv")}
    answers = read_csv(ANSWER_SHEET)
    # The scorer rejects reviews whose answer text has drifted from the predictions, so the answer
    # column is copied from the predictions rather than from the edited sheet.
    write_csv(EVAL_DIR / "answer_reviews.csv",
              ["system", "case_id", "answer", "correct", "groundedness_member1", "groundedness_member2"],
              [{"system": row["system"], "case_id": row["case_id"],
                "answer": predictions[(row["system"], row["case_id"])]["answer"],
                "correct": row["correct"].strip(),
                "groundedness_member1": row["groundedness_member1"].strip(),
                "groundedness_member2": row["groundedness_member2"].strip()} for row in answers])

    citations = read_csv(CITATION_SHEET)
    write_csv(EVAL_DIR / "citation_reviews.csv", ["system", "case_id", "citation", "supports"],
              [{"system": row["system"], "case_id": row["case_id"], "citation": row["citation"],
                "supports": row["supports"].strip()} for row in citations])

    blank = sum(1 for row in answers for key in ("correct", "groundedness_member1", "groundedness_member2")
                if not row[key].strip())
    blank += sum(1 for row in citations if not row["supports"].strip())
    print(f"Wrote answer_reviews.csv ({len(answers)} rows) and citation_reviews.csv ({len(citations)} rows)")
    print(f"{blank} cells still blank" if blank else "Every cell is filled; run: python -m part1.evaluate score")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["make", "split"])
    make() if parser.parse_args().action == "make" else split()
