import json
import os
import time
from pathlib import Path

import pandas as pd

from .answer import Answerer
from .conversation import ConversationStore
from .ingest import DATA


COLUMNS = ["id", "conversation_id", "question_id", "answer", "figure_references", "citations", "status"]


def answer_questions(questions, answerer):
    questions = questions.reset_index(drop=True).copy()
    required = {"id", "conversation_id", "turn", "question_id", "question"}
    if not required.issubset(questions.columns):
        raise ValueError(f"Missing question columns: {sorted(required - set(questions.columns))}")
    if questions["id"].duplicated().any():
        raise ValueError("Question IDs must be unique")
    store = ConversationStore(answerer)
    rows = [None] * len(questions)
    timings = [None] * len(questions)
    for conversation_id, turns in questions.groupby("conversation_id", sort=False):
        chat = store.get(conversation_id)
        ordered = turns.sort_values("turn", key=lambda values: values.astype(int))
        for position, question in ordered.iterrows():
            started = time.perf_counter()
            try:
                result = chat.answer(question["question"])
            except Exception as error:
                print(f"Question {question['id']} failed: {type(error).__name__}: {error}", flush=True)
                result = {
                    "answer": "I could not verify an answer from the documents.",
                    "status": "not_found",
                    "citations": [],
                    "figure_references": [],
                }
            elapsed = time.perf_counter() - started
            done = sum(row is not None for row in rows) + 1
            print(f"[{done}/{len(questions)}] id {question['id']} {result['status']} {elapsed:.1f}s", flush=True)
            rows[position] = {
                "id": question["id"],
                "conversation_id": conversation_id,
                "question_id": question["question_id"],
                "answer": " ".join(result["answer"].split()),
                "figure_references": ",".join(result["figure_references"]) or "NONE",
                "citations": ",".join(result["citations"]) or "NONE",
                "status": result["status"],
            }
            timings[position] = {"id": question["id"], "seconds": elapsed}
        # User-supplied values are forgotten once their conversation ends.
        store.clear(conversation_id)
    return pd.DataFrame(rows, columns=COLUMNS), timings


def run(questions_path=None, output_path=None, answerer=None):
    questions_path = Path(questions_path or os.environ.get("QUESTIONS_PATH", DATA / "Questions.csv"))
    output_path = Path(output_path or os.environ.get("OUTPUT_PATH", "submission.csv"))
    questions = pd.read_csv(questions_path, dtype=str, keep_default_na=False)
    submission, timings = answer_questions(questions, answerer or Answerer())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    output_path.with_suffix(".timings.json").write_text(
        json.dumps(timings, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(submission)} answers to {output_path}")
    return submission


if __name__ == "__main__":
    run()
