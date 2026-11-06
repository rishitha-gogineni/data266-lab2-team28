import argparse
import json
from functools import lru_cache

import pandas as pd

from .answer import Answerer
from .index import BUILD, read_jsonl
from .ingest import DATA
from .run_questions import answer_questions
from .vision import VisionModel


EVAL_DIR = BUILD / "evaluation"


def golden_cases():
    cases = json.loads((DATA / "golden_set.json").read_text(encoding="utf-8"))
    if len(cases) != 25 or len({case["case_id"] for case in cases}) != 25:
        raise ValueError("The golden set must have 25 unique cases")
    return cases


def question_frame(cases):
    return pd.DataFrame([{
        "id": case["case_id"],
        "conversation_id": case["conversation_id"],
        "turn": str(case["turn"]),
        "question_id": case["case_id"],
        "question": case["question"],
    } for case in cases])


@lru_cache(maxsize=1)
def asset_pages():
    path = BUILD / "assets.jsonl"
    if not path.exists():
        return {}
    return {
        f"{item['doc_id']}:{item['figure_id']}": f"{item['doc_id']}:p{item['page']}"
        for item in read_jsonl(path)
    }


def source_hit(items, citations):
    if not citations:
        return None
    available = set()
    for item in items[:5]:
        doc_id, rest = item.split(":", 1)
        available.add(f"{doc_id}:{rest.split(':chunk')[0]}")
        if item in asset_pages():
            available.add(asset_pages()[item])
    expected = set(citations)
    expected.update(asset_pages()[citation] for citation in citations if citation in asset_pages())
    return bool(available & expected)


def run_evaluation():
    cases = golden_cases()
    questions = question_frame(cases)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    model = VisionModel()
    all_predictions = []
    # baseline is dense only with no table checks, final is hybrid, final_rerank adds the cross-encoder.
    systems = [("baseline", {"dense_only": True}), ("final", {"rerank": False}), ("final_rerank", {"rerank": True})]
    for name, options in systems:
        answerer = Answerer(model=model, **options)
        submission, timings = answer_questions(questions, answerer)
        retrieval_by_question = {item["question"]: item["items"] for item in answerer.retrieval_log}
        for position, case in enumerate(cases):
            row = submission.iloc[position].to_dict()
            item_ids = retrieval_by_question.get(case["question"], [])
            row.update({
                "system": name,
                "category": case["category"],
                "expected_answer": case["expected_answer"],
                "expected_status": case["status"],
                "status_correct": row["status"] == case["status"],
                "retrieval_hit5": source_hit(item_ids, case["citations"]),
                "retrieved_items": json.dumps(item_ids),
                "seconds": timings[position]["seconds"],
            })
            all_predictions.append(row)
    predictions = pd.DataFrame(all_predictions)
    predictions.to_csv(EVAL_DIR / "predictions.csv", index=False)
    answers_path = EVAL_DIR / "answer_reviews.csv"
    citations_path = EVAL_DIR / "citation_reviews.csv"
    if not answers_path.exists():
        pd.DataFrame([{
            "system": row["system"],
            "case_id": row["id"],
            "answer": row["answer"],
            "correct": "",
            "groundedness_member1": "",
            "groundedness_member2": "",
        } for row in all_predictions]).to_csv(answers_path, index=False)
    if not citations_path.exists():
        citation_rows = []
        for row in all_predictions:
            if row["citations"] == "NONE":
                continue
            for citation in row["citations"].split(","):
                citation_rows.append({
                    "system": row["system"], "case_id": row["id"],
                    "citation": citation, "supports": "",
                })
        pd.DataFrame(citation_rows, columns=["system", "case_id", "citation", "supports"]).to_csv(
            citations_path, index=False
        )
    print(f"Saved predictions and review templates in {EVAL_DIR}")


def _number(series, minimum, maximum, field):
    if series.eq("").any():
        raise ValueError(f"Fill every {field} cell before scoring")
    values = pd.to_numeric(series, errors="raise")
    if not values.between(minimum, maximum).all():
        raise ValueError(f"{field} must be between {minimum} and {maximum}")
    if maximum == 1 and not values.isin([0, 1]).all():
        raise ValueError(f"{field} must be 0 or 1")
    return values


def score_evaluation():
    predictions = pd.read_csv(EVAL_DIR / "predictions.csv", dtype=str, keep_default_na=False)
    answers = pd.read_csv(EVAL_DIR / "answer_reviews.csv", dtype=str, keep_default_na=False)
    citations = pd.read_csv(EVAL_DIR / "citation_reviews.csv", dtype=str, keep_default_na=False)
    answers["correct"] = _number(answers["correct"], 0, 1, "correct")
    answers["groundedness_member1"] = _number(answers["groundedness_member1"], 1, 5, "groundedness_member1")
    answers["groundedness_member2"] = _number(answers["groundedness_member2"], 1, 5, "groundedness_member2")
    citations["supports"] = _number(citations["supports"], 0, 1, "supports")
    expected_keys = set(zip(predictions["system"], predictions["id"]))
    review_keys = set(zip(answers["system"], answers["case_id"]))
    if expected_keys != review_keys or len(answers) != len(predictions):
        raise ValueError("Answer review rows do not match predictions")
    expected_answers = {(row.system, row.id): row.answer for row in predictions.itertuples()}
    if any(expected_answers[(row.system, row.case_id)] != row.answer for row in answers.itertuples()):
        raise ValueError("Answer reviews contain stale predictions")
    expected_citations = set()
    for row in predictions.itertuples():
        if row.citations != "NONE":
            expected_citations.update((row.system, row.id, value) for value in row.citations.split(","))
    reviewed_citations = set(zip(citations["system"], citations["case_id"], citations["citation"]))
    if expected_citations != reviewed_citations or len(citations) != len(expected_citations):
        raise ValueError("Citation review rows do not match predictions")
    result_rows = []
    for system, group in predictions.groupby("system", sort=False):
        reviewed = answers[answers["system"] == system]
        citation_review = citations[citations["system"] == system]
        valid_hits = group[group["retrieval_hit5"] != ""]
        result_rows.append({
            "system": system,
            "answer_correct_out_of_25": int(reviewed["correct"].sum()),
            "retrieval_recall_at5": (valid_hits["retrieval_hit5"] == "True").mean(),
            "citation_accuracy": citation_review["supports"].mean(),
            "groundedness_average": pd.concat([
                reviewed["groundedness_member1"], reviewed["groundedness_member2"]
            ]).mean(),
            "member_agreement_within_one": (
                (reviewed["groundedness_member1"] - reviewed["groundedness_member2"]).abs() <= 1
            ).mean(),
            "median_seconds_per_question": pd.to_numeric(group["seconds"]).median(),
        })
    results = pd.DataFrame(result_rows)
    results.to_csv(EVAL_DIR / "results_table.csv", index=False)
    print(results.to_string(index=False))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "score"])
    args = parser.parse_args()
    run_evaluation() if args.action == "run" else score_evaluation()
