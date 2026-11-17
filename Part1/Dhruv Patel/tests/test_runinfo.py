import csv
import json

from part1.runinfo import COLUMNS, rows_digest, verify, write_manifest


def _write(path, rows, newline="\n"):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator=newline)
        w.writeheader()
        w.writerows(rows)


def _rows(tag):
    return [{"id": str(i), "conversation_id": "c" + str(i), "question_id": "q" + str(i), "answer": f"{tag} answer {i}, with a comma",
             "figure_references": "NONE", "citations": "NONE", "status": "answered"} for i in range(3)]


def test_manifest_matches_only_the_rows_one_run_wrote(tmp_path):
    q = tmp_path / "Questions.csv"
    q.write_text("id,question\n0,x\n", encoding="utf-8")
    a, b = tmp_path / "run_a.csv", tmp_path / "run_b.csv"
    _write(a, _rows("first"), "\r\n")
    _write(b, _rows("second"), "\r\n")
    ma = write_manifest(a, q, "hybrid_rerank")
    write_manifest(b, q, "hybrid_rerank")
    assert ma["rows"] == 3 and json.loads((tmp_path / "run_a.run.json").read_text())["rows_sha256"] == rows_digest(a)

    renamed = tmp_path / "f.csv"                       # same rows, other name and other line endings
    _write(renamed, _rows("first"), "\n")
    assert verify(renamed)["csv_name"] == "run_a.csv"

    spliced = tmp_path / "spliced.csv"                 # answers of one run with the citations of another
    rows = _rows("first")
    rows[1]["answer"] = _rows("second")[1]["answer"]
    _write(spliced, rows)
    assert verify(spliced) is None

    edited = tmp_path / "edited.csv"
    rows = _rows("first")
    rows[0]["citations"] = "DOC1:p1"
    _write(edited, rows)
    assert verify(edited) is None
