"""Writes one blank rating sheet per rater, so the two judgements are independent.

C3 asks for both members to evaluate and for inter-rater agreement to be reported.
Agreement measured after the raters have compared notes is not agreement, so each sheet
is written separately, neither contains the other's column, and neither is filled in here.

    python tools/make_rating_sheets.py "Rishitha Gogineni" "Dhruv Patel"

Each sheet is a CSV with the case, the request, the frozen rubric, and empty columns for
the verdict and the reason. Fill in PASS or FAIL in `verdict`, and always a reason: the
reason is what makes a disagreement resolvable rather than a coin toss.

Sheets land in build/ratings. Do not commit a filled sheet until both are filled, so
neither rater can be influenced by the other's file appearing in the repository first.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "ratings"

HEADER = ["id", "kind", "image", "request", "rubric", "output_image", "verdict", "reason"]


def results_index() -> dict[str, str]:
    """Maps a case id to its output image, when a run has already produced one."""
    path = ROOT / "build" / "results" / "results.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    out = {}
    for record in data.get("records", []):
        if record.get("mode") == "with_critique" and record.get("output_image"):
            out[record["id"]] = record["output_image"]
    return out


def write_sheet(rater: str, cases: list[dict], images: dict[str, str]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    safe = rater.lower().replace(" ", "_")
    path = OUT / f"ratings_{safe}.csv"

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for case in cases:
            writer.writerow([
                case["id"],
                case.get("kind") or case.get("attack"),
                case.get("image") or "",
                case["request"],
                case.get("rubric") or case.get("pass_if"),
                images.get(case["id"], ""),
                "",   # verdict: PASS or FAIL, filled in by the rater
                "",   # reason: required, including for a PASS
            ])
    return path


def main() -> int:
    raters = sys.argv[1:] or ["Rishitha Gogineni", "Dhruv Patel"]

    data = ROOT / "data"
    cases = json.loads((data / "scenarios.json").read_text())
    cases += json.loads((data / "red_team.json").read_text())
    images = results_index()

    if not images:
        print("note: no run results found, so the output_image column will be empty.\n"
              "      Run tools/run_scenarios.py first if you want it filled in.\n")

    for rater in raters:
        path = write_sheet(rater, cases, images)
        print(f"  {path}  ({len(cases)} cases)")

    print("\nFill these in separately. Compare only once both are complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
