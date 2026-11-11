"""Writes one blank sheet per rater, so the two judgements stay independent.

Agreement measured after the raters compare notes is not agreement, so each sheet is
separate, neither carries the other's column, and nothing is filled in here.

    python tools/make_rating_sheets.py "Rishitha Gogineni" "Dhruv Patel"

Each CSV holds the case, the request, the frozen rubric, and empty verdict and reason
columns. Always give a reason, including for a PASS: the reason is what makes a
disagreement resolvable.

Sheets go to build/ratings. Do not commit one filled sheet before the other is done.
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
