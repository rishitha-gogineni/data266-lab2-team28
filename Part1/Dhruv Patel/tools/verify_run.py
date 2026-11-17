"""Check that a submission CSV is exactly what one recorded pipeline run wrote.

  python tools/verify_run.py <submission.csv> [folder with *.run.json ...]

Exit code 0 and the run's commit when a manifest matches; exit code 1 when the rows match no recorded run
(the file was edited, or assembled from more than one run). Line endings and the file name do not matter.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from part1.runinfo import rows_digest, verify  # noqa: E402


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    hit = verify(argv[0], argv[1:] or None)
    if hit is None:
        print(json.dumps({"file": argv[0], "single_run": False, "rows_sha256": rows_digest(argv[0]),
                          "reason": "no run manifest has these rows; do not submit this file"}))
        return 1
    print(json.dumps({"file": argv[0], "single_run": True, "commit": hit["commit"],
                      "uncommitted_source_changes": hit["uncommitted_source_changes"], "models": hit["models"],
                      "vlm_quantization": hit["vlm_quantization"], "switches": hit.get("switches"), "finished_utc": hit["finished_utc"], "manifest": hit["manifest"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
