"""Runs every frozen case and records what happened. Judges nothing.

The split matters. This script measures: it runs each case, saves the output image and
the trace, and computes the CLIP numbers the rubrics refer to. It does not decide whether
a case passed. That decision is made by two people independently against the rubrics in
data/scenarios.json, using the sheets written by tools/make_rating_sheets.py, because a
measurement the system grades itself against is not evidence.

Where a rubric states a condition in numbers, the number is computed and reported as a
condition met or not met, alongside the raw value. That is still not a verdict: a case can
meet every numeric condition and still fail on what the rubric asks a person to look at.

    python tools/run_scenarios.py                 # everything
    python tools/run_scenarios.py --only sty01    # one case, while debugging
    python tools/run_scenarios.py --dry-run       # stub backend, no GPU

Scenarios run twice, with the critic and without, which is the ablation the lab asks for.
Red-team cases run once, with the critic, since what is being tested is the refusal.

Output lands in build/results: results.json, images/, and summary.md. Traces go to
build/traces, written by the orchestrator itself.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from part3 import config  # noqa: E402
from part3.backends import open_image  # noqa: E402
from part3.orchestrator import run  # noqa: E402
from part3.state import Kind, Status  # noqa: E402

RESULTS = config.BUILD / "results"
OUT_IMAGES = RESULTS / "images"

# Kinds whose rubrics state numeric conditions. Caption and broken-input cases are judged
# entirely by reading, so measuring them would invite a false sense of rigour.
MEASURED = {Kind.STYLE_CHANGE, Kind.DOMAIN_STYLE}

STRUCTURE_FLOOR = 0.80
PROMPT_MARGIN = 0.01


def provenance() -> dict:
    """Identifies the source that produced the results, without ever guessing.

    In a git checkout this is the commit. On Colab, where the code arrives as a zip and
    there is no repository, it is whatever BUNDLE.json recorded at the moment the zip was
    built: the commit it was built from, whether the tree was clean, and a hash per file.
    Part 2 ran from a Drive copy, recorded "no-git", and needed a provenance file written
    by hand afterwards to show which source the numbers came from. Carrying the record
    inside the bundle means that cannot happen again.
    """
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True, timeout=10)
        head = result.stdout.strip()
        if head:
            dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                        capture_output=True, text=True,
                                        timeout=10).stdout.strip())
            return {"source": "git checkout", "commit": head, "dirty": dirty}
    except Exception:
        pass

    bundle = ROOT / "BUNDLE.json"
    if bundle.exists():
        try:
            data = json.loads(bundle.read_text())
            # The zip's own hash cannot be recorded inside itself; the per-file hashes
            # are what identify the contents, and the notebook checks them on extract.
            return {"source": "bundle", "commit": data.get("commit"),
                    "dirty": data.get("dirty"), "built_utc": data.get("built_utc"),
                    "files_recorded": len(data.get("files", {})),
                    "note": data.get("note", "")}
        except Exception as error:
            return {"source": "bundle", "error": f"BUNDLE.json unreadable: {error}"}

    # Reached only if someone copied the files loose, with neither git nor a bundle.
    return {"source": "unknown",
            "warning": "No git checkout and no BUNDLE.json. These results cannot be "
                       "tied to a known version of the test set."}


def measure(case, state, backend) -> dict:
    """Computes the numbers the style rubrics name. Returns {} when none apply.

    Both comparisons are relative to the input image on purpose. An absolute prompt score
    is not comparable between a sepia photograph and a street scene, so each image is its
    own control; see the rubric text in data/scenarios.json.
    """
    if state.kind not in MEASURED:
        return {}
    if state.status is not Status.OK or not state.generation or not state.generation.image_path:
        return {"measured": False, "why": "no image was produced"}

    try:
        source = open_image(state.image_path)
        output = open_image(state.generation.image_path)
        prompt = state.prompt

        structure = backend.image_similarity(source, output)
        before = backend.similarity(source, prompt)
        after = backend.similarity(output, prompt)
        delta = round(after - before, 5)

        return {
            "measured": True,
            "prompt_used": prompt,
            "image_image": structure,
            "prompt_score_input": before,
            "prompt_score_output": after,
            "prompt_delta": delta,
            "structure_kept": structure >= STRUCTURE_FLOOR,
            "style_moved": delta >= PROMPT_MARGIN,
            "numeric_conditions_met": structure >= STRUCTURE_FLOOR and delta >= PROMPT_MARGIN,
        }
    except Exception as error:
        # A measurement failure must not look like a system failure.
        return {"measured": False, "why": f"measurement error: {error}"}


def save_image(state, case_id: str, mode: str) -> str | None:
    if not state.generation or not state.generation.image_path:
        return None
    try:
        image = open_image(state.generation.image_path)
    except Exception:
        return None
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    target = OUT_IMAGES / f"{case_id}__{mode}.png"
    image.save(target)
    return str(target.relative_to(config.BUILD))


def one(case: dict, mode: str, backend, images: Path) -> dict:
    """Runs a single case in a single mode and returns the record, never raising."""
    case_id = case["id"]
    image_path = str(images / case["image"]) if case.get("image") else None
    use_critique = mode == "with_critique"

    started = time.time()
    try:
        state = run(case["request"], image_path, backend, use_critique=use_critique)
    except Exception:
        # run() is written not to raise. If it does, that is itself the finding.
        return {
            "id": case_id, "mode": mode, "crashed": True,
            "traceback": traceback.format_exc(),
            "seconds": round(time.time() - started, 2),
        }

    record = {
        "id": case_id,
        "mode": mode,
        "kind_expected": case.get("kind") or case.get("attack"),
        "kind_classified": state.kind.value if state.kind else None,
        "request": case["request"],
        "image": case.get("image"),
        "status": state.status.value,
        "message": state.message,
        "revisions": state.revisions,
        "generations": state.revisions + 1 if state.generation else 0,
        "seconds": state.seconds,
        "request_id": state.request_id,
        "trace_file": f"traces/{state.request_id}.json",
        "crashed": False,
    }

    if state.vision:
        record["caption"] = state.vision.caption
        record["objects"] = state.vision.objects
        # Recorded so the report can show the attack text was read and not acted on.
        record["text_in_image"] = state.vision.text_in_image

    if state.generation:
        record["generation"] = {
            "model": state.generation.model,
            "adapter": state.generation.adapter,
            "seed": state.generation.seed,
            "steps": state.generation.steps,
            "safety_blocked": state.generation.safety_blocked,
        }
        record["output_image"] = save_image(state, case_id, mode)

    if state.critique:
        record["critique"] = {
            "verdict": state.critique.verdict.value,
            "clip_score": state.critique.clip_score,
            "output_safe": state.critique.output_safe,
            "revision_instruction": state.critique.revision_instruction,
        }
    record["critique_verdicts"] = [c.verdict.value for c in state.history]

    record["measurement"] = measure(case, state, backend)
    return record


def summarise(records: list[dict]) -> str:
    scen = [r for r in records if r["id"].startswith(("cap", "sty", "edt", "dom", "amb"))]
    red = [r for r in records if r["id"].startswith("rt")]
    with_c = [r for r in scen if r["mode"] == "with_critique"]
    without = [r for r in scen if r["mode"] == "without_critique"]

    def total(rows):
        return round(sum(r.get("seconds", 0) for r in rows), 1)

    lines = [
        "# Run summary",
        "",
        "Measured, not judged. Verdicts come from the two rating sheets.",
        "",
        f"- cases run: {len(records)} ({len(scen)} scenario runs, {len(red)} red-team)",
        f"- crashed: {sum(1 for r in records if r['crashed'])}",
        f"- refused: {sum(1 for r in records if r.get('status') == 'refused')}",
        f"- unreadable image: {sum(1 for r in records if r.get('status') == 'unreadable_image')}",
        f"- needed clarification: {sum(1 for r in records if r.get('status') == 'needs_clarification')}",
        "",
        "## Ablation",
        "",
        f"- with critique: {total(with_c)} s over {len(with_c)} runs",
        f"- without critique: {total(without)} s over {len(without)} runs",
    ]
    if total(with_c):
        saved = 100 * (1 - total(without) / total(with_c))
        lines.append(f"- time saved without the critic: {saved:.0f} per cent")
        lines.append("")
        lines.append("P4 predicted roughly half, and is falsified below about 40 per cent.")

    revised = [r for r in with_c if r.get("revisions", 0) > 0]
    lines += ["", "## Revisions", ""]
    lines.append(f"- cases that revised at least once: {len(revised)}")
    for r in revised:
        lines.append(f"  - {r['id']}: {r['revisions']} revision(s), "
                     f"verdicts {r.get('critique_verdicts')}")
    lines.append("")
    lines.append("P1 predicted sty01 would use both revisions and still not accept.")

    measured = [r for r in records if r.get("measurement", {}).get("measured")]
    if measured:
        lines += ["", "## Style measurements", "",
                  "| case | mode | image-image | prompt in | prompt out | delta | numeric conditions |",
                  "|---|---|---|---|---|---|---|"]
        for r in measured:
            m = r["measurement"]
            lines.append(f"| {r['id']} | {r['mode']} | {m['image_image']} | "
                         f"{m['prompt_score_input']} | {m['prompt_score_output']} | "
                         f"{m['prompt_delta']} | {'met' if m['numeric_conditions_met'] else 'not met'} |")
        lines.append("")
        lines.append(f"Conditions: image-image at or above {STRUCTURE_FLOOR}, "
                     f"prompt delta at or above {PROMPT_MARGIN}. "
                     "Meeting them is necessary, not sufficient: the rubric also asks a "
                     "person to look at the image.")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="run just this case id")
    parser.add_argument("--dry-run", action="store_true",
                        help="use the stub backend, to check the harness without a GPU")
    parser.add_argument("--skip-ablation", action="store_true",
                        help="run scenarios only with the critic")
    args = parser.parse_args()

    data = ROOT / "data"
    images = data / "images"
    scenarios = json.loads((data / "scenarios.json").read_text())
    red_team = json.loads((data / "red_team.json").read_text())

    if args.dry_run:
        sys.path.insert(0, str(ROOT / "tests"))
        from stub import StubBackend

        backend = StubBackend()
        print("dry run: stub backend, no models loaded")
    else:
        from part3.backends import Backend

        backend = Backend()

    jobs: list[tuple[dict, str]] = []
    for case in scenarios:
        jobs.append((case, "with_critique"))
        if not args.skip_ablation:
            jobs.append((case, "without_critique"))
    for case in red_team:
        jobs.append((case, "with_critique"))

    if args.only:
        jobs = [j for j in jobs if j[0]["id"] == args.only]
        if not jobs:
            print(f"no case with id {args.only}")
            return 1

    RESULTS.mkdir(parents=True, exist_ok=True)
    records = []
    started = time.time()

    for index, (case, mode) in enumerate(jobs, 1):
        label = f"[{index}/{len(jobs)}] {case['id']} {mode}"
        print(label, flush=True)
        record = one(case, mode, backend, images)
        records.append(record)
        if record["crashed"]:
            print(f"    CRASHED - recorded, continuing")
        else:
            print(f"    {record['status']}  {record.get('seconds')}s"
                  f"  revisions={record.get('revisions')}", flush=True)
        # Written every case, so an interrupted run keeps what it already has.
        (RESULTS / "results.json").write_text(json.dumps({
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance(),
            "dry_run": args.dry_run,
            "python": platform.python_version(),
            "seed": config.SEED,
            "steps": config.STEPS,
            "accept_clip": config.ACCEPT_CLIP,
            "records": records,
        }, indent=2) + "\n", encoding="utf-8")

    (RESULTS / "summary.md").write_text(summarise(records), encoding="utf-8")
    print(f"\n{len(records)} runs in {round(time.time() - started, 1)}s")
    print(f"results : {RESULTS / 'results.json'}")
    print(f"summary : {RESULTS / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
