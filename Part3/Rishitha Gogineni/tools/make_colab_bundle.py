"""Packs everything the Colab run needs into one zip, with its provenance inside it.

    python tools/make_colab_bundle.py

The zip carries BUNDLE.json: the commit it was built from, whether the working tree was
clean at that moment, and a SHA-256 for every file packed. tools/run_scenarios.py reads
it when there is no git repository, so results produced on Colab still name the source
that produced them.

This is the Part 2 lesson. Those notebooks ran from a Drive copy, recorded the commit as
"no-git", and the provenance had to be reconstructed afterwards by hashing files and
diffing them against the repository. Recording it at build time instead costs nothing and
cannot be forgotten.

A dirty tree is packed and recorded as dirty rather than refused. Refusing would invite
committing hastily just to make the script run, and an honest "built from 959c2c3 with
local modifications" is worth more than a tidy hash that is not the whole truth.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "part3_colab.zip"

# Packed because the run needs it. Anything not listed here is not needed on Colab:
# the virtual environment, the build output, the Commons originals and the notebooks all
# stay behind.
INCLUDE_DIRS = ["src", "tools"]
INCLUDE_FILES = [
    "requirements.txt",
    "README.md",
    "ARCHITECTURE.md",
    "data/scenarios.json",
    "data/red_team.json",
    "data/PREDICTIONS.md",
    "data/images/MANIFEST.md",
    # The stub lets --dry-run check the harness on Colab before the real models load,
    # which is two minutes well spent before a two hour run.
    "tests/stub.py",
    "notebooks/p3_run.ipynb",
]
INCLUDE_GLOBS = ["data/images/*.png"]

SKIP_PARTS = {"__pycache__", ".pytest_cache", ".venv", "_originals"}


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, timeout=15).stdout.strip()
    except Exception:
        return ""


def collect() -> list[Path]:
    found: list[Path] = []
    for name in INCLUDE_DIRS:
        for path in sorted((ROOT / name).rglob("*")):
            if path.is_file() and not SKIP_PARTS & set(path.parts):
                found.append(path)
    for name in INCLUDE_FILES:
        path = ROOT / name
        if path.is_file():
            found.append(path)
        else:
            print(f"  note: {name} not found, skipped")
    for pattern in INCLUDE_GLOBS:
        found.extend(sorted(p for p in ROOT.glob(pattern) if p.is_file()))
    # Deduplicate while keeping order.
    seen, unique = set(), []
    for path in found:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def main() -> int:
    files = collect()
    if not files:
        print("nothing to pack")
        return 1

    head = git("rev-parse", "--short", "HEAD") or None

    # Scoped to this folder on purpose. A repository-wide check reports files that are
    # untracked by intention elsewhere in the repo, which says nothing about whether the
    # code being packed matches its commit, and would mark every bundle dirty forever.
    changes = [line for line in git("status", "--porcelain", "--", str(ROOT)).splitlines()
               if line.strip()]
    dirty = bool(changes)

    hashes = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = {
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "commit": head,
        "dirty": dirty,
        "note": ("Built from a working tree with uncommitted changes, so the commit "
                 "names the last commit and not exactly what is in this zip. The file "
                 "hashes below identify the actual contents."
                 if dirty else
                 "Built from a clean working tree, so the commit identifies these files "
                 "exactly."),
        "files": hashes,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, Path("part3") / path.relative_to(ROOT))
        archive.writestr("part3/BUNDLE.json", json.dumps(manifest, indent=2) + "\n")

    size = OUT.stat().st_size
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()

    print(f"  {OUT}")
    print(f"  {len(files)} files, {size / 1048576:.1f} MB")
    print(f"  sha256 {digest[:16]}")
    print(f"  commit {head}{' (dirty)' if dirty else ' (clean)'}")
    if dirty:
        print("\n  This folder has uncommitted changes, so the commit above names the last"
              "\n  commit rather than exactly what is in the zip. Recorded as dirty, and the"
              "\n  file hashes identify the real contents. Committing first would let the"
              "\n  commit hash alone identify what ran:")
        for line in changes[:10]:
            print(f"    {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
