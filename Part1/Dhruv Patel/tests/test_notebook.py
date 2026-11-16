"""The Kaggle notebook carries a copy of src/part1. These tests fail when the copy is out of date."""
import ast
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "p1_rag.ipynb"
SRC = ROOT / "src" / "part1"


def _builder():
    spec = importlib.util.spec_from_file_location("build_notebook", ROOT / "tools" / "build_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _embedded(nb) -> dict:
    out = {}
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and src.startswith("%%writefile p1_src/part1/"):
            head, body = src.split("\n", 1)
            out[head.split("p1_src/part1/")[1].strip()] = body
    return out


def test_modules_cover_every_import_of_the_run():
    b = _builder()
    have = {m[:-3].replace("/", ".") for m in b.MODULES} | {"track_a"}
    for rel in b.MODULES:
        pkg = rel[:-3].split("/")[:-1]
        for node in ast.parse((SRC / rel).read_text(encoding="utf-8")).body:      # module-level imports only
            if isinstance(node, ast.ImportFrom) and node.level:
                base = pkg[:len(pkg) - (node.level - 1)]
                names = [node.module] if node.module else [a.name for a in node.names]
                for n in names:
                    target = ".".join(base + [n])
                    assert target in have, f"{rel} imports {target}, which the notebook does not carry"

def test_notebook_matches_the_source():
    if not NOTEBOOK.exists():
        pytest.skip("notebook not built yet")
    b = _builder()
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    emb = _embedded(nb)
    assert list(emb) == b.MODULES
    for rel, body in emb.items():
        assert body.strip() == (SRC / rel).read_text(encoding="utf-8").replace("\r\n", "\n").strip(), f"rebuild the notebook: {rel} changed"
    files = {rel: (SRC / rel).read_text(encoding="utf-8") for rel in b.MODULES}
    assert nb["metadata"]["p1_build"]["source_sha256"] == b.source_digest(files)
    assert b.source_digest(files) in "".join(nb["cells"][2]["source"])


def test_notebook_code_cells_parse():
    b = _builder()
    nb = b.build("0" * 40)
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and not src.startswith("%%writefile"):
            ast.parse(src)
    first = "".join(nb["cells"][2]["source"])
    assert first.startswith("# Cell 1 - run information (required)") and "SEED = 266" in first
