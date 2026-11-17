"""The Kaggle notebook carries the code of src/part1 inline. These tests fail when it is out of date."""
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


def _code_cells(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_modules_cover_every_import_of_the_run():
    b = _builder()
    have = {m[:-3].replace("/", ".") for m in b.MODULES} | {"track_a"} | b.NOT_CARRIED
    for rel in b.MODULES:
        pkg = rel[:-3].split("/")[:-1]
        for node in ast.walk(ast.parse((SRC / rel).read_text(encoding="utf-8"))):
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
    files = {rel: (SRC / rel).read_text(encoding="utf-8") for rel in b.MODULES}
    expected = [b.stage_cell(mods, files) for _, _, mods in b.STAGES]
    found = [c for c in _code_cells(nb) if "# part1/" in c]
    assert found == expected, "rebuild the notebook: src/part1 changed"
    assert nb["metadata"]["p1_build"]["source_sha256"] == b.source_digest(files)
    assert nb["metadata"]["p1_build"]["layout"] == "inline"
    assert not any(c.lstrip().startswith("%%") for c in _code_cells(nb)), "the notebook writes no files"
    assert not any("import part1" in c or "from part1" in c for c in _code_cells(nb))


def test_notebook_code_cells_parse_and_names_do_not_clash():
    b = _builder()
    nb = b.build("0" * 40)              # build() fails when two blocks bind the same name differently
    for c in _code_cells(nb):
        ast.parse(c)
    first = _code_cells(nb)[0]
    assert first.startswith("# Cell 1 - run information (required)") and "SEED = 266" in first


def test_inline_edits_are_only_the_documented_ones():
    b = _builder()
    for rel in b.MODULES:
        text = b.inline(rel, (SRC / rel).read_text(encoding="utf-8"))
        assert "__file__" not in text
        assert not any(isinstance(n, ast.ImportFrom) and n.level for n in ast.walk(ast.parse(text)))
        assert "if __name__" not in text
        for old, new in b.RENAMES.get(rel, {}).items():
            assert new in text, f"{rel}: {old} was not renamed"
