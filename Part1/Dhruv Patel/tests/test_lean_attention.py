import pytest


def test_lean_attention_switch(monkeypatch):
    sdpa = pytest.importorskip("transformers.integrations.sdpa_attention")
    if not hasattr(sdpa, "use_gqa_in_sdpa"):
        pytest.skip("this transformers version has no grouped-query switch")
    from part1 import models

    original = sdpa.use_gqa_in_sdpa
    try:
        monkeypatch.setenv("P1_LEAN_ATTENTION", "0")
        assert models.lean_attention() is False and sdpa.use_gqa_in_sdpa is original
        monkeypatch.setenv("P1_LEAN_ATTENTION", "1")
        assert models.lean_attention() is True
        assert sdpa.use_gqa_in_sdpa(None, None, None) is False      # keys and values are repeated explicitly instead
    finally:
        sdpa.use_gqa_in_sdpa = original
