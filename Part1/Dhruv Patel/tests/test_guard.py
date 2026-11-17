import os


def test_other_array_libraries_stay_off_the_gpu(monkeypatch):
    from part1 import guard

    for name in ("JAX_PLATFORMS", "XLA_PYTHON_CLIENT_PREALLOCATE", "TF_FORCE_GPU_ALLOW_GROWTH"):
        monkeypatch.delenv(name, raising=False)
    guard.keep_gpu_for_torch()
    assert os.environ["JAX_PLATFORMS"] == "cpu"
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"

    monkeypatch.setenv("JAX_PLATFORMS", "cuda")          # an explicit setting is respected
    guard.keep_gpu_for_torch()
    assert os.environ["JAX_PLATFORMS"] == "cuda"
