"""Fail closed if any library tries to reach a hosted model API.

Only open-weight models run locally. LlamaIndex and LangChain fall back to
OpenAI defaults when no model is configured; we point those clients at an
address that refuses connections and clear any key, so an accidental default
raises instead of sending data anywhere.
"""
from __future__ import annotations

import os

BLOCKED_URL = "http://127.0.0.1:9/hosted-model-apis-are-disabled"
_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY",
         "COHERE_API_KEY", "MISTRAL_API_KEY", "GROQ_API_KEY", "TOGETHER_API_KEY")


def keep_gpu_for_torch() -> None:
    """Only PyTorch may hold GPU memory in this process.

    The BM25 library uses JAX for top-k selection when JAX is installed (it is on Kaggle). JAX then reserves most
    of the free GPU memory on its first call, and the models no longer fit. JAX is kept on the CPU; BM25 over a
    few hundred passages does not need a GPU. The settings only take effect before JAX or TensorFlow is imported,
    so this runs when the package is first imported.
    """
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")


keep_gpu_for_torch()


def block_hosted_apis() -> None:
    for k in _KEYS:
        os.environ.pop(k, None)
    for k in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "ANTHROPIC_BASE_URL"):
        os.environ[k] = BLOCKED_URL
    os.environ.setdefault("LANGSMITH_TRACING", "false")
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # chromadb
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def configure_llamaindex_offline() -> None:
    """No LLM in LlamaIndex: retrieval only. Embeddings are set explicitly by the retriever."""
    block_hosted_apis()
    from llama_index.core import Settings

    Settings.llm = None  # MockLLM; LlamaIndex never generates text in this project
