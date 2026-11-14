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
