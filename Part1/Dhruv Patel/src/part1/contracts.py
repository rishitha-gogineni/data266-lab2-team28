"""Shared contract for Part 1 (Dhruv Patel).

Two retrieval tracks are compared: Track A (LlamaIndex dense + BM25) and
Track B (RAG-Anything + LightRAG + BM25). Only retrieval differs. Everything
downstream (answer graph, conversation memory, checks, evaluation) consumes
the Evidence objects defined here, so a track can be swapped by name.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Protocol, runtime_checkable

SEED = 266

# Open-weight models (Apache-2.0). Same IDs for both tracks so the comparison is fair.
EMBED_MODEL = os.environ.get("P1_EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
RERANK_MODEL = os.environ.get("P1_RERANK_MODEL", "Qwen/Qwen3-Reranker-0.6B")
VLM_MODEL = os.environ.get("P1_VLM_MODEL", "Qwen/Qwen3-VL-4B-Instruct")

# PDFs, kb_manifest.json and Questions.csv live here (never committed).
DATA_DIR = Path(os.environ.get("P1_DATA_DIR", "data"))
# Indexes, crops and caches are written here (never committed).
WORK_DIR = Path(os.environ.get("P1_WORK_DIR", "part1_runtime"))

Kind = Literal["text", "table", "figure"]
STATUSES = ("answered", "not_found", "conflict", "false_premise", "session_override")


@dataclass(frozen=True)
class Evidence:
    """One retrievable piece of a document, with everything a citation needs."""

    evidence_id: str                  # stable id, e.g. "DOC2:p4:c3" or "DOC2:Figure A-3"
    doc_id: str                       # "DOC1" | "DOC2" | "DOC3", from kb_manifest.json
    page: int                         # 1-based PDF page
    kind: Kind
    text: str                         # chunk text, table text, or caption + description of a figure
    trust_level: str                  # from kb_manifest.json
    label: Optional[str] = None       # exact printed label: "Figure B-5 (corrected)", "Table 1-2"
    caption: Optional[str] = None
    image_path: Optional[str] = None  # crop of the figure or table, relative to WORK_DIR
    score: float = 0.0
    source: str = ""                  # "dense" | "bm25" | "graph" | "label" | "rerank"
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def citation(self) -> str:
        """Citation in the submission format: DOC1:Table 1-2 or DOC2:p4."""
        return f"{self.doc_id}:{self.label}" if self.label else f"{self.doc_id}:p{self.page}"


@runtime_checkable
class Retriever(Protocol):
    """What every track implements.

    retrieve() must never return low-trust evidence (DOC3 Appendix C): that
    content is quarantined at ingestion and is not factual evidence.
    """

    name: str

    def build(self, data_dir: Path, work_dir: Path) -> None:
        """Parse the PDFs and build every index this track needs."""

    def retrieve(self, query: str, k: int = 8) -> list[Evidence]:
        """Ranked evidence for a query, best first."""

    def get_by_label(self, label: str) -> list[Evidence]:
        """Exact lookup of a numbered figure or table by its printed label."""
