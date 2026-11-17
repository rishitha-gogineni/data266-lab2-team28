"""The NVIDIA-blog multimodal RAG pipeline as a separate variant ("nvidia_blog"), for comparison.

Index      text chunks as they are; each chart as the summary of its DePlot table (table kept as metadata);
           other images as an MLLM caption. One dense vector store, no BM25, no reranker, no label lookup.
Question   embed -> top 5 chunks -> chart chunk: its stored linearized table becomes context;
           other image chunk: the MLLM answers the question from the image (VQA); text chunk: used as is
           -> one LLM call writes the answer.
The lab's output contract (status, citations, figure references, per-conversation memory) is not part of the
post, so the shared answer writer and output formatter are reused. No fact registry, calculator, query
rewriting or verification loop runs in this variant.
"""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

from langgraph.graph import END, START, StateGraph

from .chart_tables import ground_all
from .contracts import DATA_DIR, WORK_DIR
from .graph import INSPECT, AnswerGraph, TurnState
from .guard import configure_llamaindex_offline
from .ingest import ingest, load_registry
from .track_a.retriever import TrackARetriever

TOP_K = 5


class BlogRetriever(TrackARetriever):
    chroma_dir = "chroma_nvidia_blog"

    def __init__(self, work_dir: Optional[Path] = None, top_k: int = TOP_K):
        super().__init__("dense", candidates=max(top_k, 5), work_dir=work_dir)
        self.name = "nvidia_blog"
        self.top_k = top_k

    def build(self, data_dir: Path = DATA_DIR, work_dir: Optional[Path] = None) -> None:
        from llama_index.core.schema import TextNode

        configure_llamaindex_offline()
        if work_dir:
            self.work_dir = Path(work_dir)
        if not (self.work_dir / "registry.jsonl").exists():
            ingest(Path(data_dir), self.work_dir)
        ground = ground_all(self.work_dir)
        items = []
        for e in load_registry(self.work_dir):
            if e.trust_level.lower() == "low":
                continue
            if e.kind == "figure":
                g = ground.get(e.evidence_id) or {}
                what = "Summary of the chart data" if g.get("kind") == "chart" else "Image description"
                e = replace(e, text=f"{e.label}: {e.caption or ''}\n{what}: {g.get('summary', '')}",
                            extra={**(e.extra or {}), "grounding": g})
            items.append(e)
        self._items = {e.evidence_id: e for e in items}
        self._by_label = {}
        for e in items:
            if e.label:
                self._by_label.setdefault(e.label, []).append(e)
        nodes = []
        for e in items:
            meta = {"doc_id": e.doc_id, "page": e.page, "figure_id": e.label or "", "trust_level": e.trust_level, "kind": e.kind}
            n = TextNode(text=e.text, id_=e.evidence_id, metadata=meta)
            n.excluded_embed_metadata_keys = list(meta)
            n.excluded_llm_metadata_keys = list(meta)
            nodes.append(n)
        self._build_dense(nodes)

    def retrieve(self, query: str, k: int = TOP_K, rerank: bool = False):
        return [replace(self._items[i], score=float(s), source="dense") for i, s in self._dense(query)[:self.top_k]]


class BlogGraph(AnswerGraph):
    def _build(self):
        g = StateGraph(TurnState)
        g.add_node("classify", self.classify)
        g.add_node("retrieve", self.retrieve_top5)
        g.add_node("ground", self.ground)
        g.add_node("write", self.write)
        g.add_edge(START, "classify")
        g.add_edge("classify", "retrieve")
        g.add_edge("retrieve", "ground")
        g.add_edge("ground", "write")
        g.add_edge("write", END)
        return g.compile()

    def retrieve_top5(self, s: TurnState) -> dict:
        t0 = time.time()
        ev = [e for e in self.retriever.retrieve(s["query"], k=TOP_K) if e.trust_level.lower() != "low"]
        return {"evidence": ev, "notes": [], "flags": [], "calcs": [], "needs": {}, "problems": [],
                "timings": {"retrieve": time.time() - t0}}

    def ground(self, s: TurnState) -> dict:
        t0 = time.time()
        readings = {}
        work = getattr(self.retriever, "work_dir", WORK_DIR)
        for e in s["evidence"]:
            if e.kind != "figure":
                continue
            g = (e.extra or {}).get("grounding") or {}
            if g.get("kind") == "chart" and g.get("table"):
                readings[e.label] = "data table extracted from this chart by DePlot:\n" + g["table"][:1800]
            elif e.image_path:
                prompt = INSPECT.format(question=s["query"], label=e.label, caption=e.caption or "", doc=e.doc_id)
                readings[e.label] = self.vlm.generate(prompt, images=[str(Path(work) / e.image_path)], max_new_tokens=110)
        tm = dict(s.get("timings", {}))
        tm["ground"] = time.time() - t0
        return {"readings": readings, "timings": tm}
