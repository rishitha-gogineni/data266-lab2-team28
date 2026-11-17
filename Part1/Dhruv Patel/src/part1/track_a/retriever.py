"""Track A retriever built on LlamaIndex.

Modes
  dense          LlamaIndex VectorStoreIndex over ChromaDB with Qwen3-Embedding (the required baseline)
  hybrid         dense + LlamaIndex BM25Retriever, reciprocal-rank fusion, exact label lookup
  hybrid_rerank  hybrid, then Qwen3-Reranker over the fused candidates
Only trusted evidence is indexed: the registry excludes DOC3 Appendix C (quarantine.jsonl).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Optional

from ..contracts import DATA_DIR, WORK_DIR, Evidence
from ..describe import with_descriptions
from ..guard import configure_llamaindex_offline
from ..ingest import ingest, load_registry
from ..labels import base_label, labels_in

MODES = ("dense", "hybrid", "hybrid_rerank")
RERANK_CANDIDATES = int(os.environ.get("P1_RERANK_CANDIDATES", "16"))
CONTEXT_PREFIX = os.environ.get("P1_CONTEXT_PREFIX", "1") == "1"
STRUCTURE_CHILDREN = os.environ.get("P1_STRUCTURE_CHILDREN", "1") == "1"
DOC_TITLES = {"DOC1": "Blanchard, Macroeconomics, Chapters 1-2 (fall-2011 forecasts for 2011-2012)",
              "DOC2": "Supplement A: outturns 2011-2013 and revision",
              "DOC3": "Briefing B: labour, prices and policy, with erratum"}


def context_prefix(e, labels: set) -> str:
    """Source-derived context for embedding/BM25 only: document, page, object label and caption,
    and the explicit supersession relation between an original object and its corrected version."""
    parts = [f"{e.doc_id} {DOC_TITLES.get(e.doc_id, '')}", f"page {e.page}"]
    if e.label:
        parts.append(f"{e.label}: {e.caption or ''}")
        if e.label.endswith("(corrected)"):
            parts.append(f"corrected version (erratum) superseding {base_label(e.label)}")
        elif f"{e.label} (corrected)" in labels:
            parts.append(f"original version, superseded by {e.label} (corrected)")
    return " | ".join(p for p in parts if p.strip())


def bm25_text(s: str) -> str:
    """Keep label and number identity through BM25 tokenization (which drops 1-character tokens and
    splits on '-' and '.'): append compact tokens such as tabA2 / figB5c and n9p6 / neg2p3."""
    extra = []
    for m in re.finditer(r"\b(Figure|Table)\s+([A-Z])?-?(\d+)(?:-(\d+))?(\s*\(corrected\))?", s):
        extra.append(("fig" if m.group(1) == "Figure" else "tab") + (m.group(2) or "") + m.group(3) + (m.group(4) or "")
                     + ("c" if m.group(5) else ""))
    for m in re.finditer(r"(?<![\w.])([-\u2212]?)(\d+)\.(\d+)(?!\d)", s):
        extra.append(("neg" if m.group(1) else "n") + m.group(2) + "p" + m.group(3))
    return s + ("\n" + " ".join(extra) if extra else "")
RRF_K = 60


class TrackARetriever:
    def __init__(self, mode: str = "hybrid_rerank", candidates: int = 24, work_dir: Optional[Path] = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.name = f"track_a_{mode}"
        self.candidates = candidates
        self.work_dir = Path(work_dir or WORK_DIR)
        self._items: dict[str, Evidence] = {}
        self._vec = None
        self._bm25 = None
        self._by_label: dict[str, list[Evidence]] = {}

    # ------------------------------------------------------------------ build
    def build(self, data_dir: Path = DATA_DIR, work_dir: Optional[Path] = None) -> None:
        configure_llamaindex_offline()
        if work_dir:
            self.work_dir = Path(work_dir)
        if not (self.work_dir / "registry.jsonl").exists():
            ingest(Path(data_dir), self.work_dir)
        items = [e for e in with_descriptions(load_registry(self.work_dir), self.work_dir)
                 if e.trust_level.lower() != "low"]
        self._items = {e.evidence_id: e for e in items}
        self._by_label = {}
        for e in items:
            if e.label:
                self._by_label.setdefault(e.label, []).append(e)
        nodes = self._nodes(items)
        self._build_bm25(nodes)
        if self.mode in MODES:
            self._build_dense(nodes)

    def _nodes(self, items):
        """Index representation (retrieval only; evidence text stays raw):
        * every evidence item with a source-derived context prefix (document, page, object label/caption,
          supersession relation for original vs corrected objects);
        * table-row children that repeat the caption, column headers, row group/label and notes;
        * figure children that link the caption/description to the prose sentences that discuss the figure.
        Children carry ids "<parent>#<k>" and resolve to their parent evidence."""
        from llama_index.core.schema import TextNode

        labels = {e.label for e in items if e.label}
        discuss: dict[str, list[str]] = {}
        for e in items:
            if e.kind == "text":
                for sent in re.split(r"(?<=[.!?])\s+", e.text):
                    for lab in labels_in(sent):
                        if lab in labels:
                            discuss.setdefault(f"{e.doc_id}|{lab}", []).append(sent.strip())
        nodes = []

        def add(nid, text, e):
            meta = {"doc_id": e.doc_id, "page": e.page, "figure_id": e.label or "", "trust_level": e.trust_level,
                    "kind": e.kind}
            n = TextNode(text=text, id_=nid, metadata=meta)
            n.excluded_embed_metadata_keys = list(meta)
            n.excluded_llm_metadata_keys = list(meta)
            nodes.append(n)

        for e in items:
            pre = context_prefix(e, labels) if CONTEXT_PREFIX else ""
            add(e.evidence_id, (pre + "\n" + e.text) if pre else e.text, e)
            if not STRUCTURE_CHILDREN:
                continue
            if e.kind == "table":
                tbl = (e.extra or {}).get("table") or {}
                hdr = tbl.get("header", [])
                notes = " ".join(tbl.get("notes", []))[:300]
                for k, r in enumerate(tbl.get("rows", [])):
                    cells = "; ".join(f"{h}: {v}" for h, v in zip(hdr, r.get("cells", [])) if v)
                    row = f"{pre}\n{tbl.get('stub', '')} {r.get('group', '')} {r.get('label', '')}: {cells}. {notes}".strip()
                    add(f"{e.evidence_id}#r{k}", row, e)
            elif e.kind == "figure":
                sents = discuss.get(f"{e.doc_id}|{e.label}", [])[:4]
                if sents:
                    add(f"{e.evidence_id}#d", f"{pre}\n{e.caption or ''}. " + " ".join(sents), e)
        return nodes

    def _build_bm25(self, nodes):
        import Stemmer
        from llama_index.core.schema import TextNode
        from llama_index.retrievers.bm25 import BM25Retriever

        nodes = [TextNode(text=bm25_text(n.get_content()), id_=n.id_, metadata=n.metadata) for n in nodes]
        self._bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=2 * self.candidates,
                                                 stemmer=Stemmer.Stemmer("english"), language="english")

    def _build_dense(self, nodes):
        import chromadb
        from llama_index.core import StorageContext, VectorStoreIndex
        from llama_index.vector_stores.chroma import ChromaVectorStore

        from ..models import llama_embedding

        emb = llama_embedding()
        from ..models import embed_model_name

        fp = hashlib.sha256(json.dumps([embed_model_name()] + [(n.id_, n.get_content(metadata_mode="embed")) for n in nodes]).encode()).hexdigest()[:16]
        client = chromadb.PersistentClient(path=str(self.work_dir / getattr(self, "chroma_dir", "chroma_track_a")))
        name = f"{getattr(self, 'chroma_dir', 'chroma_track_a')[7:]}_{fp}"
        existing = [c.name if hasattr(c, "name") else c for c in client.list_collections()]
        coll = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
        store = ChromaVectorStore(chroma_collection=coll)
        if name in existing and coll.count() == len(nodes):
            index = VectorStoreIndex.from_vector_store(store, embed_model=emb)
        else:
            for old in existing:
                if old != name:
                    client.delete_collection(old)
            ctx = StorageContext.from_defaults(vector_store=store)
            index = VectorStoreIndex(nodes, storage_context=ctx, embed_model=emb, show_progress=False)
        self._vec = index.as_retriever(similarity_top_k=2 * self.candidates)

    # ------------------------------------------------------------------ queries
    def get_by_label(self, label: str) -> list[Evidence]:
        return [replace(e, score=1.0, source="label") for e in self._by_label.get(label, [])]

    def _label_hits(self, query: str) -> list[Evidence]:
        out = []
        for lab in labels_in(query):
            hits = self.get_by_label(lab)
            # a named figure also brings its corrected version (and vice versa): the answer layer
            # decides which one supersedes the other
            for other, es in self._by_label.items():
                if other != lab and base_label(other) == base_label(lab):
                    hits += [replace(e, score=0.99, source="label") for e in es]
            out += hits
        return out

    @staticmethod
    def _parents(hits):
        """Children resolve to their parent evidence; keep each parent's best rank."""
        out, seen = [], set()
        for i, s in hits:
            p = i.split("#", 1)[0]
            if p not in seen:
                seen.add(p)
                out.append((p, s))
        return out

    def _dense(self, query):
        return self._parents([(n.node.id_, n.score or 0.0) for n in self._vec.retrieve(query)])

    def _sparse(self, query):
        return self._parents([(n.node.id_, n.score or 0.0) for n in self._bm25.retrieve(bm25_text(query))])

    def retrieve(self, query: str, k: int = 8, rerank: bool = True) -> list[Evidence]:
        if self.mode == "dense":
            ranked = self._dense(query)[:k]
            return [replace(self._items[i], score=float(s), source="dense") for i, s in ranked]
        lists = [self._dense(query), self._sparse(query)]
        fused: dict[str, float] = {}
        for lst in lists:
            for r, (i, _) in enumerate(lst):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
        order = sorted(fused, key=lambda i: -fused[i])
        labelled = self._label_hits(query)
        lab_ids = [e.evidence_id for e in labelled]
        if self.mode == "hybrid" or not rerank:
            ids = lab_ids + [i for i in order if i not in lab_ids]
            return [replace(self._items[i], score=float(fused.get(i, 1.0)), source="label" if i in lab_ids else "fusion")
                    for i in ids[:max(k, len(lab_ids))]]
        from ..models import reranker

        # labelled hits (exact label named, its corrected/original pair) bypass the reranker and stay first;
        # the reranker only orders the fused candidates (capped) for memory
        cand = [i for i in order[:RERANK_CANDIDATES] if i not in lab_ids]
        scores = reranker().score(query, [self._items[i].text for i in cand]) if cand else []
        ranked = sorted(zip(cand, scores), key=lambda x: -x[1])
        out = [replace(self._items[i], score=1.0, source="label") for i in lab_ids]
        out += [replace(self._items[i], score=float(s), source="rerank") for i, s in ranked]
        return out[:max(k, len(lab_ids))]

    def all_evidence(self) -> list[Evidence]:
        return list(self._items.values())
