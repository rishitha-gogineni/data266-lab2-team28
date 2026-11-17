"""Retriever factory: one name per retrieval variant."""
from __future__ import annotations

from .contracts import Retriever


def get_retriever(name: str) -> Retriever:
    if name in ("dense", "track_a_dense"):
        from .track_a import TrackARetriever

        return TrackARetriever("dense")
    if name in ("hybrid", "track_a_hybrid"):
        from .track_a import TrackARetriever

        return TrackARetriever("hybrid")
    if name in ("hybrid_rerank", "track_a", "track_a_hybrid_rerank"):
        from .track_a import TrackARetriever

        return TrackARetriever("hybrid_rerank")
    if name == "nvidia_blog":
        from .blog_rag import BlogRetriever  # NVIDIA-blog variant: DePlot-grounded charts, dense top 5

        return BlogRetriever()
    if name == "track_b":
        from .track_b.retriever import TrackBRetriever  # owned by Track B; imported lazily

        return TrackBRetriever()
    raise ValueError(f"unknown retriever {name!r}")


NAMES = ("dense", "hybrid", "hybrid_rerank", "nvidia_blog", "track_b")
