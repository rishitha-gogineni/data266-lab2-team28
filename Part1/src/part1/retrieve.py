import json
import os
import re

import chromadb
from rank_bm25 import BM25Okapi

from .index import BUILD, COLLECTION, load_records, searchable_text
from .labels import base_label, find_labels


CANDIDATES = int(os.environ.get("RETRIEVAL_CANDIDATES", "50"))
RERANK_MODEL = os.environ.get("RERANKER_MODEL", "BAAI/bge-reranker-base")
RERANK_POOL = int(os.environ.get("RERANK_POOL", "30"))
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "the", "that", "this",
    "to", "was", "were", "what", "when", "where", "which", "who", "why", "with",
}
# "What is X?" strips to almost nothing after stopwords, so the pages that merely mention the term
# outrank the one that defines it. These questions are recognised by form, never by subject.
DEFINITION_QUESTION = re.compile(
    r"^\s*(?:what\s+(?:is|are|does)\b|define\b|what\s+do\s+(?:we|economists)\s+mean\b)"
    r"|\bhow\s+d(?:o|oes)\b[^?]{0,60}\b(?:measure|define|calculate|construct)\b",
    re.I,
)
# Wording that marks a passage as stating a definition rather than using the term.
DEFINITION_CUE = re.compile(
    r"\b(?:is|are)\s+defined\s+as\b|\bdefinition\s+of\b|\bno\s+official\s+definition\b"
    r"|\bthe\s+convention\s+is\b|\bis\s+called\b|\bwe\s+call\b|\brefers?\s+to\b"
    r"|\bis\s+the\s+(?:rate|ratio|sum|value|measure|price|average)\b",
    re.I,
)


def words(text):
    text = re.sub(r"\bu\.?\s*s\.?\b", "united states", text.lower())
    return [word for word in re.findall(r"[a-z0-9]+", text) if word not in STOPWORDS]


class Retriever:
    def __init__(self, rerank=False):
        self.records = [item for item in load_records() if item["trust_level"] != "low"]
        self.by_id = {item["item_id"]: item for item in self.records}
        self.texts = [searchable_text(item) for item in self.records]
        self.texts_by_id = {item["item_id"]: text for item, text in zip(self.records, self.texts)}
        self.bm25 = BM25Okapi([words(text) for text in self.texts])
        config = json.loads((BUILD / "index_config.json").read_text(encoding="utf-8"))
        self.backend = config["backend"]
        if self.backend == "bge":
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(config["model_id"])
        else:
            import joblib

            self.vectorizer, self.reducer = joblib.load(BUILD / "svd.joblib")
        self.collection = chromadb.PersistentClient(path=str(BUILD / "chroma")).get_collection(COLLECTION)
        self.reranker = None
        if rerank:
            from sentence_transformers import CrossEncoder

            self.reranker = CrossEncoder(RERANK_MODEL, max_length=512)
            try:
                # Half precision halves the reranker's GPU memory beside the vision model.
                self.reranker.model.half()
            except Exception:
                pass

    def _rerank(self, question, ranked):
        """Cross-encoder scores for the fused pool; items outside the pool keep their fused order after it."""
        pool = ranked[:RERANK_POOL]
        scores = self.reranker.predict([(question, self.texts_by_id[item_id]) for item_id in pool], batch_size=8)
        order = [item_id for _, item_id in sorted(zip(scores, pool), key=lambda pair: -float(pair[0]))]
        return order + ranked[RERANK_POOL:]

    def _dense(self, question):
        if self.backend == "bge":
            query = self.model.encode_query(question, normalize_embeddings=True).tolist()
        else:
            from sklearn.preprocessing import normalize

            query = normalize(self.reducer.transform(self.vectorizer.transform([question])))[0].tolist()
        return self.collection.query(
            query_embeddings=[query],
            n_results=min(CANDIDATES, self.collection.count()),
            where={"trust_level": {"$ne": "low"}},
        )["ids"][0]

    def _exact(self, labels):
        """Keep named assets together, with any corrected version first."""
        wanted = []
        for label in labels:
            base = base_label(label)
            wanted += [f"{base} (corrected)", label, base]
        wanted = [value.lower() for value in dict.fromkeys(wanted)]
        exact = []
        for value in wanted:
            exact += [item["item_id"] for item in self.records if item["figure_id"].lower() == value]
        return list(dict.fromkeys(exact))

    def search(self, question, limit=10, dense_only=False, extra_labels=()):
        scores = {}
        for rank, item_id in enumerate(self._dense(question), 1):
            scores[item_id] = scores.get(item_id, 0) + 1 / (60 + rank)
        if dense_only:
            ranked = sorted(scores, key=scores.get, reverse=True)[:limit]
            return [self.by_id[item_id] for item_id in ranked if item_id in self.by_id]

        bm_scores = self.bm25.get_scores(words(question))
        for rank, position in enumerate(sorted(range(len(self.records)), key=lambda i: bm_scores[i], reverse=True)[:CANDIDATES], 1):
            item_id = self.records[position]["item_id"]
            scores[item_id] = scores.get(item_id, 0) + 1 / (60 + rank)
        terms = set(words(question))
        years = {term for term in terms if re.fullmatch(r"(?:19|20)\d{2}", term)}
        rare_terms = {term for term in terms if self.bm25.idf.get(term, 0) >= 1.2}
        defining = bool(DEFINITION_QUESTION.search(question)) and not years
        for item_id in scores:
            item = self.by_id[item_id]
            present = terms.intersection(words(searchable_text(item)))
            coverage = len(present) / max(1, len(terms))
            if rare_terms.issubset(present):
                scores[item_id] += 0.01 * coverage
            if years and item["content_type"] == "table" and coverage >= 0.6 and rare_terms.issubset(present):
                scores[item_id] += 0.008
            # For a definition question, prefer the passage that defines the term over the many that use it.
            if defining and item["content_type"] == "text" and rare_terms and rare_terms.issubset(present):
                if DEFINITION_CUE.search(item["text"]):
                    scores[item_id] += 0.012
        ranked = [item_id for item_id in sorted(scores, key=scores.get, reverse=True) if item_id in self.by_id]
        if self.reranker is not None:
            # Named figures and the per-document best hits below are still added after reranking,
            # so conflict and revision evidence from other documents is not lost.
            ranked = self._rerank(question, ranked)

        exact = self._exact(find_labels(question) + list(extra_labels))
        selected = list(exact)
        if (years and rare_terms and not exact) or (self.reranker is not None and not exact):
            for doc_id in sorted({item["doc_id"] for item in self.records}):
                best = next((item_id for item_id in ranked
                             if self.by_id[item_id]["doc_id"] == doc_id
                             and (self.reranker is not None
                                  or rare_terms.issubset(set(words(searchable_text(self.by_id[item_id])))))), None)
                if best and best not in selected:
                    selected.append(best)
        per_doc = {}
        for item_id in selected:
            doc_id = self.by_id[item_id]["doc_id"]
            per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
        for item_id in ranked:
            if len(selected) >= max(limit, len(exact)):
                break
            if item_id in selected:
                continue
            doc_id = self.by_id[item_id]["doc_id"]
            if per_doc.get(doc_id, 0) >= 5:
                continue
            selected.append(item_id)
            per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
        rest = [item_id for item_id in ranked if item_id in selected and item_id not in exact]
        return [self.by_id[item_id] for item_id in exact + rest]


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m part1.retrieve <question>")
    question = " ".join(sys.argv[1:])
    for item in Retriever().search(question):
        print(item["item_id"], item["content_type"], item["trust_level"])
