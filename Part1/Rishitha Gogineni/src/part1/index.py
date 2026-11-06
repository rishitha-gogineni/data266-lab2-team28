import json
import os
from pathlib import Path

import chromadb


ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
MODEL_ID = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
BACKEND = os.environ.get("EMBEDDING_BACKEND", "bge")
COLLECTION = "part1_evidence"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def searchable_text(item):
    if item["content_type"] == "text":
        return item["text"]
    parts = [item["figure_id"], item["caption"], item.get("description", ""), item.get("values", ""), item["text"]]
    return "\n".join(part for part in parts if part)


def load_records():
    chunks = read_jsonl(BUILD / "chunks.jsonl")
    assets = read_jsonl(BUILD / "assets.jsonl")
    descriptions_path = BUILD / "descriptions.json"
    descriptions = json.loads(descriptions_path.read_text(encoding="utf-8")) if descriptions_path.exists() else {}
    values_path = BUILD / "chart_values.json"
    values = json.loads(values_path.read_text(encoding="utf-8")) if values_path.exists() else {}
    for item in assets:
        item["description"] = descriptions.get(item["item_id"], "")
        item["values"] = values.get(item["item_id"], "")
    return chunks + assets


def build_index():
    records = load_records()
    texts = [searchable_text(item) for item in records]
    if BACKEND == "bge":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_ID)
        vectors = model.encode_document(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
    elif BACKEND == "svd":
        import joblib
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=30000)
        sparse = vectorizer.fit_transform(texts)
        reducer = TruncatedSVD(n_components=min(64, len(records) - 1), random_state=0)
        vectors = normalize(reducer.fit_transform(sparse))
        joblib.dump((vectorizer, reducer), BUILD / "svd.joblib")
    else:
        raise ValueError(f"Unknown embedding backend: {BACKEND}")
    client = chromadb.PersistentClient(path=str(BUILD / "chroma"))
    try:
        client.delete_collection(COLLECTION)
    except chromadb.errors.NotFoundError:
        pass
    collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    for start in range(0, len(records), 64):
        block = records[start:start + 64]
        collection.add(
            ids=[item["item_id"] for item in block],
            documents=texts[start:start + 64],
            embeddings=vectors[start:start + 64].tolist(),
            metadatas=[{
                "doc_id": item["doc_id"],
                "page": item["page"],
                "figure_id": item["figure_id"],
                "trust_level": item["trust_level"],
                "content_type": item["content_type"],
            } for item in block],
        )
    (BUILD / "index_config.json").write_text(
        json.dumps({"backend": BACKEND, "model_id": MODEL_ID}, indent=2), encoding="utf-8"
    )
    print(f"Indexed {collection.count()} records with {BACKEND}")


if __name__ == "__main__":
    build_index()
