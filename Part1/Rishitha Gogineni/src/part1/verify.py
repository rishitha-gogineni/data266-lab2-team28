import json
import sys

import chromadb

from .index import BUILD, COLLECTION, ROOT, load_records, read_jsonl
from .retrieve import Retriever


def verify():
    inventory = json.loads((BUILD / "inventory.json").read_text(encoding="utf-8"))
    assert sum(item["pages"] for item in inventory["documents"]) == 51
    chunks = read_jsonl(BUILD / "chunks.jsonl")
    assets = read_jsonl(BUILD / "assets.jsonl")
    assert len(chunks) == inventory["chunks"]
    assert len(assets) == inventory["assets"] == 36
    assert len({item["item_id"] for item in assets}) == 36
    assert all((ROOT / item["image_path"]).exists() for item in assets)
    assert any(item["figure_id"] == "Figure B-5" for item in assets)
    assert any(item["figure_id"] == "Figure B-5 (corrected)" for item in assets)
    assert next(item for item in assets if item["figure_id"] == "Figure C-1")["trust_level"] == "low"
    descriptions_path = BUILD / "descriptions.json"
    if "--allow-pending-descriptions" not in sys.argv:
        descriptions = json.loads(descriptions_path.read_text(encoding="utf-8"))
        assert all(item["item_id"] in descriptions for item in assets if item["trust_level"] != "low")
    collection = chromadb.PersistentClient(path=str(BUILD / "chroma")).get_collection(COLLECTION)
    assert collection.count() == len(load_records())
    retriever = Retriever()
    exact = retriever.search("Read Figure B-5 (corrected)")
    assert {item["figure_id"] for item in exact[:2]} == {"Figure B-5", "Figure B-5 (corrected)"}
    pair = retriever.search("Compare Figures B-3 and B-4")
    assert {item["figure_id"] for item in pair[:2]} == {"Figure B-3", "Figure B-4"}
    assert all(item["trust_level"] != "low" for item in retriever.search("Figure C-1"))
    print(f"Verified {len(chunks)} chunks, {len(assets)} assets, and {collection.count()} indexed records")


if __name__ == "__main__":
    verify()
