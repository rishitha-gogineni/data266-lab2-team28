import hashlib
import json
import re
from pathlib import Path

import pdfplumber
import pypdfium2


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BUILD = ROOT / "build"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def page_trust(document, page_number):
    trust = document["trust_level"]
    for override in document.get("section_trust_overrides", []):
        if page_number in override["pages"]:
            trust = override["trust_level"]
    return trust


def chunk_words(text, size=250, overlap=35):
    words = re.findall(r"\S+", text)
    if not words:
        return []
    chunks = []
    position = 0
    while position < len(words):
        stop = min(position + size, len(words))
        chunks.append(" ".join(words[position:stop]))
        if stop == len(words):
            break
        position = stop - overlap
    return chunks


def printed_page(doc_id, page_number):
    return page_number + 3 if doc_id == "DOC1" else page_number


def ingest():
    manifest = read_json(DATA / "kb_manifest.json")
    regions = read_json(DATA / "asset_regions.json")
    captions = read_json(DATA / "asset_captions.json")
    image_dir = BUILD / "assets"
    image_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    assets = []
    inventory = []

    for document in manifest["documents"]:
        doc_id = document["doc_id"]
        source = DATA / document["file"]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        with pdfplumber.open(source) as pdf:
            if len(pdf.pages) != document["pages"]:
                raise ValueError(f"Unexpected page count in {source.name}")
            render_pdf = pypdfium2.PdfDocument(source)
            for page_number, page in enumerate(pdf.pages, 1):
                trust = page_trust(document, page_number)
                text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
                for number, body in enumerate(chunk_words(text), 1):
                    chunks.append({
                        "item_id": f"{doc_id}:p{page_number}:chunk{number}",
                        "doc_id": doc_id,
                        "page": page_number,
                        "printed_page": printed_page(doc_id, page_number),
                        "figure_id": "",
                        "trust_level": trust,
                        "content_type": "text",
                        "text": body,
                        "source_sha256": digest,
                    })

                for asset_page, label, box in regions[doc_id]:
                    if asset_page != page_number:
                        continue
                    if label not in captions[doc_id]:
                        raise ValueError(f"Missing caption for {doc_id} {label}")
                    left, top, right, bottom = box
                    if not (0 <= left < right <= page.width and 0 <= top < bottom <= page.height):
                        raise ValueError(f"Invalid crop for {doc_id} {label}")
                    scale = 2
                    rendered = render_pdf[page_number - 1].render(scale=scale).to_pil()
                    crop = rendered.crop(tuple(round(value * scale) for value in box))
                    safe_label = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
                    image_path = image_dir / f"{doc_id}_{safe_label}.png"
                    crop.save(image_path)
                    crop_text = page.crop(tuple(box)).extract_text() or ""
                    assets.append({
                        "item_id": f"{doc_id}:{label}",
                        "doc_id": doc_id,
                        "page": page_number,
                        "printed_page": printed_page(doc_id, page_number),
                        "figure_id": label,
                        "trust_level": trust,
                        "content_type": "figure" if label.startswith("Figure") else "table",
                        "caption": captions[doc_id][label],
                        "image_path": str(image_path.relative_to(ROOT)),
                        "text": crop_text,
                        "source_sha256": digest,
                    })
        inventory.append({"doc_id": doc_id, "pages": document["pages"], "file": source.name, "sha256": digest})

    if len(assets) != sum(map(len, regions.values())):
        raise ValueError("Some asset crops were not created")
    save_jsonl(BUILD / "chunks.jsonl", chunks)
    save_jsonl(BUILD / "assets.jsonl", assets)
    (BUILD / "inventory.json").write_text(
        json.dumps({"documents": inventory, "chunks": len(chunks), "assets": len(assets)}, indent=2),
        encoding="utf-8",
    )
    print(f"Extracted {len(chunks)} text chunks and {len(assets)} figure or table crops")


if __name__ == "__main__":
    ingest()
