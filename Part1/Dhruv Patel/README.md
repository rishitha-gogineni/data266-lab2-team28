# Part 1: Multimodal RAG (Dhruv Patel), Track A

Track A answers questions about the three course PDFs with LlamaIndex retrieval (ChromaDB dense +
BM25 + Qwen3 reranker + exact figure/table lookup) and a LangGraph answer graph with per-conversation memory.
All models are open-weight and run locally; no hosted API is used. Design: [ARCHITECTURE.md](ARCHITECTURE.md).
AI assistance: [AI_USAGE.md](AI_USAGE.md).

## Layout
```
src/part1/        contracts.py (shared Evidence/Retriever contract), ingest.py, describe.py, models.py, guard.py,
                  labels.py, resolve.py, checks.py, memory.py, graph.py, retrievers.py,
                  evaluate.py, run_questions.py, track_a/retriever.py
data/             dev_questions.json (30 development questions written from the PDFs before tuning)
tests/            CPU tests with stub models (pytest)
tools/            eval_all.py, retrieval_recall.py
```

## Setup
```bash
python -m venv .venv   # Python 3.11
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```
Data and work folders come from environment variables (nothing is hard-coded):
```bash
export P1_DATA_DIR=/path/to/part1_data      # Document*.pdf, kb_manifest.json, Questions.csv
export P1_WORK_DIR=/path/to/work            # indexes, crops, caches (rebuilt automatically)
export PYTHONPATH="$PWD/src"
```
Optional settings: `P1_DTYPE` (auto | bfloat16 | float16), `P1_VLM_QUANT` (none | 8bit | 4bit),
`P1_VLM_MAX_SIDE` (image side sent to the VLM, default 1280), `P1_DEVICE`, `P1_EXTRACTOR` (pdfplumber | pymupdf),
`P1_EMBED_MODEL`, `P1_EMBED_DEVICE`, `P1_MODEL_DIR` (folder of local model copies for offline runs, e.g. an attached
Kaggle dataset), `P1_CONTEXT_PREFIX` / `P1_STRUCTURE_CHILDREN` (index representation, default on), `P1_RETRIEVER`.
Every model is loaded from a local path (P1_MODEL_DIR, then the Hugging Face cache), so `HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1` runs work once the models are present.

## Run
```bash
python -m part1.ingest $P1_DATA_DIR $P1_WORK_DIR     # text chunks, figure/table crops, table facts, quarantine
python -m part1.describe                               # Qwen3-VL descriptions of the 26 trusted figures (cached)
QUESTIONS_PATH=$P1_DATA_DIR/Questions.csv python -m part1.run_questions --out submission.csv
python $P1_DATA_DIR/validate_submission.py submission.csv $P1_DATA_DIR/Questions.csv
python -m part1.evaluate --retriever dense            # or hybrid / hybrid_rerank / track_b
python tools/eval_all.py OUT_DIR dense hybrid hybrid_rerank
python -m pytest tests -q                              # CPU, stub models
```
`run_questions` builds anything missing (ingestion, descriptions, Chroma index) and answers each conversation
turn by turn with fresh memory, then writes `submission.csv` with no manual step.

## Results
Measured on the RTX 5080 laptop (16 GB), seed 266, hybrid retriever (dense Qwen3-Embedding-0.6B + BM25, RRF, exact
label lookup), Qwen3-VL-4B answer model, offline. Composite = 0.4 fact coverage + 0.2 status + 0.2 figure-reference F1
+ 0.2 citations (half document overlap, half exact). Question sets are our own, written from the PDFs: dev (30,
tuning), selection (23, frozen before the improvement round), final (15, frozen before tuning, scored once).

| Version | Set | Composite | Facts | Status | Figure F1 | Citation acc. | Recall@5 | Median s | Total s | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline 4482fa9 | dev | 0.901 | 29/30 | 0.967 | 0.837 | 0.806 | 0.964 | 10.65 | 300.0 | 15.26 |
| Baseline 4482fa9 | selection | 0.829 | 19/23 | 0.957 | 0.855 | 0.833 | 0.952 | 8.28 | 213.1 | 15.26 |
| Improved 881b079 | dev | 0.894 | 29/30 | 0.967 | 0.816 | 0.833 | 1.000 | 9.24 | 266.9 | 14.83 |
| Improved 881b079 | selection | 0.937 | 22/23 | 1.000 | 0.971 | 0.957 | 0.952 | 6.69 | 181.9 | 14.83 |
| Improved 881b079 | final (once) | 0.824 | 13/15 | 0.867 | 0.856 | 0.867 | 0.929 | 5.61 | 112.5 | 14.99 |

Caveats: the selection set is no longer a clean estimate (several fixes were designed after reading baseline
selection failures); the final set is the honest generalisation number and has no baseline score by design.
Earlier reranker comparison (88fcca9): hybrid_rerank 0.858 vs hybrid 0.893 on dev with peak 16.76 GB, so the
reranker is optional (`--retriever hybrid_rerank`), not the default.

Cold run of the 40 practice questions at 881b079 (fresh work folder: pdfplumber ingestion, Chroma index, 26 figure
descriptions, 40 answers): 613.5 s total, of which 285.8 s build, median 7.87 s per question, peak 14.61 GB,
0 errors, `validate_submission.py`: valid, 40 rows. Kaggle T4 time is not measured yet.

Embedding check (retrieval-only Recall@5, 49 dev+selection questions): Qwen3-Embedding-0.6B with pdfplumber 0.959,
with PyMuPDF 0.980; Qwen3-Embedding-4B with pdfplumber 0.980 but 8.37 GB for the embedder alone, which does not fit
next to Qwen3-VL-4B in 15 GB, so 0.6B stays.
