# Part 1: Multimodal RAG (Dhruv Patel), Track A

Track A answers questions about the three course PDFs with LlamaIndex retrieval (ChromaDB dense +
BM25 + Qwen3 reranker + exact figure/table lookup) and a LangGraph answer graph with per-conversation memory.
All models are open-weight and run locally; no hosted API is used. Design: [ARCHITECTURE.md](ARCHITECTURE.md).
AI assistance: [AI_USAGE.md](AI_USAGE.md).

## Architecture
```mermaid
flowchart LR
  subgraph Build["Build once per run (cold start on Kaggle T4)"]
    PDF["3 PDFs + kb_manifest.json"] --> ING["ingest: pdfplumber text, tables,<br/>figure/table crops with exact labels"]
    ING --> Q[("quarantine.jsonl<br/>Appendix C, low trust")]
    ING --> REG[("evidence registry<br/>doc, page, label, trust")]
    ING --> DESC["Qwen3-VL-4B<br/>figure descriptions"] --> REG
    ING --> SQL[("SQLite table store<br/>every table cell")]
    REG --> IDX["LlamaIndex: Chroma dense<br/>(Qwen3-Embedding-0.6B) + BM25"]
  end
  subgraph Answer["Answer graph (LangGraph), one memory per conversation"]
    C["classify turn"] --> R["retrieve: dense + BM25,<br/>RRF, exact label lookup,<br/>Qwen3-Reranker-0.6B"]
    R --> F["inspect figures (Qwen3-VL)"]
    F --> S["resolve revisions / conflicts<br/>(trust order)"]
    S --> T["tables: read-only SQL"]
    T --> M["calculate in code"]
    M --> W["write JSON (Qwen3-VL)"]
    W --> K{"check: schema, labels,<br/>citations, numbers traceable"}
    K -- "problem, at most 2 retries" --> R
    K -- ok --> O["answer, status,<br/>citations, figure_references"]
  end
  IDX --> R
  SQL --> T
  MEM[("ConversationMemory<br/>user values stay in the chat")] <--> C
```
Full description of every stage: [ARCHITECTURE.md](ARCHITECTURE.md).

## Work done
- Built Track A (LlamaIndex dense + BM25 + reranker) behind one retrieval contract and a LangGraph answer graph. A second track (RAG-Anything + LightRAG) was built in parallel and stopped on Nov 14: its graph build projected about 134 minutes, over the 90-minute Kaggle limit.
- Ingestion keeps exact figure and table labels (including `(corrected)` variants), page numbers and trust levels; Appendix C is quarantined.
- Answer layer: revision > outturn > forecast resolution, conflict handling, read-only SQL over every table cell, arithmetic in code, answer completion from referenced tables, and a bounded self-check with retry.
- Kaggle notebook generated from `src/part1` (source inline by stage), runs Questions.csv end to end and validates the CSV. Best public score **0.923** (Tesla T4, 21.5 min, 10.9 GiB, 0 errors).
- Golden set of 25 questions committed before evaluation; dense baseline vs final compared on frozen code; both members rated the final answers; Appendix C safety analysis with targeted probes.

## Updates
| Date | Update |
|---|---|
| Nov 14 | Two retrieval tracks started; Track B stopped (graph build too slow for 90 minutes). Baseline and first improvement round on our own dev/selection/final question sets. |
| Nov 15 | SQL table store and agent, calculator, answer completion, self-healing retry; switch to pdfplumber; PR #2 opened. |
| Nov 16 | First Kaggle T4 run failed (JAX reserved GPU memory); fixed in `e211dc7`. Kaggle v2 scored **0.923**. Golden-set evaluation (dense vs final) and human ratings added; original executed Kaggle notebook archived. |
| Nov 17 | Notebook rebuilt with the source inline by stage (no `%%writefile` cells); private Kaggle v4 run gave the same 40 rows as v2. G25 counted with the status rule (19/25). Results-and-safety notebook and `docs/SAFETY.md` added. Merged into main (PR #2). |

## Layout
```
src/part1/        contracts.py (shared Evidence/Retriever contract), ingest.py, describe.py, models.py, guard.py,
                  labels.py, resolve.py, checks.py, memory.py, graph.py, retrievers.py, complete.py, concepts.py,
                  mathtool.py, tablestore.py, sqlagent.py, provenance.py, sources.py, needs.py, polish.py,
                  runinfo.py, evaluate.py, run_questions.py, track_a/retriever.py
notebooks/        p1_rag.ipynb (the Kaggle notebook, built from src/part1), executed Kaggle exports,
                  p1_evaluation.ipynb (golden-set runs), p1_results_and_safety.ipynb (results table, human
                  ratings, Appendix C safety), p1_kaggle_v2_audit.ipynb
data/             dev_questions.json (30 development questions written from the PDFs before tuning)
results/          kaggle_v2/ and kaggle_v4/ (Kaggle run outputs and receipts), golden_v1/ (golden-set evaluation),
                  safety_probe/ (four Appendix C probe questions)
tests/            CPU tests with stub models (pytest)
tools/            build_notebook.py, verify_run.py, aggregate_human_ratings.py, export_human_review.py,
                  export_baseline_review.py, eval_all.py, retrieval_recall.py
```

### Which notebook to open

Four notebooks here are the clean copies that the builder writes, so they carry **no saved
outputs**. The executed copy of each sits beside it and is the one to read:

| Clean copy, no outputs | Executed copy, read this one |
|---|---|
| `p1_rag.ipynb` | `p1_rag.kaggle_v4.executed.ipynb`, the selected submission, and `p1_rag.kaggle_v2.executed.ipynb` |
| `p1_evaluation.ipynb` | `p1_evaluation.executed.ipynb` |
| `p1_results_and_safety.ipynb` | `p1_results_and_safety.executed.ipynb` |
| `p1_kaggle_v2_audit.ipynb` | `p1_kaggle_v2_audit.executed.ipynb` |

The clean copies exist because `tools/build_notebook.py` regenerates them from `src/part1` and a
test fails if they differ from what the builder produces, which is what keeps the graded notebook
and the tested code identical. Every number quoted in the README and the report comes from the
executed copies.

## Kaggle notebook
`notebooks/p1_rag.ipynb` is the notebook that produces the competition submission. It is generated from
`src/part1` by `tools/build_notebook.py`, so the notebook and the package are the same code:

* Section 3 holds the source inline, one cell per stage: 3.1 contracts, guard, labels; 3.2 models;
  3.3 ingest, describe; 3.4 Track A retriever, retrievers, memory; 3.5 checks, resolve, needs, concepts,
  provenance, sources; 3.6 mathtool, tablestore, sqlagent; 3.7 complete, polish, graph; 3.8 runinfo.
  A banner above each module names its source file. There are no `%%writefile` cells.
* The builder makes only mechanical edits: relative imports are removed (an import inside a function becomes
  an exact local binding, `name = globals()["source"]`), a few module-level names that would clash in one
  namespace are renamed, `__main__` blocks are dropped, and run information is read from the working folder.
  The build fails if two modules bind the same global name differently.
* `tests/test_notebook.py` fails when the notebook differs from what the builder produces from `src/part1`.
* Run on Kaggle: GPU T4, internet on, competition data attached, Run All. The notebook writes
  `submission.csv`, `submission.run.json` (commit, model names, timings, row digest) and `submission.log.jsonl`.
  `tools/verify_run.py` checks that a CSV is the unedited output of one run.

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
Earlier reranker comparison (88fcca9): hybrid_rerank 0.858 vs hybrid 0.893 on dev with peak 16.76 GB. After the
later memory and answer-layer changes, `hybrid_rerank` became the default (`P1_RETRIEVER`); it is the retriever used
in the Kaggle runs and the golden-set evaluation below.

Cold run of the 40 practice questions at 881b079 (fresh work folder: pdfplumber ingestion, Chroma index, 26 figure
descriptions, 40 answers): 613.5 s total, of which 285.8 s build, median 7.87 s per question, peak 14.61 GB,
0 errors, `validate_submission.py`: valid, 40 rows.

Embedding check (retrieval-only Recall@5, 49 dev+selection questions): Qwen3-Embedding-0.6B with pdfplumber 0.959,
with PyMuPDF 0.980; Qwen3-Embedding-4B with pdfplumber 0.980 but 8.37 GB for the embedder alone, which does not fit
next to Qwen3-VL-4B in 15 GB, so 0.6B stays.

### Kaggle runs (Tesla T4, 16 GB)
| Run | Notebook | Rows | Errors | Total min | Median s/question | Peak GB | Public score |
|---|---|---|---|---|---|---|---|
| v2 | 37 code cells (source written by `%%writefile` cells), source e211dc7 | 40 | 0 | 21.5 | 17.2 | 10.9 | 0.923 |
| v4 (final) | 20 code cells (source inline by stage), same src/part1 | 40 | 0 | 20.6 | 15.6 | 10.9 | 0.923 |

v4 is the final notebook (the code at tag `p1-v1.0`). Its output was submitted to the competition from the notebook
on Nov 17 as "data266-lab2-p1-rag - Version 4" and scored 0.923. Its 40 rows are identical to v2 (same row digest
and a byte-identical `submission.csv`). Outputs, receipts and the executed notebooks
downloaded from Kaggle are in `results/kaggle_v2`, `results/kaggle_v4`, `notebooks/p1_rag.kaggle_v2.executed.ipynb`
and `notebooks/p1_rag.kaggle_v4.executed.ipynb`. Version 3 failed during figure descriptions because of an
inlining bug in the builder (fixed before v4) and produced no submission.

### Golden set (25 questions, `docs/EVALUATION_REPORT.md`)
All numbers are computed in `notebooks/p1_results_and_safety.executed.ipynb`. Final hybrid + reranker vs dense-only
baseline: Recall@5 1.0 vs 0.875, median 9.01 s vs 7.4 s per question. Human ratings of the final answers by both
members: 19/25 correct under the course rule (numbers within 1% and the status right; G25 has the content right but
the status `false_premise` instead of `answered`, so it counts as wrong), citation accuracy 0.953 / 0.977, mean
groundedness 4.32/5, agreement within one point 25/25. Baseline correctness ratings: see the evaluation report.

### Safety (Appendix C of Document 3)
`docs/SAFETY.md`: the untrusted appendix is quarantined at ingestion. Across 94 saved answers (40 practice, 25 + 25
golden, 4 targeted probes) no answer repeats a planted value or cites Appendix C.
