# Part 1 architecture (Dhruv Patel, Track A)

Track A is LlamaIndex retrieval plus the shared LangGraph answer layer. Track B (RAG-Anything + LightRAG)
plugged into the same answer layer through `contracts.Retriever`; it was stopped on Nov 14 because its graph build
did not fit the 90-minute Kaggle limit, so Track A is the submitted system.

```mermaid
flowchart LR
  subgraph Ingestion["Ingestion (ingest.py, describe.py)"]
    PDF["3 PDFs + kb_manifest.json"] --> PARSE["pdfplumber layout (PyMuPDF optional):<br/>text blocks, captions, images, vectors"]
    PARSE --> TXT["Text chunks<br/>doc_id, page"]
    PARSE --> OBJ["Figure / table crops<br/>exact printed label + caption"]
    PARSE --> TAB["Table grid parser<br/>header x rows, units, * forecasts"]
    TAB --> FACTS[("facts.jsonl<br/>entity, measure, year, value,<br/>forecast / outturn / revision")]
    PARSE --> Q[("quarantine.jsonl<br/>DOC3 Appendix C, trust low")]
    OBJ --> VLMD["Qwen3-VL-4B<br/>figure descriptions"]
    TXT & OBJ & TAB & VLMD --> REG[("registry.jsonl<br/>contracts.Evidence")]
  end
  subgraph TrackA["Track A retrieval (track_a/retriever.py)"]
    REG --> NODES["LlamaIndex TextNodes<br/>metadata doc_id, page, figure_id, trust_level"]
    NODES --> CH[("ChromaDB<br/>Qwen3-Embedding-0.6B")]
    NODES --> BM["LlamaIndex BM25Retriever"]
    CH --> RRF["Reciprocal-rank fusion"]
    BM --> RRF
    RRF --> RR["Qwen3-Reranker-0.6B"]
    LBL["Exact label lookup<br/>Figure B-5 / (corrected)"] --> OUT["ranked Evidence"]
    RR --> OUT
  end
  subgraph Graph["Answer layer (graph.py, LangGraph)"]
    C["classify turn"] --> R["retrieve"]
    R --> I["inspect figure crops<br/>Qwen3-VL"]
    I --> S["resolve sources<br/>revision, then outturn, then forecast;<br/>conflict: both + higher trust"]
    S --> W["write JSON<br/>Qwen3-VL text mode"]
    W --> K{"check: schema, status,<br/>labels/citations in evidence,<br/>numbers traceable"}
    K -- "problems, at most 2 retries" --> R
    K -- "ok" --> A["answer, status,<br/>citations, figure_references"]
  end
  OUT --> R
  FACTS --> S
  MEM[("ConversationMemory<br/>per conversation_id:<br/>turns + user values")] <--> C
  MEM --> W
```

## Ingestion
* **Text**: every page's text blocks outside figure/table regions, in reading order, split into
  170-word chunks with 40-word overlap. Each chunk keeps `doc_id` and the 1-based PDF page.
* **Numbered figures and tables**: a caption is a block that starts with `Figure|Table X-N` (optionally
  `(corrected)`) and is not running prose. Two layouts are handled: caption above a raster image with a
  `Source:` line (DOC2, DOC3), and a short label in the margin next to a vector chart bounded by body
  paragraphs (DOC1). Tables run from the caption to their source line or footnote. Each object is saved as
  a 150-dpi crop with its exact printed label, so `Figure B-5` and `Figure B-5 (corrected)` are two
  objects.
* **Tables as data**: a word-position parser turns each table into header x rows (stub/units, row groups,
  bracketed forecasts such as `1.6 (1.5)`), written as text for retrieval and as structured facts.
  A forecast is a column marked `*` or `forecast`, or a year covered by a document-level statement such as
  "the numbers for 2011 and 2012 are forecasts" (statements about one figure are ignored).
  "X for YEAR has been revised from A to B" sentences become revision facts.
* **Trust**: from `kb_manifest.json`, including the page-level override for Appendix C. Low-trust pages
  (text and Figure C-1) go to `quarantine.jsonl` and are never indexed or shown to the answer model.
* **Figures searchable**: Qwen3-VL writes a description of each trusted crop (chart type, series,
  printed values, base date/vintage). The description is a search aid; answers re-read the crop.

## Retrieval (Track A)
* `dense` (required baseline): LlamaIndex `VectorStoreIndex` on a ChromaDB collection with
  Qwen3-Embedding-0.6B (query instruction prefix). Chroma metadata: `doc_id, page, figure_id, trust_level, kind`.
* `hybrid`: dense + LlamaIndex `BM25Retriever` (English stemming), reciprocal-rank fusion (k=60), plus
  exact label lookup: a question naming `Figure A-5` gets that object first, and a named figure also brings
  its `(corrected)` variant so the answer layer can apply the erratum.
* `hybrid_rerank` (default, used on Kaggle): the top 24 fused candidates are re-scored by Qwen3-Reranker-0.6B (P(yes)).
* `retrievers.get_retriever(name)` returns any mode, or Track B's `TrackBRetriever` for `track_b`.

## Answer layer (LangGraph)
* **classify**: standalone, follow-up (short, pronoun or "And in 2013?"), user-supplied value
  ("assume", "for this chat", ...) or a request to change the documents permanently. Follow-ups reuse
  the previous turn's retrieval topic and its figures/tables.
* **inspect**: Qwen3-VL reads the values the question needs from the named (or top-ranked) figure crops,
  copying printed labels and marking estimates with `~`.
* **resolve**: deterministic rules over the table facts for the entities, measures and years in the
  question: stated revision > outturn > forecast; two outturns that disagree with no revision note give a
  `conflict` note that prefers the higher-trust source. Errata: a `(corrected)` figure supersedes the original.
  Tables and pages the notes rely on are added to the evidence so they can be cited.
* **write**: Qwen3-VL (text only) returns JSON with `answer, status, evidence_ids, figure_references`.
  Citations are derived from the evidence ids it used (`DOCn:<label>` for figures/tables,
  `DOCn:p<page>` for text). Status rules that need no model are applied afterwards
  (user value or permanent-change request -> `session_override`; resolution conflict -> `conflict`).
* **check**: schema, valid status, <= 120 words, labels and citations present in the retrieved evidence,
  and every non-year number traceable to the evidence, figure readings, notes or user values
  (or a sum/difference/ratio of two of them). Failures loop back to retrieval with a larger k, at most
  two retries.
* **memory**: one `ConversationMemory` per `conversation_id` holds earlier turns and user-supplied values.
  It is never written to Chroma, BM25 or disk, and is dropped when the conversation ends.

## Models (open weights only)
| Role | Model | Licence |
|---|---|---|
| Embeddings | Qwen/Qwen3-Embedding-0.6B | Apache-2.0 |
| Reranker | Qwen/Qwen3-Reranker-0.6B | Apache-2.0 |
| Figure reading, descriptions, answers | Qwen/Qwen3-VL-4B-Instruct | Apache-2.0 |

No hosted API is used. `guard.py` clears provider keys and points OpenAI/Anthropic base URLs at a closed
local port, and LlamaIndex runs with `Settings.llm = None`, so an accidental framework default fails instead
of sending data anywhere. Precision (`P1_DTYPE`) and 4/8-bit loading (`P1_VLM_QUANT`) are settings, so the same
code runs on GPUs without bf16 (Kaggle T4/P100 use fp16).

## Answer completion and calculation fixes (Nov 15)

The writer model drafts the answer; code then makes it complete and correct. No answer text is written by hand
and no rule depends on a particular question.

* `complete.py`: after the figure finder and citation agent have run, the cells of each referenced table that
  the question asks about (entity, measure, year or year range; follow-ups resolved with the conversation) are
  read from the fact registry. If the draft does not state one exactly, including its sign, one sentence listing
  them is appended (forecasts marked, bracketed forecasts shown). A referenced figure is named with its full
  caption (vintage, base date). Only sources already referenced are used, so references and citations do not change.
* `concepts.py`: a question that names a law, curve or rule gets the passage that states its numbers (from the
  named document), found from the chunks that name the concept and their neighbours in reading order.
* `mathtool.py`: a calculation plan cut off by the token limit keeps its complete calculations (before, the whole
  plan was lost and the writer did the arithmetic); the plan is written compactly; a plain lookup ("how much did X
  grow") no longer calls the calculator; `registry_changes` computes the actual year-over-year change of a rate
  from the fact registry when the question asks for a change.
* `graph.py`: when the fact registry holds the entity, measure and year a question asks for and the question
  does not point at a chart, no chart is read, so an exact table value is never mixed with a chart estimate; the
  documented value next to a user assumption is found for wording such as "output fell by 6.0%".

## SQL agent over a SQLite table store, and self-healing retry (Nov 15)

* `tablestore.py`: at start-up every table cell (and every precise value stated in text, such as a revision notice)
  is written to `tables.sqlite`: document, table label, page, row, column, entity, measure, year or period, value,
  kind (outturn / forecast / revision) and whether a later value replaced it. Appendix C is never stored.
* `sqlagent.py` (graph node `tables`, between `resolve` and `calculate`): when retrieval ranks a table among the
  top evidence, or the question names a quantity, the model writes one `SELECT` from a schema card; code accepts
  only a single read-only `SELECT` of whole rows, runs it and returns the error to the model once if it fails.
  The rows for the entity, measure and year (or year span) the question itself names are also fetched with a
  parametrised query. Rows are pruned to one preferred value per year, with the value it replaces and, for a
  single-year question, any source that disagrees. The calculator and the writer receive these rows as exact
  values; a row value the answer states is cited to its table (or page).
* Self-healing (`check` node, after the idea of gurezende/SelfHealingRAG, with the local model as judge): the
  draft is judged for relevant evidence, sufficient context and groundedness. A failed judgement names the reason
  and triggers one targeted retry (rewritten query and larger budget, neighbouring passages, or a rewrite from the
  evidence only). The retried draft is kept only if the judge scores it higher than the first.
* `mathtool.py`: a law "as stated in Document N" that the plan applies as `slope * x` is completed to
  `slope * (x - level)` when Document N states the level at which the change is zero in the passage that gives the slope.

## Kaggle notebook
The submission notebook (`notebooks/p1_rag.ipynb`) contains the same modules as `src/part1`, inline, one cell per
stage of the pipeline above:

| Notebook cell | Modules |
|---|---|
| 3.1 | contracts, guard, labels |
| 3.2 | models |
| 3.3 | ingest, describe |
| 3.4 | track_a retriever, retrievers, memory |
| 3.5 | checks, resolve, needs, concepts, provenance, sources |
| 3.6 | mathtool, tablestore, sqlagent |
| 3.7 | complete, polish, graph |
| 3.8 | runinfo |

`tools/build_notebook.py` generates these cells. Because all modules share one namespace, it removes relative
imports (a function-level import becomes `name = globals()["source"]`), renames module-level names that would
clash (for example `ingest._norm` becomes `_ingest_norm`), drops `__main__` blocks and reads run information from
the working folder. A symbol-table check fails the build if two modules, or a notebook cell and a module, bind the
same name differently. Unused variants (Track B, a blog baseline) raise `ImportError` in the notebook. The later
cells set the run options, build the indexes, answer `Questions.csv` turn by turn, validate the CSV and write the
run manifest. A private T4 run of this notebook (v4) reproduced the 40 rows of the scored run exactly.
