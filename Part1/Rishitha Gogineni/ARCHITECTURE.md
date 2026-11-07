# Part 1 architecture

```mermaid
flowchart LR
    A[Three read-only PDFs] --> B[Page text chunks and 36 labeled crops]
    B --> C[Qwen descriptions and chart value transcriptions of trusted crops]
    B --> X[Table facts: values, forecast or outturn, revisions, stated relations]
    B --> D[BM25]
    B --> E[BGE embeddings in Chroma]
    C --> E
    Q[Question] --> T[Turn classifier: override, edit request, follow-up, standalone]
    M[Per-conversation memory] --> T
    T --> L[Label parser]
    D --> F[Reciprocal-rank fusion]
    E --> F
    F --> R[Optional cross-encoder reranker]
    R --> G[Named figures only, corrected version first, best hit per document, low trust excluded]
    L --> G
    X --> N[Fact notes: current value, conflicts, missing values, provenance, computed arithmetic, premise check]
    T --> N
    G --> P[Qwen answer: rules, fenced evidence, fact notes, relevant crops]
    N --> P
    M --> P
    P --> V[JSON check, citation normalization, status and label checks against facts]
    V --> K[Submission CSV]
    V --> M
```

How the design targets each scoring component:

- **Answer (0.40):** evidence text, chart value transcriptions and the original crops of named figures. Numbers the question needs from tables (changes, forecast errors, gaps between sources, user-value comparisons, relation predictions) are computed in code and given to the model.
- **Status (0.20):** an ordered status rule list in the prompt, plus code checks: the turn classifier fixes temporary values and edit requests; table facts decide revision, outturn and conflict; the premise check and the "asserting question" rule govern false_premise; provenance decides whether a value exists in the documents.
- **Figure references (0.20):** the label parser handles plurals and abbreviations; corrected figures take precedence; named questions keep only their named figures; unnamed questions keep only labels whose image was shown or whose values appear in the answer.
- **Citations (0.20):** only citations present in the evidence or the table facts are accepted; variant spellings are normalized; every document holding a value for the asked quantity can be cited for conflicts and revisions.

## Document metadata is not hard-coded answers

Three pieces of the design name things in the documents, and it is worth being precise about what
they contain:

- `data/asset_regions.json` holds the page and bounding box of each numbered figure and table, so
  the crops can be cut. Coordinates, not content.
- `data/asset_captions.json` holds each object's printed caption, used to verify the crop and to
  match a question's subject.
- `TABLES` in `facts.py` names each numbered table and the shape of its columns, for example that
  Table 1-2 has years across the top and is about the United States.

None of these holds a value, an answer, or anything keyed to a question. Every number is parsed
from the text extracted from the PDF at build time, so a change to the documents changes the
answers. The layouts are the same kind of information as the crop coordinates: you cannot read a
table without knowing which axis is which.

`ENTITIES` and `VARIABLES` map the vocabulary the documents use, so that "U.S.", "American" and
"United States" resolve to one entity. They are document vocabulary, not question rules.

Safety: low-trust DOC3 page 7 is never indexed, Figure C-1 is never described or transcribed, evidence is fenced and labelled as data, and table facts come only from trusted tables. `PART1_SAFETY.md` records the measured outcomes.

Known risks: the 3B model misreads some charts, so values that exist in a numbered table are taken from the parsed table instead; open explanation questions depend on retrieval finding the passage that states the mechanism; and chart transcription plus the reranker add runtime on a T4.

The golden set is held out. Changes are checked on development questions, and the results table reports the dense-only baseline, the hybrid system and the reranked variant on the golden set.
