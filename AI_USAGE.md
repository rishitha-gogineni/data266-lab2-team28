# AI usage

This file declares the AI coding assistants used on Lab 2 and what each was used for, as the
course requires. Both team members reviewed all generated code, verified expected answers against
the source PDFs, ran the notebooks, and wrote their own analysis and report conclusions.

## Tools

| Tool | Used for |
|---|---|
| Codex (OpenAI) | Part 1 architecture, initial module structure, unit tests, notebook scaffolding, library and model research |
| Claude Code (Anthropic) | Code review against the requirements, retrieval and answer logic, the table fact layer, GPU memory handling, evaluation scaffolding |

## Part 1

Codex produced the initial structure: ingestion, indexing, retrieval, the answer step, the test
suite and the notebook generator. It also researched candidate models, pinned library versions and
prompt injection defences.

Claude Code reviewed that code against the requirements and revised figure label matching,
conversation intent handling, the answer prompt, citation normalisation and the answer fallback.
It then added `src/part1/facts.py`, which parses the numbered tables and resolves revisions,
outturns and conflicts in code rather than leaving them to the language model, along with the
computed arithmetic, premise checks and provenance answers that use it.

Later rounds added chart value transcription at build time, named figure filtering, the optional
cross encoder reranker, GPU memory limits with retries after out of memory errors, and a set of
answer repairs: completing answers from checked table values, informative answers for missing
values, scoping conflict wording to the years a question names, and a retrieval bonus for
passages that define a term.

## The golden set

`data/golden_set.json` is the 25 case evaluation set reported in the results table. Claude Code
drafted candidate cases with the evidence location for each answer. Both team members then
verified every case against the PDFs and rewrote the questions in their own words. All 25
committed questions differ from the drafted candidates.

## Scope

No AI assistant was used beyond what is described here. Any further tools used before submission
must be added to this file.
