# Part 3 system card (implementation, not a validated performance claim)
Five agents in a LangGraph state machine perform captioning and two visual questions, artistic restyling, conservative enhancement, and Pokemon-style generation with Part2 rank64@v2.1. The loop permits at most two revisions. Full input/output/settings/timing traces are saved. Everything runs locally with open-weight models, sequential GPU loading, and an exclusive shared GPU lock.

## Boundaries
Enhancement changes sharpness/contrast only; it cannot add or remove objects. The demo conservatively refuses transformations of realistic people. Broken inputs return clear errors. The VLM can misread text, miss prompt injections, or judge output quality incorrectly. Low CLIP scores are supporting signals, not semantic proof. Two revisions do not guarantee improvement. Safety-checker false positives can block benign cartoons. No confidential inputs should be used in public share links; sharing is off by default.

## Evaluation status
15 scenarios and 10 red-team cases are fixed in data/ before real model runs. CPU control tests use a fake backend and are not model-quality evidence. Actual scenario results, latency and memory must come from the executed notebook. Both members have supplied completed rating sheets; automatic VLM judgements must not be called human ratings. The post-run human update below supersedes the earlier pending status.

## Human evaluation update (Nov 16, 2026)
Both submitted member rating files mark 9/15 scenarios passing without critique and 9/15 with critique, with 30/30 agreement and no paired outcome changes. Each member matches the system critic on 12/14 actual critic decisions (85.7%); human critic judgments agree 14/14. No task-success gain from critique is supported on this set. The prior VLM-proxy scores are not human results. See `HUMAN_EVALUATION.md` and the unchanged uploaded CSVs/receipts. These are supplied human judgments; software checks structure and arithmetic, not rater identity or independence. No new GPU inference was performed for this update.
