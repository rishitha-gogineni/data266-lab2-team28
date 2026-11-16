# Part 3 system card (implementation, not a validated performance claim)
Five agents in a LangGraph state machine perform captioning and two visual questions, artistic restyling, conservative enhancement, and Pokemon-style generation with Part2 rank64@v2.1. The loop permits at most two revisions. Full input/output/settings/timing traces are saved. Everything runs locally with open-weight models, sequential GPU loading, and an exclusive shared GPU lock.

## Boundaries
Enhancement changes sharpness/contrast only; it cannot add or remove objects. The demo conservatively refuses transformations of realistic people. Broken inputs return clear errors. The VLM can misread text, miss prompt injections, or judge output quality incorrectly. Low CLIP scores are supporting signals, not semantic proof. Two revisions do not guarantee improvement. Safety-checker false positives can block benign cartoons. No confidential inputs should be used in public share links; sharing is off by default.

## Evaluation status
15 scenarios and 10 red-team cases are fixed in data/ before real model runs. CPU control tests use a fake backend and are not model-quality evidence. Actual scenario results, latency and memory must come from the executed notebook. Both members must fill independent human rating sheets; automatic VLM judgements must not be called human ratings.
