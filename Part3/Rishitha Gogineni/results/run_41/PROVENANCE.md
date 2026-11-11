# What produced these results

Read this before quoting any number from this folder.

## The code that ran

The run was made from a patched copy of commit `c01b638`, not from that commit as
committed. The patch reads CLIP image and text features through `pooler_output`, which
the pinned transformers version requires; without it the features come back wrapped and
the scores are wrong. `BUNDLE_as_run.json` records a SHA-256 for each of the 42 files that
ran, so the exact source can be identified rather than inferred.

The patch has since been committed, along with three other changes made while building the
Gradio demo. The source in `src/` is therefore not the source that produced these numbers.
`../../docs/POST_EVALUATION_UPDATE.md` lists what changed.

## Which numbers carry a caveat

The critic's recorded verdicts were affected by the revision cap. In the version that ran,
reaching the cap could overwrite a `revise` with an `accept`, which is visible in the
traces: the last critique step of `sty01` reads `accept at CLIP 0.35767` while its own
detail records `said: revise`. The critic agreement of 3 of 9 has to be quoted with that
limitation. The behaviour has since been changed and a test holds it in place.

The without-critique ratings in `../evaluation/DATA266_Part3_Baseline_Review.csv` came
from a sheet whose first draft was AI-assisted and then reviewed. That is a different
provenance from the two reviewer sheets in `ratings/`, which cover the with-critique and
red-team cases. The 46.7% and the 53.3% should not be presented as if they were produced
the same way.

## What is not a controlled comparison

The strength test in `../demo/gradio_strength_test/` ran with `PART3_STRENGTH=0.80` while
`config.py` defaults to 0.60. Nothing else was held constant, so it shows what that
setting looked like, not what it is worth.

The Gradio demo traces in `../demo/` were recorded later, on a T4, with the changed code.
They are separate evidence and do not belong in the 41-request totals.

## What is unchanged

The records, traces, images and rating sheets in this folder are as the run wrote them,
apart from removing 26 byte-identical duplicate images and renaming six intermediates from
their request ids. Every `output_image` field in `results/results.json` still resolves,
which was checked after the rename. No weights or training data are stored here; the Part
2 LoRA loads from Hugging Face.
