# Changes made after the run

The 41-request run used a patched copy of commit `c01b638`. The patch read CLIP features
through `pooler_output`, which the pinned transformers requires. The records, ratings and
traces from that run are unchanged and stay as they are.

The source has since changed in four places:

- `agents/critique.py` keeps a `revise` verdict even at the revision cap.
- `orchestrator.py` ends after two revisions without presenting that verdict as acceptance.
- `agents/prompting.py` puts the requested style ahead of the description for style
  changes, and records the whole prompt in the trace rather than the first 80 characters.
- `app.py` loads models one at a time so the demo fits on a T4.

Do not report the recorded success rates or critic agreement as measurements of this code.
Measuring the current source would need a fresh run of all 41 requests, which is not
required to finish documenting the recorded one.
