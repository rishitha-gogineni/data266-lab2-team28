# Post-evaluation code changes

The saved 41-request experiment was run using a CLIP-compatible patch derived from commit `c01b638`. It predated the later Gradio corrections. The original data, rating files, and traces are unchanged.

The **current** source makes three changes: `agents/critique.py` keeps a `revise` verdict even at the revision cap; `orchestrator.py` ends after two revisions without presenting that verdict as an acceptance; and `agents/prompting.py` puts the requested style ahead of the description for style changes. The Gradio app also uses memory-managed model loading so it can run on a T4. The extra CPU regression tests added to the review package check the code paths, not live image-model quality.

Do not report the 41-case success rates or old critic agreement as measurements of the newer code. The later Gradio demo and strength-0.80 test are separate evidence. A new full GPU run would be needed to measure the updated source on all 41 requests; it is not necessary just to finish documenting the historical evaluation.
