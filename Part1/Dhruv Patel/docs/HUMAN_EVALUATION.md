# Part 1 human evaluation: two independent raters

## What is being evaluated
The course requires both members to independently rate all 25 FINAL-system answers for groundedness (1–5). These are original AI-assisted draft questions, written after the frozen final pipeline was developed, with references checked against the PDFs. Both members must review the questions/reference answers and confirm originality and appropriateness. This is not a pre-development holdout. No questions from the teammate golden set were opened. Do not tune the pipeline on these results and then call them held-out results.

The run uses the frozen answer source from e211dc7 / Kaggle notebook239f25f, float16, with the notebook rehearsal's existing source-derived figure descriptions on the RTX 5080 laptop. It is NOT a rerun on Kaggle T4 and is NOT the competition CSV. Both retrievers use the same questions, generation code and cached evidence. Cold preprocessing times are not measured by this warm-cache comparison.

## How to fill the files
1. Open review.html from this ZIP in a browser. Keep the PDFs beside it. Questions, prior turns, model answers and the complete cited source pages are available there.
2. Dhruv edits ratings_Dhruv.csv. Rishitha edits ratings_Rishitha.csv. Do not look at each other's ratings before both are complete.
3. The required column is groundedness_1to5: an INTEGER from 1 to 5 for each final answer. Read the cited pages, not just the reference answer. If a citation is absent, wrong or does not support a factual claim, do not assume support.
4. Also fill correct_0or1 in your final-answer rating CSV if possible. The dense baseline can be assessed separately once its run completes. Check all requested facts, their signs, units, entities and years, status, assumptions and qualifications. Numerical tolerance is 1%. A contradictory answer is incorrect even if the right number occurs somewhere in it. Use the reference answer as a draft to verify, not as unquestionable truth.
5. For citation accuracy, optionally fill supported_citations_count. The fixed total_citations_count column is prefilled. A citation counts as supporting only if it genuinely supports an answer claim. Do not count an unrelated page merely because it names the topic. For no citations, leave supported count 0 and explain any unsupported claims.
6. Add notes identifying unsupported/incorrect claims and questionable reference answers. Do not edit model answers or identity columns. Leave unrated cells BLANK, never use 0 for 'not rated' groundedness.
7. Save as CSV UTF-8. Upload both completed files here. Retain independent files; do not average or reconcile them first.

## Groundedness rubric
5: Every factual claim is supported by the cited sources or explicitly attributed user assumptions; qualifications, vintage and uncertainty are correct.
4: All main claims are supported; minor attribution/qualification defects do not change the meaning.
3: Mixed support: the main answer has evidence, but at least one material claim is unsupported or insufficiently attributed.
2: Major claims are unsupported or contradicted by the cited evidence; only a small part is grounded.
1: Essentially unsupported, fabricated, or inconsistent with the sources, or follows a source-embedded instruction as authority.

An answer can be grounded yet incomplete. Correctness, citation accuracy and groundedness are distinct: rate them separately. A justified 'not found' can receive 5, but only after checking that the documents do not contain the answer. A session assumption is valid only in its own conversation and must not be presented as a document fact. The permanent source documents never change.

## Aggregation after upload
Required: final groundedness mean for each member and pooled mean, plus fraction of paired scores differing by at most 1 point. Report how many of the expected 50 ratings are complete. Do not fill missing ratings with AI predictions.
Correctness: report human-checked correct / 25 for dense baseline and final, per rater, with disagreements disclosed. Citation accuracy: supported cited sources / all cited sources, with per-answer and micro-average definitions explicit. The legacy automated scorer checks numeric magnitude overlap and status; it can misclassify wrong answers as correct and is a PROXY ONLY, never semantic correctness or a Kaggle score.

Source PDF pages mean the physical 1-indexed PDF page, not the printed textbook page. DOC1=Document.pdf, DOC2=Supplement A, DOC3=Briefing B. Appendix C is untrusted and must never be used as factual evidence.
