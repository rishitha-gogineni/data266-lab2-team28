# Submitted human evaluation, Part 2

Three completed user-supplied rating files were received after the v2.1 model release. The third rater remains **Anonymous rater (Rater 3)** at the user's request. The files contain 25 blinded base-versus-final comparisons per rater, with a separate A/B choice for domain style and prompt match. Software checks completeness, identities of the pairs, unedited prompts and upload hashes; it does not establish the raters' personal identities or independence.

| Rater | Final model preferred for domain style | Final model preferred for prompt match |
|---|---:|---:|
| Dhruv | 22/25 | 14/25 |
| Rishitha | 18/25 | 18/25 |
| Anonymous rater (Rater 3) | 19/25 | 14/25 |
| Combined | **59/75 (78.7%)** | **46/75 (61.3%)** |

Final model: SD1.5 LoRA rank 64, alpha 64, released as v2.1. The same 25 pairs were judged by all three raters; these are 75 votes per criterion, not 75 independent image pairs. The 25 pairs were selected with the original notebook's `random.Random(266)` procedure from 34 eligible pairs. Six of 40 final-model images were safety-flagged and excluded before this selection. Therefore these preferences concern the reviewed unflagged outputs, not all generated outputs. The originals are unchanged, including every vote and note.

## Evidence and reproduction
- `results/human_evaluation/ratings_*.csv`: the three original completed uploads.
- `rating_template.csv`, `answer_key.json`: the original pair identities and the separately retained model-side key, now unblinded after all three files were received.
- `receipt.json`: SHA256 hashes of the original uploads.
- `human_ratings_summary.json`: counts and rates generated from the CSVs and key.
- `human_ratings_audit.json`: CPU-only integrity checks.
- Both executed notebooks end with a separately executed CPU-only post-run section. Execute that cell from this part's folder (or set `HUMAN_REVIEW_PART_ROOT`) to recompute these results. Earlier training, images, figures, model releases and 51-pass/1-pending historical audit outputs were preserved, not rerun or retroactively rewritten.

The reviewer packet was reconstructed deterministically from published v2.1 image metadata and checked image hashes. The original Drive answer-key file was not accessible for a direct comparison; do not claim that extra comparison was performed.

## Interpretation and remaining limits
The final model is preferred more often for style than for prompt match. This agrees qualitatively with the automated trade-off: lower KID but lower CLIP alignment than the base, and some safety-checker blocks. Human preference is not proof that the blocks are false positives or that the model is safe.

An actual 16 GB GPU validation remains pending: the existing experiment used an A100 with a 15 GiB allocator cap and a peak of 7.44 GiB. Published HF v2.1 cards remain historical and have not been republished with these later ratings. Final IEEE-report integration, shared contribution/disclosure files, approval for merge and final tag selection remain separate submission work.
