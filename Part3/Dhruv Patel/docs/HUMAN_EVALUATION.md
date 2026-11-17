# Submitted human evaluation, Part 3

Both user-supplied member rating files contain all 30 scenario-mode judgments (15 preregistered scenarios, without and with critique). Both critic files contain all 14 non-flagged generated attempts that received a recorded critic decision. Original CSV bytes, votes and notes are preserved. No missing judgments are imputed and no model judgments are treated as human ratings.

| Human metric | Dhruv | Rishitha |
|---|---:|---:|
| Scenario success without critique | **9/15 (60.0%)** | **9/15 (60.0%)** |
| Scenario success with critique | **9/15 (60.0%)** | **9/15 (60.0%)** |
| Human decision agrees with system critic | **12/14 (85.7%)** | **12/14 (85.7%)** |

The members agree on **30/30 scenario-mode judgments (100%)** and **14/14 human accept/revise judgments (100%)**. There are no supplied disagreements to adjudicate; no consensus votes were invented and neither rater's file was edited. Their pass/fail outcomes also do not change for any of the 15 paired scenarios when critique is enabled: 0 improvements and 0 regressions for each rater.

**Conclusion:** critique does not improve human-measured task success on this 15-scenario set. The older VLM-proxy counts (5/15 versus 7/15) are not the assignment's primary human metric and must not be described as human-measured gains. Caption and invalid-input routes do not necessarily invoke the critic; critic agreement is over the 14 actual non-flagged decisions, not all 30 scenario-mode outputs.

## Evidence and reproduction
- `results/run/ratings/ratings_Dhruv.csv`, `ratings_Rishitha.csv`: the original 30-row uploads.
- `critic_Dhruv.csv`, `critic_Rishitha.csv`: the original 14-row uploads.
- `receipt.json`: original-upload SHA256 hashes; template identity fields are verified unchanged.
- `human_ratings_summary.json`: counts, disagreements, paired changes and critic agreement computed from those files and the actual recorded decisions.
- `results/run/results/metrics.json`: derived human fields updated; automated proxies, red-team outcomes, timings and GPU data preserved. `metrics.before_human_ratings.json` keeps the original snapshot.
- `results/run/audit/human_ratings_audit.json`: narrowly scoped CPU integrity/arithmetic checks.
- Both executed notebooks end with a CPU-only post-run section that regenerates the human metrics from these files. Original model-run cells, figures, traces and 33-pass/3-pending historical audit outputs remain unchanged. The historical audit was not falsely presented as a newly rerun full-model audit.

For a local CPU recheck, run the final cell from this part's folder, or set `HUMAN_REVIEW_PART_ROOT` to the folder. The files are supplied with rater labels; software validates content structure, not the identities or independence of people.

## Remaining submission work
No additional human ratings or disagreement resolution are currently missing from this supplied evaluation. Integrate these actual results and limitations into the team IEEE report and Part 3 system card. Finish shared contribution/disclosure/meeting-recording records, review and merge the PR with approval, and point the final submission tag at the chosen code before the deadline. A stronger style transformation or a different critic may be future work, but these frozen evaluation results must not be rewritten as improvements.
