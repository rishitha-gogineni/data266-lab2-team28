# Contributions

Pair_Programming_Team_28. Both members implement and run the complete pipeline for every part, and
each can explain code written by the other.

| Member | GitHub |
|---|---|
| Rishitha Gogineni | rishitha-gogineni |
| Dhruv Patel | pateldhruv1672 |

## Part 1: multimodal RAG

### Rishitha Gogineni

- Set up the repository, the folder structure and the ignore rules, and made every commit and the
  `p1-v1.0` tag.
- Ran the pipeline on Kaggle across the submission rounds, downloaded and inspected each
  `submission.csv`, and compared answers against the three PDFs to find what was failing.
- Diagnosed and directed the answer-quality work: completing answers from the checked table
  values, informative answers for missing values, scoping conflict wording to the years a question
  names, keeping figure labels out of answers that named none, definition-aware retrieval, and the
  figure label and caption added to bare answers.
- Selected the final Kaggle submission, which scored 0.879 and placed third on the public
  leaderboard.
- Verified the chart answers against the figure crops, confirming that Figures A-4, A-5, A-6, A-7,
  B-4 and B-5 (corrected) are read correctly despite errors in the machine-read transcriptions.
- Ran the golden-set evaluation on Kaggle, rated all 75 answers for groundedness, decided the
  borderline correctness cases, and produced the results table.
- Wrote the safety record and confirmed the injection defence against the stored runs.

### Dhruv Patel

TODO: complete. Suggested areas to describe, so the split is visible rather than implied:
ingestion and figure crops, the index, retrieval and evidence selection, conversation handling,
the table fact layer, the golden set, independent groundedness rating, and running the pipeline
end to end on his own copy under `Part1/Dhruv Patel/`.

### Joint

- The 25 golden cases were verified against the PDFs and rewritten by both members. All 25
  committed questions differ from the drafted candidates.
- Both members rated groundedness independently. Their scores matched on 59 of the 75 answers and
  never differed by more than one point.

## Part 2: diffusion fine-tuning

TODO: complete once Part 2 is under way.

## Part 3: multi-agent system

TODO: complete once Part 3 is under way.

## Meeting recordings

Every knowledge-transfer session and every discussion of architecture and trade-offs is recorded,
as the team rules require.

| Date | Topic | Link |
|---|---|---|
| TODO | TODO | TODO |

## Report

TODO: who wrote which sections of the report, the Part 2 model card and the Part 3 system card.
