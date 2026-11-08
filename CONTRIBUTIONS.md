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

### Rishitha Gogineni

- Built the pipeline under `Part2/Rishitha Gogineni/`: data preparation with perceptual
  de-duplication and a seeded 90/10 split, the LoRA training loop over the UNet attention
  projections, generation, and the evaluation module.
- Froze the 20 evaluation prompts and their hash before either run started, so the measurements
  could not be chosen to suit the results.
- Trained both runs on a Colab T4 at float16, holding all eleven settings identical except the
  LoRA rank, so the rank 4 and rank 32 comparison is controlled.
- Measured the four required quantities on all three models: KID against the held-out test
  images, CLIP score, LPIPS diversity between seeds, and GPU-hours with peak memory.
- Found that the three models had different numbers of usable images after safety blocking, which
  made the KID values not directly comparable, and recomputed KID over the 12 prompt/seed pairs
  usable in every model.
- Designed the blinded human evaluation: 25 pairs with randomised sides and the answer key in a
  separate file, and rated one of the three sheets.
- Published both adapters and the 120 generated images to Hugging Face and wrote the model cards.
- Wrote the safety analysis covering the dataset licence, the safety-checker blocking counts and
  the memorization check, and made every Part 2 commit and the `p2-v1.0` tag.

### Dhruv Patel

TODO: complete. Suggested areas to describe, so the split is visible rather than implied: the
training loop and scheduler on his own copy under `Part2/Dhruv Patel/`, the metric
implementations, running the pipeline end to end independently, and the review of the rank
comparison.

- Rated one of the three blinded human evaluation sheets, scoring 17 of 25 for domain style and 8
  of 25 for prompt match.

### Joint

- Three raters judged the same 25 blinded pairs. The fine-tune won on domain style for 54 of the
  75 judgements (72%) and on prompt match for 26 (34.67%), and the three raters agreed closely:
  80%, 68% and 68% on style.
- Run 2 at rank 32 was chosen as the final model by both members, on its lower KID and its higher
  style preference.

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
