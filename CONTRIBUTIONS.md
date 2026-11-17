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
- Selected the final Kaggle submission, `submission (11).csv`, which scored 0.879 against a
  previous best of 0.858. It is ticked as the final submission on the competition page. The
  team stood seventh on the public leaderboard on 11 November, having been third when the
  run was made; that board uses about 48% of the test data and changes as other teams
  submit.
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

### Rishitha Gogineni

- Built the system under `Part3/Rishitha Gogineni/`: the five agents, the pydantic shared state
  and JSON trace, the orchestrator holding the single revision loop, and the model backends.
- Checked model compatibility on Colab before writing the pipeline, confirming that Qwen2.5-VL-3B,
  Stable Diffusion 1.5 with the Part 2 rank 32 adapter, instruct-pix2pix and CLIP all load inside
  12.40 GiB of the 22.03 GiB available, and that 256 LoRA tensors attach.
- Ran the single-image smoke test through generate, critique, edit and score, which produced the
  finding the evaluation was then designed around: the critic's edit lowered prompt alignment from
  0.36364 to 0.34848 while leaving structure intact at 0.8741, so a revision can make a result
  worse.
- Wrote the 15 scenarios and the 11 red-team cases with their pass rubrics, and committed them
  with the test images before any case was run, so the Git timestamp shows the rubrics were not
  fitted to the results.
- Recorded four predictions before the run with the observation that would falsify each one. P4
  held and P1 was falsified by its own stated criterion, and both are reported as found.
- Sourced the test images, checking each licence through the Commons API rather than assuming it,
  and recorded every source and hash.
- Ran the 41-request experiment on Colab: 15 scenarios with the critic, the same 15 without, and
  the 11 red-team cases.
- Diagnosed the CLIP incompatibility that the run hit, where the pinned transformers returns
  wrapped feature objects, and patched the backend so the scores were correct.
- Rated all 26 judged cases against the frozen rubrics.
- Found and fixed the revision-cap behaviour, where reaching the limit overwrote the critic's
  revise verdict with accept, which is why the recorded critic agreement is reported with a
  caveat.
- Built the Gradio demo app and tested it on a T4, loading one model at a time to stay inside its
  memory.
- Wrote the system card, the red-team safety analysis and the architecture documentation, and made
  every Part 3 commit and the `p3-v1.0` tag.

### Dhruv Patel

TODO: complete. Suggested areas to describe, so the split is visible rather than implied: running
the pipeline end to end on his own copy under `Part3/Dhruv Patel/`, the agents or routes he
implemented there, his independent rating of the 26 cases, and his review of the orchestration and
the safety boundaries.

### Joint

- Both members judged all 26 rated cases independently against the rubrics committed before the
  run, and agreed on every case. The rubrics were written to be decidable, with closed object
  lists for the caption cases and numeric thresholds for the style cases, which is why agreement
  is high.
- Across the three parts there was no case that needed resolving. In Part 1 both members rated
  groundedness on every final answer and never differed by more than one point, matching exactly
  on 59 of 75. In Part 3 both judged all 26 rated cases and agreed on every one. In Part 2 the
  three raters did differ on individual pairs, most often on prompt match; those ratings were
  deliberately not reconciled, because the measure is the blinded win rate over all 75
  judgements, so each rater's sheet is reported as recorded.

## Meeting recordings

Every knowledge-transfer session and every discussion of architecture and trade-offs is recorded,
as the team rules require.

| Date | Topic | Link |
|---|---|---|
| TODO | TODO | TODO |

## Report

Dhruv Patel wrote the first full draft of the report, including the LaTeX source, the Graphviz
architecture diagrams and the figures taken from the executed notebooks. Rishitha Gogineni
corrected the AI-use paragraph in Section V so that it states each member's declaration
separately rather than one blanket practice.

Each member wrote the cards for their own system: the Part 2 model card on each adapter's
Hugging Face repository, and the Part 3 system card in each member's `docs/` folder, both of
which the report summarises.

TODO: both members still have to read the whole report and put it in their own words, then
record here which sections each one rewrote.
