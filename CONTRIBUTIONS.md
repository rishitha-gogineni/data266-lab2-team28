# Contributions

Pair_Programming_Team_28. Both members implement and run the complete pipeline for every part, and
each can explain code written by the other.

| Member | GitHub |
|---|---|
| Rishitha Gogineni | rishitha-gogineni |
| Dhruv Patel | pateldhruv1672 |

## How we worked

We shared the work on all three parts equally. Each of us built and ran a complete system for
every part, so every part in this repository has two independent implementations, one under
`Rishitha Gogineni/` and one under `Dhruv Patel/`. The lab only asks the partner who is not
leading to run a working baseline, but we both wanted to be able to explain any part of the
submission in the demo, and building the thing yourself is the surest way to be able to do that.
The report calls them System A (Rishitha) and System B (Dhruv).

For Part 1 this produced two different designs. Rishitha built a plain Python pipeline with BGE
embeddings, a BM25 hybrid, reciprocal rank fusion, a cross-encoder reranker and a table-fact
parser. Dhruv built LlamaIndex retrieval behind a LangGraph answer graph with a SQLite table store
and read-only SQL. We each wrote our own 25-question golden set, which means neither system was
tuned against the other's questions, and also means the two scores are reported side by side
rather than compared. Only one submission counts on Kaggle, so we compared the two and submitted
Dhruv's version 4, which scored 0.923.

For Part 2 we used different datasets so that we were not running the same experiment twice.
Rishitha fine-tuned Stable Diffusion 1.5 on Naruto captions and compared LoRA rank 4 against rank
32, holding everything else constant so that any difference belonged to rank. Dhruv fine-tuned on
Pokemon captions with an eight-run sweep over ranks 4 to 128 plus an alpha study, selecting on a
validation split so the test set was used once. Both of us published our adapters and our 120
generated images to Hugging Face.

For Part 3 we each implemented all five agents. Rishitha built a
plain Python orchestrator over a typed shared state with 53 CPU tests against a stub backend;
Dhruv built a LangGraph state machine where each agent is a node. Each of us drove our own Part 2
adapter for the domain-style route, so the two parts stay connected within each member's work. We
each wrote our own 15 scenarios with rubrics and 10 red-team cases, and committed them before
running anything.

Most of what we learned about each other's systems came from rating them. Both of us rated the
Part 1 golden answers of both systems, both of us were raters for both Part 2 human evaluations
alongside an outside rater, and both of us judged all 15 Part 3 scenarios in both modes for each
system. Reading someone else's output closely enough to score it against a rubric turned out to be
a better way of understanding their system than reading their code.

Dhruv wrote the first full draft of the report, covering both implementations. Rishitha revised
the System A passages and added the Part 3 figure showing the edit failures. The sections below
set out who did what in each part.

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
- Selected `submission (11).csv` as the best of her own scored runs, at 0.879 against a previous
  best of 0.858. The team's final submission on the competition page is Dhruv Patel's version 4,
  which scored 0.923. On 11 November the team stood seventh on the public leaderboard, having been
  third when her run was made; that board uses about 48% of the test data and changes as other
  teams submit.
- Verified the chart answers against the figure crops, confirming that Figures A-4, A-5, A-6, A-7,
  B-4 and B-5 (corrected) are read correctly despite errors in the machine-read transcriptions.
- Ran the golden-set evaluation on Kaggle, rated all 75 answers for groundedness, decided the
  borderline correctness cases, and produced the results table.
- Wrote the safety record and confirmed the injection defence against the stored runs.

### Dhruv Patel

Drafted from `Part1/Dhruv Patel/README.md` and the commit history. Dhruv to confirm or correct.

- Built a complete second implementation under `Part1/Dhruv Patel/`: LlamaIndex retrieval behind
  one shared contract, with Qwen3-Embedding-0.6B dense search, BM25, reciprocal rank fusion, exact
  label lookup and the Qwen3-Reranker-0.6B.
- Started a second retrieval track on RAG-Anything and LightRAG and stopped it on 14 November when
  its graph build projected about 134 minutes, over the 90-minute Kaggle limit.
- Wrote the ingestion with pdfplumber, keeping exact figure and table labels including the
  `(corrected)` variants, page numbers and trust levels, and quarantining Appendix C to a file
  that never reaches the evidence registry.
- Built the SQLite table store and the read-only SQL agent so table values are queried rather than
  read off charts, with arithmetic computed in code.
- Built the LangGraph answer graph: turn classification, revision over outturn over forecast
  resolution, conflict handling by trust order, and a final checker that can send a question back
  to retrieval at most twice.
- Generated the Kaggle notebook from `src/part1` with the source inline by stage, and added a test
  that fails if the notebook differs from what the builder produces, so the graded notebook and the
  tested code cannot drift apart.
- Diagnosed the first failed Kaggle run, where the BM25 library reserved GPU memory through JAX and
  the models no longer fit, and fixed it in `e211dc7`.
- Ran the graded notebook on Kaggle: version 2 scored 0.923 on a T4 in 21.5 minutes at 10.9 GiB
  with no errors, version 3 failed on an inlining bug he found and fixed, and version 4 reproduced
  version 2's 40 rows byte for byte. Version 4 is the team's selected final submission.
- Wrote 30 development questions from the PDFs before tuning, and froze a 23-question selection set
  and a 15-question final set, the latter scored once.
- Committed his own 25-question golden set before evaluation and compared the dense baseline with
  the final system on frozen code.
- Rated the golden answers independently, and wrote the Appendix C safety analysis, including four
  targeted probe questions and the scan over all 94 saved answers.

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

Drafted from `Part2/Dhruv Patel/README.md` and the commit history. Dhruv to confirm or correct.

- Built a complete second implementation under `Part2/Dhruv Patel/` on the Pokemon BLIP captions,
  driven by one YAML configuration, with the whole part in a single executed notebook.
- Cleaned the dataset and split it at seed 266 into 685 training, 64 validation and 84 test images,
  keeping each near-duplicate family on one side of the split so a test image cannot have a twin in
  training.
- Fixed 20 evaluation prompts before training and recorded their hash.
- Ran an eight-run sweep: ranks 4 to 128 with alpha equal to rank, then alpha halved and doubled at
  the best rank, every run on the same 4,000-step budget with EMA, min-SNR loss weighting, caption
  dropout and cached latents.
- Selected on the validation split alone, by KID and then CLIP, taking only the two finalists to the
  test set so it was touched once. Rank 64 was selected by the preregistered rule.
- Found during the run that images blacked out by the safety checker were still being scored, which
  had distorted the earlier ranking, and re-released as `v2.1` scoring unflagged images only and
  reporting the flag counts.
- Logged GPU-hours and peak memory for every run: 0.222 GPU-hours for the final run, 1.86 for the
  whole sweep, and a peak of 7.44 GiB.
- Wrote a separate audit notebook that recomputes the split, the prompts, the budgets and the
  metrics from the saved files with independent code.
- Published the adapters and the 120 generated images to Hugging Face, keeping `v1.0` and `v2.0` as
  tags rather than overwriting them, and kept the first attempt at ranks 4 and 16 in `archive_v1/`
  for comparison.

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

Drafted from `Part3/Dhruv Patel/README.md` and `Part3/Dhruv Patel/CONTRIBUTIONS.md`. Dhruv to
confirm or correct.

- Built a complete second implementation under `Part3/Dhruv Patel/`: five agents as nodes of one
  LangGraph state machine over a typed shared state, with conditional edges for the routes, a
  counter enforcing the two-revision cap, and a JSON trace written for every request.
- Loaded models one at a time so the whole graph fits inside a 16 GB budget.
- Used SD 1.5 img2img for style, his own Part 2 rank-64 adapter at `v2.1` for the domain style, and
  a non-generative enhancement filter so no object can be added or removed on that route.
- Committed 15 scenarios with their rubrics and 10 red-team cases before any model ran, and ran
  every scenario twice, with the critic and without, on an RTX 5080 laptop GPU.
- Found and fixed schema echo, routing, enhancement and safety-checker problems in smoke runs
  before the graded run.
- Built the Gradio app and tested it with the real models through Gradio's own client on six
  requests.
- Wrote an audit notebook that re-checks the saved run.
- Rated all 15 scenarios in both modes and the critic decisions independently, and read the Part 3
  implementation in `Part3/Rishitha Gogineni/` as a reference without reusing its code, outputs,
  scores or ratings.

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

## Design choices

For Part 1, we spent a lot of time deciding how to find the right evidence in the PDFs. Dense
retrieval could find a passage even when a question used different wording, but exact figure
labels, years, and table entries mattered too. That led us to combine dense retrieval with BM25
and rerank the results. We then took different approaches to answering: one system used a direct
Python pipeline with a table fact parser, while the other used LlamaIndex, a LangGraph answer
flow, and a SQLite store for table values. In both, we kept document and page references with the
evidence, calculated arithmetic in code, and kept the untrusted appendix out of the material used
for answers. We also explored RAG-Anything and LightRAG, but dropped that track on 14 November
when its graph build was projected to take about 134 minutes against Kaggle's 90-minute limit.

We made a deliberate choice about evaluation as well. Sharing one golden set of 25 questions would
have been easier, but after tuning against the same questions, the two systems' scores would be
harder to interpret. We wrote separate sets and reported the results side by side rather than
treating them as directly comparable. Kaggle allowed one selected submission for the team, so we
compared our best public runs, 0.879 and 0.923, and chose Dhruv's version 4.

For Part 2, we chose different datasets, Naruto and Pokemon, so the two experiments would give us
different things to investigate. Our model-selection approaches were different too. One comparison
kept the training settings fixed and changed only the LoRA rank from 4 to 32. The other ran a
wider rank and alpha sweep and selected a model using validation data. We also had to think
carefully about evaluation when the safety checker blocked generated images. Those images could
not simply be treated as ordinary outputs without affecting the metrics.

For Part 3, the main design question was how to make five agents work together while keeping their
decisions easy to follow. One version used a plain Python orchestrator with a typed shared state;
the other used LangGraph with conditional paths between agents. Both recorded what happened to
each request, reused our Part 2 adapters for the domain-style route, and managed model loading to
fit the GPU budget. The lab caps the revision loop at two attempts, which matters because a critic
can otherwise keep sending an image back for changes. We also ran scenarios with and without the
critic rather than assuming it helped. One recorded edit reduced prompt alignment, so the
comparison had to account for cases where the extra step made the result worse.

## Knowledge transfer

Once the systems were running, we walked each other through the decisions that were difficult to
understand from code alone. Rishitha explained the table fact parser and why arithmetic is done in
code, the typed state and backend interface that let 53 tests run on CPU, and why her Part 2
experiment changed nothing except LoRA rank. She also explained the revision-cap problem in Part 3
and why the original critic-agreement figure needs a caveat. Dhruv explained how his LangGraph
answer flow returns to retrieval when a check fails, how the SQLite table store and read-only SQL
agent handle numerical questions, and how the notebook builder keeps the Kaggle notebook aligned
with the tested source. He also went through the eight-run sweep, the alpha study, and the
safety-checker scoring error that led to the v2.1 release.

Rating each other's outputs helped us understand the systems in a different way. We both reviewed
the Part 1 golden answers, took part in both Part 2 human evaluations with an outside rater, and
judged the Part 3 scenarios in both modes for each system. Scoring an answer against a rubric
often made us go back and ask why the system produced it.

## Meeting recordings

The knowledge-transfer sessions and the discussions of architecture and trade-offs are recorded
and kept together in one folder:

https://drive.google.com/drive/folders/1BRcWx-rAEnyItK6OJz0UM8Fj9gH_R6u_?usp=sharing

## Report

Dhruv Patel wrote the first full draft of the report, including the LaTeX source, the Graphviz
architecture diagrams and the figures taken from the executed notebooks. Rishitha Gogineni
corrected the AI-use paragraph in Section V so that it states each member's declaration
separately rather than one blanket practice.

Each member wrote the cards for their own system: the Part 2 model card on each adapter's
Hugging Face repository, and the Part 3 system card in each member's `docs/` folder, both of
which the report summarises.

Rishitha Gogineni revised every System A passage: the Part 1 design, results, baseline comparison
and the two safety passages; the Part 2 data, method, results, failure modes and safety analysis;
and the Part 3 design, results, system card and red-team notes. She also built the Part 3 figure
showing the three edit failures, from the inputs and the accepted outputs of her recorded run, and
corrected the Section V wording so it matches each member's `AI_USAGE.md`.

The System B passages were revised on 17 November as well: the Part 1 ingestion, retrieval, answer
graph and notebook paragraphs, the Part 2 data and method, and the Part 3 design, results,
efficiency and system card. The Part 1 results paragraph was also extended to report the dense
baseline comparison once both members had rated those 25 answers. No number was changed anywhere
in that pass; every numeral in the source was compared before and after.

Dhruv Patel to read the revised System B passages and confirm them as his own words before
submission, as C3.1 requires.
