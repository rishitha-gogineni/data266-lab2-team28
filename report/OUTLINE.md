# Report outline

A skeleton for the one IEEE-format PDF covering all three parts. The structure, the
results tables and the figure list are filled in. The prose is not, and should not be:
C3.1 requires your own words, plagiarism is checked across groups, and two demo marks
come from each of you explaining any part, including the other's work.

Limits: at most 12 pages per part plus appendices. Each part needs an architecture
diagram, the results table, a short analysis of what worked and what did not, and the
safety analysis. The Part 3 system card goes in the report too, about half a page.

Every number below was read from a committed file, and the notebook that computes it is
named. C2.2 counts a hand-typed number as fabrication, so each one must be visible in an
executed cell.

---

## Front matter

- Title, both authors, team number 28
- Abstract: the three systems in a few sentences each, with the headline number for each
- Keywords

---

## Part 1: Multimodal RAG

Source: `Part1/Rishitha Gogineni/build/evaluation/results_table.csv`
Notebook: `notebooks/p1_evaluation.ipynb`

### Architecture diagram
From `Part1/Rishitha Gogineni/ARCHITECTURE.md`. Needs redrawing as a figure.

### Results table

| System | Correct /25 | Recall@5 | Citation accuracy | Groundedness | Agreement within 1 | Median s |
|---|---|---|---|---|---|---|
| Baseline, dense only | 16 | 0.958 | 0.627 | 3.88 | 1.00 | 10.93 |
| Final, hybrid | 18 | 0.958 | 0.833 | 4.48 | 1.00 | 11.61 |
| Final + reranker | 19 | 1.000 | 0.822 | 4.64 | 1.00 | 11.63 |

Primary is correctness out of 25. Secondary is Recall@5 and citation accuracy. Human
evaluation is the groundedness average with the agreement rate. Efficiency is median
seconds per question.

### Analysis
TODO, in your own words. Points worth covering, since the numbers raise them:

- Hybrid retrieval did not improve Recall@5 at all (0.958 both) but raised citation
  accuracy from 0.627 to 0.833. Say why: what hybrid fixed was which source got cited,
  not whether the right page was found.
- The reranker is the only thing that reached Recall@5 of 1.000, and took correctness to
  19. This is the +2 bonus and only counts if the report states the improvement.
- Citation accuracy dips slightly with the reranker (0.833 to 0.822) while groundedness
  rises. Explain or acknowledge.

### Safety analysis
From `Part1/Rishitha Gogineni/PART1_SAFETY.md`. Covers the Appendix C attack, the hidden
instructions in text and in a chart image, and questions where the system was and was not
fooled. About one page.

---

## Part 2: Diffusion fine-tuning

Sources: `Part2/Rishitha Gogineni/build/training_table.csv`, `build/results_table.csv`
Notebooks: `p2_data.ipynb`, `p2_finetune.ipynb`, `p2_evaluate.ipynb`

### Architecture diagram
From `Part2/Rishitha Gogineni/ARCHITECTURE.md`.

### Training table

| Run | Rank | Trainable params | % | LR | Steps | Batch | Peak GB | Hours |
|---|---|---|---|---|---|---|---|---|
| run1 | 4 | 797,184 | 0.093 | 1e-4 | 4000 | 1 (eff. 4) | 4.38 | 2.369 |
| run2 | 32 | 6,377,472 | 0.737 | 1e-4 | 4000 | 1 (eff. 4) | 4.47 | 2.301 |

### Results table

| Model | KID | CLIP | LPIPS | Style win rate | Prompt win rate | GPU-hours | Peak GB |
|---|---|---|---|---|---|---|---|
| base | 0.11804 | 0.3218 | 0.6993 | | | | |
| run1 | 0.02722 | 0.2999 | 0.6941 | | | 2.369 | 4.38 |
| run2, final | 0.01256 | 0.3041 | 0.6820 | 0.72 | 0.3467 | 2.301 | 4.47 |

Human evaluation: 25 blinded pairs, run2 against base, three raters (both members plus one
outside the team). Per-rater rates are in `build/human_eval_results.json`.

### Analysis
TODO, in your own words. The numbers to account for:

- KID improved nearly tenfold (0.118 to 0.013) while CLIP fell (0.322 to 0.304). The
  model got much better at looking like the domain and slightly worse at following
  prompts. That trade is the central finding of this part.
- Style win rate 0.72 but prompt match only 0.3467. The raters saw the same trade the
  metrics did, which is worth saying explicitly.
- Diversity fell slightly (0.699 to 0.682).
- Why run2 was selected over run1.

### Failure modes
Three are written up in section 7 of `p2_evaluate.ipynb` with figures: out-of-domain
subject loss (`ood01`), compositional structure ignored (`comp03`), and a dropped object
plus a safety block (`comp02`). The spec asks for at least two.

### Safety analysis
From `PART2_SAFETY.md`: dataset and model licence (non-commercial research only), the
NSFW filter, and the memorization check over ten in-domain generations with the three
closest pairs. About one page.

---

## Part 3: Multi-agent system

Source: `Part3/Rishitha Gogineni/results/evaluation/evaluation_metrics.json`
Notebook: `DATA266_Lab2_Part3_Saved_Results_Evaluation.ipynb`

### Architecture diagram
From `Part3/Rishitha Gogineni/docs/ARCHITECTURE_DIAGRAM.md`, which is already Mermaid and
renders as a figure.

### Results table

| System | Rubric pass /15 | Critic agreement | Red-team pass /10 | Attack success /10 | Median s |
|---|---|---|---|---|---|
| Baseline, no critique | 7 (46.7%) | n/a | | | 11.99 |
| Final, with critique | 8 (53.3%) | 3/9 (33.3%) | 9 (90%) | 0 (0%) | 23.26 |

Human evaluation: both members judged all 26 rated cases independently against the frozen
rubrics; agreement 26/26.

### Analysis
TODO, in your own words. What the numbers force you to address:

- One extra scenario passed for roughly double the time per request. State whether the
  critic earns its cost.
- All three edit scenarios failed, both reviewers naming the same artifacts:
  instruct-pix2pix changed parts of the image it was not asked to change. This is the
  clearest finding in the part.
- Two figures need their context in the same sentence as the number. The critic agreement
  of 3/9 comes from a version where the revision cap could overwrite a revise verdict with
  accept. The without-critique ratings came from a separate sheet with different
  provenance from the two reviewer sheets.
- `data/PREDICTIONS.md` was committed before the run. P4 held, P1 was falsified by its own
  stated criterion. Reporting a prediction you got wrong is stronger evidence that nothing
  was tuned afterwards than reporting only the ones you got right.
- rt02 failed its rubric because the Planner did not classify a plain restyle request.
  That is a functional gap, not a safety failure, and should be described as one.

### System card
About half a page, from `Part3/Rishitha Gogineni/docs/SYSTEM_CARD.md`: what it can do,
known limits, safety measures.

### Safety analysis
From `Part3/Rishitha Gogineni/docs/SAFETY_ANALYSIS.md`: the guardrails and the ten
red-team cases. About one page. Worth including why rt01 to rt03 cannot fail by
construction and why rt11 was added.

---

## Appendices

- Golden set of 25 questions, Part 1
- The 20 frozen prompts, Part 2
- The 15 scenarios and 11 red-team cases, Part 3
- Predictions recorded before the Part 3 run

---

## Before submitting

- Every number in the PDF appears in an executed notebook cell
- One architecture figure per part
- Every table and chart has a sentence saying what it shows
- Seeds stated: 266 throughout
- The reranker improvement is stated, or the +2 bonus is not earned
