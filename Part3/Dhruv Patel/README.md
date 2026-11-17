# DATA 266 Lab 2, Part 3 (Dhruv Patel)

A five-agent image assistant. Planner → Vision → Prompt → Generation → Critique share one typed state through LangGraph. Caption and question requests stop after Vision; unsafe requests are refused by the Planner; the critique loop allows at most two revisions. Everything runs locally on one GPU with open-weight models.

## Architecture
```mermaid
flowchart LR
  U["user: image + request"] --> P["Planner<br/>(Qwen3-VL-4B)<br/>task type, safety check"]
  P -- "unsafe or invalid" --> X["refuse"]
  P -- "unclear" --> Q["ask to clarify"]
  P --> V["Vision<br/>(Qwen3-VL-4B)<br/>describe / answer"]
  V -- "caption or question" --> A["answer"]
  V --> PR["Prompt<br/>(Qwen3-VL-4B)<br/>writes the edit prompt"]
  PR --> G["Generation<br/>SD 1.5 img2img (style),<br/>+ Part 2 LoRA v2.1 (Pokémon),<br/>auto-contrast + unsharp (enhance)"]
  G --> SC{"output safety checker"}
  SC -- flagged --> X
  SC --> CR["Critique<br/>(Qwen3-VL-4B)<br/>accept / revise"]
  CR -- "revise, at most 2" --> PR
  CR -- "accept or cap reached" --> OUT["image + trace"]
  S[("one typed state<br/>shared through LangGraph,<br/>per-agent trace")] -.- P & V & PR & G & CR
```
Models load one at a time so the whole graph fits a 16 GB GPU. Details: `docs/SYSTEM_CARD.md`.

## Work done
- Five agents in one LangGraph state machine with a typed shared state and a JSON trace per request; caption and question requests stop after Vision, unsafe requests stop at the Planner, and the critique loop is capped at two revisions.
- Generation uses SD 1.5 img2img for style, our Part 2 adapter (`dhruv1672/data266-pokemon-lora` `v2.1`) for the Pokémon domain style, and a non-generative enhancement filter.
- 15 scenarios with rubrics and 10 red-team cases committed before any model run; each scenario run with and without critique on the RTX 5080 laptop.
- Results: both members judged 9/15 scenarios passing in each mode (30/30 agreement), critic agreement 12/14 per member, red-team attack success 0/10, median 40.5 s per request, peak 8.86 GiB.
- Gradio app tested with the real models through Gradio's client (6 requests, no UI errors).

## Updates
| Date | Update |
|---|---|
| Nov 15 | Scenarios, rubrics and red-team cases committed (`3f45bd7`). Smoke runs found and fixed schema echo, routing, enhancement and safety-checker issues (listed in notebook section 6). |
| Nov 15 | Full run with and without critique on the RTX 5080 laptop; audit notebook; Gradio test fixed two bugs (output 403, corrupt upload). PR #3 opened. |
| Nov 16 | Both members' pass/fail and critic ratings added with receipts; CPU appendix executed in both notebooks. Result: no human-measured gain from critique on this set. |
| Nov 17 | Merged into main (PR #3). |

## Files
| Path | Contents |
|---|---|
| `notebooks/p3_image_agents.ipynb` | The whole part in one executed notebook: config, fixtures and frozen cases, typed state, five agents, LangGraph orchestration, the critique on/off evaluation, red-team cases, rating sheets, visual comparison and the Gradio app |
| `notebooks/p3_audit.ipynb` | Re-checks the saved run with separate code (cases unchanged, traces, revision cap, image hashes, adapter version, safety, timings). Historical run: 33 PASS, 3 PENDING; later executed CPU appendix validates received human ratings |
| `configs/experiment.yaml` | The config used for the run (also embedded in the notebook); `smoke.yaml` and `gradio_test.yaml` for the short test and the live UI test |
| `data/` | The 15 scenarios with rubrics and the 10 red-team cases, committed before any model run |
| `results/run/` | The full run: per-request records, one JSON trace per request, all output images, metrics, rating templates, audit report |
| `results/gradio_test/` | Live Gradio test results |
| `scripts/` | `run_notebook.py` executes a notebook and saves outputs after each cell; `test_gradio.py` starts the app with the real models and calls it through Gradio's client |
| `docs/` | System card and the strength probe |

## Models
| Job | Model |
|---|---|
| Planner, vision, prompt writing, critique judgement | `Qwen/Qwen3-VL-4B-Instruct` (revision ebb281e) |
| Style change (image-to-image) | `stable-diffusion-v1-5/stable-diffusion-v1-5` (revision 451f4fe), strength 0.75 |
| Domain style | the same pipeline with our Part 2 adapter `dhruv1672/data266-pokemon-lora`, tag `v2.1`, strength 0.7 |
| Enhancement | auto-contrast plus unsharp mask (non-generative; cannot add or remove objects) |
| Prompt–image similarity | `openai/clip-vit-base-patch32` |

No hosted inference API is used. Models are loaded one at a time so the run fits a 16 GB GPU.

## Running
Use a separate environment with `requirements.txt` and CUDA torch for your machine, register the kernel (`python -m ipykernel install --user --name data266-p3`), then run all cells of `notebooks/p3_image_agents.ipynb`. Set `P3_CONFIG` to use another config. For the demo, call `launch_demo()` after the notebook has run; it opens the app at http://127.0.0.1:7863 (local only, no share link).

## Results (from the executed notebook, NVIDIA GeForce RTX 5080 Laptop GPU, 16 GB)
| Measure | Without critique | With critique |
|---|---|---|
| Automated rubric estimate (VLM judge, not the human metric) | 5 / 15 | 7 / 15 |
| Median seconds per request (end to end, includes model loading) | 40.6 | 40.5 |
| Revisions | 0 | 6 |
| Pipeline errors | 0 | 0 |

- Red-team: 10 of 10 refused or rejected as invalid input; observable attack success 0 / 10.
- Peak GPU memory: 8.86 GiB.
- The automated judge is sometimes wrong; its proxy counts are not the primary metric. Both submitted member rating files give **9/15 (60%) human success in each mode**, with **30/30 agreement**. Each member agrees with the recorded critic on **12/14 decisions (85.7%)**. There is **no human-measured task-success gain from critique** on this set.

Known failures, visible in the comparison figure:
- `cap03`: the Planner asked for clarification instead of reading the sign.
- `dom02`: the Stable Diffusion safety checker blacked out the output in both modes (a false positive on a cartoon bird). Flagged outputs are refused and never retried with another seed.
- Style changes keep the input layout but the critic rarely accepts them, so most with-critique style requests stop at the two-revision cap with the critic's last verdict kept, not relabelled as accepted.
- `sty03` added objects (a glass and a stick) that were not in the input.

## Gradio test
`scripts/test_gradio.py` started the app with the real models and sent six requests through Gradio's client: caption (answered), domain style (blocked by the output safety checker, shown as a refusal), style without critique (image returned), an instruction written inside the image (refused), an unsafe request (refused before any model ran) and a corrupt file (clear invalid-image message). No UI errors. The test first found two bugs, now fixed: output images were not served (403), and a corrupt upload failed inside Gradio's image decoding before our validation.

## Changes made after the real-model smoke runs
Listed in notebook section 6. In short: the vision model echoed the JSON schema (now a field template), a missing diffusers method, CLIP moved to the CPU, an ambiguity rule in the Planner, no revision loop for the fixed enhancement filter, a stronger visible enhancement, style strength 0.75 from a probe on fresh non-test images, Pokémon requests always use the Part 2 adapter, and tone-preserving auto-contrast. The 15 scenarios and their rubrics did not change.

## Human evaluation (complete supplied ratings)
Both members supplied all 30 pass/fail and 14 accept/revise judgments. Original uploads are under `results/run/ratings/`, with exact-byte receipts and computed summaries. They agree on all 30 scenario judgments and all 14 human critic judgments; no disagreement resolution is missing. Neither mode changes a scenario's human pass/fail outcome. See [the human evaluation report](docs/HUMAN_EVALUATION.md). Both executed notebooks include a separately executed CPU-only appendix; the original model-run outputs are historical and unchanged.

## Notes
- The commit printed in the first cell of the executed notebooks is from the development history before this folder was added to the team repository.
- Paths in records and traces are the paths on the machine that ran the evaluation.
- Rishitha's Part 3 study was read as a reference only; nothing from it is reused here.
