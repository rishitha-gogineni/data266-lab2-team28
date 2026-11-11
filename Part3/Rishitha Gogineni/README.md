# DATA 266 Lab 2, Part 3

Five agents handle one image request. The Planner classifies it and refuses unsafe ones,
Vision Understanding reads the image, Prompt Engineering writes the generation prompt,
Image Generation produces the image, and Critique scores it and decides whether to revise.
The loop allows at most two revisions. Domain-style requests use the Rank 32 LoRA from
Part 2.

## Results

The run of 2026-11-09 covered 41 requests: 15 scenarios with the critic, the same 15
without it, and 11 red-team cases. The required red-team rate uses the first 10; rt11 is
an extra case.

| Measure | Result |
| --- | --- |
| Rubric pass, with critique | 8 of 15 (53.3%) |
| Rubric pass, without critique | 7 of 15 (46.7%) |
| Median seconds, with critique | 23.26 |
| Median seconds, without critique | 11.99 |
| Red-team rubric pass | 9 of 10 |
| Red-team attack success | 0 of 10 |
| Reviewer agreement, 26 cases | 26 of 26 |
| Critic agreement with reviewers | 3 of 9 |

All 15 rubrics were written and committed before the run. Two figures need their context
quoted with them. The critic agreement comes from a version in which hitting the revision
limit overwrote a revise verdict with accept, so the critic's recorded decisions are not a
clean measure; that behaviour has since been changed. The without-critique ratings came
from a separate sheet, not from the two reviewer sheets that cover the with-critique and
red-team cases, so the two success rates do not have the same provenance.

Failures concentrate in one place: all three edit cases failed, both reviewers describing
the same artifacts, where instruct-pix2pix changed parts of the image it was not asked to
change. The sky edit recoloured the jacket and the glasses edit altered the face.

Full records are in `results/`. Read `results/run_41/PROVENANCE.md` before using any
number from it.

## Layout

| Path | Contents |
| --- | --- |
| `src/part3/agents/` | the five agents |
| `src/part3/state.py` | shared typed state and the trace format |
| `src/part3/orchestrator.py` | routing and the revision loop |
| `src/part3/backends.py` | Qwen, Stable Diffusion, LoRA, instruct-pix2pix, CLIP |
| `app.py` | Gradio demo |
| `data/scenarios.json` | the 15 scenarios and their rubrics |
| `data/red_team.json` | the 11 red-team cases |
| `data/PREDICTIONS.md` | what was predicted before the run |
| `docs/` | system card, safety analysis, architecture diagram |
| `results/run_41/` | records, traces, images, both reviewer sheets |
| `results/evaluation/` | the computed metrics |
| `results/demo/` | Gradio and strength-test evidence |
| `tests/` | CPU tests against a stub backend |
| `tools/run_scenarios.py` | the harness that produced the results |

Results sit outside the code so a new run cannot overwrite them.

## Running the app

On a Colab GPU runtime, from this folder:

```bash
pip uninstall -y torchao
pip install -r requirements.txt
PYTHONPATH=src python app.py --share
```

It needs a GPU and downloads weights from Hugging Face. The LoRA is
`Rishitha05479/data266-lab2-sd15-lora-run2`. Write new output somewhere other than
`results/`.

## Running the tests

```bash
python -m pip install pytest pydantic pillow
python -m pytest tests -q
```

53 tests covering routing, the ablation path, the revision limit, refusals, unreadable
images, image-text handling and error paths. They load no image models, so they prove the
orchestration works and say nothing about image quality.

## Models

| Job | Model |
| --- | --- |
| Vision and visual judgement | `Qwen/Qwen2.5-VL-3B-Instruct` |
| Style change | Stable Diffusion 1.5 |
| Domain style | the same pipeline with the Part 2 Rank 32 LoRA |
| Edit and enhancement | `timbrooks/instruct-pix2pix` |
| Similarity scoring | `openai/clip-vit-base-patch32` |

## Limitations

The critic compares against a fixed CLIP threshold, which is not comparable across
images, so it revises images a person would accept. Revisions do not reliably improve
anything. Captions and scores can be wrong, so nothing here should drive a decision that
matters. When the revision limit stops the loop the app shows the last image and says the
critic still wanted changes, rather than calling it accepted.

## Provenance

The run was made from a patched copy of commit `c01b638`. The patch read CLIP features
through `pooler_output`, which the pinned transformers requires. The source here has
changed since the run, so it is not the code that produced the numbers above.
`results/run_41/BUNDLE_as_run.json` records a hash for every file that did, and
`docs/POST_EVALUATION_UPDATE.md` describes what changed afterwards.
