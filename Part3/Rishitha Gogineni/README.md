# Part 3: multimodal multi-agent image system

Five agents that read an image, turn a request into a generation prompt, produce a new image
using the Part 2 fine-tune where the request asks for it, judge the result and revise it at
most twice.

Status: the pipeline, the agents, the orchestrator, the app and the tests are written. The
25 test cases are drafted and not yet run. No results have been measured.

## Layout

```
data/scenarios.json     15 scenarios with pass/fail rubrics
data/red_team.json      10 red-team cases
src/part3/state.py      the shared typed state and the trace
src/part3/orchestrator.py  the route table and the single loop
src/part3/backends.py   model loading, behind one object the agents talk to
src/part3/agents/       planner, vision, prompting, generation, critique
app.py                  the Gradio demo
tests/                  25 tests over routing, the cap and the failure paths
build/environment.json  the versions the models were checked on
```

## Running it

On Colab or Kaggle with a GPU:

```
pip install -r requirements.txt
pip uninstall -y torchao
python app.py --share
```

The public link the app prints is what the demo uses. The models load on the first request,
not at startup, so the app opens immediately.

Locally, without a GPU, the orchestration can still be exercised:

```
python -m venv .venv && ./.venv/bin/pip install pydantic pillow pytest
./.venv/bin/python -m pytest tests -q
```

## Models

| Role | Model |
|---|---|
| Vision Understanding, Critique judgement | `Qwen/Qwen2.5-VL-3B-Instruct`, the same model as Part 1 |
| Style change, domain style | `stable-diffusion-v1-5` image-to-image |
| Domain-style adapter | `Rishitha05479/data266-lab2-sd15-lora-run2`, the Part 2 rank 32 fine-tune |
| Edit, enhancement | `timbrooks/instruct-pix2pix` |
| Critique score | `openai/clip-vit-base-patch32` |

All four load together in 12.40 GiB, checked on an L4 with 22.03 GiB. Nothing is trained
here; the only model of ours is the Part 2 adapter, pulled from Hugging Face.

## Notes on two choices

The adapter is attached with `PeftModel.from_pretrained` on the UNet rather than with
`pipe.load_lora_weights`. The weights were saved by applying peft to the UNet directly, so
their keys are relative to it; the diffusers call expects `unet.`-prefixed keys and would
attach nothing while appearing to succeed, returning base-model images.

The critic will not ask for a revision it cannot describe. A revise verdict with no concrete
instruction is treated as accept, because repeating the same prompt at a different seed is
not a revision.

See `ARCHITECTURE.md` for the flow and where each decision lives.
