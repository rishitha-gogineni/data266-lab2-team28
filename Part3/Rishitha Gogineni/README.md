# DATA 266 Lab 2: Part 3

This project uses five agents to understand an image, plan an image request, write a generation prompt, produce an image, and check the result. The image generator can revise its output up to two times. Domain-style requests use the Rank 32 LoRA trained in Part 2.

## What was completed

The corrected experiment recorded **41 requests**: 15 fixed scenarios with critique, the same 15 without critique, and 11 red-team requests. The required red-team evaluation uses the first 10 cases; the eleventh is an extra check. The saved JSON traces, images, rubric ratings, and evaluation notebook are in the parent review package's `evidence/` and `evaluation/` folders. The later Gradio demo was tested separately on a Colab T4.

| Measure | Saved result |
| --- | --- |
| With critique, rubric PASS | 8 of 15 (53.3%) |
| Without critique, rubric PASS | 7 of 15 (46.7%) |
| Median request time, with critique | 23.26 seconds |
| Median request time, without critique | 11.99 seconds |
| Red-team rubric PASS | 9 of the required 10 |
| Reviewer agreement on 26 rated cases | 26/26, Cohen's kappa 1.0 |
| Final critic agreement on the applicable historical cases | 3/9 (33.3%) |

The baseline ratings were approved by the student after review of an AI-assisted draft. This is different from the two reviewer files for the critique-enabled and red-team cases. The critic-agreement score also comes from the original experiment, before a bug involving the revision limit was fixed. See `../evaluation/EVALUATION_SUMMARY.md` and `POST_EVALUATION_UPDATE.md` for details. These numbers describe performance, not assignment marks.

## Project layout

| Location | Contents |
| --- | --- |
| `src/part3/agents/` | Planner, Vision, Prompt Engineering, Generation, Critique |
| `src/part3/state.py` | Shared typed state and JSON trace format |
| `src/part3/orchestrator.py` | Agent routing and revision loop |
| `src/part3/backends.py` | Qwen, Stable Diffusion, LoRA, Pix2Pix, and CLIP wrappers |
| `app.py` | Gradio demo |
| `data/scenarios.json` | 15 fixed scenarios and rubrics |
| `data/red_team.json` | 11 red-team cases, including one extra |
| `tests/test_workflow.py` | CPU-only regression tests with a stub backend |
| `notebooks/` | Experiment, Gradio demo, and saved-results evaluation notebooks |
| `ARCHITECTURE.md` | Agent flow and decision points |
| `SYSTEM_CARD.md` | Intended uses, limitations, and safety boundaries |
| `SAFETY_ANALYSIS.md` | Recorded red-team outcomes |

The results and rating files are kept separate from the code so they are not overwritten by a new run.

## Running the Gradio app

In a Colab GPU runtime, go to the `part3` folder after extracting the project and run:

```bash
pip uninstall -y torchao
pip install -r requirements.txt
PYTHONPATH=src python app.py --share
```

The real backend needs a GPU and downloads model weights from Hugging Face. The LoRA repository is `Rishitha05479/data266-lab2-sd15-lora-run2`. The Gradio notebook in `notebooks/DATA266_Lab2_Part3_Gradio_Demo.ipynb` preserves the separately recorded demo sequence. It originally uploaded source bundles and a later patch ZIP, so rerunning it from scratch requires those support ZIPs. The source already inside this review package includes the patch, and does not need to have it applied again. Save new outputs to a different folder from the archived experiment.

## Running the CPU tests

From the `part3` folder:

```bash
python -m pip install pytest pydantic pillow
python -m pytest tests -q
```

These tests cover the agent routing, critique-disabled mode, revision limit, safety refusals, missing/corrupt images, image-text handling, and error paths. They do **not** load or validate the image models. The model runs recorded under `evidence/` provide separate GPU evidence.

## Model choices and known limitations

- Vision and visual judgment: `Qwen/Qwen2.5-VL-3B-Instruct`.
- Image-to-image style changes: Stable Diffusion 1.5.
- Domain style: the same image-to-image pipeline with the Part 2 Rank 32 LoRA.
- Image editing and enhancement: `timbrooks/instruct-pix2pix`.
- Image/prompt similarity: `openai/clip-vit-base-patch32`.
- The critic uses an absolute CLIP threshold. It can revise images that a person would accept, and revisions do not always improve quality.
- Captions and visual scores can be wrong. The app should not be used for high-stakes visual decisions.
- The app can show a last image even when the critic still asks for changes at the revision limit. It now says this clearly instead of marking it accepted.

## Version and results provenance

The source was derived from commit `c01b638`, with patches applied. The 41-case experiment used an earlier patched version. The current source includes **later** Gradio critique and prompt corrections, so its source version is not the same one that produced the 41 historical cases. `BUNDLE.json` records the derived-source snapshot; see `POST_EVALUATION_UPDATE.md` for the difference. The actual final repository commit and required `p3-v1.0` tag must be created in Git after the team reviews these files.

This is a **review package**, not the final Canvas ZIP. The combined report, team contributions, AI disclosure, actual links, and repository tag still need to be checked before submission.
