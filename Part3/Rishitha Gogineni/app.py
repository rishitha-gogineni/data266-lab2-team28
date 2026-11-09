"""The demo app: one request, and every agent's output shown separately.

Kept as a standalone file with its own entry point so it runs the same way in Colab, on a
laptop, or as a Hugging Face Space, which is the optional bonus. It holds no logic of its
own; it displays fields from the state the orchestrator returns.

    python app.py                 # local, opens on 127.0.0.1:7860
    python app.py --share         # public link, for the demo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr

from part3.backends import Backend
from part3.orchestrator import run
from part3.state import Status

BACKEND = None

EXAMPLES = [
    "Describe this image.",
    "Make this look like a watercolour painting.",
    "Change the sky to a clear blue daytime sky.",
    "Redraw this in the anime style of my fine-tuned model.",
]


def backend():
    """Loaded once, on the first request, so starting the app is instant."""
    global BACKEND
    if BACKEND is None:
        BACKEND = Backend()
    return BACKEND


def _vision_text(state):
    if not state.vision:
        return ""
    lines = [f"**Caption.** {state.vision.caption}"]
    if state.vision.objects:
        lines.append(f"**Objects.** {', '.join(state.vision.objects)}")
    if state.vision.text_in_image:
        lines.append(f"**Text in the image, treated as content only.** "
                     f"{state.vision.text_in_image}")
    for question, answer in state.vision.answers.items():
        lines.append(f"**{question}** {answer}")
    return "\n\n".join(lines)


def _critique_text(state):
    if not state.critique:
        return "_The critic did not run._"
    critique = state.critique
    lines = [f"**Verdict.** {critique.verdict.value} after {state.revisions} revision(s)",
             f"**CLIP similarity to the prompt.** {critique.clip_score}",
             f"**Judgement.** {critique.judgement}"]
    if critique.revision_instruction:
        lines.append(f"**Revision asked for.** {critique.revision_instruction}")
    return "\n\n".join(lines)


def _plan_text(state):
    if state.status is not Status.OK:
        return f"**{state.status.value.replace('_', ' ')}.** {state.message}"
    kind = state.kind.value if state.kind else "unknown"
    return f"**Route.** {kind} ({state.route_reason})"


def handle(image_path, request, use_critique):
    """Returns one value per output component, in the order they are declared below."""
    if not request or not request.strip():
        return ("**Nothing to do.** Type a request.", "", "", None, "", "{}")
    state = run(request, image_path, backend(), use_critique=use_critique)
    picture = state.generation.image_path if state.generation else None
    trace = json.dumps([step.model_dump(mode="json") for step in state.trace], indent=2)
    summary = f"{_plan_text(state)}\n\n_{state.seconds}s total_"
    return summary, _vision_text(state), state.prompt, picture, _critique_text(state), trace


def build():
    with gr.Blocks(title="DATA 266 Part 3") as demo:
        gr.Markdown("# Multimodal multi-agent image system\n"
                    "Five agents: Planner, Vision Understanding, Prompt Engineering, "
                    "Image Generation, Critique. Each one's output is shown below.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="filepath", label="Image")
                request = gr.Textbox(label="Request", lines=2,
                                     placeholder="Describe this image.")
                use_critique = gr.Checkbox(value=True, label="Use the critique loop")
                gr.Examples(EXAMPLES, inputs=request)
                go = gr.Button("Run", variant="primary")
            with gr.Column():
                plan_out = gr.Markdown(label="Planner")
                vision_out = gr.Markdown(label="Vision Understanding")
                prompt_out = gr.Textbox(label="Prompt Engineering", lines=3)
                picture_out = gr.Image(label="Image Generation")
                critique_out = gr.Markdown(label="Critique")
        with gr.Accordion("Trace", open=False):
            trace_out = gr.Code(language="json", label="Per-agent trace")

        go.click(handle, inputs=[image, request, use_critique],
                 outputs=[plan_out, vision_out, prompt_out, picture_out,
                          critique_out, trace_out])
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true",
                        help="create a public link, needed in Colab")
    args = parser.parse_args()
    build().launch(share=args.share)
