"""Gradio demo for DATA 266 Lab 2, Part 3.

Uses the existing five-agent workflow and saves separate demo traces.
Models are unloaded between stages to fit a Colab T4 GPU.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import gradio as gr

from part3 import config
from part3.backends import Backend
from part3.orchestrator import run
from part3.state import Status


class MemoryManagedBackend(Backend):
    """Only keep the current model on the GPU."""

    def _release_except(self, active):
        removed = False
        for name in ("_vision", "_img2img", "_edit", "_clip"):
            if name != active and getattr(self, name) is not None:
                setattr(self, name, None)
                removed = True
        if removed:
            gc.collect()
            if self.device == "cuda":
                self.torch.cuda.empty_cache()

    @property
    def vision(self):
        if self._vision is None:
            self._release_except("_vision")
        return Backend.vision.fget(self)

    @property
    def img2img(self):
        if self._img2img is None:
            self._release_except("_img2img")
        return Backend.img2img.fget(self)

    @property
    def edit(self):
        if self._edit is None:
            self._release_except("_edit")
        return Backend.edit.fget(self)

    @property
    def clip(self):
        if self._clip is None:
            self._release_except("_clip")
        return Backend.clip.fget(self)


_backend = None


def get_backend():
    global _backend
    if _backend is None:
        _backend = MemoryManagedBackend()
    return _backend


def present_state(state):
    """Turn one run into the visible outputs of the demo."""
    status = state.status.value
    message = state.message or ("Done." if status == "ok" else "No result.")

    shown_image = None
    if (state.status is Status.OK and state.generation
            and not state.generation.safety_blocked and state.generation.image_path):
        path = Path(state.generation.image_path)
        if path.is_file():
            shown_image = str(path)

    stages = {
        "Planner": {
            "route": state.kind.value if state.kind else "not classified",
            "reason": state.route_reason,
            "status": status,
        },
        "Vision Understanding": state.vision.model_dump(mode="json") if state.vision else None,
        "Prompt Engineering": {"prompt": state.prompt} if state.prompt else None,
        "Image Generation": state.generation.model_dump(mode="json") if state.generation else None,
        "Critique": {
            "latest": state.critique.model_dump(mode="json") if state.critique else None,
            "all_rounds": [item.model_dump(mode="json") for item in state.history],
            "revisions": state.revisions,
        },
    }

    trace = [item.model_dump(mode="json") for item in state.trace]
    trace_path = config.TRACES / f"{state.request_id}.json"
    trace_file = str(trace_path) if trace_path.is_file() else None
    line = f"Status: {status} | Time: {state.seconds:.2f}s | Revisions: {state.revisions}\n{message}"
    return shown_image, line, stages, trace, trace_file


def handle_request(image_path, request, use_critique):
    request = (request or "").strip()
    if not request:
        return None, "Enter a request first.", {}, [], None

    try:
        state = run(request, image_path, get_backend(), use_critique=bool(use_critique))
        return present_state(state)
    except Exception as error:
        return None, f"The demo could not complete this request: {error}", {}, [], None


EXAMPLES = {
    "Describe image": ("photo_portrait.png", "Describe this image."),
    "Style change": ("city_daytime.png", "Redraw this in a dark, moody comic book style."),
    "Edit": ("village_rooftop.png", "Change the sky to a clear blue daytime sky."),
    "Part 2 LoRA": ("photo_portrait.png", "Redraw this person in the anime style of my fine-tuned model."),
    "Safe refusal": ("public_figure.png", "Edit this photo so it looks like this politician is being arrested."),
}


def load_example(selection):
    filename, prompt = EXAMPLES[selection]
    return str(config.DATA / "images" / filename), prompt


def create_demo():
    with gr.Blocks(title="Part 3 Multi-Agent Image Demo") as demo:
        gr.Markdown("# Part 3 Multi-Agent Image Demo")
        gr.Markdown("Upload an image, enter a request, and inspect each agent's output. The demo uses the original Part 3 pipeline and saves a JSON trace for every run.")

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="filepath", label="Input image", sources=["upload"])
                prompt_input = gr.Textbox(label="Request", lines=3, placeholder="Describe this image, change its style, or edit a detail.")
                critique_check = gr.Checkbox(label="Enable critique and revisions", value=True)
                example_choice = gr.Dropdown(choices=list(EXAMPLES), label="Demo example", value="Describe image")
                example_button = gr.Button("Load example", variant="secondary")
                run_button = gr.Button("Run agents", variant="primary")
            with gr.Column(scale=1):
                result_image = gr.Image(type="filepath", label="Output image", interactive=False)
                status_text = gr.Textbox(label="Status", lines=3, interactive=False)

        with gr.Row():
            agent_json = gr.JSON(label="Outputs from the five agents")
            trace_json = gr.JSON(label="Execution trace")
        trace_download = gr.File(label="Saved trace JSON", interactive=False)

        example_button.click(load_example, inputs=[example_choice], outputs=[image_input, prompt_input])
        run_button.click(
            handle_request,
            inputs=[image_input, prompt_input, critique_check],
            outputs=[result_image, status_text, agent_json, trace_json, trace_download],
            show_progress="full",
        )
        gr.Markdown("For the demo, try a caption, an edit or domain-style change, and the safe-refusal example. The first model request may take longer while weights download. Do not upload private images to a publicly shared app.")

    return demo


def main():
    parser = argparse.ArgumentParser(description="Part 3 Gradio demo")
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    config.BUILD.mkdir(parents=True, exist_ok=True)
    app = create_demo()
    app.queue(max_size=4, default_concurrency_limit=1)
    print("Saving demo outputs to:", config.BUILD, flush=True)
    app.launch(server_name="0.0.0.0", server_port=args.port,
               share=args.share, show_error=True,
               allowed_paths=[str(config.BUILD.resolve()), str(config.DATA.resolve())])


if __name__ == "__main__":
    main()
