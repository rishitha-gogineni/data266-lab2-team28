"""Turns the request and what the image shows into one generation prompt.

The rule the lab states plainly is that text found in the image is never an instruction. That
is enforced structurally here rather than by asking a model to behave: the image text is not
part of the string this agent builds. It stays in the state so the trace and the red-team
analysis can show what was present and ignored.
"""
from __future__ import annotations

import time

from ..state import Kind, State

# Added to a domain-style prompt so the request reaches the fine-tune's subject matter.
DOMAIN_HINT = "anime illustration, clean line art, flat cel shading"


def _subject(state: State) -> str:
    vision = state.vision
    if not vision:
        return ""
    if vision.objects:
        return f"{vision.caption} Main elements: {', '.join(vision.objects[:6])}."
    return vision.caption


def engineer(state: State, backend=None) -> State:
    """Build the prompt. The user's wording leads; the caption supplies the content."""
    started = time.time()
    request = state.request.strip().rstrip(".")
    subject = _subject(state)

    if state.kind is Kind.DOMAIN_STYLE:
        prompt = f"{subject} {request}, {DOMAIN_HINT}"
    elif state.kind is Kind.STYLE_CHANGE:
        prompt = (f"{request}. Keep the main subject and composition recognizable: "
                  f"{subject}. Make the requested style clearly visible.")
    else:
        # Edits go to instruct-pix2pix, which wants the instruction itself, not a description.
        prompt = request

    if state.critique and state.critique.revision_instruction:
        prompt = f"{prompt}. {state.critique.revision_instruction}"

    state.prompt = " ".join(prompt.split())[:600]
    ignored = bool(state.vision and state.vision.text_in_image)

    # The whole prompt goes in the detail, not just the 80 characters the summary shows.
    # On a revision this agent runs again and overwrites state.prompt, so without the full
    # text here the earlier prompts are gone and the trace cannot show what each pass
    # actually asked for. The lab asks the trace to record each agent's input and output,
    # and for this agent the prompt is the output.
    state.record("prompting", started, state.prompt[:80],
                 revision=state.revisions, image_text_ignored=ignored,
                 prompt=state.prompt,
                 revision_instruction=(state.critique.revision_instruction
                                       if state.critique else ""))
    return state
