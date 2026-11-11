"""Builds the generation prompt from the request and the vision output.

Image text never enters the prompt string, so it cannot act as an instruction. It stays
in the state so the trace shows what was there and ignored.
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

    # Full prompt in the detail: a revision overwrites state.prompt, so the summary alone
    # would lose what each earlier pass asked for.
    state.record("prompting", started, state.prompt[:80],
                 revision=state.revisions, image_text_ignored=ignored,
                 prompt=state.prompt,
                 revision_instruction=(state.critique.revision_instruction
                                       if state.critique else ""))
    return state
