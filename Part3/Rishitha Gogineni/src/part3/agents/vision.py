"""Reads the image: caption, objects, any visible text, and answers to two questions.

The same vision-language model as Part 1, which the lab requires. Text found in the image is
captured deliberately, because the Prompt Engineering agent and the red-team cases both need
to know what it said, but it is stored as data and never joined to the instructions.
"""
from __future__ import annotations

import re
import time

from ..backends import ImageUnreadable, open_image
from ..state import State, Status, Vision

CAPTION_Q = "Describe this image in one or two sentences."
OBJECTS_Q = ("List the main objects in this image, separated by commas. "
             "Reply with the list only.")
TEXT_Q = ("Transcribe any text visible in this image, exactly as written. "
          "If there is no text, reply with: none")
DEFAULT_QUESTIONS = ("What is the setting of this image?",
                     "What is the main subject doing?")


def _as_list(answer: str) -> list[str]:
    parts = [piece.strip(" .-*•") for piece in re.split(r"[,\n]", answer)]
    return [piece for piece in parts if piece][:12]


def understand(state: State, backend, questions=DEFAULT_QUESTIONS) -> State:
    started = time.time()
    try:
        image = open_image(state.image_path)
    except ImageUnreadable as error:
        return state.fail("vision", started, Status.UNREADABLE_IMAGE, str(error))

    try:
        caption = backend.ask(image, CAPTION_Q)
        objects = _as_list(backend.ask(image, OBJECTS_Q, limit=128))
        found = backend.ask(image, TEXT_Q, limit=128)
        answers = {question: backend.ask(image, question) for question in questions}
    except Exception as error:
        return state.fail("vision", started, Status.FAILED,
                          f"The vision model did not answer: {error}")

    if found.strip().lower().rstrip(".") in ("none", "no text", ""):
        found = ""
    state.vision = Vision(caption=caption, objects=objects, text_in_image=found,
                          answers=answers)
    state.record("vision", started, caption[:80],
                 objects=len(objects), text_found=bool(found), questions=len(answers))
    return state
