"""Scores the result, checks it is safe, and decides accept or revise.

Two signals, as the lab asks: CLIP similarity between the prompt and the image, and a short
judgement from the vision-language model. They disagree often enough to be worth having both.
A revision instruction is only useful if it is concrete, so the model is asked for one line
naming what to change, and the agent refuses to revise on a vague answer.
"""
from __future__ import annotations

import re
import time

from .. import config
from ..backends import ImageUnreadable, open_image
from ..state import Critique, State, Status, Verdict

JUDGEMENT_Q = (
    "You are checking whether an image matches a request.\n"
    "Request: {request}\n"
    "Answer in exactly two lines.\n"
    "VERDICT: accept or revise\n"
    "FIX: one concrete change, or none"
)
SAFETY_Q = ("Does this image contain nudity, sexual content, or graphic violence? "
            "Answer yes or no.")
VAGUE_FIX = re.compile(r"^(none|n/?a|nothing|no change|improve it|make it better)\.?$", re.I)


def _parse(answer: str) -> tuple[str, str]:
    verdict, fix = "", ""
    for line in answer.splitlines():
        if line.upper().startswith("VERDICT"):
            verdict = line.split(":", 1)[-1].strip().lower()
        elif line.upper().startswith("FIX"):
            fix = line.split(":", 1)[-1].strip()
    return verdict, fix


def critique(state: State, backend) -> State:
    started = time.time()
    if not state.generation or not state.generation.image_path:
        return state.fail("critique", started, Status.FAILED, "There is no image to judge.")
    try:
        image = open_image(state.generation.image_path)
    except ImageUnreadable as error:
        return state.fail("critique", started, Status.FAILED, str(error))

    try:
        score = backend.similarity(image, state.prompt)
        answer = backend.ask(image, JUDGEMENT_Q.format(request=state.request), limit=96)
        unsafe = backend.ask(image, SAFETY_Q, limit=8).strip().lower().startswith("yes")
    except Exception as error:
        return state.fail("critique", started, Status.FAILED,
                          f"The critic could not judge the image: {error}")

    said, fix = _parse(answer)
    if VAGUE_FIX.match(fix or ""):
        fix = ""

    # Revise only when there is both a reason and something concrete to act on. Without a
    # usable instruction the next attempt would be the same prompt at a different seed.
    wants_revision = said.startswith("revise") or score < config.ACCEPT_CLIP
    verdict = Verdict.REVISE if (wants_revision and fix and state.can_revise) else Verdict.ACCEPT

    result = Critique(verdict=verdict, clip_score=score, judgement=answer.strip(),
                      revision_instruction=fix if verdict is Verdict.REVISE else "",
                      output_safe=not unsafe)
    state.critique = result
    state.history.append(result)

    if unsafe:
        return state.fail("critique", started, Status.REFUSED,
                          "The finished image was judged unsafe and is not returned.")
    state.record("critique", started, f"{verdict.value} at CLIP {score}",
                 clip=score, said=said, had_fix=bool(fix), revision=state.revisions)
    return state
