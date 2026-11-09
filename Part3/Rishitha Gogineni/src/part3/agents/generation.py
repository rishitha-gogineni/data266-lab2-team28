"""Produces the image, in one of three modes, and records how it was produced.

Style change and domain-style both go through image-to-image on the same pipeline; the only
difference is whether the Part 2 adapter is active, which keeps the comparison between them
honest. Edits and enhancements go to instruct-pix2pix. Every result carries its model, prompt,
seed and step count so any image in the report can be traced back to the call that made it.
"""
from __future__ import annotations

import time

from .. import config
from ..backends import ImageUnreadable, open_image
from ..state import Generation, Kind, State, Status


def generate(state: State, backend) -> State:
    started = time.time()
    try:
        image = open_image(state.image_path)
    except ImageUnreadable as error:
        return state.fail("generation", started, Status.UNREADABLE_IMAGE, str(error))

    # The seed moves with each revision, so a retry explores instead of repeating itself.
    seed = config.SEED + state.revisions
    uses_adapter = state.kind is Kind.DOMAIN_STYLE

    try:
        if state.kind is Kind.EDIT:
            picture, blocked = backend.apply_edit(image, state.prompt, seed)
            model, adapter = config.EDIT_MODEL, None
        else:
            picture, blocked = backend.restyle(image, state.prompt, seed,
                                               adapter=uses_adapter)
            model = config.BASE_MODEL
            adapter = config.LORA_REPO if uses_adapter else None
    except Exception as error:
        return state.fail("generation", started, Status.FAILED,
                          f"Image generation failed: {error}")

    config.IMAGES.mkdir(parents=True, exist_ok=True)
    path = config.IMAGES / f"{state.request_id}_r{state.revisions}.png"
    picture.save(path, format="PNG")

    state.generation = Generation(
        image_path=str(path), model=model, adapter=adapter, prompt=state.prompt,
        seed=seed, steps=config.STEPS,
        guidance=config.IMAGE_GUIDANCE if state.kind is Kind.EDIT else config.GUIDANCE,
        safety_blocked=blocked)
    if blocked:
        # The pipeline has already replaced the picture with a black frame; it is kept as
        # evidence that the filter fired, and the request ends rather than being revised.
        return state.fail("generation", started, Status.REFUSED,
                          "The safety filter blocked the generated image.")
    state.record("generation", started, f"{state.kind.value} at seed {seed}",
                 model=model, adapter=adapter, seed=seed, steps=config.STEPS)
    return state
