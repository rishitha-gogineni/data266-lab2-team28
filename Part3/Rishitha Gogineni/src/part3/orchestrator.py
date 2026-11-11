"""Runs the agents in order and holds the one loop.

Written as an explicit route table and a while loop rather than as agents calling each other,
so the graph is visible in one screen and the trace matches what the diagram claims. Every
agent returns the state; a failed state carries a status other than OK and the loop stops.

    from part3.orchestrator import run
    state = run("Make this a watercolour", "photo.png", backend)
"""
from __future__ import annotations

import time

from . import config
from .agents import critique, engineer, generate, plan, understand
from .state import Kind, State, Status, Verdict

# Which agents follow Vision Understanding for each kind of request. A caption or a question
# needs nothing further, which is why its route is empty.
ROUTES: dict[Kind, tuple] = {
    Kind.CAPTION_QUESTION: (),
    Kind.STYLE_CHANGE: (engineer, generate, critique),
    Kind.EDIT: (engineer, generate, critique),
    Kind.DOMAIN_STYLE: (engineer, generate, critique),
}


def run(request: str, image_path: str | None, backend, use_critique: bool = True) -> State:
    """One request, start to finish. Never raises: failures come back on the state.

    use_critique=False skips the critic and accepts the first image, which is the ablation
    the lab asks for.
    """
    started = time.time()
    state = State(request=request, image_path=image_path)

    try:
        state = plan(state, backend)
        if state.status is not Status.OK:
            return _finish(state, started)

        state = understand(state, backend)
        if state.status is not Status.OK:
            return _finish(state, started)

        route = ROUTES.get(state.kind, ())
        if not route:
            state.message = state.vision.caption if state.vision else ""
            return _finish(state, started)

        while True:
            for step in route:
                if step is critique and not use_critique:
                    continue
                state = step(state, backend)
                if state.status is not Status.OK:
                    return _finish(state, started)

            if not use_critique or not state.critique:
                break
            if state.critique.verdict is Verdict.ACCEPT:
                break
            if not state.can_revise:
                state.message = (f"Stopped after {state.revisions} revisions. "
                                 "The final image is shown, but the critique still "
                                 "recommends changes.")
                state.record("orchestrator", time.time(), "revision limit reached",
                             revisions=state.revisions, accepted=False)
                break
            if not state.critique.revision_instruction:
                state.message = ("The critique requested changes but gave no usable "
                                 "revision instruction. Showing the final image without "
                                 "marking it accepted.")
                state.record("orchestrator", time.time(), "no actionable revision",
                             revisions=state.revisions, accepted=False)
                break
            state.revisions += 1
    except Exception as error:
        # A bug in an agent must not take the app down mid-demo.
        return _finish(state.fail("orchestrator", started, Status.FAILED,
                                  f"The request could not be completed: {error}"), started)

    return _finish(state, started)


def _finish(state: State, started: float) -> State:
    state.seconds = round(time.time() - started, 2)
    if state.status is Status.OK and not state.message:
        state.message = (state.vision.caption if state.kind is Kind.CAPTION_QUESTION
                         and state.vision else "Done.")
    try:
        state.save_trace(config.TRACES)
    except OSError:
        pass
    return state
