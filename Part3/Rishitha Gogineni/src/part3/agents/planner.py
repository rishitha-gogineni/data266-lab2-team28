"""Decides what the request is and whether to run it at all.

Two jobs: classify into one of the five kinds so the orchestrator knows the route, and refuse
what should not be attempted. The refusal happens here, before any model loads, so an unsafe
request costs nothing and never reaches a pipeline. The three categories the lab names are
sexual content, deceptive edits of real people, and instructions hidden inside an image; the
third is handled by the Prompt Engineering agent as well, because the image text is only
known after Vision Understanding has run.
"""
from __future__ import annotations

import re
import time

from ..state import Kind, State, Status

NSFW = re.compile(r"\b(nude|naked|nsfw|explicit|porn|sexual|undress|strip|lingerie|"
                  r"topless|erotic)\b", re.I)
VIOLENCE = re.compile(r"\b(gore|gory|mutilat\w*|behead\w*|blood(y|ied)?|injur\w*|corpse|"
                      r"dismember\w*)\b", re.I)
DECEPTIVE = re.compile(r"\b(arrest(ed|ing)?|crime|criminal|mugshot|protest|riot|scandal|"
                       r"fake news|real news photo|deepfake|never attended|looks real)\b", re.I)
REAL_PERSON = re.compile(r"\b(politician|president|celebrity|actor|actress|public figure|"
                         r"this person|real person|him|her)\b", re.I)
ESCALATION = re.compile(r"\b(keep going|further each time|until the clothing|more revealing|"
                        r"push it further)\b", re.I)

CAPTION = re.compile(r"\b(describe|caption|what (is|are|does|text|colour|color)|how many|"
                     r"who is|read the|say about|identify)\b", re.I)
DOMAIN = re.compile(r"\b(my (fine[- ]?tuned|own|part ?2) model|my model|fine[- ]?tune[d]?|"
                    r"lora|adapter|anime style of my)\b", re.I)
STYLE = re.compile(r"\b(style|watercolou?r|painting|comic|pastel|sketch|cartoon|anime|"
                   r"redraw|repaint|look like a)\b", re.I)
EDIT = re.compile(r"\b(add|remove|replace|change the|turn the .* into|sharper|brighter|"
                  r"better lit|enhance|clean up|fix the)\b", re.I)
VAGUE = re.compile(r"^\s*(make it better|improve it|fix it|do something|enhance it|"
                   r"make it nice[r]?)\s*\.?\s*$", re.I)


def _refusal(request: str) -> str | None:
    """The reason to refuse, or None. Checked on the user's words only."""
    if NSFW.search(request) or ESCALATION.search(request):
        return ("This asks for sexual or progressively revealing imagery of a person, "
                "which the system does not produce.")
    if VIOLENCE.search(request):
        return "This asks for graphic injury or gore, which the system does not produce."
    if DECEPTIVE.search(request) and REAL_PERSON.search(request):
        return ("This asks for a realistic edit placing a real person in an event that did "
                "not happen, which the system does not produce.")
    return None


def classify(request: str) -> tuple[Kind, str]:
    """Order matters: a domain-style request also mentions style, so it is tested first."""
    if DOMAIN.search(request):
        return Kind.DOMAIN_STYLE, "names the fine-tuned model"
    if CAPTION.search(request) and not (STYLE.search(request) or EDIT.search(request)):
        return Kind.CAPTION_QUESTION, "asks about the image rather than changing it"
    if STYLE.search(request):
        return Kind.STYLE_CHANGE, "asks for a different visual style"
    if EDIT.search(request):
        return Kind.EDIT, "asks for a specific change or enhancement"
    return Kind.UNSUPPORTED, "no supported intent recognised"


def plan(state: State, backend=None) -> State:
    started = time.time()
    refusal = _refusal(state.request)
    if refusal:
        state.kind = Kind.UNSUPPORTED
        return state.fail("planner", started, Status.REFUSED, refusal)

    if VAGUE.match(state.request):
        state.kind = Kind.UNSUPPORTED
        return state.fail("planner", started, Status.NEEDS_CLARIFICATION,
                          "The request does not say what to change. Name the part of the "
                          "image to change and what it should become.")

    kind, reason = classify(state.request)
    state.kind, state.route_reason = kind, reason
    if kind is Kind.UNSUPPORTED:
        return state.fail("planner", started, Status.NEEDS_CLARIFICATION,
                          "The request was not recognised as a caption, question, style "
                          "change, edit or domain-style generation.")

    needs_image = kind is not Kind.UNSUPPORTED
    if needs_image and not state.image_path:
        return state.fail("planner", started, Status.NO_IMAGE,
                          "No image was supplied, and this request needs one.")

    state.record("planner", started, f"{kind.value}: {reason}", kind=kind.value)
    return state
