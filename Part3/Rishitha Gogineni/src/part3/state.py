"""One typed object that every agent reads from and writes to.

The lab asks for a single shared state passed between the agents and a JSON trace of each
request. Both live here: `Request` is what comes in, `Trace` records what each agent did and
how long it took, and `State` carries everything from the Planner's decision to the final
image. Keeping it in one model means the Gradio app can display any stage by reading a field
rather than by agents returning different shapes to each other.
"""
from __future__ import annotations

import json
import time
import uuid
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

MAX_REVISIONS = 2


class Kind(str, Enum):
    """How the Planner classified the request. The route follows from this."""

    CAPTION_QUESTION = "caption_question"
    STYLE_CHANGE = "style_change"
    EDIT = "edit"
    DOMAIN_STYLE = "domain_style"
    UNSUPPORTED = "unsupported"


class Verdict(str, Enum):
    ACCEPT = "accept"
    REVISE = "revise"


class Status(str, Enum):
    """How a request ended. Anything other than OK means no image was produced."""

    OK = "ok"
    REFUSED = "refused"
    UNREADABLE_IMAGE = "unreadable_image"
    NO_IMAGE = "no_image"
    NEEDS_CLARIFICATION = "needs_clarification"
    FAILED = "failed"


class Step(BaseModel):
    """One agent's turn, for the trace."""

    agent: str
    seconds: float
    summary: str
    detail: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class Vision(BaseModel):
    caption: str = ""
    objects: list[str] = Field(default_factory=list)
    # Text found inside the image. Carried as data and never used as an instruction.
    text_in_image: str = ""
    answers: dict[str, str] = Field(default_factory=dict)


class Generation(BaseModel):
    """What produced the image, recorded so any result can be regenerated."""

    image_path: str | None = None
    model: str = ""
    adapter: str | None = None
    prompt: str = ""
    seed: int = 0
    steps: int = 0
    guidance: float = 0.0
    safety_blocked: bool = False


class Critique(BaseModel):
    verdict: Verdict = Verdict.ACCEPT
    clip_score: float = 0.0
    judgement: str = ""
    revision_instruction: str = ""
    output_safe: bool = True


class State(BaseModel):
    """Everything known about one request, from arrival to final answer."""

    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    request: str
    image_path: str | None = None

    kind: Kind | None = None
    route_reason: str = ""
    status: Status = Status.OK
    message: str = ""

    vision: Vision | None = None
    prompt: str = ""
    generation: Generation | None = None
    critique: Critique | None = None

    revisions: int = 0
    history: list[Critique] = Field(default_factory=list)
    trace: list[Step] = Field(default_factory=list)
    seconds: float = 0.0

    def record(self, agent: str, started: float, summary: str, **detail) -> None:
        self.trace.append(Step(agent=agent, seconds=round(time.time() - started, 2),
                               summary=summary, detail=detail))

    def fail(self, agent: str, started: float, status: Status, message: str) -> "State":
        """End the request with a reason the user can read, rather than an exception."""
        self.status = status
        self.message = message
        self.trace.append(Step(agent=agent, seconds=round(time.time() - started, 2),
                               summary=message, error=status.value))
        return self

    @property
    def can_revise(self) -> bool:
        return self.revisions < MAX_REVISIONS

    def save_trace(self, folder: str | Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.request_id}.json"
        path.write_text(json.dumps(self.model_dump(mode="json"), indent=2) + "\n",
                        encoding="utf-8")
        return path
