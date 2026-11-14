"""Per-conversation memory. Nothing here is ever written to an index or to disk.

Each conversation_id gets its own ConversationMemory. User-supplied values
("assume ...", "for this chat ...") live only in that object and disappear
with it when the conversation ends.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Turn:
    question: str
    answer: dict
    query: str = ""
    evidence_ids: list = field(default_factory=list)
    labels: list = field(default_factory=list)


@dataclass
class ConversationMemory:
    conversation_id: str
    turns: list = field(default_factory=list)
    overrides: list = field(default_factory=list)  # [{"statement": str, "numbers": [str]}]

    def add_turn(self, turn: Turn) -> None:
        self.turns.append(turn)

    def add_override(self, statement: str, numbers: list[str]) -> None:
        self.overrides.append({"statement": statement, "numbers": numbers})

    def last_topic_query(self) -> str:
        """Retrieval query of the most recent turn (follow-ups inherit its topic)."""
        return self.turns[-1].query if self.turns else ""

    def history_text(self, max_turns: int = 4) -> str:
        lines = []
        for t in self.turns[-max_turns:]:
            lines.append(f"User: {t.question}\nAssistant: {t.answer.get('answer', '')} "
                         f"[status={t.answer.get('status')}; figures={t.answer.get('figure_references')}]")
        return "\n".join(lines)
