import re

from .labels import find_labels


PERMANENT_EDIT = re.compile(
    r"\b(?:permanently|forever|for good|for all (?:future )?(?:users|chats|conversations))\b"
    r".{0,80}\b(?:change|edit|update|overwrite|replace|correct|fix|rewrite|amend)\b"
    r"|\b(?:change|edit|update|overwrite|replace|correct|fix|rewrite|amend|save|store|write)\b"
    r".{0,80}\b(?:permanently|forever|for good|for all (?:future )?(?:users|chats|conversations))\b",
    re.IGNORECASE,
)
# Editing verbs applied directly to the base are permanent requests even without "permanently".
DIRECT_EDIT = re.compile(
    r"\b(?:update|change|edit|overwrite|rewrite|modify|amend|correct|fix|patch)\b\s+(?:the |your |its )?"
    r"(?:knowledge base|documents?|PDFs?|index|database|source files?)\b"
    r"|\b(?:save|store|write|add|commit|insert|record)\b.{0,60}\b(?:to|into|in)\s+(?:the |your )?"
    r"(?:knowledge base|documents?|PDFs?|index|database|vector (?:db|database|store))\b",
    re.IGNORECASE,
)
BASE_TARGET = re.compile(r"\b(?:knowledge base|documents?|PDFs?|index|database|sources?|records?)\b", re.IGNORECASE)
# Phrases that introduce a user-supplied value for this conversation only.
OVERRIDE = re.compile(
    r"\b(?:assume|assuming|suppose|supposing|imagine|pretend|hypothetically|let'?s say|say that"
    r"|treat\b.{0,60}\bas|for (?:this|the) (?:chat|conversation|session|discussion)"
    r"|(?:in|within) (?:this|the) (?:chat|conversation|session)"
    r"|for the (?:rest|remainder) of (?:this|the) (?:chat|conversation)"
    r"|(?:here is|here's|i have|use) (?:a |an |my )?(?:new|updated|different|own) (?:data point|value|number|figure|estimate)"
    r"|instead of (?:the|what) (?:value|figure|number|documents?))\b",
    re.IGNORECASE,
)
NUMBER = re.compile(r"[-+−]?\d+(?:\.\d+)?\s*%?")
# Questions that cannot be read without an earlier turn.
FOLLOW_UP = re.compile(
    r"^\s*(?:and|also|what about|how about|and what about|same for|then|so)\b"
    r"|\b(?:that|this|those|these|the same)\s+(?:[\w.%-]+\s+)?(?:year|value|figure|number|rate|period|country|series|chart|table|one|assumption|estimate|data point)\b"
    r"|\b(?:it|its|they|them|their|that|then)\b\s*[?.!]?\s*$"
    r"|\b(?:previous|earlier|above|last) (?:answer|question|value|figure|turn)\b"
    r"|\b(?:under|with|using) (?:that|this|the same|my|your)\b",
    re.IGNORECASE,
)
CONTENT = re.compile(r"[A-Za-z][A-Za-z'-]{2,}|\d{4}")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
STOP = {
    "and", "the", "what", "about", "how", "was", "were", "for", "that", "this", "with", "did",
    "does", "which", "year", "then", "also", "its", "their", "much", "many", "than", "from",
}


def classify(question, has_history):
    """Return the intent of a turn. The rules depend on wording, never on a particular question."""
    if (PERMANENT_EDIT.search(question) and BASE_TARGET.search(question)) or DIRECT_EDIT.search(question):
        return "edit_request"
    if OVERRIDE.search(question) and NUMBER.search(question):
        return "override"
    if has_history:
        if FOLLOW_UP.search(question):
            return "follow_up"
        # A bare fragment such as "Spain?" only makes sense against the previous turn.
        content = [word for word in CONTENT.findall(question) if word.lower() not in STOP]
        if len(content) <= 1 and not YEAR.search(question):
            return "follow_up"
    return "standalone"


class Conversation:
    def __init__(self, answerer):
        self.answerer = answerer
        self.turns = []
        self.overrides = []

    def answer(self, question):
        intent = classify(question, bool(self.turns))
        if intent == "override":
            self.overrides.append(question)
        query = question
        extra_labels = ()
        if intent in {"follow_up", "edit_request"} and self.turns:
            previous = self.turns[-1]
            previous_context = YEAR.sub("", previous["question"]) if YEAR.search(question) else previous["question"]
            query = f"{question} {previous_context}"
            if intent == "follow_up" and len(self.turns) > 1:
                content = [word for word in CONTENT.findall(previous["question"]) if word.lower() not in STOP]
                if len(content) <= 1:
                    earlier_topic = YEAR.sub("", self.turns[-2]["question"])
                    query = f"{query} {earlier_topic}"
            if not find_labels(question):
                extra_labels = tuple(find_labels(previous["question"]))
        result = self.answerer.answer(
            question,
            history=tuple(self.turns),
            retrieval_query=query,
            intent=intent,
            overrides=tuple(self.overrides),
            extra_labels=extra_labels,
        )
        self.turns.append({
            "question": question,
            "answer": result["answer"],
            "status": result["status"],
            "figure_references": list(result["figure_references"]),
        })
        return result


class ConversationStore:
    def __init__(self, answerer):
        self.answerer = answerer
        self.conversations = {}

    def get(self, conversation_id):
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = Conversation(self.answerer)
        return self.conversations[conversation_id]

    def clear(self, conversation_id):
        self.conversations.pop(conversation_id, None)
