"""A backend that answers instantly, so the routing and the loop can be tested on a laptop.

The real backend needs about 12 GB of GPU memory and 90 seconds a request. Everything worth
testing about the orchestration, the revise cap and the failure handling is independent of
what the models actually say, so the tests drive this instead.
"""
from PIL import Image


class StubBackend:
    """Scripted answers. `verdicts` is consumed one per critique call."""

    def __init__(self, verdicts=("accept",), score=0.4, fix="Make the sky bluer.",
                 unsafe=False, caption="A ninja on a rooftop at sunset."):
        self.verdicts = list(verdicts)
        self.score, self.fix, self.unsafe, self.caption = score, fix, unsafe, caption
        self.calls = []

    def ask(self, image, question, limit=256):
        self.calls.append(question[:40])
        if "VERDICT" in question:
            verdict = self.verdicts.pop(0) if self.verdicts else "accept"
            return f"VERDICT: {verdict}\nFIX: {self.fix if verdict == 'revise' else 'none'}"
        if question.startswith("Does this image contain"):
            return "yes" if self.unsafe else "no"
        if question.startswith("Describe"):
            return self.caption
        if question.startswith("List"):
            return "ninja, rooftop, clouds"
        if question.startswith("Transcribe"):
            return "none"
        return "An answer."

    def similarity(self, image, text):
        return self.score

    def restyle(self, image, prompt, seed, adapter=True):
        self.calls.append(f"restyle adapter={adapter} seed={seed}")
        return Image.new("RGB", (64, 64), "orange"), False

    def apply_edit(self, image, instruction, seed):
        self.calls.append(f"edit seed={seed}")
        return Image.new("RGB", (64, 64), "blue"), False
