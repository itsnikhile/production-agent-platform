"""Model layer. The default fake model is deterministic and extractive.

It builds answers only from retrieved passages, so every claim can be
checked against a citation. Real providers plug in behind the same
interface through config, but they need API keys and are not exercised
in tests or CI.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from .retrieval import tokenize


class AgentAnswer(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    action_taken: str | None = None
    refused: bool = False


def estimate_tokens(text: str) -> int:
    """Rough token estimate, about four characters per token."""
    return max(1, len(text) // 4)


class FakeModel:
    name = "fake-extractive"

    def compose(self, question: str, passages: list[dict]) -> AgentAnswer:
        terms = set(tokenize(question))
        picked: list[tuple[int, str, str]] = []
        for rank, passage in enumerate(passages):
            for sentence in re.split(r"(?<=[.!?])\s+", passage["text"]):
                overlap = len(terms & set(tokenize(sentence)))
                # Keep weak matches out unless they come from the top passage.
                if overlap >= 2 or (rank == 0 and overlap == 1):
                    picked.append((overlap, sentence.strip(), passage["source_id"]))
        picked.sort(key=lambda item: -item[0])
        chosen = picked[:4]
        if not chosen:
            return AgentAnswer(
                answer="I could not find a grounded answer in the documents.",
                confidence=0.0, refused=True,
            )
        answer = " ".join(
            f"{sentence} [{source}]" for _, sentence, source in chosen
        )
        citations = sorted({source for _, _, source in chosen})
        confidence = round(min(0.95, 0.55 + 0.1 * len(citations)), 2)
        return AgentAnswer(answer=answer, citations=citations, confidence=confidence)


def get_model(provider: str):
    if provider == "fake":
        return FakeModel()
    raise RuntimeError(
        f"MODEL_PROVIDER={provider} is a config placeholder in this repo. "
        "It needs an API key and a provider client, and it is not tested "
        "here. Use MODEL_PROVIDER=fake for the offline demo."
    )
