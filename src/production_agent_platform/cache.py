"""Semantic cache for repeated questions, in memory."""

from __future__ import annotations

from .retrieval import cosine, hashing_embedding


class SemanticCache:
    def __init__(self, threshold: float = 0.98):
        self.threshold = threshold
        self.entries: list[tuple[list[float], str, dict]] = []
        self.hits = 0
        self.misses = 0

    def lookup(self, question: str) -> dict | None:
        qvec = hashing_embedding(question)
        best, best_score = None, 0.0
        for vec, _, payload in self.entries:
            score = cosine(qvec, vec)
            if score > best_score:
                best, best_score = payload, score
        if best is not None and best_score >= self.threshold:
            self.hits += 1
            return best
        self.misses += 1
        return None

    def store(self, question: str, payload: dict) -> None:
        self.entries.append((hashing_embedding(question), question, payload))

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0

    def stats(self) -> dict:
        return {"hits": self.hits, "misses": self.misses,
                "hit_rate": self.hit_rate, "entries": len(self.entries)}
