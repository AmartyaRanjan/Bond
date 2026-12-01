"""Deterministic offline stand-ins for tests and demos."""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Sequence


class HashEmbedder:
    """Bag-of-words hashing embedder: texts sharing words have higher cosine similarity."""
    def __init__(self, dim: int = 256):
        self.dim = dim

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in re.findall(r"\w+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class ScriptedLLM:
    """Returns canned replies in order (last one repeats), or calls `fn(prompt, system)`."""
    def __init__(self, replies: Sequence[str] | Callable[[str, str | None], str]):
        self._replies, self.calls = replies, []

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append(prompt)
        if callable(self._replies):
            return self._replies(prompt, system)
        return self._replies[min(len(self.calls) - 1, len(self._replies) - 1)]
