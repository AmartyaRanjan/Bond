from __future__ import annotations

from bond.protocols import LLM
from bond.rag._json import parse_json

SYSTEM = "You rewrite search queries for a retrieval system. Reply with JSON only."


class QueryRewriter:
    """Query reformulation. Uses what the evaluator said was missing, and avoids repeating earlier queries."""
    def __init__(self, llm: LLM, n: int = 2):
        self.llm, self.n = llm, n

    async def rewrite(self, question: str, *, previous: list[str] | None = None, missing: str = "") -> list[str]:
        prompt = (f"Question: {question}\nPrevious queries (do not repeat): {previous or []}\n"
                  f"What the evidence lacked: {missing or 'unknown'}\n"
                  f'Return {{"queries": [up to {self.n} short, distinct search queries]}}.')
        try:
            data = parse_json(await self.llm.complete(prompt, system=SYSTEM))
            qs = data["queries"] if isinstance(data, dict) else data
            out = [q.strip() for q in qs if isinstance(q, str) and q.strip() and q.strip() not in (previous or [])]
        except Exception:  # fail soft: fall back to the original question + missing hint
            out = []
        return out[: self.n] or ([f"{question} {missing}".strip()] if missing and f"{question} {missing}".strip() not in (previous or []) else [])
