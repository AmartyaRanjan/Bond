from __future__ import annotations

from collections.abc import Sequence

from bond.protocols import LLM
from bond.rag._json import parse_json
from bond.types import Assessment, Evidence

SYSTEM = "You judge whether evidence is sufficient to answer a question. Reply with JSON only."


class EvidenceEvaluator:
    """LLM-judged sufficiency. If the model output is unusable it degrades to a score heuristic and says so."""
    def __init__(self, llm: LLM, threshold: float = 0.6, fallback_min_score: float = 0.3):
        self.llm, self.threshold, self.fallback_min_score = llm, threshold, fallback_min_score

    async def evaluate(self, question: str, evidence: Sequence[Evidence]) -> Assessment:
        if not evidence:
            return Assessment(False, 0.0, missing="no evidence retrieved", reason="empty")
        ctx = "\n".join(f"[{i}] {e.text[:600]}" for i, e in enumerate(evidence, 1))
        prompt = (f"Question: {question}\nEvidence:\n{ctx}\n"
                  'Return {"score": 0..1 (does the evidence fully answer the question?), "missing": "what is still unknown", "reason": "..."}')
        try:
            d = parse_json(await self.llm.complete(prompt, system=SYSTEM))
            score = min(1.0, max(0.0, float(d["score"])))
            return Assessment(score >= self.threshold, score, str(d.get("missing", "")), str(d.get("reason", "")))
        except Exception as exc:
            top = max((e.score or 0.0) for e in evidence)
            return Assessment(top >= self.fallback_min_score, top, reason=f"heuristic fallback ({type(exc).__name__})")
