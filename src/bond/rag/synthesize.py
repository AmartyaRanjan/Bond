from __future__ import annotations

import re
from collections.abc import Sequence

from bond.protocols import LLM
from bond.types import Answer, Assessment, Citation, Evidence

SYSTEM = ("Answer using ONLY the numbered sources. Cite every claim with [n] markers. "
          "If the sources do not contain the answer, say so plainly. Do not invent sources.")


class Synthesizer:
    """Evidence synthesis with citations. Markers pointing at non-existent sources are removed and reported,
    so every citation in the result maps to a real piece of evidence."""
    def __init__(self, llm: LLM, max_chars: int = 1200):
        self.llm, self.max_chars = llm, max_chars

    async def synthesize(self, question: str, evidence: Sequence[Evidence], assessment: Assessment | None = None,
                         notes: list[str] | None = None) -> Answer:
        notes = list(notes or [])
        if not evidence:
            return Answer("I could not find any evidence to answer this question.", [], [], assessment, notes + ["no evidence"])
        ctx = "\n\n".join(f"[{i}] ({e.source}) {e.text[:self.max_chars]}" for i, e in enumerate(evidence, 1))
        text = (await self.llm.complete(f"Sources:\n{ctx}\n\nQuestion: {question}", system=SYSTEM)).strip()
        used = {int(m) for m in re.findall(r"\[(\d+)\]", text)}
        bad = {n for n in used if not 1 <= n <= len(evidence)}
        for n in bad:
            text = text.replace(f"[{n}]", "")
        if bad:
            notes.append(f"removed invalid citation markers {sorted(bad)}")
        good = sorted(used - bad)
        if not good:
            notes.append("answer carries no citations")
        cites = [Citation(n, evidence[n - 1].chunk_id, evidence[n - 1].document_id, evidence[n - 1].source,
                          evidence[n - 1].text[:200]) for n in good]
        return Answer(re.sub(r"[ \t]+", " ", text).strip(), cites, list(evidence), assessment, notes)
