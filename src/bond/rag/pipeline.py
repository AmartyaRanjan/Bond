"""Framework-free reference loop: retrieve -> evaluate -> (reformulate -> retrieve)* -> [web] -> synthesize.
Bounded by `max_iterations`; every degradation is recorded in `Answer.notes`. The LangGraph and Draco adapters
reuse the same components so the three runtimes behave identically."""
from __future__ import annotations

from collections.abc import Sequence

from bond.protocols import WebSearch
from bond.rag.evaluate import EvidenceEvaluator
from bond.rag.retrieve import Retriever, rrf
from bond.rag.rewrite import QueryRewriter
from bond.rag.synthesize import Synthesizer
from bond.types import Answer, Evidence


class RAGPipeline:
    def __init__(self, retriever: Retriever, evaluator: EvidenceEvaluator, rewriter: QueryRewriter,
                 synthesizer: Synthesizer, web: WebSearch | None = None, max_iterations: int = 3, k: int = 5):
        self.retriever, self.evaluator, self.rewriter, self.synthesizer = retriever, evaluator, rewriter, synthesizer
        self.web, self.max_iterations, self.k = web, max_iterations, k

    async def run(self, question: str, *, document_ids: Sequence[str] | None = None) -> Answer:
        notes: list[str] = []
        queries, tried = [question], []
        evidence: list[Evidence] = []
        assessment = None
        for i in range(self.max_iterations):
            tried += queries
            try:
                found = await self.retriever.retrieve(queries, k=self.k, document_ids=document_ids)
            except Exception as exc:
                notes.append(f"retrieval failed: {type(exc).__name__}: {exc}")
                break
            evidence = rrf([evidence, found])[: self.k] if evidence else found
            assessment = await self.evaluator.evaluate(question, evidence)
            if assessment.sufficient:
                break
            queries = await self.rewriter.rewrite(question, previous=tried, missing=assessment.missing)
            if not queries:
                notes.append("no new queries to try")
                break
        else:
            notes.append(f"iteration limit ({self.max_iterations}) reached")
        if (assessment is None or not assessment.sufficient) and self.web is not None:
            try:
                web = await self.web.search(question, self.k)
                evidence = rrf([evidence, web])[: self.k + len(web)]
                assessment = await self.evaluator.evaluate(question, evidence)
                notes.append("used web search fallback")
            except Exception as exc:
                notes.append(f"web search failed: {type(exc).__name__}: {exc}")
        return await self.synthesizer.synthesize(question, evidence, assessment, notes)
