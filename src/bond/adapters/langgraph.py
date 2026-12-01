"""BOND <-> LangGraph. Needs `pip install langgraph`.

`rag_nodes` returns BOND's RAG steps as LangGraph node functions (retrieve, evaluate, rewrite, web, synthesize) over `RAGState`.
BOND does not build the graph: edges, loop limits, routing and checkpointing are LangGraph's (and Draco's) job, so you wire the
nodes into your own graph. `should_continue` is the one RAG-specific predicate you will want on the evaluate edge.
State holds plain dicts so any checkpointer can serialise it."""
from __future__ import annotations

import operator
from dataclasses import asdict
from typing import Annotated, Any

from typing_extensions import TypedDict

from bond.errors import MissingDependency
from bond.rag.retrieve import rrf
from bond.types import Assessment, Evidence

try:
    import langgraph  # noqa: F401  (fail early with a clear message if missing)
except ImportError as e:  # pragma: no cover
    raise MissingDependency("pip install langgraph") from e


class RAGState(TypedDict, total=False):
    question: str
    document_ids: list[str] | None
    queries: list[str]
    tried: Annotated[list[str], operator.add]
    evidence: list[dict]
    assessment: dict
    iterations: int
    notes: Annotated[list[str], operator.add]
    answer: dict


def _ev(ds) -> list[Evidence]:
    return [Evidence(**d) for d in ds]


def rag_nodes(retriever, evaluator, rewriter, synthesizer, web=None, k: int = 5):
    async def retrieve(s: RAGState):
        qs = s.get("queries") or [s["question"]]
        try:
            found = await retriever.retrieve(qs, k=k, document_ids=s.get("document_ids"))
        except Exception as exc:
            return {"tried": qs, "notes": [f"retrieval failed: {type(exc).__name__}: {exc}"], "iterations": s.get("iterations", 0) + 1,
                    "assessment": asdict(Assessment(False, 0.0, reason="retrieval error"))}
        merged = rrf([_ev(s.get("evidence", [])), found])[:k] if s.get("evidence") else found
        return {"evidence": [asdict(e) for e in merged], "tried": qs, "iterations": s.get("iterations", 0) + 1}

    async def evaluate(s: RAGState):
        if s.get("assessment", {}).get("reason") == "retrieval error":
            return {}
        return {"assessment": asdict(await evaluator.evaluate(s["question"], _ev(s.get("evidence", []))))}

    async def rewrite(s: RAGState):
        return {"queries": await rewriter.rewrite(s["question"], previous=s.get("tried", []), missing=s["assessment"].get("missing", ""))}

    async def web_node(s: RAGState):
        try:
            hits = await web.search(s["question"], k)
        except Exception as exc:
            return {"notes": [f"web search failed: {type(exc).__name__}: {exc}"]}
        merged = rrf([_ev(s.get("evidence", [])), hits])[: k + len(hits)]
        a = await evaluator.evaluate(s["question"], merged)
        return {"evidence": [asdict(e) for e in merged], "assessment": asdict(a), "notes": ["used web search fallback"]}

    async def synthesize(s: RAGState):
        a = s.get("assessment")
        ans = await synthesizer.synthesize(s["question"], _ev(s.get("evidence", [])), Assessment(**a) if a else None, s.get("notes", []))
        return {"answer": asdict(ans)}

    return {"retrieve": retrieve, "evaluate": evaluate, "rewrite": rewrite, "web": web_node, "synthesize": synthesize}


def should_continue(state: RAGState, max_iterations: int = 3) -> str:
    """Suggested edge after `evaluate`: "synthesize" if the evidence is sufficient, "limit" once `max_iterations` rounds
    are used, else "rewrite"."""
    if state.get("assessment", {}).get("sufficient"):
        return "synthesize"
    return "limit" if state.get("iterations", 0) >= max_iterations else "rewrite"
