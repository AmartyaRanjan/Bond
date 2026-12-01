"""BOND <-> LangGraph. Needs `pip install langgraph`.

`build_rag_graph` wires BOND components into a graph: retrieve -> evaluate -> (rewrite -> retrieve)* -> [web] -> synthesize.
State holds plain dicts so any checkpointer can serialise it. `rag_nodes` returns the bare node functions
if you want to compose your own graph (e.g. an orchestrator that routes between a RAG agent and a web agent)."""
from __future__ import annotations

import operator
from dataclasses import asdict
from typing import Annotated, Any

from typing_extensions import TypedDict

from bond.errors import MissingDependency
from bond.rag.retrieve import rrf
from bond.types import Assessment, Evidence

try:
    from langgraph.graph import END, START, StateGraph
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


def build_rag_graph(retriever, evaluator, rewriter, synthesizer, web=None, *, max_iterations: int = 3, k: int = 5, checkpointer=None):
    n = rag_nodes(retriever, evaluator, rewriter, synthesizer, web, k)
    g = StateGraph(RAGState)
    for name, fn in n.items():
        if name != "web" or web is not None:
            g.add_node(name, fn)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "evaluate")
    fallback = "web" if web is not None else "synthesize"

    def after_eval(s: RAGState) -> str:
        if s.get("assessment", {}).get("sufficient"):
            return "synthesize"
        return fallback if s.get("iterations", 0) >= max_iterations else "rewrite"

    g.add_conditional_edges("evaluate", after_eval, {"synthesize": "synthesize", "rewrite": "rewrite", fallback: fallback})
    g.add_conditional_edges("rewrite", lambda s: "retrieve" if s.get("queries") else fallback,
                            {"retrieve": "retrieve", fallback: fallback})
    if web is not None:
        g.add_edge("web", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile(checkpointer=checkpointer)
