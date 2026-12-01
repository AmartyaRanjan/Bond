"""BOND <-> Draco. Needs `pip install draco-harness`.

* `DracoRetriever`  makes a BOND retriever satisfy `draco.adapters.retrieval.Retriever`, so Draco's
                    `retrieval_workload` applies its authorization and tracing around it.
* `register_tools`  registers `knowledge_search` / `web_search` as policy-guarded Draco tools.
* `pipeline_workload` / `graph_workload` expose a BOND pipeline or compiled LangGraph as a Draco workload
                    (register it with `Harness.register` or `AgentRegistry.register`)."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

from bond.errors import MissingDependency

try:
    from draco.adapters.retrieval import Evidence as DracoEvidence
    from draco.adapters.retrieval import RetrievalResult
    from draco.core.context import ExecutionContext
    from draco.core.errors import ContractError
    from draco.tools import ToolFailure, ToolRegistry, native_tool
    from pydantic import BaseModel, Field
except ImportError as e:  # pragma: no cover
    raise MissingDependency("pip install draco-harness") from e


class DracoRetriever:
    def __init__(self, retriever):
        self._r = retriever

    async def retrieve(self, ctx: ExecutionContext, query: str, document_ids: list[str] | None) -> RetrievalResult:
        ctx.check()
        ev = await self._r.retrieve(query, document_ids=document_ids)
        return RetrievalResult(query=query, evidence=[DracoEvidence(**asdict(e)) for e in ev])


class _KnowledgeArgs(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=20)


class _WebArgs(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=10)


def register_tools(registry: ToolRegistry, retriever=None, web=None) -> list[str]:
    """Registers whichever of knowledge/web is given. Web output is flagged untrusted so Draco scans it for injected instructions."""
    names = []
    if retriever is not None:
        @native_tool(registry, name="knowledge_search", description="Search the internal knowledge base; returns evidence passages.",
                     input_model=_KnowledgeArgs, group="bond")
        async def knowledge_search(args: _KnowledgeArgs, ctx: ExecutionContext):
            ctx.check()
            return {"evidence": [asdict(e) for e in await retriever.retrieve(args.query, k=args.k)]}
        names.append("knowledge_search")
    if web is not None:
        @native_tool(registry, name="web_search", description="Search the public web; returns result snippets with URLs.",
                     input_model=_WebArgs, group="bond", untrusted_output=True, permissions={"network"})
        async def web_search(args: _WebArgs, ctx: ExecutionContext):
            ctx.check()
            try:
                return {"evidence": [asdict(e) for e in await web.search(args.query, args.k)]}
            except Exception as exc:
                raise ToolFailure("upstream_error", f"web search failed: {type(exc).__name__}", retryable=True) from exc
        names.append("web_search")
    return names


def _inp(inp: Any) -> tuple[str, list[str] | None]:
    if isinstance(inp, str):
        return inp, None
    if isinstance(inp, dict) and isinstance(inp.get("question") or inp.get("query"), str):
        return inp.get("question") or inp["query"], inp.get("document_ids")
    raise ContractError("input must be a question string or {'question': str, 'document_ids': [...]}")


def pipeline_workload(pipeline):
    """BOND RAGPipeline -> Draco Workload returning the Answer as a dict."""
    async def run(ctx: ExecutionContext, inp: Any) -> dict:
        ctx.check()
        q, docs = _inp(inp)
        return asdict(await pipeline.run(q, document_ids=docs))
    return run


def graph_workload(graph, **kw):
    """Compiled BOND LangGraph -> Draco Workload (thread id, recursion-limit budget and interrupts handled by Draco's adapter)."""
    from draco.adapters.langgraph import graph_workload as gw
    return gw(graph, to_state=lambda x: {"question": _inp(x)[0], "document_ids": _inp(x)[1]},
              from_state=lambda s: s.get("answer", s), **kw)
