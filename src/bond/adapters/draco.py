"""BOND <-> Draco. Needs `pip install draco-harness`. BOND adds RAG capability; Draco keeps everything about running it.

* `DracoLLM`       a Draco `ModelProvider` as a BOND `LLM`. Each call is budget-charged, traced, cancellable and retried
                   by Draco (`generate` + `call_with_retry`). Build one per execution, from the workload's `ctx`.
* `DracoEmbedder`  a BOND embedder run under Draco's retry and cancellation.
* `DracoRetriever` a BOND retriever as `draco.adapters.retrieval.Retriever`, so Draco's `retrieval_workload` applies
                   authorization and tracing around it.
* `register_tools` `knowledge_search` / `web_search` as policy-guarded Draco tools.

Routing, handoffs, budgets, deadlines and graph execution are Draco's (`Router`, `Harness`, `graph_workload`); not repeated here."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict

from bond.errors import MissingDependency

try:
    from draco.adapters.model_provider import ModelProvider, ModelRequest
    from draco.adapters.model_provider import generate as draco_generate
    from draco.adapters.retrieval import Evidence as DracoEvidence
    from draco.adapters.retrieval import RetrievalResult
    from draco.core.context import ExecutionContext
    from draco.harness.instrument import call_with_retry
    from draco.tools import ToolFailure, ToolRegistry, native_tool
    from pydantic import BaseModel, Field
except ImportError as e:  # pragma: no cover
    raise MissingDependency("pip install draco-harness") from e


def _retryable(exc: BaseException) -> bool:
    return bool(getattr(exc, "retryable", False))


class DracoLLM:
    """BOND `LLM` backed by a Draco provider, e.g. `OpenAICompatProvider("http://localhost:11434/v1", model="llama3.1")`."""
    def __init__(self, provider: ModelProvider, ctx: ExecutionContext, *, model: str | None = None,
                 params: dict | None = None, max_attempts: int = 3):
        self.provider, self.ctx, self.model, self.params, self.max_attempts = provider, ctx, model, params or {}, max_attempts

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        req = ModelRequest(msgs, self.model, dict(self.params))
        resp = await call_with_retry(self.ctx, lambda: draco_generate(self.ctx, self.provider, req),
                                     max_attempts=self.max_attempts)
        return resp.text


class DracoEmbedder:
    """Runs any BOND embedder under Draco's cancellation check and retry (transient `EmbeddingError`s only)."""
    def __init__(self, embedder, ctx: ExecutionContext, max_attempts: int = 3):
        self._e, self.ctx, self.max_attempts = embedder, ctx, max_attempts

    @property
    def dim(self) -> int:
        return self._e.dim

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return await call_with_retry(self.ctx, lambda: self._e.embed(texts), max_attempts=self.max_attempts, retry_on=_retryable)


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
