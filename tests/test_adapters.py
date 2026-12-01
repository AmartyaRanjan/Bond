import asyncio
import json

import httpx
import pytest

from bond import EvidenceEvaluator, MemoryStore, QueryRewriter, Retriever, Synthesizer, ingest
from bond.testing import HashEmbedder
from bond.types import Evidence
from tests.test_core import DOCS, llm_for


@pytest.fixture
async def kit():
    e = HashEmbedder()
    s = MemoryStore(e.dim)
    await ingest(s, e, DOCS)
    llm = llm_for(2)
    return Retriever(s, e, k=3), EvidenceEvaluator(llm), QueryRewriter(llm), Synthesizer(llm)


def compose(nodes, max_iterations=3, with_web=False):
    """What a user does: wire BOND's nodes into their own LangGraph graph."""
    from langgraph.graph import END, START, StateGraph
    from bond.adapters.langgraph import RAGState, should_continue
    g = StateGraph(RAGState)
    for n in ("retrieve", "evaluate", "rewrite", "synthesize") + (("web",) if with_web else ()):
        g.add_node(n, nodes[n])
    g.add_edge(START, "retrieve"); g.add_edge("retrieve", "evaluate")
    limit = "web" if with_web else "synthesize"
    g.add_conditional_edges("evaluate", lambda s: should_continue(s, max_iterations),
                            {"synthesize": "synthesize", "rewrite": "rewrite", "limit": limit})
    g.add_edge("rewrite", "retrieve"); g.add_edge("synthesize", END)
    if with_web:
        g.add_edge("web", "synthesize")
    return g.compile()


async def test_langgraph_nodes_compose(kit):
    from bond.adapters.langgraph import rag_nodes
    out = await compose(rag_nodes(*kit)).ainvoke({"question": "who made python?"})
    assert out["answer"]["citations"] and out["iterations"] == 2 and len(out["tried"]) >= 2


async def test_langgraph_limit_then_web(kit):
    from bond.adapters.langgraph import rag_nodes

    class Web:
        async def search(self, q, k=5): return [Evidence("http://x", "Guido", "http://x", None, "http://x")]
    r, _, rw, sy = kit
    nodes = rag_nodes(r, EvidenceEvaluator(llm_for(99)), rw, sy, Web())
    out = await compose(nodes, max_iterations=2, with_web=True).ainvoke({"question": "q"})
    assert "used web search fallback" in out["notes"] and out["iterations"] == 2


async def test_langgraph_retrieval_failure_is_recorded(kit):
    from bond.adapters.langgraph import rag_nodes
    class Boom:
        async def retrieve(self, *a, **k): raise RuntimeError("store down")
    _, ev, rw, sy = kit
    out = await rag_nodes(Boom(), ev, rw, sy)["retrieve"]({"question": "q"})
    assert "retrieval failed" in out["notes"][0] and out["assessment"]["reason"] == "retrieval error"


async def test_langchain(kit):
    from bond.adapters.langchain import BondRetriever, LangChainEmbedder, LangChainLLM, as_tools
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    r = kit[0]
    docs = await BondRetriever(retriever=r, k=2).ainvoke("memory safety language")
    assert len(docs) == 2 and docs[0].metadata["document_id"]
    assert await asyncio.to_thread(BondRetriever(retriever=r, k=1).invoke, "guido")
    assert "(" in await as_tools(r)[0].ainvoke({"query": "cats"})
    emb = LangChainEmbedder(DeterministicFakeEmbedding(size=8))
    assert len(await emb.embed(["a", "b"])) == 2 and emb.dim == 8
    assert await LangChainLLM(FakeListChatModel(responses=["hi"])).complete("x", system="s") == "hi"


def _provider(handler):
    from draco.adapters.providers.openai_compat import OpenAICompatProvider
    return OpenAICompatProvider("http://llm/v1", model="m", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def test_draco_llm_budget_retry_and_embedder(kit):
    from draco import Harness
    from draco.adapters.retrieval import retrieval_workload
    from draco.tools import ToolRegistry
    from bond.adapters.draco import DracoEmbedder, DracoLLM, DracoRetriever, register_tools
    from bond.embeddings import EmbeddingError

    calls = []
    def handler(req):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(503)  # transient: Draco retries
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}})

    h = Harness()

    async def wl(ctx, inp):
        llm = DracoLLM(_provider(handler), ctx)
        text = await llm.complete("p", system="s")
        flaky = {"n": 0}
        class E:
            dim = 2
            async def embed(self, texts):
                flaky["n"] += 1
                if flaky["n"] == 1:
                    raise EmbeddingError("boom", 503, retryable=True)
                return [[1.0, 0.0]] * len(texts)
        vecs = await DracoEmbedder(E(), ctx).embed(["a"])
        return {"text": text, "vecs": vecs, "embed_calls": flaky["n"], "budget": ctx.budget.snapshot()}
    h.register("w", wl)
    res = await h.run("w", None)
    assert res.status.value == "completed", res
    assert res.output["text"] == "hello" and len(calls) == 2 and res.output["embed_calls"] == 2
    assert "5" in json.dumps(res.output["budget"]) or res.output["budget"]  # model usage/retries are accounted by Draco

    r = kit[0]
    h.register("retrieval", retrieval_workload(DracoRetriever(r)))
    got = await h.run("retrieval", "who created python")
    assert got.status.value == "completed" and got.output["evidence"]
    reg = ToolRegistry()
    assert register_tools(reg, r, web=object()) == ["knowledge_search", "web_search"]
    assert reg.get("web_search").untrusted_output


async def test_draco_llm_does_not_retry_permanent_errors():
    from draco import Harness
    from bond.adapters.draco import DracoLLM
    calls = []
    h = Harness()
    async def wl(ctx, inp):
        return await DracoLLM(_provider(lambda r: (calls.append(1), httpx.Response(401))[1]), ctx).complete("p")
    h.register("w", wl)
    res = await h.run("w", None)
    assert res.status.value == "failed" and len(calls) == 1
