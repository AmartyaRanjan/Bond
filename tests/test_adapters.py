import asyncio
import json

import pytest

from bond import EvidenceEvaluator, MemoryStore, QueryRewriter, Retriever, Synthesizer, ingest
from bond.testing import HashEmbedder, ScriptedLLM
from bond.types import Evidence
from tests.test_core import DOCS, llm_for


@pytest.fixture
async def kit():
    e = HashEmbedder()
    s = MemoryStore(e.dim)
    await ingest(s, e, DOCS)
    llm = llm_for(2)
    return Retriever(s, e, k=3), EvidenceEvaluator(llm), QueryRewriter(llm), Synthesizer(llm)


async def test_langgraph(kit):
    from bond.adapters.langgraph import build_rag_graph
    out = await build_rag_graph(*kit).ainvoke({"question": "who made python?"})
    assert out["answer"]["citations"] and out["iterations"] == 2 and len(out["tried"]) >= 2


async def test_langgraph_limit_with_web(kit):
    from bond.adapters.langgraph import build_rag_graph

    class Web:
        async def search(self, q, k=5): return [Evidence("http://x", "Guido", "http://x", None, "http://x")]
    r, _, rw, sy = kit
    llm = llm_for(99)
    out = await build_rag_graph(r, EvidenceEvaluator(llm), rw, sy, Web(), max_iterations=2).ainvoke({"question": "q"})
    assert "used web search fallback" in out["notes"] and out["iterations"] == 2


async def test_langchain(kit):
    from bond.adapters.langchain import BondRetriever, LangChainEmbedder, LangChainLLM, as_tools
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    r = kit[0]
    docs = await BondRetriever(retriever=r, k=2).ainvoke("memory safety language")
    assert len(docs) == 2 and docs[0].metadata["document_id"]
    assert await asyncio.to_thread(BondRetriever(retriever=r, k=1).invoke, "guido")  # sync path, no running loop in that thread
    tool = as_tools(r)[0]
    assert "(" in await tool.ainvoke({"query": "cats"})
    emb = LangChainEmbedder(DeterministicFakeEmbedding(size=8))
    assert len(await emb.embed(["a", "b"])) == 2 and emb.dim == 8
    assert await LangChainLLM(FakeListChatModel(responses=["hi"])).complete("x", system="s") == "hi"


async def test_draco(kit):
    from draco import Harness, Identity
    from draco.adapters.retrieval import retrieval_workload
    from draco.tools import ToolRegistry
    from bond.adapters.draco import DracoRetriever, pipeline_workload, register_tools, graph_workload
    from bond.adapters.langgraph import build_rag_graph
    from bond import RAGPipeline
    r, ev, rw, sy = kit
    h = Harness()
    h.register("retrieval", retrieval_workload(DracoRetriever(r)))
    res = await h.run("retrieval", "who created python")
    assert res.status.value == "completed" and res.output["evidence"]
    h.register("rag", pipeline_workload(RAGPipeline(r, ev, rw, sy)))
    res = await h.run("rag", "who made python?")
    assert res.status.value == "completed" and res.output["citations"]
    h.register("rag_graph", graph_workload(build_rag_graph(r, ev, rw, sy)))
    res = await h.run("rag_graph", {"question": "who made python?"})
    assert res.status.value == "completed" and res.output["citations"]
    bad = await h.run("rag", 123)
    assert bad.status.value == "failed"
    reg = ToolRegistry()
    assert register_tools(reg, r, web=object()) == ["knowledge_search", "web_search"]
    assert reg.get("web_search").untrusted_output
