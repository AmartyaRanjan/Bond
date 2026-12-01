"""BOND <-> LangChain. Needs `pip install langchain-core`."""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from bond.errors import MissingDependency

try:
    from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun
    from langchain_core.documents import Document
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.tools import StructuredTool
except ImportError as e:  # pragma: no cover
    raise MissingDependency("pip install langchain-core") from e


def evidence_to_document(e) -> Document:
    return Document(page_content=e.text, id=e.chunk_id or None,
                    metadata={"document_id": e.document_id, "source": e.source, "score": e.score, **e.locator})


class BondRetriever(BaseRetriever):
    """Any BOND `Retriever` as a LangChain `BaseRetriever` (use it in any LangChain chain or agent)."""
    retriever: Any
    k: int = 5

    async def _aget_relevant_documents(self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun) -> list[Document]:
        return [evidence_to_document(e) for e in await self.retriever.retrieve(query, k=self.k)]

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return [evidence_to_document(e) for e in asyncio.run(self.retriever.retrieve(query, k=self.k))]
        raise RuntimeError("inside a running event loop use ainvoke()/aget_relevant_documents()")


class LangChainEmbedder:
    """LangChain `Embeddings` -> BOND `Embedder`. Pass `dim` or it is probed with one call on first use."""
    def __init__(self, embeddings, dim: int | None = None):
        self._e, self.dim = embeddings, dim or 0

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = await self._e.aembed_documents(list(texts))
        self.dim = self.dim or (len(out[0]) if out else 0)
        return out


class LangChainLLM:
    """Any LangChain chat model -> BOND `LLM`."""
    def __init__(self, chat_model):
        self._m = chat_model

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        msgs = ([SystemMessage(system)] if system else []) + [HumanMessage(prompt)]
        c = (await self._m.ainvoke(msgs)).content
        return c if isinstance(c, str) else "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)


def as_tools(retriever=None, web=None) -> list[StructuredTool]:
    """`knowledge_search` and/or `web_search` as LangChain tools; they return text with the source for each passage."""
    def fmt(ev) -> str:
        return "\n\n".join(f"[{i}] ({e.source}) {e.text}" for i, e in enumerate(ev, 1)) or "No results."
    tools = []
    if retriever is not None:
        async def knowledge_search(query: str) -> str:
            return fmt(await retriever.retrieve(query))
        tools.append(StructuredTool.from_function(coroutine=knowledge_search, name="knowledge_search",
                     description="Search the internal knowledge base."))
    if web is not None:
        async def web_search(query: str) -> str:
            return fmt(await web.search(query))
        tools.append(StructuredTool.from_function(coroutine=web_search, name="web_search",
                     description="Search the public web."))
    return tools
