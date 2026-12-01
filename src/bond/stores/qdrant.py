from __future__ import annotations

import uuid

from bond.errors import MissingDependency
from bond.types import Chunk


class QdrantStore:
    """Qdrant backend. `url=":memory:"` runs an embedded instance (handy for tests)."""
    def __init__(self, dim: int, collection: str = "bond", url: str = ":memory:", api_key: str | None = None,
                 m: int = 16, ef_construct: int = 200):
        try:
            from qdrant_client import AsyncQdrantClient
        except ImportError as e:
            raise MissingDependency("pip install 'bond-rag[qdrant]'") from e
        self._q = AsyncQdrantClient(location=url, api_key=api_key) if url == ":memory:" else AsyncQdrantClient(url=url, api_key=api_key)
        self.dim, self.collection, self._m, self._ef, self._ready = dim, collection, m, ef_construct, False

    async def _ensure(self):
        if self._ready:
            return
        from qdrant_client import models as m
        if not await self._q.collection_exists(self.collection):
            await self._q.create_collection(self.collection,
                vectors_config=m.VectorParams(size=self.dim, distance=m.Distance.COSINE),
                hnsw_config=m.HnswConfigDiff(m=self._m, ef_construct=self._ef))
            await self._q.create_payload_index(self.collection, "document_id", m.PayloadSchemaType.KEYWORD)
            await self._q.create_payload_index(self.collection, "text", m.TextIndexParams(
                type=m.TextIndexType.TEXT, tokenizer=m.TokenizerType.WORD, lowercase=True))
        self._ready = True

    @staticmethod
    def _pid(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    async def upsert(self, chunks):
        from qdrant_client import models as m
        await self._ensure()
        await self._q.upsert(self.collection, points=[m.PointStruct(id=self._pid(c.id), vector=c.embedding,
            payload={"chunk_id": c.id, "document_id": c.document_id, "text": c.text, "metadata": c.metadata}) for c in chunks])

    async def query(self, vector, k=5, *, document_ids=None):
        from qdrant_client import models as m
        await self._ensure()
        flt = m.Filter(must=[m.FieldCondition(key="document_id", match=m.MatchAny(any=list(document_ids)))]) if document_ids is not None else None
        res = await self._q.query_points(self.collection, query=list(vector), limit=k, query_filter=flt, with_payload=True)
        return [(Chunk(p.payload["chunk_id"], p.payload["document_id"], p.payload["text"], p.payload.get("metadata", {})), p.score)
                for p in res.points]

    async def text_query(self, query, k=5, *, document_ids=None, candidates=200):
        """Qdrant's full-text filter selects candidates (unranked); they are ranked locally with BM25."""
        from qdrant_client import models as m
        from bond.lexical import BM25Index, default_tokenize
        await self._ensure()
        toks = default_tokenize(query)
        if not toks:
            return []
        any_token = m.Filter(should=[m.FieldCondition(key="text", match=m.MatchText(text=t)) for t in toks])
        must: list = [any_token]
        if document_ids is not None:
            must.append(m.FieldCondition(key="document_id", match=m.MatchAny(any=list(document_ids))))
        pts, _ = await self._q.scroll(self.collection, scroll_filter=m.Filter(must=must), limit=candidates, with_payload=True)
        chunks = [Chunk(p.payload["chunk_id"], p.payload["document_id"], p.payload["text"], p.payload.get("metadata", {})) for p in pts]
        sc = BM25Index().score_texts(query, [c.text for c in chunks])
        return sorted(zip(chunks, sc), key=lambda x: x[1], reverse=True)[:k]

    async def delete(self, document_ids):
        from qdrant_client import models as m
        await self._ensure()
        await self._q.delete(self.collection, points_selector=m.FilterSelector(filter=m.Filter(
            must=[m.FieldCondition(key="document_id", match=m.MatchAny(any=list(document_ids)))])))

    async def count(self):
        await self._ensure()
        return (await self._q.count(self.collection, exact=True)).count

    async def close(self):
        await self._q.close()
