from __future__ import annotations

from bond.errors import MissingDependency
from bond.types import Chunk


class OpenSearchStore:
    """OpenSearch k-NN backend (HNSW via the Lucene engine)."""
    def __init__(self, dim: int, index: str = "bond", hosts=("http://localhost:9200",), m: int = 16,
                 ef_construction: int = 200, **client_kwargs):
        try:
            from opensearchpy import AsyncOpenSearch
        except ImportError as e:
            raise MissingDependency("pip install 'bond-rag[opensearch]'") from e
        self._c = AsyncOpenSearch(hosts=list(hosts), **client_kwargs)
        self.dim, self.index, self._m, self._ef, self._ready = dim, index, m, ef_construction, False

    async def _ensure(self):
        if self._ready:
            return
        if not await self._c.indices.exists(index=self.index):
            await self._c.indices.create(index=self.index, body={
                "settings": {"index": {"knn": True}},
                "mappings": {"properties": {
                    "document_id": {"type": "keyword"}, "text": {"type": "text"}, "metadata": {"type": "object", "enabled": False},
                    "embedding": {"type": "knn_vector", "dimension": self.dim, "method": {
                        "name": "hnsw", "space_type": "cosinesimil", "engine": "lucene",
                        "parameters": {"m": self._m, "ef_construction": self._ef}}}}}})
        self._ready = True

    async def upsert(self, chunks):
        from opensearchpy.helpers import async_bulk
        await self._ensure()
        await async_bulk(self._c, ({"_index": self.index, "_id": c.id, "_source": {
            "document_id": c.document_id, "text": c.text, "metadata": c.metadata, "embedding": c.embedding}} for c in chunks),
            refresh=True)

    async def query(self, vector, k=5, *, document_ids=None):
        knn = {"vector": list(vector), "k": k}
        if document_ids is not None:
            knn["filter"] = {"terms": {"document_id": list(document_ids)}}
        r = await self._c.search(index=self.index, body={"size": k, "query": {"knn": {"embedding": knn}},
                                                         "_source": ["document_id", "text", "metadata"]})
        # Lucene cosinesimil scores are (1 + cos) / 2; map back to cosine.
        return [(Chunk(h["_id"], h["_source"]["document_id"], h["_source"]["text"], h["_source"].get("metadata", {})),
                 2 * h["_score"] - 1) for h in r["hits"]["hits"]]

    async def text_query(self, query, k=5, *, document_ids=None):
        """Native BM25 `match` query."""
        await self._ensure()
        flt = [{"terms": {"document_id": list(document_ids)}}] if document_ids is not None else []
        r = await self._c.search(index=self.index, body={"size": k, "_source": ["document_id", "text", "metadata"],
            "query": {"bool": {"must": [{"match": {"text": query}}], "filter": flt}}})
        return [(Chunk(h["_id"], h["_source"]["document_id"], h["_source"]["text"], h["_source"].get("metadata", {})), h["_score"])
                for h in r["hits"]["hits"]]

    async def delete(self, document_ids):
        await self._ensure()
        await self._c.delete_by_query(index=self.index, refresh=True,
                                      body={"query": {"terms": {"document_id": list(document_ids)}}})

    async def count(self):
        await self._ensure()
        return (await self._c.count(index=self.index))["count"]

    async def close(self):
        await self._c.close()
