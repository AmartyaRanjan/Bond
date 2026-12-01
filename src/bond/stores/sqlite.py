from __future__ import annotations

import asyncio
import json
import sqlite3

import numpy as np

from bond.stores.memory import MemoryStore
from bond.types import Chunk


class SQLiteStore(MemoryStore):
    """Durable store: chunks and vectors live in a SQLite file; an HNSW index is rebuilt in memory on open.
    Fine up to a few hundred thousand chunks; use Qdrant/OpenSearch/Postgres beyond that."""
    def __init__(self, path: str, dim: int, **index_kw):
        super().__init__(dim, **index_kw)
        self._dim, self._db = dim, sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, document_id TEXT NOT NULL,"
                         " text TEXT NOT NULL, metadata TEXT NOT NULL, embedding BLOB NOT NULL)")
        self._db.execute("CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(document_id)")
        self._db.commit()
        self._loaded = False

    async def _load(self) -> None:
        if self._loaded:
            return
        for id_, doc, text, meta, blob in self._db.execute("SELECT id, document_id, text, metadata, embedding FROM chunks"):
            c = Chunk(id_, doc, text, json.loads(meta), np.frombuffer(blob, dtype=np.float32).tolist())
            await MemoryStore.upsert(self, [c])
        self._loaded = True

    async def upsert(self, chunks):
        await self._load()
        rows = [(c.id, c.document_id, c.text, json.dumps(c.metadata), np.asarray(c.embedding, dtype=np.float32).tobytes())
                for c in chunks if c.embedding is not None]
        await asyncio.to_thread(self._write, "INSERT OR REPLACE INTO chunks VALUES(?,?,?,?,?)", rows)
        await MemoryStore.upsert(self, chunks)

    def _write(self, sql, rows):
        with self._db:
            self._db.executemany(sql, rows)

    async def query(self, vector, k=5, *, document_ids=None):
        await self._load()
        return await MemoryStore.query(self, vector, k, document_ids=document_ids)

    async def delete(self, document_ids):
        await self._load()
        await asyncio.to_thread(self._write, "DELETE FROM chunks WHERE document_id=?", [(d,) for d in document_ids])
        await MemoryStore.delete(self, document_ids)

    async def text_query(self, query, k=5, *, document_ids=None):
        await self._load()
        return await MemoryStore.text_query(self, query, k, document_ids=document_ids)

    async def count(self):
        await self._load()
        return await MemoryStore.count(self)

    async def close(self):
        self._db.close()
