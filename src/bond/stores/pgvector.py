from __future__ import annotations

import json

from bond.errors import MissingDependency
from bond.types import Chunk


def _vec(v) -> str:
    return "[" + ",".join(repr(float(x)) for x in v) + "]"


class PgVectorStore:
    """PostgreSQL + pgvector (HNSW, cosine). Needs `CREATE EXTENSION vector` privileges on first use."""
    def __init__(self, dim: int, dsn: str, table: str = "bond_chunks", m: int = 16, ef_construction: int = 64):
        try:
            import psycopg  # noqa: F401
        except ImportError as e:
            raise MissingDependency("pip install 'bond-rag[postgres]'") from e
        if not table.isidentifier():
            raise ValueError("table must be a plain identifier")
        self.dim, self.dsn, self.table, self._m, self._ef, self._ready = dim, dsn, table, m, ef_construction, False

    async def _conn(self):
        import psycopg
        return await psycopg.AsyncConnection.connect(self.dsn, autocommit=True)

    async def _ensure(self):
        if self._ready:
            return
        async with await self._conn() as c:
            await c.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await c.execute(f"CREATE TABLE IF NOT EXISTS {self.table}(id text PRIMARY KEY, document_id text NOT NULL,"
                            f" text text NOT NULL, metadata jsonb NOT NULL DEFAULT '{{}}', embedding vector({self.dim}) NOT NULL,"
                            f" tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED)")
            await c.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_fts ON {self.table} USING gin (tsv)")
            await c.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_doc ON {self.table}(document_id)")
            await c.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_hnsw ON {self.table} USING hnsw (embedding vector_cosine_ops)"
                            f" WITH (m={int(self._m)}, ef_construction={int(self._ef)})")
        self._ready = True

    async def upsert(self, chunks):
        await self._ensure()
        async with await self._conn() as c, c.cursor() as cur:
            await cur.executemany(
                f"INSERT INTO {self.table}(id, document_id, text, metadata, embedding) VALUES (%s,%s,%s,%s,%s::vector)"
                " ON CONFLICT (id) DO UPDATE SET document_id=EXCLUDED.document_id, text=EXCLUDED.text,"
                " metadata=EXCLUDED.metadata, embedding=EXCLUDED.embedding",
                [(x.id, x.document_id, x.text, json.dumps(x.metadata), _vec(x.embedding)) for x in chunks])

    async def query(self, vector, k=5, *, document_ids=None):
        await self._ensure()
        where, args = "", [_vec(vector)]
        if document_ids is not None:
            where, args = "WHERE document_id = ANY(%s)", [_vec(vector), list(document_ids)]
        args += [_vec(vector), k]
        async with await self._conn() as c, c.cursor() as cur:
            await cur.execute(f"SELECT id, document_id, text, metadata, 1 - (embedding <=> %s::vector) FROM {self.table} {where}"
                              " ORDER BY embedding <=> %s::vector LIMIT %s", args)
            return [(Chunk(i, d, t, m if isinstance(m, dict) else json.loads(m)), float(s)) for i, d, t, m, s in await cur.fetchall()]

    async def text_query(self, query, k=5, *, document_ids=None):
        """Postgres full-text search ranked with ts_rank_cd."""
        await self._ensure()
        where, args = "tsv @@ websearch_to_tsquery('english', %s)", [query, query]
        if document_ids is not None:
            where += " AND document_id = ANY(%s)"
            args.append(list(document_ids))
        args.append(k)
        async with await self._conn() as c, c.cursor() as cur:
            await cur.execute(f"SELECT id, document_id, text, metadata, ts_rank_cd(tsv, websearch_to_tsquery('english', %s)) AS r"
                              f" FROM {self.table} WHERE {where} ORDER BY r DESC LIMIT %s", args)
            return [(Chunk(i, d, t, m if isinstance(m, dict) else json.loads(m)), float(s)) for i, d, t, m, s in await cur.fetchall()]

    async def delete(self, document_ids):
        await self._ensure()
        async with await self._conn() as c:
            await c.execute(f"DELETE FROM {self.table} WHERE document_id = ANY(%s)", [list(document_ids)])

    async def count(self):
        await self._ensure()
        async with await self._conn() as c, c.cursor() as cur:
            await cur.execute(f"SELECT count(*) FROM {self.table}")
            return (await cur.fetchone())[0]

    async def close(self):
        pass
