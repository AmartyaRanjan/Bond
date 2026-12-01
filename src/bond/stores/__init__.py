"""Vector store backends. Heavy ones are imported lazily so `import bond` needs only numpy."""
from bond.stores.flat import FlatIndex
from bond.stores.hnsw import HNSWIndex
from bond.stores.memory import MemoryStore
from bond.stores.sqlite import SQLiteStore


def create_store(kind: str, dim: int, **kw):
    """create_store("memory"|"sqlite"|"qdrant"|"opensearch"|"postgres", dim, **backend_kwargs)"""
    if kind == "memory":
        return MemoryStore(dim, **kw)
    if kind == "sqlite":
        return SQLiteStore(kw.pop("path"), dim, **kw)
    if kind == "qdrant":
        from bond.stores.qdrant import QdrantStore
        return QdrantStore(dim, **kw)
    if kind == "opensearch":
        from bond.stores.opensearch import OpenSearchStore
        return OpenSearchStore(dim, **kw)
    if kind in ("postgres", "pgvector"):
        from bond.stores.pgvector import PgVectorStore
        return PgVectorStore(dim, **kw)
    raise ValueError(f"unknown store kind {kind!r}")
