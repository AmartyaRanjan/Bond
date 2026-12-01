"""Recursive text splitter with overlap, and an ingest helper."""
from __future__ import annotations

import hashlib
from collections.abc import Sequence

from bond.protocols import Embedder, VectorStore
from bond.types import Chunk

_SEPS = ["\n\n", "\n", ". ", " "]


def split_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    """Split on the coarsest separator that keeps pieces <= size, then merge with `overlap` characters of carry-over."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []

    def pieces(t: str, seps: list[str]) -> list[str]:
        if len(t) <= size or not seps:
            return [t[i:i + size] for i in range(0, len(t), size)] if len(t) > size else [t]
        out = []
        for part in t.split(seps[0]):
            if part:
                out += pieces(part, seps[1:]) if len(part) > size else [part]
        return out

    chunks, cur = [], ""
    for p in pieces(text, _SEPS):
        if cur and len(cur) + len(p) + 1 > size:
            chunks.append(cur)
            cur = (cur[-overlap:] + " " + p) if overlap else p
        else:
            cur = f"{cur} {p}".strip() if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def make_chunks(document_id: str, text: str, source: str = "", size: int = 800, overlap: int = 100,
                metadata: dict | None = None) -> list[Chunk]:
    return [Chunk(id=hashlib.sha1(f"{document_id}:{i}:{t}".encode()).hexdigest()[:20], document_id=document_id, text=t,
                  metadata={**(metadata or {}), "source": source or document_id, "index": i})
            for i, t in enumerate(split_text(text, size, overlap))]


async def ingest(store: VectorStore, embedder: Embedder, documents: Sequence[tuple[str, str]], *, source_names: dict[str, str] | None = None,
                 size: int = 800, overlap: int = 100, batch: int = 64) -> int:
    """documents: [(document_id, text)]. Re-ingesting a document replaces its previous chunks. Returns chunk count."""
    total = 0
    for doc_id, text in documents:
        chunks = make_chunks(doc_id, text, (source_names or {}).get(doc_id, ""), size, overlap)
        await store.delete([doc_id])
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            for c, v in zip(part, await embedder.embed([c.text for c in part])):
                c.embedding = v
            await store.upsert(part)
        total += len(chunks)
    return total
