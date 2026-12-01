import json
import random

import numpy as np
import pytest

from bond import (BM25Index, EvidenceEvaluator, FlatIndex, HNSWIndex, LexicalReranker, MemoryStore, QueryRewriter,
                  Retriever, SQLiteStore, Synthesizer, cosine, create_store, dot, euclidean, ingest, mmr,
                  split_text, weighted_fusion)
from bond.stores.qdrant import QdrantStore
from bond.testing import HashEmbedder, ScriptedLLM
from bond.types import Evidence

DOCS = [("cats", "Cats are small carnivorous mammals. Cats purr when content."),
        ("dogs", "Dogs are loyal domesticated animals. Dogs bark at strangers."),
        ("python", "Python is a programming language created by Guido van Rossum."),
        ("rust", "Rust is a systems programming language focused on memory safety.")]


def test_similarity():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1) and cosine([1, 0], [0, 1]) == pytest.approx(0)
    assert cosine([0, 0], [1, 1]) == 0.0 and dot([1, 2], [3, 4]) == 11 and euclidean([0, 0], [3, 4]) == -5


def test_hnsw_recall():
    rng = np.random.default_rng(1)
    data = rng.normal(size=(1500, 32))
    idx = HNSWIndex(32, M=16, ef_construction=100, ef_search=64)
    for v in data:
        idx.add(v)
    hit = tot = 0
    for q in rng.normal(size=(40, 32)):
        truth = {n for n, _ in idx.brute_force(q, 10)}
        hit += len(truth & {n for n, _ in idx.search(q, 10)})
        tot += 10
    assert hit / tot > 0.9


def test_hnsw_delete_and_flat_metrics():
    idx = HNSWIndex(2)
    a, b = idx.add([1, 0]), idx.add([0.9, 0.1])
    idx.delete(a)
    assert [n for n, _ in idx.search([1, 0], 2)] == [b]
    f = FlatIndex(2, "euclidean")
    f.add([0, 0]); n = f.add([5, 5])
    assert f.search([4, 4], 1)[0][0] == n


def test_bm25():
    ix = BM25Index()
    ix.add("a", "the quick brown fox"); ix.add("b", "lazy dogs sleep"); ix.add("c", "fox fox fox jumps")
    assert [k for k, _ in ix.search("fox", 3)] == ["c", "a"]
    ix.delete("c")
    assert [k for k, _ in ix.search("fox", 3)] == ["a"]
    assert ix.search("fox", 3, allowed={"b"}) == []


def test_split_text():
    parts = split_text("word " * 500, 200, 20)
    assert all(len(p) <= 260 for p in parts) and len(parts) > 5
    assert split_text("short") == ["short"] and split_text("  ") == []


async def _stores(tmp_path):
    e = HashEmbedder()
    yield "memory", MemoryStore(e.dim)
    yield "flat", MemoryStore(e.dim, index="flat")
    yield "sqlite", SQLiteStore(str(tmp_path / "b.db"), e.dim)
    yield "qdrant", QdrantStore(e.dim, collection="t")


@pytest.mark.parametrize("name", ["memory", "flat", "sqlite", "qdrant"])
async def test_store_conformance(tmp_path, name):
    e = HashEmbedder()
    store = {s: st async for s, st in _stores(tmp_path)}[name]
    assert await ingest(store, e, DOCS) == 4 and await store.count() == 4
    top = (await store.query((await e.embed(["programming language"]))[0], 2))
    assert {c.document_id for c, _ in top} == {"python", "rust"} and top[0][1] >= top[1][1]
    only = await store.query((await e.embed(["programming language"]))[0], 4, document_ids=["cats"])
    assert {c.document_id for c, _ in only} == {"cats"}
    lex = await store.text_query("Guido", 3)
    assert lex and lex[0][0].document_id == "python"
    await ingest(store, e, [("python", "Python updated text")])  # replaces, not duplicates
    assert await store.count() == 4
    await store.delete(["cats"])
    assert await store.count() == 3
    await store.close()


async def test_sqlite_persists(tmp_path):
    e, path = HashEmbedder(), str(tmp_path / "p.db")
    s1 = SQLiteStore(path, e.dim); await ingest(s1, e, DOCS); await s1.close()
    s2 = SQLiteStore(path, e.dim)
    assert await s2.count() == 4
    assert (await s2.text_query("Rust memory", 1))[0][0].document_id == "rust"


async def test_hybrid_mmr_rerank():
    e, s = HashEmbedder(), MemoryStore(HashEmbedder().dim)
    await ingest(s, e, DOCS)
    for kw in (dict(mode="lexical"), dict(mode="hybrid"), dict(mode="hybrid", fusion="weighted"),
               dict(mode="hybrid", mmr_lambda=0.5, reranker=LexicalReranker())):
        out = await Retriever(s, e, k=2, **kw).retrieve("memory safety programming")
        assert out[0].document_id == "rust" and len(out) == 2, kw
    multi = await Retriever(s, e, k=3).retrieve(["cats purr", "Guido Python"])
    assert {x.document_id for x in multi[:2]} == {"cats", "python"}
    with pytest.raises(Exception):
        Retriever(object(), e, mode="lexical")


def test_fusion_and_mmr():
    a = [Evidence("1", "x", "c1", 0.9), Evidence("2", "y", "c2", 0.1)]
    b = [Evidence("2", "y", "c2", 5.0), Evidence("3", "z", "c3", 1.0)]
    assert weighted_fusion([a, b], [0.4, 0.6])[0].chunk_id == "c2"
    assert mmr([1, 0], [[1, 0], [1, 0.01], [0.5, 0.8]], 2, 0.3) == [0, 2]  # skips the near-duplicate


def llm_for(sufficient_after: int):
    """Scripted LLM answering the three RAG roles by system prompt."""
    n = {"eval": 0}
    def fn(prompt, system):
        if "rewrite search queries" in (system or ""):
            return json.dumps({"queries": ["Guido van Rossum creator"]})
        if "judge whether" in (system or ""):
            n["eval"] += 1
            ok = n["eval"] >= sufficient_after
            return json.dumps({"score": 0.9 if ok else 0.1, "missing": "who created it", "reason": "r"})
        return "Python was created by Guido van Rossum [1]. Also [9]."
    return ScriptedLLM(fn)


async def test_synthesizer_cites_and_drops_invalid_markers():
    ev = [Evidence("python", "Python was created by Guido van Rossum.", "c1", 0.9, "py.pdf")]
    ans = await Synthesizer(llm_for(1)).synthesize("who made python?", ev)
    assert [c.marker for c in ans.citations] == [1] and ans.citations[0].source == "py.pdf" and "[9]" not in ans.text
    assert any("invalid citation" in n for n in ans.notes)
    none = await Synthesizer(ScriptedLLM(["no markers here"])).synthesize("q", ev)
    assert none.citations == [] and any("no citations" in n for n in none.notes)
    empty = await Synthesizer(ScriptedLLM(["x"])).synthesize("q", [])
    assert "could not find" in empty.text and empty.notes == ["no evidence"]


async def test_rewriter_avoids_repeats_and_fails_soft():
    llm = llm_for(1)
    assert await QueryRewriter(llm).rewrite("q", previous=["other"], missing="m") == ["Guido van Rossum creator"]
    assert await QueryRewriter(llm).rewrite("q", previous=["Guido van Rossum creator"], missing="m") == ["q m"]  # repeat filtered -> fallback
    assert await QueryRewriter(ScriptedLLM(["garbage"])).rewrite("q", missing="") == []  # nothing useful to try


async def test_evaluator_llm_and_heuristic_fallback():
    ev = [Evidence("d", "t", "c", 0.8)]
    assert (await EvidenceEvaluator(llm_for(1)).evaluate("q", ev)).sufficient
    assert not (await EvidenceEvaluator(llm_for(99)).evaluate("q", ev)).sufficient
    a = await EvidenceEvaluator(ScriptedLLM(["garbage"])).evaluate("q", ev)
    assert a.sufficient and "heuristic" in a.reason
    assert (await EvidenceEvaluator(llm_for(1)).evaluate("q", [])).reason == "empty"
