import json

import httpx
import pytest

from bond.embeddings import EmbeddingError, GeminiEmbedder, OpenAICompatEmbedder, create_embedder


def client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_openai_compat_embedder_orders_and_batches():
    sizes = []
    def h(req):
        ins = json.loads(req.content)["input"]; sizes.append(len(ins))
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [float(i), 1.0]} for i in reversed(range(len(ins)))]})
    e = OpenAICompatEmbedder("m", "http://x", client=client(h))
    e.batch = 2
    out = await e.embed(["a", "b", "c"])
    assert out == [[0.0, 1.0], [1.0, 1.0], [0.0, 1.0]] and sizes == [2, 1] and e.dim == 2


async def test_gemini_embedder():
    def h(req):
        assert req.headers["x-goog-api-key"] == "k"
        return httpx.Response(200, json={"embeddings": [{"values": [0.1, 0.2, 0.3]}] * len(json.loads(req.content)["requests"])})
    g = GeminiEmbedder("text-embedding-004", "k", client=client(h))
    assert len(await g.embed(["a"] * 150)) == 150 and g.dim == 3


async def test_errors_are_typed_and_do_not_echo_input():
    for status, retryable in ((429, True), (503, True), (401, False)):
        e = OpenAICompatEmbedder("m", "http://x", client=client(lambda r, s=status: httpx.Response(s, text="secret input text")))
        with pytest.raises(EmbeddingError) as ei:
            await e.embed(["x"])
        assert ei.value.retryable is retryable and "secret" not in str(ei.value)


def test_factory(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk")
    assert isinstance(create_embedder("openai:text-embedding-3-small"), OpenAICompatEmbedder)
    o = create_embedder("ollama:nomic-embed-text")
    assert o.base_url == "http://localhost:11434/v1" and o.api_key is None
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(EmbeddingError):
        create_embedder("openai:x")
    assert create_embedder("openai:x", base_url="http://gw/v1").api_key is None
    with pytest.raises(ValueError):
        create_embedder("nope:x")
    with pytest.raises(ValueError):
        create_embedder("noprefix")
