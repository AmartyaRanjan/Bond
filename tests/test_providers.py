import json

import httpx
import pytest

from bond.providers import (AnthropicLLM, GeminiEmbedder, GeminiLLM, OpenAICompatEmbedder, OpenAICompatLLM, ProviderError,
                            create_embedder, create_llm)


def client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_openai_compat():
    seen = {}
    def h(req):
        seen.update(url=str(req.url), auth=req.headers["authorization"], body=json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
    llm = OpenAICompatLLM("m", "http://x/v1/", "k", client=client(h))
    assert await llm.complete("p", system="s") == "hi"
    assert seen["url"] == "http://x/v1/chat/completions" and seen["auth"] == "Bearer k"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "s"}


async def test_anthropic_and_gemini_shapes():
    def ha(req):
        assert req.headers["x-api-key"] == "k" and req.headers["anthropic-version"]
        b = json.loads(req.content); assert b["system"] == "s" and b["messages"][0]["content"] == "p"
        return httpx.Response(200, json={"content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]})
    assert await AnthropicLLM("m", "k", client=client(ha)).complete("p", system="s") == "AB"

    def hg(req):
        assert req.headers["x-goog-api-key"] == "k" and req.url.path.endswith("/models/g:generateContent")
        assert json.loads(req.content)["systemInstruction"]["parts"][0]["text"] == "s"
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "G"}]}}]})
    assert await GeminiLLM("g", "k", client=client(hg)).complete("p", system="s") == "G"
    with pytest.raises(ProviderError):
        await GeminiLLM("g", "k", client=client(lambda r: httpx.Response(200, json={"promptFeedback": {}}))).complete("p")


async def test_retry_then_fail_fast():
    calls = []
    def h(req):
        calls.append(1)
        return httpx.Response(429 if len(calls) < 3 else 200, json={"choices": [{"message": {"content": "ok"}}]})
    assert await OpenAICompatLLM("m", "http://x", client=client(h), retries=3).complete("p") == "ok" and len(calls) == 3
    calls.clear()
    with pytest.raises(ProviderError) as ei:
        await OpenAICompatLLM("m", "http://x", client=client(lambda r: (calls.append(1), httpx.Response(401, text="no"))[1])).complete("p")
    assert ei.value.status == 401 and len(calls) == 1  # 4xx is not retried


async def test_embedders():
    def h(req):
        ins = json.loads(req.content)["input"]
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [float(i), 1.0]} for i in reversed(range(len(ins)))]})
    e = OpenAICompatEmbedder("m", "http://x", client=client(h))
    out = await e.embed(["a", "b", "c"])
    assert out[0] == [0.0, 1.0] and out[2] == [2.0, 1.0] and e.dim == 2

    def hg(req):
        n = len(json.loads(req.content)["requests"])
        return httpx.Response(200, json={"embeddings": [{"values": [0.1, 0.2, 0.3]}] * n})
    g = GeminiEmbedder("text-embedding-004", "k", client=client(hg))
    assert len(await g.embed(["a"] * 150)) == 150 and g.dim == 3


def test_factory(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk"); monkeypatch.setenv("ANTHROPIC_API_KEY", "ak"); monkeypatch.setenv("GOOGLE_API_KEY", "gk")
    assert isinstance(create_llm("openai:gpt-4o-mini"), OpenAICompatLLM)
    assert isinstance(create_llm("anthropic:claude-sonnet-5-5"), AnthropicLLM)
    assert isinstance(create_llm("google:gemini-2.0-flash"), GeminiLLM)
    o = create_llm("ollama:llama3.1")  # no key needed
    assert o.base_url == "http://localhost:11434/v1" and o.api_key is None
    v = create_llm("vllm:m", base_url="http://h:8000/v1")
    assert v.base_url == "http://h:8000/v1"
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ProviderError):
        create_llm("openai:gpt-4o")
    assert create_llm("openai:m", base_url="http://gw/v1").api_key is None  # custom gateway without a key
    with pytest.raises(ValueError):
        create_llm("nope:m")
    with pytest.raises(ValueError):
        create_llm("noprefix")
    assert isinstance(create_embedder("ollama:nomic-embed-text"), OpenAICompatEmbedder)
