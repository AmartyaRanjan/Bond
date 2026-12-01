"""LLM and embedding clients for any provider, on plain `httpx` (no vendor SDKs).

    llm = create_llm("anthropic:claude-sonnet-5-5")        # ANTHROPIC_API_KEY
    llm = create_llm("openai:gpt-4o-mini")                  # OPENAI_API_KEY
    llm = create_llm("google:gemini-2.0-flash")             # GOOGLE_API_KEY
    llm = create_llm("huggingface:meta-llama/Llama-3.1-8B-Instruct")   # HF_TOKEN, HF router
    llm = create_llm("ollama:llama3.1")                     # local, http://localhost:11434/v1
    llm = create_llm("vllm:my-model", base_url="http://host:8000/v1")
    llm = create_llm("openai:any-model", base_url="https://my-gateway/v1", api_key="...")   # any OpenAI-compatible server
    llm = create_llm("hf-local:Qwen/Qwen2.5-0.5B-Instruct") # transformers, in-process

    emb = create_embedder("local:BAAI/bge-small-en-v1.5")   # sentence-transformers, in-process
    emb = create_embedder("openai:text-embedding-3-small")  # also ollama:, vllm:, huggingface:, google:

Anything else works through `bond.adapters.langchain.LangChainLLM` / `LangChainEmbedder`."""
from __future__ import annotations

import asyncio
import os
import random
from collections.abc import Sequence

from bond.errors import BondError, MissingDependency

# provider -> (base_url, api-key env var or None)
OPENAI_COMPAT = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "huggingface": ("https://router.huggingface.co/v1", "HF_TOKEN"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
    "vllm": ("http://localhost:8000/v1", None),
    "lmstudio": ("http://localhost:1234/v1", None),
}


class ProviderError(BondError):
    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


class _Http:
    """POST JSON with timeout and bounded retry (429/5xx/transport errors) using exponential backoff + jitter."""
    def __init__(self, timeout: float = 60.0, retries: int = 3, client=None):
        try:
            import httpx
        except ImportError as e:
            raise MissingDependency("pip install 'bond-rag[web]'  (httpx)") from e
        self._httpx, self.timeout, self.retries, self._client = httpx, timeout, retries, client

    async def post(self, url: str, headers: dict, body: dict) -> dict:
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                if self._client is not None:
                    r = await self._client.post(url, headers=headers, json=body)
                else:
                    async with self._httpx.AsyncClient(timeout=self.timeout) as c:
                        r = await c.post(url, headers=headers, json=body)
                if r.status_code == 429 or r.status_code >= 500:
                    last = ProviderError(f"{r.status_code} from {url}: {r.text[:200]}", r.status_code)
                elif r.status_code >= 400:
                    raise ProviderError(f"{r.status_code} from {url}: {r.text[:300]}", r.status_code)  # not retryable
                else:
                    return r.json()
            except self._httpx.TransportError as exc:
                last = ProviderError(f"transport error: {type(exc).__name__}: {exc}")
            if attempt < self.retries:
                await asyncio.sleep(min(8.0, 0.5 * 2 ** attempt) * (0.5 + random.random()))
        raise last or ProviderError("request failed")


def _key(explicit: str | None, env: str | None, provider: str) -> str | None:
    key = explicit or (os.environ.get(env) if env else None)
    if env and not key:
        raise ProviderError(f"{provider}: set {env} or pass api_key=")
    return key


# ----------------------------------------------------------------------------- LLMs
class OpenAICompatLLM:
    """Chat Completions API: OpenAI, Hugging Face router, Together, Groq, OpenRouter, Ollama, vLLM, LM Studio, ..."""
    def __init__(self, model: str, base_url: str, api_key: str | None = None, temperature: float = 0.0,
                 max_tokens: int = 1024, extra: dict | None = None, **http):
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.temperature, self.max_tokens, self.extra, self._http = temperature, max_tokens, extra or {}, _Http(**http)

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        h = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        d = await self._http.post(f"{self.base_url}/chat/completions", h, {
            "model": self.model, "messages": msgs, "temperature": self.temperature, "max_tokens": self.max_tokens, **self.extra})
        try:
            return d["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"unexpected response shape: {str(d)[:200]}") from e


class AnthropicLLM:
    def __init__(self, model: str, api_key: str | None = None, base_url: str = "https://api.anthropic.com",
                 temperature: float = 0.0, max_tokens: int = 1024, **http):
        self.model, self.api_key, self.base_url = model, _key(api_key, "ANTHROPIC_API_KEY", "anthropic"), base_url.rstrip("/")
        self.temperature, self.max_tokens, self._http = temperature, max_tokens, _Http(**http)

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        body = {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                "messages": [{"role": "user", "content": prompt}]}
        if system:
            body["system"] = system
        d = await self._http.post(f"{self.base_url}/v1/messages", {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}, body)
        try:
            return "".join(b.get("text", "") for b in d["content"] if b.get("type") == "text")
        except (KeyError, TypeError) as e:
            raise ProviderError(f"unexpected response shape: {str(d)[:200]}") from e


class GeminiLLM:
    def __init__(self, model: str, api_key: str | None = None, base_url: str = "https://generativelanguage.googleapis.com/v1beta",
                 temperature: float = 0.0, max_tokens: int = 1024, **http):
        self.model, self.api_key, self.base_url = model, _key(api_key, "GOOGLE_API_KEY", "google"), base_url.rstrip("/")
        self.temperature, self.max_tokens, self._http = temperature, max_tokens, _Http(**http)

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": self.temperature, "maxOutputTokens": self.max_tokens}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        d = await self._http.post(f"{self.base_url}/models/{self.model}:generateContent", {"x-goog-api-key": self.api_key}, body)
        try:
            return "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"unexpected response (blocked or empty?): {str(d)[:200]}") from e


class HFLocalLLM:
    """In-process transformers text-generation pipeline (chat template applied)."""
    def __init__(self, model: str, max_tokens: int = 512, **pipeline_kw):
        try:
            from transformers import pipeline
        except ImportError as e:
            raise MissingDependency("pip install transformers torch") from e
        self._p, self.max_tokens = pipeline("text-generation", model=model, **pipeline_kw), max_tokens

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        out = await asyncio.to_thread(self._p, msgs, max_new_tokens=self.max_tokens, do_sample=False)
        return out[0]["generated_text"][-1]["content"]


# ----------------------------------------------------------------------------- embedders
class _BatchEmbedder:
    batch = 64

    async def _batch(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            out += await self._batch(list(texts[i:i + self.batch]))
        if out and not self.dim:
            self.dim = len(out[0])
        return out


class OpenAICompatEmbedder(_BatchEmbedder):
    def __init__(self, model: str, base_url: str, api_key: str | None = None, dim: int = 0, **http):
        self.model, self.base_url, self.api_key, self.dim, self._http = model, base_url.rstrip("/"), api_key, dim, _Http(**http)

    async def _batch(self, texts):
        h = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        d = await self._http.post(f"{self.base_url}/embeddings", h, {"model": self.model, "input": texts})
        try:
            return [x["embedding"] for x in sorted(d["data"], key=lambda x: x["index"])]
        except (KeyError, TypeError) as e:
            raise ProviderError(f"unexpected embeddings response: {str(d)[:200]}") from e


class GeminiEmbedder(_BatchEmbedder):
    batch = 100

    def __init__(self, model: str = "text-embedding-004", api_key: str | None = None, dim: int = 0,
                 base_url: str = "https://generativelanguage.googleapis.com/v1beta", **http):
        self.model, self.api_key, self.dim = model, _key(api_key, "GOOGLE_API_KEY", "google"), dim
        self.base_url, self._http = base_url.rstrip("/"), _Http(**http)

    async def _batch(self, texts):
        d = await self._http.post(f"{self.base_url}/models/{self.model}:batchEmbedContents", {"x-goog-api-key": self.api_key},
                                  {"requests": [{"model": f"models/{self.model}", "content": {"parts": [{"text": t}]}} for t in texts]})
        try:
            return [e["values"] for e in d["embeddings"]]
        except (KeyError, TypeError) as e:
            raise ProviderError(f"unexpected embeddings response: {str(d)[:200]}") from e


class SentenceTransformerEmbedder:
    """Local, in-process embeddings (sentence-transformers). Vectors are L2-normalised."""
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", **kw):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise MissingDependency("pip install sentence-transformers") from e
        self._m = SentenceTransformer(model, **kw)
        self.dim = self._m.get_sentence_embedding_dimension()

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        v = await asyncio.to_thread(self._m.encode, list(texts), normalize_embeddings=True)
        return v.tolist()


# ----------------------------------------------------------------------------- factories
def _split(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise ValueError(f"spec must look like 'provider:model', got {spec!r}")
    p, m = spec.split(":", 1)
    return p.lower(), m


def create_llm(spec: str, *, api_key: str | None = None, base_url: str | None = None, **kw):
    p, model = _split(spec)
    if p in ("anthropic", "claude"):
        return AnthropicLLM(model, api_key, **({"base_url": base_url} if base_url else {}), **kw)
    if p in ("google", "gemini"):
        return GeminiLLM(model, api_key, **({"base_url": base_url} if base_url else {}), **kw)
    if p in ("hf-local", "transformers"):
        return HFLocalLLM(model, **kw)
    if p in OPENAI_COMPAT:
        url, env = OPENAI_COMPAT[p]
        return OpenAICompatLLM(model, base_url or url, _key(api_key, env, p) if not base_url or api_key else (os.environ.get(env) if env else None), **kw)
    raise ValueError(f"unknown provider {p!r}; known: anthropic, google, hf-local, {', '.join(OPENAI_COMPAT)}")


def create_embedder(spec: str, *, api_key: str | None = None, base_url: str | None = None, dim: int = 0, **kw):
    p, model = _split(spec)
    if p in ("local", "sentence-transformers", "st"):
        return SentenceTransformerEmbedder(model, **kw)
    if p in ("google", "gemini"):
        return GeminiEmbedder(model, api_key, dim, **kw)
    if p in OPENAI_COMPAT:
        url, env = OPENAI_COMPAT[p]
        return OpenAICompatEmbedder(model, base_url or url, _key(api_key, env, p) if not base_url or api_key else (os.environ.get(env) if env else None), dim, **kw)
    raise ValueError(f"unknown embedding provider {p!r}")
