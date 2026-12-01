"""Embedding clients. Draco ships LLM providers but no embedders, so these live here.
LLM clients, retry, budgets and tracing are deliberately NOT here: use Draco's providers (`bond.adapters.draco.DracoLLM`)
or any LangChain chat model (`bond.adapters.langchain.LangChainLLM`).

    emb = create_embedder("local:BAAI/bge-small-en-v1.5")     # sentence-transformers, in-process
    emb = create_embedder("openai:text-embedding-3-small")    # also ollama:, vllm:, together:, huggingface:, ...
    emb = create_embedder("google:text-embedding-004")

Under Draco, wrap with `bond.adapters.draco.DracoEmbedder` to get retry and cancellation."""
from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence

from bond.errors import BondError, MissingDependency

# provider -> (base_url, api-key env var or None). All speak the OpenAI /embeddings API.
OPENAI_COMPAT = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "huggingface": ("https://router.huggingface.co/v1", "HF_TOKEN"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
    "vllm": ("http://localhost:8000/v1", None),
    "lmstudio": ("http://localhost:1234/v1", None),
}


class EmbeddingError(BondError):
    """An embedding request failed. `retryable` marks transient failures (timeouts, 429, 5xx)."""
    def __init__(self, msg: str, status: int | None = None, retryable: bool = False):
        super().__init__(msg)
        self.status, self.retryable = status, retryable


class _Http:
    def __init__(self, timeout: float = 60.0, client=None):
        try:
            import httpx
        except ImportError as e:
            raise MissingDependency("pip install 'bond-rag[web]'  (httpx)") from e
        self._httpx, self.timeout, self._client = httpx, timeout, client

    async def post(self, url: str, headers: dict, body: dict) -> dict:
        try:
            if self._client is not None:
                r = await self._client.post(url, headers=headers, json=body)
            else:
                async with self._httpx.AsyncClient(timeout=self.timeout) as c:
                    r = await c.post(url, headers=headers, json=body)
        except self._httpx.HTTPError as exc:
            raise EmbeddingError(f"embedding request failed ({type(exc).__name__})", retryable=True) from exc
        if r.status_code >= 400:  # body is not echoed: it can contain the input text
            raise EmbeddingError(f"embedding endpoint returned HTTP {r.status_code}", r.status_code,
                                 retryable=r.status_code in (408, 425, 429) or r.status_code >= 500)
        try:
            return r.json()
        except ValueError as exc:
            raise EmbeddingError("embedding endpoint returned invalid JSON") from exc


def _key(explicit: str | None, env: str | None, provider: str) -> str | None:
    key = explicit or (os.environ.get(env) if env else None)
    if env and not key:
        raise EmbeddingError(f"{provider}: set {env} or pass api_key=")
    return key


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
            raise EmbeddingError(f"unexpected embeddings response: {str(d)[:200]}") from e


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
            raise EmbeddingError(f"unexpected embeddings response: {str(d)[:200]}") from e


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


# ----------------------------------------------------------------------------- factory
def create_embedder(spec: str, *, api_key: str | None = None, base_url: str | None = None, dim: int = 0, **kw):
    if ":" not in spec:
        raise ValueError(f"spec must look like 'provider:model', got {spec!r}")
    p, model = spec.split(":", 1)
    p = p.lower()
    if p in ("local", "sentence-transformers", "st"):
        return SentenceTransformerEmbedder(model, **kw)
    if p in ("google", "gemini"):
        return GeminiEmbedder(model, api_key, dim, **kw)
    if p in OPENAI_COMPAT:
        url, env = OPENAI_COMPAT[p]
        key = _key(api_key, env, p) if (api_key or not base_url) else (os.environ.get(env) if env else None)
        return OpenAICompatEmbedder(model, base_url or url, key, dim, **kw)
    raise ValueError(f"unknown embedding provider {p!r}; known: local, google, {', '.join(OPENAI_COMPAT)}")
