"""Web search tools returning `Evidence` (source = URL) so web and knowledge-base results are interchangeable."""
from __future__ import annotations

from bond.errors import MissingDependency
from bond.types import Evidence


def _httpx():
    try:
        import httpx
        return httpx
    except ImportError as e:
        raise MissingDependency("pip install 'bond-rag[web]'") from e


class TavilySearch:
    def __init__(self, api_key: str, timeout: float = 15.0, client=None):
        self.api_key, self.timeout, self._client = api_key, timeout, client

    async def search(self, query: str, k: int = 5) -> list[Evidence]:
        httpx = _httpx()
        async with (self._client or httpx.AsyncClient(timeout=self.timeout)) as c:
            r = await c.post("https://api.tavily.com/search", json={"api_key": self.api_key, "query": query, "max_results": k})
            r.raise_for_status()
        return [Evidence(document_id=h["url"], text=h.get("content", ""), chunk_id=h["url"], score=h.get("score"), source=h["url"],
                         locator={"title": h.get("title", "")}) for h in r.json().get("results", [])[:k]]


class SearxngSearch:
    """Self-hosted SearXNG (no API key). Needs `format=json` enabled in its settings."""
    def __init__(self, base_url: str = "http://localhost:8080", timeout: float = 15.0, client=None):
        self.base_url, self.timeout, self._client = base_url.rstrip("/"), timeout, client

    async def search(self, query: str, k: int = 5) -> list[Evidence]:
        httpx = _httpx()
        async with (self._client or httpx.AsyncClient(timeout=self.timeout)) as c:
            r = await c.get(f"{self.base_url}/search", params={"q": query, "format": "json"})
            r.raise_for_status()
        return [Evidence(document_id=h["url"], text=h.get("content", ""), chunk_id=h["url"], source=h["url"],
                         locator={"title": h.get("title", "")}) for h in r.json().get("results", [])[:k]]
