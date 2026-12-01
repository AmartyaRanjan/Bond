"""BM25 (Okapi) lexical search, in-memory, with deletion. Scores are raw BM25 (>= 0, unbounded)."""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence

STOPWORDS = frozenset("a an and are as at be by for from has have in is it its of on or that the to was were will with".split())


def default_tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75, tokenize: Callable[[str], list[str]] = default_tokenize):
        self.k1, self.b, self.tokenize = k1, b, tokenize
        self._len: dict[str, int] = {}
        self._post: dict[str, dict[str, int]] = {}  # term -> {doc: tf}
        self._terms: dict[str, list[str]] = {}  # doc -> unique terms (for deletion)
        self._total = 0

    def __len__(self) -> int:
        return len(self._len)

    def add(self, key: str, text: str) -> None:
        if key in self._len:
            self.delete(key)
        toks = self.tokenize(text)
        tf = Counter(toks)
        self._len[key] = len(toks)
        self._total += len(toks)
        self._terms[key] = list(tf)
        for t, n in tf.items():
            self._post.setdefault(t, {})[key] = n

    def delete(self, key: str) -> None:
        if key not in self._len:
            return
        self._total -= self._len.pop(key)
        for t in self._terms.pop(key):
            p = self._post[t]
            p.pop(key, None)
            if not p:
                del self._post[t]

    def search(self, query: str, k: int = 5, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        n = len(self._len)
        if n == 0:
            return []
        avg = self._total / n or 1.0
        acc: dict[str, float] = {}
        for t in set(self.tokenize(query)):
            post = self._post.get(t)
            if not post:
                continue
            idf = math.log(1.0 + (n - len(post) + 0.5) / (len(post) + 0.5))
            for key, tf in post.items():
                if allowed is not None and key not in allowed:
                    continue
                norm = tf + self.k1 * (1 - self.b + self.b * self._len[key] / avg)
                acc[key] = acc.get(key, 0.0) + idf * tf * (self.k1 + 1) / norm
        return sorted(acc.items(), key=lambda kv: kv[1], reverse=True)[:k]

    def score_texts(self, query: str, texts: Sequence[str]) -> list[float]:
        """BM25 of `query` over an ad-hoc candidate set (statistics taken from that set only)."""
        tmp = BM25Index(self.k1, self.b, self.tokenize)
        for i, t in enumerate(texts):
            tmp.add(str(i), t)
        got = dict(tmp.search(query, len(texts)))
        return [got.get(str(i), 0.0) for i in range(len(texts))]
