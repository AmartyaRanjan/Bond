"""Distance/similarity primitives. Every function returns a score where HIGHER IS BETTER."""
from __future__ import annotations

import numpy as np

Metric = str  # "cosine" | "dot" | "euclidean"


def normalize(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.where(n == 0, 1.0, n)


def cosine(a, b) -> float:
    """cos(a, b) = a.b / (|a||b|); 0.0 if either vector is zero."""
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else 0.0


def dot(a, b) -> float:
    return float(np.asarray(a, dtype=np.float32) @ np.asarray(b, dtype=np.float32))


def euclidean(a, b) -> float:
    """Negative L2 distance, so larger means closer."""
    return -float(np.linalg.norm(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))


def scores(query, matrix, metric: Metric = "cosine") -> np.ndarray:
    """Vectorised scores of `query` against every row of `matrix`."""
    q, m = np.asarray(query, dtype=np.float32), np.asarray(matrix, dtype=np.float32)
    if m.size == 0:
        return np.zeros(0, dtype=np.float32)
    if metric == "cosine":
        return normalize(m) @ normalize(q)
    if metric == "dot":
        return m @ q
    if metric == "euclidean":
        return -np.linalg.norm(m - q, axis=1)
    raise ValueError(f"unknown metric {metric!r}")
