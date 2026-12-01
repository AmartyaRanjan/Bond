"""Plain dataclasses shared by every BOND component. `Evidence` mirrors `draco.adapters.retrieval.Evidence`
field-for-field so the Draco adapter is a straight conversion."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    id: str
    document_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None


@dataclass
class Evidence:
    document_id: str
    text: str
    chunk_id: str = ""
    score: float | None = None
    source: str = ""  # file name or URL
    locator: dict[str, Any] = field(default_factory=dict)  # page, offsets ...


@dataclass
class Citation:
    marker: int  # the [n] used in the answer text
    chunk_id: str
    document_id: str
    source: str
    quote: str


@dataclass
class Assessment:
    sufficient: bool
    score: float  # 0..1 confidence that the evidence answers the question
    missing: str = ""  # what is still unknown, fed to the query rewriter
    reason: str = ""


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    assessment: Assessment | None = None
    notes: list[str] = field(default_factory=list)  # degradations, dropped citations, limits hit
