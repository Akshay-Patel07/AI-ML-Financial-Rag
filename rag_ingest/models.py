"""Data passed between pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Block:
    """A unit of extracted text that keeps where it came from (page, section, sheet rows)."""

    text: str
    page: int | None = None          # 1-based PDF page
    section: str | None = None       # nearest heading, or sheet name for Excel
    kind: str = "text"               # "text", "table" or "ocr"
    rows: tuple[int, int] | None = None  # Excel row range (inclusive)


@dataclass
class Document:
    source: str                  # path relative to the raw folder
    doc_id: str                  # sha256 of the file bytes
    file_type: str               # "pdf", "xlsx", "md", "txt"
    title: str
    blocks: list[Block] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str                # "<doc_id[:12]>:<index>", stable across runs
    doc_id: str
    source: str
    title: str
    text: str
    index: int
    section: str | None = None
    pages: list[int] = field(default_factory=list)
    rows: tuple[int, int] | None = None
    kind: str = "text"
    n_tokens: int = 0

    def payload(self) -> dict:
        """Metadata stored next to the vector, used later for filters and citations."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source": self.source,
            "title": self.title,
            "section": self.section,
            "pages": self.pages,
            "rows": list(self.rows) if self.rows else None,
            "kind": self.kind,
            "chunk_index": self.index,
            "n_tokens": self.n_tokens,
            "text": self.text,
        }
