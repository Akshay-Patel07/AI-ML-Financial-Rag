"""Settings for the ingestion pipeline. Every value can be overridden by an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    raw_dir: Path = field(default_factory=lambda: Path(_env("RAG_RAW_DIR", str(ROOT / "data" / "raw"))))
    # Local (embedded) Qdrant keeps its files here. Ignored when QDRANT_URL is set.
    qdrant_path: Path = field(default_factory=lambda: Path(_env("QDRANT_PATH", str(ROOT / "data" / "qdrant"))))
    qdrant_url: str | None = field(default_factory=lambda: os.environ.get("QDRANT_URL") or None)
    collection: str = field(default_factory=lambda: _env("QDRANT_COLLECTION", "financial_docs"))
    manifest_path: Path = field(default_factory=lambda: Path(_env("RAG_MANIFEST", str(ROOT / "data" / "manifest.json"))))
    # "fastembed" (real semantic embeddings, runs on CPU) or "hash" (offline, for tests only).
    embedder: str = field(default_factory=lambda: _env("RAG_EMBEDDER", "fastembed"))
    embed_model: str = field(default_factory=lambda: _env("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    chunk_tokens: int = field(default_factory=lambda: int(_env("RAG_CHUNK_TOKENS", "400")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("RAG_CHUNK_OVERLAP", "60")))
    excel_rows_per_chunk: int = field(default_factory=lambda: int(_env("RAG_EXCEL_ROWS", "25")))
    # A PDF page with less extracted text than this is treated as scanned and sent to OCR.
    ocr_min_chars: int = field(default_factory=lambda: int(_env("RAG_OCR_MIN_CHARS", "30")))
    batch_size: int = field(default_factory=lambda: int(_env("RAG_BATCH_SIZE", "64")))
