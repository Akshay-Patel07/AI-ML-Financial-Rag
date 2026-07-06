"""
ingest.py
Loads documents, splits them into section-aware chunks, and builds a
persisted chunk store. This mirrors Phase 1 of the full RAG project guide:
multi-format loading + structure-aware chunking + stable chunk IDs.
"""
import json
import re
from pathlib import Path
from dataclasses import dataclass, asdict

DOCS_DIR = Path(__file__).parent / "sample_docs"
STORE_PATH = Path(__file__).parent / "app" / "chunk_store.json"


@dataclass
class Chunk:
    chunk_id: str
    source: str
    heading: str
    text: str


def split_into_sections(raw_text: str) -> list[tuple[str, str]]:
    """Structure-aware split: break on markdown '## ' headings.
    Returns list of (heading, content) tuples.
    """
    sections = re.split(r"\n(?=## )", raw_text)
    result = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        lines = section.split("\n", 1)
        heading = lines[0].lstrip("# ").strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        if body:
            result.append((heading, body))
    return result


def build_chunk_store() -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc_path in sorted(DOCS_DIR.glob("*.md")):
        raw_text = doc_path.read_text(encoding="utf-8")
        sections = split_into_sections(raw_text)
        for idx, (heading, body) in enumerate(sections):
            chunk_id = f"{doc_path.stem}::{idx}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    source=doc_path.name,
                    heading=heading,
                    text=body.replace("\n", " ").strip(),
                )
            )
    return chunks


def main():
    chunks = build_chunk_store()
    STORE_PATH.parent.mkdir(exist_ok=True)
    STORE_PATH.write_text(
        json.dumps([asdict(c) for c in chunks], indent=2), encoding="utf-8"
    )
    print(f"Indexed {len(chunks)} chunks from "
          f"{len(list(DOCS_DIR.glob('*.md')))} documents -> {STORE_PATH}")


if __name__ == "__main__":
    main()
