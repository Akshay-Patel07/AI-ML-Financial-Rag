"""Structure-aware chunking with a token budget and overlap.

Rules:
- A chunk never mixes two Markdown sections or two Excel row groups.
- PDF text can run across pages; the chunk keeps the list of pages it covers, for citations.
- Paragraphs are kept whole when they fit; long ones are split at sentence ends.
- Each new chunk repeats the last ~`overlap` tokens of the previous one, so a fact cut at a
  boundary is still found.

Token counts are estimated (words x 1.3), which is close enough for English with BGE-style
tokenizers and avoids downloading a tokenizer just to chunk.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .models import Block, Chunk, Document

_SENT_END = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z0-9(\"'])")


def count_tokens(text: str) -> int:
    return math.ceil(len(text.split()) * 1.3)


@dataclass
class _Unit:
    text: str
    page: int | None
    tokens: int


def _split_long(text: str, max_tokens: int) -> list[str]:
    """Split text that is over budget at sentence ends, then by words as a last resort."""
    pieces: list[str] = []
    for sent in _SENT_END.split(text):
        if count_tokens(sent) <= max_tokens:
            pieces.append(sent)
            continue
        words = sent.split()
        step = max(1, int(max_tokens / 1.3))
        pieces.extend(" ".join(words[i:i + step]) for i in range(0, len(words), step))
    return [p for p in pieces if p.strip()]


def _units(block: Block, max_tokens: int) -> list[_Unit]:
    out = []
    for para in re.split(r"\n\s*\n", block.text):
        para = " ".join(para.split())
        if not para:
            continue
        parts = [para] if count_tokens(para) <= max_tokens else _split_long(para, max_tokens)
        out.extend(_Unit(p, block.page, count_tokens(p)) for p in parts)
    return out


def _table_chunks(block: Block, max_tokens: int) -> list[tuple[str, Block]]:
    """Excel blocks are already sized by rows; split further only if a block is still too big,
    repeating the sheet line so every piece says which sheet it is from."""
    if count_tokens(block.text) <= max_tokens:
        return [(block.text, block)]
    head, *lines = block.text.split("\n")
    out, buf = [], []
    for line in lines:
        if buf and count_tokens("\n".join([head, *buf, line])) > max_tokens:
            out.append((head + "\n" + "\n".join(buf), block))
            buf = []
        buf.append(line)
    if buf:
        out.append((head + "\n" + "\n".join(buf), block))
    return out


def chunk_document(doc: Document, max_tokens: int = 400, overlap: int = 60) -> list[Chunk]:
    if overlap >= max_tokens:
        raise ValueError("overlap must be smaller than max_tokens")
    chunks: list[Chunk] = []

    def emit(text: str, section, pages, kind, rows=None):
        text = text.strip()
        if not text:
            return
        idx = len(chunks)
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id[:12]}:{idx}",
            doc_id=doc.doc_id,
            source=doc.source,
            title=doc.title,
            text=text,
            index=idx,
            section=section,
            pages=sorted({p for p in pages if p is not None}),
            rows=rows,
            kind=kind,
            n_tokens=count_tokens(text),
        ))

    # Group consecutive prose blocks that share a section; tables stand alone.
    groups: list[list[Block]] = []
    for b in doc.blocks:
        if b.kind == "table":
            groups.append([b])
        elif groups and groups[-1][0].kind != "table" and groups[-1][-1].section == b.section:
            groups[-1].append(b)
        else:
            groups.append([b])

    for group in groups:
        first = group[0]
        if first.kind == "table":
            for text, blk in _table_chunks(first, max_tokens):
                emit(text, blk.section, [], "table", blk.rows)
            continue

        kind = "ocr" if any(b.kind == "ocr" for b in group) else "text"
        units = [u for b in group for u in _units(b, max_tokens)]
        window: list[_Unit] = []
        tokens = 0
        for u in units:
            if window and tokens + u.tokens > max_tokens:
                emit(" ".join(w.text for w in window), first.section, [w.page for w in window], kind)
                # carry the tail of this chunk into the next one
                carry: list[_Unit] = []
                carried = 0
                for w in reversed(window):
                    if carried + w.tokens > overlap:
                        break
                    carry.insert(0, w)
                    carried += w.tokens
                window, tokens = carry, carried
            window.append(u)
            tokens += u.tokens
        if window:
            emit(" ".join(w.text for w in window), first.section, [w.page for w in window], kind)
    return chunks


def embedding_text(chunk: Chunk) -> str:
    """Text sent to the embedding model: the chunk plus its title and section, so a chunk like
    'The limit is 5%' still carries what it is about."""
    head = " > ".join(x for x in (chunk.title, chunk.section) if x)
    return f"{head}\n{chunk.text}" if head else chunk.text
