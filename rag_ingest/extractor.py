"""Turn files into Documents made of Blocks. Supports PDF (with OCR fallback), Excel, Markdown and text."""
from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

from .models import Block, Document
from . import ocr_handler

log = logging.getLogger(__name__)

SUPPORTED = {".pdf": "pdf", ".xlsx": "xlsx", ".xlsm": "xlsx", ".md": "md", ".txt": "txt"}


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def discover(raw_dir: Path) -> list[Path]:
    return sorted(p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(path: Path, ocr_min_chars: int = 30) -> tuple[list[Block], list[str]]:
    from pypdf import PdfReader

    blocks: list[Block] = []
    warnings: list[str] = []
    reader = PdfReader(str(path))
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = _clean(page.extract_text() or "")
        except Exception as exc:  # a broken page should not stop the whole file
            warnings.append(f"page {i}: text extraction failed ({exc})")
            text = ""
        if len(text) >= ocr_min_chars:
            blocks.append(Block(text=text, page=i))
            continue
        ocr_text = ocr_handler.ocr_pdf_page(path, i)
        if ocr_text is None:
            warnings.append(f"page {i}: no text layer and OCR is not available, page skipped")
        elif ocr_text.strip():
            blocks.append(Block(text=_clean(ocr_text), page=i, kind="ocr"))
        else:
            warnings.append(f"page {i}: OCR found no text")
    return blocks, warnings


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def extract_excel(path: Path, rows_per_block: int = 25) -> tuple[list[Block], list[str]]:
    """Each sheet becomes blocks of rows. Each row is written as "header: value" pairs,
    so a chunk still makes sense when it is read without the rest of the table."""
    from openpyxl import load_workbook

    blocks: list[Block] = []
    warnings: list[str] = []
    wb = load_workbook(str(path), read_only=True, data_only=True)  # data_only: formula results, not formulas
    for ws in wb.worksheets:
        rows = [[_cell(v) for v in r] for r in ws.iter_rows(values_only=True)]
        rows = [r for r in rows if any(r)]
        if not rows:
            continue
        header, body = rows[0], rows[1:]
        header = [h or f"column_{j + 1}" for j, h in enumerate(header)]
        if not body:
            warnings.append(f"sheet {ws.title!r}: header only, skipped")
            continue
        for start in range(0, len(body), rows_per_block):
            part = body[start:start + rows_per_block]
            lines = []
            for r in part:
                pairs = [f"{h}: {v}" for h, v in zip(header, r) if v]
                if pairs:
                    lines.append("; ".join(pairs))
            if lines:
                first = start + 2  # +1 for 1-based rows, +1 for the header row
                blocks.append(Block(
                    text=f"Sheet {ws.title}\n" + "\n".join(lines),
                    section=ws.title,
                    kind="table",
                    rows=(first, first + len(part) - 1),
                ))
    wb.close()
    return blocks, warnings


def extract_markdown(path: Path) -> tuple[list[Block], list[str]]:
    """Split on headings so each block is one section, and remember the heading."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    blocks: list[Block] = []
    current = None
    buf: list[str] = []

    def flush():
        text = _clean("\n".join(buf))
        if text:
            blocks.append(Block(text=text, section=current))

    for line in raw.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            flush()
            buf = []
            current = m.group(1).strip()
        else:
            buf.append(line)
    flush()
    return blocks, []


def extract_text(path: Path) -> tuple[list[Block], list[str]]:
    text = _clean(path.read_text(encoding="utf-8", errors="replace"))
    return ([Block(text=text)] if text else []), []


def load_document(path: Path, raw_dir: Path, ocr_min_chars: int = 30, excel_rows: int = 25) -> Document:
    ftype = SUPPORTED[path.suffix.lower()]
    if ftype == "pdf":
        blocks, warnings = extract_pdf(path, ocr_min_chars)
    elif ftype == "xlsx":
        blocks, warnings = extract_excel(path, excel_rows)
    elif ftype == "md":
        blocks, warnings = extract_markdown(path)
    else:
        blocks, warnings = extract_text(path)
    return Document(
        source=path.relative_to(raw_dir).as_posix(),
        doc_id=file_hash(path),
        file_type=ftype,
        title=path.stem.replace("_", " ").replace("-", " "),
        blocks=blocks,
        warnings=warnings,
    )
