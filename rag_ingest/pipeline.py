"""Ingest a folder of documents into Qdrant.

    python -m rag_ingest.pipeline                  # ingest data/raw with fastembed
    python -m rag_ingest.pipeline --embedder hash  # offline plumbing check
    python -m rag_ingest.pipeline --rebuild        # drop the collection and start over

Re-running is safe: a file whose content hash has not changed is skipped, a changed file has
its old chunks deleted before the new ones go in, and a file that was removed from the folder
has its chunks removed from the index.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .chunker import chunk_document, embedding_text
from .config import Settings
from .embedder import Embedder, get_embedder
from .extractor import discover, file_hash, load_document
from .vector_store import VectorStore

log = logging.getLogger("rag_ingest")


@dataclass
class Report:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    warnings: dict[str, list[str]] = field(default_factory=dict)
    chunks_written: int = 0
    total_points: int = 0
    seconds: float = 0.0

    def summary(self) -> str:
        return (f"added {len(self.added)}, updated {len(self.updated)}, unchanged {len(self.unchanged)}, "
                f"removed {len(self.removed)}, failed {len(self.failed)}; "
                f"{self.chunks_written} chunks written, {self.total_points} in the index "
                f"({self.seconds:.1f}s)")


def _load_manifest(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _save_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    tmp.replace(path)  # atomic, so a crash never leaves half a manifest


def run(settings: Settings, embedder: Embedder | None = None, rebuild: bool = False) -> Report:
    t0 = time.perf_counter()
    report = Report()
    raw_dir = settings.raw_dir
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Input folder not found: {raw_dir}")

    embedder = embedder or get_embedder(settings.embedder, settings.embed_model, settings.batch_size)
    store = VectorStore(settings.collection, path=str(settings.qdrant_path), url=settings.qdrant_url)
    try:
        if rebuild:
            store.drop()
            settings.manifest_path.unlink(missing_ok=True)
        manifest = _load_manifest(settings.manifest_path)
        if manifest and any(m.get("embedder") != embedder.name for m in manifest.values()):
            raise RuntimeError("The index was built with another embedder. Run with --rebuild.")
        store.ensure_collection(embedder.dim, embedder.name)

        files = discover(raw_dir)
        seen: set[str] = set()
        for path in files:
            source = path.relative_to(raw_dir).as_posix()
            seen.add(source)
            try:
                digest = file_hash(path)
                old = manifest.get(source)
                if old and old["doc_id"] == digest:
                    report.unchanged.append(source)
                    continue

                doc = load_document(path, raw_dir, settings.ocr_min_chars, settings.excel_rows_per_chunk)
                if doc.warnings:
                    report.warnings[source] = doc.warnings
                chunks = chunk_document(doc, settings.chunk_tokens, settings.chunk_overlap)
                if not chunks:
                    raise ValueError("no text could be extracted")

                vectors: list[list[float]] = []
                for i in range(0, len(chunks), settings.batch_size):
                    batch = chunks[i:i + settings.batch_size]
                    vectors.extend(embedder.embed_documents([embedding_text(c) for c in batch]))

                if old:
                    store.delete_doc(old["doc_id"])
                store.upsert(chunks, vectors)
                (report.updated if old else report.added).append(source)
                report.chunks_written += len(chunks)
                manifest[source] = {
                    "doc_id": digest,
                    "chunks": len(chunks),
                    "file_type": doc.file_type,
                    "embedder": embedder.name,
                    "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
                _save_manifest(settings.manifest_path, manifest)  # after every file, so a crash loses little
                log.info("%s: %d chunks", source, len(chunks))
            except Exception as exc:
                report.failed[source] = f"{type(exc).__name__}: {exc}"
                log.error("%s failed: %s", source, exc)

        for source in sorted(set(manifest) - seen):
            store.delete_doc(manifest[source]["doc_id"])
            del manifest[source]
            report.removed.append(source)
        _save_manifest(settings.manifest_path, manifest)
        report.total_points = store.count()
    finally:
        store.close()
    report.seconds = time.perf_counter() - t0
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest documents into the Qdrant index.")
    parser.add_argument("--input", type=Path, help="folder of PDF, XLSX, MD or TXT files (default data/raw)")
    parser.add_argument("--embedder", choices=["fastembed", "hash"], help="default fastembed")
    parser.add_argument("--rebuild", action="store_true", help="drop the collection and re-ingest everything")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    settings = Settings()
    if args.input:
        settings.raw_dir = args.input
    if args.embedder:
        settings.embedder = args.embedder

    report = run(settings, rebuild=args.rebuild)
    print(report.summary())
    for src, warns in report.warnings.items():
        for w in warns:
            print(f"  warning  {src}: {w}")
    for src, err in report.failed.items():
        print(f"  FAILED   {src}: {err}")
    out = settings.manifest_path.parent / "ingest_report.json"
    out.write_text(json.dumps(report.__dict__, indent=2))
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
