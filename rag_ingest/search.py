"""Query the index from the terminal, to check that ingestion worked.

    python -m rag_ingest.search "What is the minimum bid price requirement?"
    python -m rag_ingest.search "capital adequacy" --k 3 --source rbi_kyc.pdf

Use the same --embedder as ingestion. This is plain vector search; hybrid search and
reranking come next week.
"""
from __future__ import annotations

import argparse
import textwrap

from .config import Settings
from .embedder import get_embedder
from .vector_store import VectorStore


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Search the Qdrant index.")
    p.add_argument("query")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--source", help="only search one file (path as stored, e.g. rbi_kyc.pdf)")
    p.add_argument("--embedder", choices=["fastembed", "hash"])
    args = p.parse_args(argv)

    s = Settings()
    if args.embedder:
        s.embedder = args.embedder
    emb = get_embedder(s.embedder, s.embed_model, s.batch_size)
    store = VectorStore(s.collection, path=str(s.qdrant_path), url=s.qdrant_url)
    try:
        if store.count() == 0:
            print("The index is empty. Run: python -m rag_ingest.pipeline")
            return 1
        hits = store.search(emb.embed_query(args.query), args.k, args.source)
    finally:
        store.close()
    for rank, h in enumerate(hits, 1):
        pl = h.payload
        where = f"p.{','.join(map(str, pl['pages']))}" if pl.get("pages") else ""
        if pl.get("rows"):
            where = f"rows {pl['rows'][0]}-{pl['rows'][1]}"
        print(f"[{rank}] {h.score:.3f}  {pl['source']}  {pl.get('section') or ''}  {where}".rstrip())
        print(textwrap.indent(textwrap.shorten(pl["text"], 300), "    "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
