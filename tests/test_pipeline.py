import json

from rag_ingest import ocr_handler
from rag_ingest.embedder import HashEmbedder
from rag_ingest.pipeline import run
from rag_ingest.vector_store import VectorStore


def _search(settings, query, k=3):
    store = VectorStore(settings.collection, path=str(settings.qdrant_path))
    try:
        return store.search(HashEmbedder().embed_query(query), k)
    finally:
        store.close()


def test_end_to_end_and_incremental(settings, raw_dir, monkeypatch):
    monkeypatch.setattr(ocr_handler, "ocr_available", lambda: False)

    r1 = run(settings)
    assert sorted(r1.added) == ["bank_ratios.xlsx", "kyc_rules.pdf", "listing_memo.md"]
    assert not r1.failed
    assert "kyc_rules.pdf" in r1.warnings          # the scanned page is reported
    assert r1.total_points == r1.chunks_written > 0

    hit = _search(settings, "minimum bid price per share")[0]
    assert hit.payload["source"] == "listing_memo.md"
    assert hit.payload["section"] == "Minimum bid price"

    # second run: nothing changed, nothing re-embedded
    r2 = run(settings)
    assert len(r2.unchanged) == 3 and r2.chunks_written == 0
    assert r2.total_points == r1.total_points

    # edit one file: its old chunks are replaced, not duplicated
    (raw_dir / "listing_memo.md").write_text("# Memo\n\n## Bid price\nThe bid price rule changed to 2 dollars.\n")
    r3 = run(settings)
    assert r3.updated == ["listing_memo.md"]
    manifest = json.loads(settings.manifest_path.read_text())
    assert r3.total_points == sum(m["chunks"] for m in manifest.values())

    # remove a file: its chunks leave the index
    (raw_dir / "bank_ratios.xlsx").unlink()
    r4 = run(settings)
    assert r4.removed == ["bank_ratios.xlsx"]
    assert all(h.payload["source"] != "bank_ratios.xlsx" for h in _search(settings, "CRAR Bank", 10))


def test_rebuild_starts_over(settings):
    first = run(settings)
    again = run(settings, rebuild=True)
    assert len(again.added) == 3 and again.total_points == first.total_points


def test_bad_file_is_reported_not_fatal(settings, raw_dir):
    (raw_dir / "broken.pdf").write_bytes(b"not a pdf")
    r = run(settings)
    assert "broken.pdf" in r.failed
    assert len(r.added) == 3
