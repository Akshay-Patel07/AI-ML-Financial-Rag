import pytest

from rag_ingest.chunker import chunk_document, count_tokens, embedding_text
from rag_ingest.models import Block, Document


def _doc(blocks):
    return Document(source="x.pdf", doc_id="a" * 64, file_type="pdf", title="x", blocks=blocks)


def _long_text(n_sentences):
    return " ".join(f"Sentence number {i} says something about capital rules." for i in range(n_sentences))


def test_budget_and_overlap():
    doc = _doc([Block(_long_text(120), page=1), Block(_long_text(40), page=2)])
    chunks = chunk_document(doc, max_tokens=120, overlap=30)
    assert len(chunks) > 3
    assert all(c.n_tokens <= 120 for c in chunks)
    # the start of each chunk repeats the end of the previous one
    for a, b in zip(chunks, chunks[1:]):
        assert b.text.split(".")[0] in a.text
    assert chunks[-1].pages[-1] == 2


def test_sections_are_not_mixed():
    doc = _doc([Block("Alpha rules apply.", section="A"), Block("Beta rules apply.", section="B")])
    chunks = chunk_document(doc, max_tokens=200, overlap=20)
    assert [c.section for c in chunks] == ["A", "B"]


def test_tables_stand_alone_and_keep_rows():
    doc = _doc([
        Block("Intro text.", page=None),
        Block("Sheet S\nBank: A; CRAR: 15\nBank: B; CRAR: 16", section="S", kind="table", rows=(2, 3)),
    ])
    chunks = chunk_document(doc, max_tokens=200, overlap=20)
    assert [c.kind for c in chunks] == ["text", "table"]
    assert chunks[1].rows == (2, 3)


def test_ids_are_stable():
    doc = _doc([Block(_long_text(50), page=1)])
    a = [c.chunk_id for c in chunk_document(doc, 100, 20)]
    b = [c.chunk_id for c in chunk_document(doc, 100, 20)]
    assert a == b and len(set(a)) == len(a)


def test_overlap_must_be_smaller():
    with pytest.raises(ValueError):
        chunk_document(_doc([Block("x")]), max_tokens=50, overlap=50)


def test_embedding_text_has_context():
    c = chunk_document(_doc([Block("The limit is 5%.", section="Exposure")]), 100, 10)[0]
    assert embedding_text(c).startswith("x > Exposure")
    assert count_tokens("one two three") == 4
