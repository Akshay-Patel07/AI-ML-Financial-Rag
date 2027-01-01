from rag_ingest import extractor, ocr_handler


def test_pdf_pages_and_scanned_page(raw_dir, monkeypatch):
    monkeypatch.setattr(ocr_handler, "ocr_available", lambda: False)
    blocks, warnings = extractor.extract_pdf(raw_dir / "kyc_rules.pdf")
    assert [b.page for b in blocks] == [1, 3]
    assert "Know Your Customer" in blocks[0].text
    assert any("page 2" in w and "OCR" in w for w in warnings)


def test_pdf_ocr_fallback_is_used(raw_dir, monkeypatch):
    monkeypatch.setattr(extractor.ocr_handler, "ocr_pdf_page", lambda path, n: "Scanned circular text")
    blocks, _ = extractor.extract_pdf(raw_dir / "kyc_rules.pdf")
    ocr = [b for b in blocks if b.kind == "ocr"]
    assert len(ocr) == 1 and ocr[0].page == 2


def test_excel_rows_keep_headers(raw_dir):
    blocks, warnings = extractor.extract_excel(raw_dir / "bank_ratios.xlsx", rows_per_block=25)
    assert len(blocks) == 2                     # 30 data rows -> 25 + 5
    assert blocks[0].rows == (2, 26) and blocks[1].rows == (27, 31)
    assert "Bank: Bank 0; Year: 2024; CRAR %: 15" in blocks[0].text
    assert all(b.section == "Ratios" for b in blocks)


def test_markdown_sections(raw_dir):
    blocks, _ = extractor.extract_markdown(raw_dir / "listing_memo.md")
    assert [b.section for b in blocks] == ["Minimum bid price", "Market value"]


def test_discover_and_hash(raw_dir):
    files = extractor.discover(raw_dir)
    assert {f.name for f in files} == {"kyc_rules.pdf", "bank_ratios.xlsx", "listing_memo.md"}
    f = raw_dir / "listing_memo.md"
    assert extractor.file_hash(f) == extractor.file_hash(f)
