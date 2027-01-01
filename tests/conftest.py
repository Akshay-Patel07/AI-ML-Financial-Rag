from pathlib import Path

import pytest


def make_pdf(path: Path, pages: list[str]) -> Path:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 6, text)
    pdf.output(str(path))
    return path


def make_xlsx(path: Path) -> Path:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Ratios"
    ws.append(["Bank", "Year", "CRAR %", "Gross NPA %"])
    for i in range(30):
        ws.append([f"Bank {i}", 2024, 15.0 + i / 10, 3.5])
    wb.create_sheet("Empty")
    wb.save(str(path))
    return path


MD = """# Listing memo

## Minimum bid price
A listed company must keep a minimum bid price of 1 dollar per share.

## Market value
The market value of publicly held shares must be at least 1 million dollars.
"""


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    d = tmp_path / "raw"
    d.mkdir()
    make_pdf(d / "kyc_rules.pdf", [
        "Know Your Customer rules. Banks must verify the identity of every customer before opening "
        "an account. Periodic updation of KYC is required every two years for high risk customers.",
        "",  # a page with no text layer, like a scanned page
        "Customer due diligence includes identifying the beneficial owner of a legal entity.",
    ])
    make_xlsx(d / "bank_ratios.xlsx")
    (d / "listing_memo.md").write_text(MD)
    return d


@pytest.fixture
def settings(tmp_path: Path, raw_dir: Path):
    from rag_ingest.config import Settings

    s = Settings()
    s.raw_dir = raw_dir
    s.qdrant_path = tmp_path / "qdrant"
    s.qdrant_url = None
    s.manifest_path = tmp_path / "manifest.json"
    s.embedder = "hash"
    s.collection = "test_docs"
    return s
