# Run guide: ingestion and vector index

This builds the index that the Q&A service will search: documents in `data/raw/` are read,
chunked, embedded with a free local model and stored in Qdrant, with the page or row range
of every chunk kept for citations.

## 1. Set up (about 10 minutes)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest -q                            # 14 tests, no downloads needed
```

Optional, for scanned PDFs: install the Tesseract program
(macOS `brew install tesseract`, Ubuntu `sudo apt install tesseract-ocr`,
Windows: the installer from the UB Mannheim Tesseract page, then add it to PATH).
Without it, pages with no text layer are skipped and listed as warnings.

## 2. Add documents

Copy 5 to 10 public documents into `data/raw/`, for example RBI Master Directions (PDF) and a
bank's annual report. Record each one in `data/raw/SOURCES.md`.

## 3. Build the index

```bash
python -m rag_ingest.pipeline -v
```

The first run downloads the embedding model (BAAI/bge-small-en-v1.5, about 70 MB) and caches it.
The output ends with a summary like:

```
added 7, updated 0, unchanged 0, removed 0, failed 0; 1240 chunks written, 1240 in the index (95.3s)
  warning  kyc_md.pdf: page 41: no text layer and OCR is not available, page skipped
```

Details of the run are in `data/ingest_report.json`; what is indexed is in `data/manifest.json`.

Run it again and every file shows as unchanged. Edit, add or delete a file and only that file
is re-processed. `--rebuild` starts from an empty index, which is needed after changing the
embedding model or the chunk size.

## 4. Check it

```bash
python -m rag_ingest.search "How often must KYC be updated for high-risk customers?"
python -m rag_ingest.search "gross NPA ratio" --k 3 --source annual_report_2025.pdf
```

Each hit shows its score, file, section and page (or Excel rows), so you can judge whether the
right passage came back.

## Settings

All in `rag_ingest/config.py`, each overridable by an environment variable (see `.env.example`):
chunk size `RAG_CHUNK_TOKENS` (400), overlap `RAG_CHUNK_OVERLAP` (60), Excel rows per chunk
`RAG_EXCEL_ROWS` (25), model `RAG_EMBED_MODEL`, collection `QDRANT_COLLECTION`.

## Qdrant server (optional)

By default Qdrant runs inside the Python process and keeps its files in `data/qdrant/`.
To use a server with a dashboard instead:

```bash
docker compose up -d
export QDRANT_URL=http://localhost:6333
python -m rag_ingest.pipeline --rebuild
```

Dashboard: http://localhost:6333/dashboard

## Offline check

`--embedder hash` runs the whole pipeline with no model download. Its vectors carry no meaning,
so use it only to check the plumbing; the tests and CI use it.
