# Financial Document Q&A: Hybrid RAG with Cited Answers

A FastAPI service that answers questions over financial documents. It retrieves context with hybrid search (BM25 keyword ranking fused with TF-IDF similarity through Reciprocal Rank Fusion) and returns answers in which every sentence is tied to a numbered source chunk.

The demo runs with no API key. Turn on a free LLM (Groq's free tier or a local Ollama model) and the same pipeline writes the answer under a strict grounding prompt. No paid model and no key is stored in the repo.

## Why hybrid retrieval

Financial and compliance text is full of exact terms that semantic search alone tends to miss, such as rule numbers (`5450(a)(1)`), tickers and abbreviations. BM25 catches exact terms; vector-style similarity catches paraphrases. Reciprocal Rank Fusion merges the two ranked lists without having to calibrate two different score scales.

## Architecture

```
sample_docs/*.md
      │  ingest.py: split on "## " headings, stable chunk IDs
      ▼
app/chunk_store.json
      │
      ▼
HybridRetriever (app/retrieval.py)
  ├─ TF-IDF + cosine similarity  ─┐
  └─ BM25 (rank_bm25)            ─┴─► Reciprocal Rank Fusion (k = 60) ─► top-k chunks
      │
      ▼
Answer generation (app/generate.py)
  ├─ default: extractive, best-matching sentences tagged [n]
  └─ with a free LLM (Groq or Ollama): context-only prompt, cites [n],
     says so when the context is insufficient
      │
      ▼
FastAPI (app/main.py): POST /ask, GET /documents, GET /health
```

## Quickstart

```bash
pip install -r requirements.txt
python ingest.py                 # builds app/chunk_store.json
uvicorn app.main:app --reload    # Swagger UI at http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the minimum bid price requirement for Nasdaq listing?"}'
```

### Optional: free LLM answers

```bash
# .env.example lists every setting; export them in your shell (never commit a key)

# Option A: Groq free tier (key from console.groq.com, kept in your shell only)
export GROQ_API_KEY=...            # model: llama-3.1-8b-instant

# Option B: fully local, no key at all
ollama pull llama3.2
export LLM_PROVIDER=ollama
```

`LLM_MODEL` overrides the default model for either provider (for example `llama-3.3-70b-versatile` on Groq or `qwen2.5:7b` on Ollama).

The response contains the answer, its citations (source file, section heading, chunk ID), the retrieved chunks with their fused scores, and a `grounded` flag that is `false` when the documents do not support an answer.

## Ingestion and vector index (`rag_ingest/`)

The next stage of the project replaces the Markdown-only loader with a pipeline that indexes
real public documents in a vector database. Run steps are in [docs/RUN_GUIDE.md](docs/RUN_GUIDE.md).

```
data/raw/ (PDF, XLSX, MD, TXT)
   │  extractor.py    PDF text per page; scanned pages go to OCR (ocr_handler.py, Tesseract)
   │                  Excel rows written as "header: value" pairs; Markdown split on headings
   ▼
chunker.py            ~400-token chunks, 60-token overlap, never across sections or tables,
   │                  keeps pages or row ranges for citations
   ▼
embedder.py           BAAI/bge-small-en-v1.5 via fastembed (free, CPU, no API key)
   ▼
vector_store.py       Qdrant, embedded or server; stable point IDs, payload with citation metadata
   ▲
pipeline.py           content-hash manifest: unchanged files skipped, changed files replaced,
                      deleted files removed; per-file errors reported, not fatal
```

```bash
pip install -r requirements-dev.txt
python -m rag_ingest.pipeline -v
python -m rag_ingest.search "minimum capital to risk-weighted assets ratio"
```

Design choices:

- **Embedded Qdrant first:** no server to run while developing; the same code talks to a
  Qdrant server by setting `QDRANT_URL` (see `docker-compose.yml`).
- **Title and section in the embedded text:** a chunk such as "The limit is 5%" is embedded
  with the document and section it belongs to, so it can still be found.
- **Idempotent by design:** point IDs come from the file's SHA-256 and the chunk's position,
  so a re-run overwrites rather than duplicates.
- **Tested offline:** the 14 tests and CI use a hashed bag-of-words embedder and embedded
  Qdrant, so they need no model download or network.

## Design decisions

- **Structure-aware chunking:** documents are split on section headings rather than fixed character windows, so each chunk is one coherent unit (one risk factor, one compliance requirement).
- **TF-IDF as the dense stand-in:** it keeps the demo free of external services and API cost. Free open embeddings (for example `BAAI/bge-small-en-v1.5` or `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face, run locally) replace one method, `HybridRetriever._dense_rank`; the fusion and API layers do not change.
- **Extractive answers by default:** the default path only returns sentences that exist in the sources, so it cannot state anything the documents do not contain.
- **Explicit "not enough information" path:** when no retrieved sentence matches the question, the API says so instead of guessing.

## Data

`sample_docs/` holds three synthetic documents written for this project (an earnings summary, risk factors and a listing-requirements memo). They contain no real company data.

## Project layout

```
├── ingest.py            # original Markdown chunker for the demo API
├── rag_ingest/          # ingestion pipeline: extract, chunk, embed, index in Qdrant
├── tests/               # pytest suite for the pipeline
├── docs/RUN_GUIDE.md    # how to build and check the index
├── app/
│   ├── retrieval.py     # hybrid search and RRF fusion
│   ├── generate.py      # grounded answer generation (extractive and LLM)
│   ├── main.py          # FastAPI service
│   └── chunk_store.json # generated index
├── sample_docs/         # synthetic financial documents
└── requirements.txt
```

## Roadmap

- Replace TF-IDF with free local embeddings (bge-small) and a vector store (Chroma or Qdrant).
- Add a retrieval evaluation set (recall@k, MRR) and answer-faithfulness checks.
- Add unit tests and a GitHub Actions workflow.
- Ingest real public filings (for example SEC EDGAR) on a schedule.

## Tech stack

Python, FastAPI, Pydantic, scikit-learn, rank_bm25, httpx, Groq / Ollama (free, OpenAI-compatible API), Qdrant, fastembed (BGE embeddings), pypdf, openpyxl, Tesseract OCR
