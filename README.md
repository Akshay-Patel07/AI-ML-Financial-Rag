# Financial Document Q&A: Hybrid RAG with Cited Answers

A FastAPI service that answers questions over financial documents. It retrieves context with hybrid search (BM25 keyword ranking fused with TF-IDF similarity through Reciprocal Rank Fusion) and returns answers in which every sentence is tied to a numbered source chunk.

The demo runs with no API key. When `ANTHROPIC_API_KEY` is set, the same pipeline uses Claude to write the answer under a strict grounding prompt.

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
  └─ with ANTHROPIC_API_KEY: LLM answer, context-only prompt, cites [n],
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

The response contains the answer, its citations (source file, section heading, chunk ID), the retrieved chunks with their fused scores, and a `grounded` flag that is `false` when the documents do not support an answer.

## Design decisions

- **Structure-aware chunking:** documents are split on section headings rather than fixed character windows, so each chunk is one coherent unit (one risk factor, one compliance requirement).
- **TF-IDF as the dense stand-in:** it keeps the demo free of external services and API cost. Real embeddings (for example `text-embedding-3-small` or Bedrock Titan) replace one method, `HybridRetriever._dense_rank`; the fusion and API layers do not change.
- **Extractive answers by default:** the default path only returns sentences that exist in the sources, so it cannot state anything the documents do not contain.
- **Explicit "not enough information" path:** when no retrieved sentence matches the question, the API says so instead of guessing.

## Data

`sample_docs/` holds three synthetic documents written for this project (an earnings summary, risk factors and a listing-requirements memo). They contain no real company data.

## Project layout

```
├── ingest.py            # chunking and indexing
├── app/
│   ├── retrieval.py     # hybrid search and RRF fusion
│   ├── generate.py      # grounded answer generation (extractive and LLM)
│   ├── main.py          # FastAPI service
│   └── chunk_store.json # generated index
├── sample_docs/         # synthetic financial documents
└── requirements.txt
```

## Roadmap

- Replace TF-IDF with real embeddings and a vector store (Chroma or Qdrant).
- Add a retrieval evaluation set (recall@k, MRR) and answer-faithfulness checks.
- Add unit tests and a GitHub Actions workflow.
- Ingest real public filings (for example SEC EDGAR) on a schedule.

## Tech stack

Python, FastAPI, Pydantic, scikit-learn, rank_bm25, Anthropic SDK
