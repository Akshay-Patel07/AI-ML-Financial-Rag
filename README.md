# Financial Document Q&A — Hybrid RAG (1-Hour MVP)

A scoped-down build of the "RAG Pipeline with Hybrid Search" project. Ingests
financial documents, retrieves relevant context using **hybrid search**
(keyword + semantic-style similarity, fused with Reciprocal Rank Fusion), and
returns answers that are **grounded and cited** — every claim traces back to
a specific document section.

## Why this exists

Most "I called an LLM API" portfolio projects don't survive five minutes of
technical questioning. This one is built around the part that actually
matters in production RAG systems: making sure retrieval surfaces the right
context, and making sure the answer never says something the source
documents don't support.

## Quickstart

```bash
pip install -r requirements.txt
python ingest.py                       # builds app/chunk_store.json
uvicorn app.main:app --reload          # http://127.0.0.1:8000/docs
```

Try it:
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the minimum bid price requirement for Nasdaq listing?"}'
```

## Architecture decisions (the part to talk about in interviews)

**Hybrid retrieval, not just embeddings.** Dense-only search misses exact
terms — "SOFR", "MVPHS", rule numbers like "5450(a)(1)" — that show up
constantly in financial and compliance documents. BM25 (sparse) catches
those; TF-IDF cosine similarity (the dense stand-in here) catches paraphrase
and conceptual matches. Reciprocal Rank Fusion combines both ranked lists
without needing to calibrate two different score scales against each other.

**Why TF-IDF instead of real embeddings for this MVP.** It proves the fusion
and citation architecture works with zero external dependencies and zero API
cost, in about a minute of indexing time — which matters when you're
demoing in an interview and don't want a flaky network call live. Swapping
in `text-embedding-3-small` or Bedrock Titan embeddings is a single function
change in `app/retrieval.py` (`HybridRetriever._dense_rank`); nothing else
in the pipeline needs to know the difference. That's the point worth making
out loud — you designed the seam where the swap happens.

**Extractive-by-default answer generation.** No API key required to run the
whole thing. The answer never paraphrases or fills gaps — it pulls the
actual relevant sentences from retrieved chunks and tags each with its
citation marker, so "faithfulness" is 100% by construction rather than
something you have to evaluate after the fact. `app/generate.py` also has a
working LLM-backed path (`generate_llm_answer`) using the Anthropic SDK that
activates automatically if `ANTHROPIC_API_KEY` is set — same grounding
contract, real synthesis instead of sentence extraction.

**Structure-aware chunking.** Documents split on markdown `##` headings
rather than fixed character windows, so each chunk is a coherent unit (one
risk factor, one compliance requirement) instead of a mid-sentence cut.

## Extending toward what the JD actually asks for

- **AWS**: swap `chunk_store.json` for S3-backed storage, run ingestion as a
  Lambda triggered on object upload, and put the FastAPI service behind API
  Gateway or on ECS Fargate. If you want to stay in the AWS GenAI stack
  end-to-end, swap the embedding call for **Bedrock Titan Embeddings** —
  same one-function swap point described above.
- **RPA / web-scraping**: replace the static `sample_docs/` folder with a
  scraper that pulls SEC EDGAR filings or earnings call transcripts on a
  schedule — this is the same "ingestion pipeline" muscle the JD's RPA bullet
  is gesturing at.
- **Spec-driven development**: the `Chunk` and `RetrievedChunk` dataclasses
  and the Pydantic request/response models in `app/main.py` are the
  contracts. If you want to lean into this explicitly, write the OpenAPI
  spec or a short markdown spec for `/ask` *before* touching code next time
  you extend this — FastAPI will validate your implementation against it
  for free via `/docs`.
- **Quality/reliability under guidance** (a JD bullet almost word for word):
  the honest "I don't know" path in `generate.py` when retrieval confidence
  is low, and the fact that every answer is independently verifiable against
  `retrieved_chunks` in the response, are both small things that read as
  "this person thinks about failure modes," which is exactly the muscle a
  2-4 YOE AI engineer is being hired to demonstrate.

## What to say in the interview, in one breath

"I built a hybrid retrieval system over financial documents — BM25 fused
with similarity search via reciprocal rank fusion, structure-aware chunking,
and answers that are extractively grounded so they can't hallucinate beyond
what's in the source. It runs with zero API keys for the demo, and has a
single seam where you'd swap in Bedrock or OpenAI embeddings and a real LLM
for production — I designed it that way on purpose."

## Project layout

```
finance-doc-rag/
├── ingest.py              # chunking + indexing
├── app/
│   ├── retrieval.py        # hybrid search + RRF fusion
│   ├── generate.py         # grounded answer generation (extractive + LLM)
│   ├── main.py              # FastAPI service
│   └── chunk_store.json    # generated index (gitignore in real use)
├── sample_docs/             # synthetic financial documents
└── requirements.txt
```
