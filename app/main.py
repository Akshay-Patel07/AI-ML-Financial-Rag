"""
app/main.py
FastAPI service exposing the RAG pipeline. Mirrors Phase 5 of the full
project guide: POST /ask returns answer + citations + confidence; GET
/documents lists what's indexed.

Run with:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs for interactive Swagger UI.
"""
import os
from collections import Counter
from fastapi import FastAPI
from pydantic import BaseModel

from app.retrieval import HybridRetriever
from app.generate import generate_extractive_answer, generate_llm_answer

app = FastAPI(
    title="Financial Document Q&A (Hybrid RAG)",
    description="Hybrid (dense + sparse) retrieval over financial documents "
                "with grounded, cited answers.",
    version="0.1.0",
)

retriever = HybridRetriever()


class AskRequest(BaseModel):
    question: str
    top_k: int = 5


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[dict]
    retrieved_chunks: list[dict]
    grounded: bool


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    chunks = retriever.retrieve(req.question, top_k=req.top_k)

    if os.environ.get("ANTHROPIC_API_KEY"):
        result = generate_llm_answer(req.question, chunks)
    else:
        result = generate_extractive_answer(req.question, chunks)

    return AskResponse(
        question=req.question,
        answer=result["answer"],
        citations=result["citations"],
        retrieved_chunks=[
            {"source": c.source, "heading": c.heading, "score": c.score, "text": c.text}
            for c in chunks
        ],
        grounded=result["grounded"],
    )


@app.get("/documents")
def list_documents():
    sources = Counter(c["source"] for c in retriever.chunks)
    return {
        "documents": [
            {"source": src, "chunk_count": count} for src, count in sources.items()
        ],
        "total_chunks": len(retriever.chunks),
    }


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": len(retriever.chunks)}
