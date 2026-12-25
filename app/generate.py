"""
app/generate.py
Turns retrieved chunks into a grounded answer with inline citations.

Default mode: extractive (no API key needed) — returns the most relevant
sentences from the retrieved chunks, each tagged with its citation marker.
This is intentionally honest: it never invents text that isn't in a source
chunk, so "faithfulness" is 100% by construction.

LLM mode uses free models only, through any OpenAI-compatible endpoint:
  - Groq free tier: set GROQ_API_KEY (default model llama-3.1-8b-instant)
  - Ollama on your own machine: set LLM_PROVIDER=ollama (default model llama3.2)
The prompt enforces the same grounding rule the full project's Phase 3
specifies: answer only from context, cite with [n], and say so explicitly
when the context is insufficient. No key is ever stored in the repo.
"""
import os
import re

import httpx

from app.retrieval import RetrievedChunk

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.1-8b-instant",
        "key_env": "GROQ_API_KEY",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "model": "llama3.2",
        "key_env": None,
    },
}


def _provider() -> str | None:
    """Which free LLM backend is configured, or None for extractive mode."""
    name = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if name in PROVIDERS:
        return name
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    return None


def llm_configured() -> bool:
    return _provider() is not None


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


STOPWORDS = {
    "the", "is", "are", "was", "were", "what", "who", "how", "why", "did",
    "does", "do", "and", "for", "with", "this", "that", "you", "your",
    "can", "will", "has", "have", "had", "about", "any", "all", "much",
    "many", "name", "tell", "give",
}


def generate_extractive_answer(question: str, chunks: list[RetrievedChunk]) -> dict:
    """No-API-key answer: rank sentences across retrieved chunks by overlap
    with the question's keywords, return the best ones with citations."""
    raw_terms = set(w.lower() for w in re.findall(r"\w+", question) if len(w) > 2)
    question_terms = raw_terms - STOPWORDS

    if not question_terms:
        return {
            "answer": "The retrieved documents don't contain enough information "
                      "to answer this confidently. Try rephrasing, or check the "
                      "source documents listed below manually.",
            "citations": [],
            "grounded": False,
        }

    scored_sentences = []
    for i, chunk in enumerate(chunks, start=1):
        for sentence in _split_sentences(chunk.text):
            terms = set(w.lower() for w in re.findall(r"\w+", sentence))
            overlap = len(terms & question_terms)
            if overlap > 0:
                scored_sentences.append((overlap, i, sentence))

    if not scored_sentences:
        return {
            "answer": "The retrieved documents don't contain enough information "
                      "to answer this confidently. Try rephrasing, or check the "
                      "source documents listed below manually.",
            "citations": [],
            "grounded": False,
        }

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    top = scored_sentences[:4]

    answer_parts = [f"{sentence} [{idx}]" for _, idx, sentence in top]
    citations = [
        {"marker": i, "source": c.source, "heading": c.heading, "chunk_id": c.chunk_id}
        for i, c in enumerate(chunks, start=1)
    ]

    return {
        "answer": " ".join(answer_parts),
        "citations": citations,
        "grounded": True,
    }


def generate_llm_answer(question: str, chunks: list[RetrievedChunk]) -> dict:
    """LLM path on a free model (Groq free tier or local Ollama). Same
    grounding contract as the extractive path, with real synthesis."""
    name = _provider()
    if name is None:
        raise RuntimeError("No LLM configured: set GROQ_API_KEY or LLM_PROVIDER=ollama")
    cfg = PROVIDERS[name]
    base_url = os.environ.get("LLM_BASE_URL", cfg["base_url"]).rstrip("/")
    model = os.environ.get("LLM_MODEL", cfg["model"])
    headers = {"Content-Type": "application/json"}
    if cfg["key_env"]:
        api_key = os.environ.get(cfg["key_env"])
        if not api_key:
            raise RuntimeError(f"{cfg['key_env']} not set")
        headers["Authorization"] = f"Bearer {api_key}"

    context_blocks = "\n\n".join(
        f"[{i}] (source: {c.source} — {c.heading})\n{c.text}"
        for i, c in enumerate(chunks, start=1)
    )
    system_prompt = (
        "Answer the question using ONLY the numbered context blocks provided. "
        "Cite every claim with its bracketed source number, e.g. [1]. "
        "If the context doesn't contain enough information, say so explicitly "
        "instead of guessing."
    )
    response = httpx.post(
        f"{base_url}/chat/completions",
        headers=headers,
        json={
            "model": model,
            "temperature": 0,
            "max_tokens": 500,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context_blocks}\n\nQuestion: {question}"},
            ],
        },
        timeout=60,
    )
    response.raise_for_status()
    answer_text = response.json()["choices"][0]["message"]["content"] or ""
    citations = [
        {"marker": i, "source": c.source, "heading": c.heading, "chunk_id": c.chunk_id}
        for i, c in enumerate(chunks, start=1)
    ]
    return {"answer": answer_text.strip(), "citations": citations, "grounded": True}
