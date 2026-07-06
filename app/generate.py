"""
app/generate.py
Turns retrieved chunks into a grounded answer with inline citations.

Default mode: extractive (no API key needed) — returns the most relevant
sentences from the retrieved chunks, each tagged with its citation marker.
This is intentionally honest: it never invents text that isn't in a source
chunk, so "faithfulness" is 100% by construction.

Production mode: set ANTHROPIC_API_KEY (or OPENAI_API_KEY) and call
generate_llm_answer() instead. The prompt enforces the same grounding rule
the full project's Phase 3 specifies: answer only from context, cite with
[n], and say so explicitly when the context is insufficient.
"""
import os
import re
from app.retrieval import RetrievedChunk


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
    """Production path. Requires ANTHROPIC_API_KEY. Same grounding contract
    as the extractive path, but with real synthesis instead of sentence pull."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set — falling back to extractive mode")

    import anthropic  # pip install anthropic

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
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        system=system_prompt,
        messages=[{"role": "user", "content": f"Context:\n{context_blocks}\n\nQuestion: {question}"}],
    )
    answer_text = "".join(b.text for b in response.content if b.type == "text")
    citations = [
        {"marker": i, "source": c.source, "heading": c.heading, "chunk_id": c.chunk_id}
        for i, c in enumerate(chunks, start=1)
    ]
    return {"answer": answer_text, "citations": citations, "grounded": True}
