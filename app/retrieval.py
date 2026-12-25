"""
app/retrieval.py
Hybrid retrieval engine: TF-IDF cosine similarity (stands in for dense
embedding search) fused with BM25 (sparse keyword search) via Reciprocal
Rank Fusion. This mirrors Phase 2 of the full RAG project guide.

Swap-in note for production: replace TfidfRetriever with free local
embeddings (BAAI/bge-small-en-v1.5 via sentence-transformers) + a real vector store (Chroma/Qdrant). The fusion
and API layers below don't need to change.
"""
import json
from pathlib import Path
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

STORE_PATH = Path(__file__).parent / "chunk_store.json"


@dataclass
class RetrievedChunk:
    chunk_id: str
    source: str
    heading: str
    text: str
    score: float


class HybridRetriever:
    def __init__(self, store_path: Path = STORE_PATH):
        with open(store_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.texts = [c["text"] for c in self.chunks]

        # Dense proxy: TF-IDF + cosine similarity
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)

        # Sparse: BM25 over tokenized text
        tokenized = [t.lower().split() for t in self.texts]
        self.bm25 = BM25Okapi(tokenized)

    def _dense_rank(self, query: str) -> list[int]:
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.tfidf_matrix)[0]
        return list(sims.argsort()[::-1])

    def _sparse_rank(self, query: str) -> list[int]:
        scores = self.bm25.get_scores(query.lower().split())
        return list(scores.argsort()[::-1])

    def retrieve(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[RetrievedChunk]:
        dense_order = self._dense_rank(query)
        sparse_order = self._sparse_rank(query)

        # Reciprocal Rank Fusion
        fused_scores: dict[int, float] = {}
        for rank, idx in enumerate(dense_order):
            fused_scores[idx] = fused_scores.get(idx, 0) + 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(sparse_order):
            fused_scores[idx] = fused_scores.get(idx, 0) + 1.0 / (rrf_k + rank + 1)

        ranked = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

        results = []
        for idx, score in ranked:
            c = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    source=c["source"],
                    heading=c["heading"],
                    text=c["text"],
                    score=round(score, 4),
                )
            )
        return results
