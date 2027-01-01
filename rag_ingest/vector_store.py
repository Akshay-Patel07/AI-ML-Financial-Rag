"""Qdrant wrapper. Runs embedded (files on disk, no server) or against a Qdrant server
(QDRANT_URL, for example the one in docker-compose.yml). The code is the same for both."""
from __future__ import annotations

import uuid

from qdrant_client import QdrantClient, models

from .models import Chunk

_NS = uuid.UUID("6f1c2a8e-3d4b-4e5f-9a7b-1c2d3e4f5a6b")


def point_id(chunk_id: str) -> str:
    """Stable UUID per chunk, so re-running ingestion overwrites points instead of duplicating."""
    return str(uuid.uuid5(_NS, chunk_id))


class VectorStore:
    def __init__(self, collection: str, path: str | None = None, url: str | None = None):
        self.collection = collection
        self.is_server = bool(url)
        self.client = QdrantClient(url=url) if url else QdrantClient(path=path)

    def ensure_collection(self, dim: int, model_name: str) -> None:
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            size = info.config.params.vectors.size
            if size != dim:
                raise RuntimeError(
                    f"Collection {self.collection!r} holds {size}-dim vectors but the embedder makes "
                    f"{dim}-dim ones. Run with --rebuild, or use another QDRANT_COLLECTION."
                )
            return
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            metadata={"embedding_model": model_name},
        )
        if self.is_server:  # payload indexes speed up filters on a server; embedded mode has none
            for field in ("doc_id", "source", "kind"):
                self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD)

    def drop(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self.client.upsert(
            self.collection,
            points=[
                models.PointStruct(id=point_id(c.chunk_id), vector=v, payload=c.payload())
                for c, v in zip(chunks, vectors)
            ],
        )

    def delete_doc(self, doc_id: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            )),
        )

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection, exact=True).count

    def search(self, vector: list[float], limit: int = 5, source: str | None = None):
        flt = None
        if source:
            flt = models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))])
        return self.client.query_points(self.collection, query=vector, limit=limit, query_filter=flt,
                                        with_payload=True).points

    def close(self) -> None:
        self.client.close()
