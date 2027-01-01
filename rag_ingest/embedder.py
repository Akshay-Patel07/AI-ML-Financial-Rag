"""Embedding back ends.

- FastEmbedEmbedder: real semantic embeddings (default BAAI/bge-small-en-v1.5, 384 dimensions).
  Free, runs on CPU through ONNX, no API key. The model (~70 MB) downloads on first use.
- HashEmbedder: deterministic hashed bag of words. No download and no meaning, so use it only
  for tests, CI and checking the plumbing.
"""
from __future__ import annotations

from typing import Iterable, Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64):
        from fastembed import TextEmbedding

        self.name = model_name
        self.batch_size = batch_size
        self._model = TextEmbedding(model_name=model_name)
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        # BGE models expect a short instruction in front of queries; fastembed adds it here.
        return next(iter(self._model.query_embed(text))).tolist()


class HashEmbedder:
    def __init__(self, dim: int = 384):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.name = f"hash-{dim}"
        self.dim = dim
        self._vec = HashingVectorizer(n_features=dim, alternate_sign=False, norm="l2", stop_words="english")

    def _encode(self, texts: Iterable[str]) -> list[list[float]]:
        m = self._vec.transform(list(texts)).toarray().astype(np.float32)
        return m.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]


def get_embedder(kind: str, model_name: str, batch_size: int = 64) -> Embedder:
    if kind == "fastembed":
        return FastEmbedEmbedder(model_name, batch_size)
    if kind == "hash":
        return HashEmbedder()
    raise ValueError(f"unknown embedder {kind!r}: use 'fastembed' or 'hash'")
