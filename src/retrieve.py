"""Hybrid retrieval over spec chunks (F4): BM25 plus embeddings, merged with Reciprocal Rank Fusion.

Embeddings are cached to disk as .npy, keyed by the spec file hash (FR4.1).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from src.llm import Usage
from src.models import Chunk

RRF_K = 60
TOP_K = 5
CACHE_DIR = Path(".cache/embeddings")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./\-][a-z0-9]+)*")


class EmbedLLM(Protocol):
    embed_model: str

    def embed(self, texts: list[str], task: Literal["document", "query"] = "document"
              ) -> tuple[np.ndarray, Usage]: ...


def tokenize(text: str) -> list[str]:
    """Lower-case tokens that keep codes, grades and clause numbers whole ('5.2', 'p-3101', '316')."""
    return TOKEN_RE.findall(text.lower())


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank), rank counted from 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _normalise_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def cached_embeddings(llm: EmbedLLM, chunks: list[Chunk], file_hash: str, cache_dir: Path = CACHE_DIR
                      ) -> tuple[np.ndarray, Usage]:
    """Load chunk embeddings from the cache, or embed and save them."""
    content = hashlib.sha256("\x00".join(c.text for c in chunks).encode()).hexdigest()[:12]
    model = re.sub(r"[^\w.-]", "_", llm.embed_model)
    path = cache_dir / f"{file_hash[:16]}_{model}_{content}.npy"
    if path.exists():
        return np.load(path), Usage()
    vectors, usage = llm.embed([c.text for c in chunks], task="document")
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors, usage


@dataclass
class HybridIndex:
    chunks: list[Chunk]
    bm25: BM25Okapi
    vectors: np.ndarray  # row-normalised

    @classmethod
    def build(cls, llm: EmbedLLM, chunks: list[Chunk], file_hash: str, cache_dir: Path = CACHE_DIR
              ) -> tuple[HybridIndex, Usage]:
        vectors, usage = cached_embeddings(llm, chunks, file_hash, cache_dir)
        bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks])
        return cls(chunks, bm25, _normalise_rows(vectors)), usage

    def keyword_ranking(self, query: str) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]

    def vector_ranking(self, query_vector: np.ndarray) -> list[int]:
        sims = self.vectors @ _normalise_rows(query_vector.reshape(1, -1))[0]
        return [int(i) for i in np.argsort(-sims, kind="stable")]

    def search(self, llm: EmbedLLM, query: str, top_k: int = TOP_K) -> tuple[list[Chunk], Usage]:
        """Top chunks by RRF over the BM25 and cosine rankings (FR4.2)."""
        query_vector, usage = llm.embed([query], task="query")
        fused = rrf([self.keyword_ranking(query), self.vector_ranking(query_vector[0])])
        return [self.chunks[i] for i, _ in fused[:top_k]], usage
