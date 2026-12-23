"""Tests for tokenising, RRF, the embedding cache and hybrid search (M4)."""

from __future__ import annotations

import zlib

import numpy as np

from src.models import Chunk
from src.retrieve import HybridIndex, rrf, tokenize
from tests.fakes import FakeLLM


def hashed_bow(texts: list[str]) -> np.ndarray:
    """Deterministic bag-of-words vectors, standing in for real embeddings."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, text in enumerate(texts):
        for token in tokenize(text):
            out[i, zlib.crc32(token.encode()) % 64] += 1
    return out


CHUNKS = [
    Chunk(doc_id="s", clause_id="3.3", section_title="S3", page=1, text="S3\n3.3 Maximum pump speed shall not exceed 900 rpm."),
    Chunk(doc_id="s", clause_id="4.2", section_title="S4", page=1, text="S4\n4.2 Shaft sleeve shall be 316 stainless steel."),
    Chunk(doc_id="s", clause_id="5.1", section_title="S5", page=2, text="S5\n5.1 Motor rating shall not exceed 110 kW."),
    Chunk(doc_id="s", clause_id="5.3", section_title="S5", page=2, text="S5\n5.3 Motor shall be CSA certified for use in Canada."),
]


def test_tokenize_keeps_codes_whole():
    assert tokenize("Clause 5.2: IP55, P-3101, 316 SS, m3/h") == ["clause", "5.2", "ip55", "p-3101", "316", "ss", "m3/h"]


def test_rrf_formula_and_order():
    fused = dict(rrf([[0, 1, 2], [2, 0]]))
    assert np.isclose(fused[0], 1 / 61 + 1 / 62)
    assert np.isclose(fused[2], 1 / 63 + 1 / 61)
    assert np.isclose(fused[1], 1 / 62)
    assert [d for d, _ in rrf([[0, 1, 2], [2, 0]])] == [0, 2, 1]


def test_rrf_ties_break_by_index():
    assert [d for d, _ in rrf([[1], [0]])] == [0, 1]


def test_embeddings_cached_by_file_hash(tmp_path):
    calls = []

    def embed(texts):
        calls.append(len(texts))
        return hashed_bow(texts)

    llm = FakeLLM(embed_fn=embed)
    HybridIndex.build(llm, CHUNKS, "abc123", tmp_path)
    _, usage = HybridIndex.build(llm, CHUNKS, "abc123", tmp_path)
    assert calls == [4] and usage.calls == 0
    assert len(list(tmp_path.glob("abc123*.npy"))) == 1


def test_search_finds_exact_code_and_returns_top_k(tmp_path):
    llm = FakeLLM(embed_fn=hashed_bow)
    index, _ = HybridIndex.build(llm, CHUNKS, "h", tmp_path)
    hits, _ = index.search(llm, "Which certification (CSA) is required?", top_k=2)
    assert hits[0].clause_id == "5.3" and len(hits) == 2
    hits, _ = index.search(llm, "shaft sleeve material", top_k=5)
    assert hits[0].clause_id == "4.2" and len(hits) == 4
