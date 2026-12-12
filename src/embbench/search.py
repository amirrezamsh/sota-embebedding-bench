"""Scoring, MaxP aggregation and deterministic ranking.

Ordering contract (PLAN.md 5.1, matches KE's ``(-score, docid)``): documents are ranked by
descending score; ties are broken by ascending doc id. A document's score is the max over its
chunks. Chunks of one document must be contiguous (``chunk_doc_idx`` non-decreasing).
"""
from __future__ import annotations

from typing import Iterator, Sequence

import numpy as np
import scipy.sparse as sp


def dense_scores(q: np.ndarray, c: np.ndarray, device: str | None = None) -> np.ndarray:
    """fp32 ``q @ c.T``. ``q``, ``c`` should already be L2-normalised. Uses torch if ``device`` given."""
    if device is None:
        return np.asarray(q, dtype=np.float32) @ np.asarray(c, dtype=np.float32).T
    import torch

    qt = torch.as_tensor(np.asarray(q, dtype=np.float32), device=device)
    ct = torch.as_tensor(np.asarray(c, dtype=np.float32), device=device)
    out = (qt @ ct.T).cpu().numpy()
    return out


def sparse_scores(q: sp.csr_matrix, c_t: sp.csc_matrix) -> np.ndarray:
    """Sparse dot product. ``c_t`` is the transposed (vocab x chunks) CSC matrix. Returns dense."""
    return np.asarray((q @ c_t).todense(), dtype=np.float32)


def maxp(chunk_scores: np.ndarray, chunk_doc_idx: np.ndarray, n_docs: int) -> np.ndarray:
    """(Q, n_chunks) -> (Q, n_docs): max over each document's chunks."""
    chunk_doc_idx = np.asarray(chunk_doc_idx)
    if chunk_scores.shape[1] != len(chunk_doc_idx):
        raise ValueError("chunk_scores width must equal len(chunk_doc_idx)")
    if len(chunk_doc_idx) and np.any(np.diff(chunk_doc_idx) < 0):
        raise ValueError("chunk_doc_idx must be non-decreasing (chunks contiguous per doc)")
    if len(chunk_doc_idx) == n_docs and np.array_equal(chunk_doc_idx, np.arange(n_docs)):
        return chunk_scores
    starts = np.flatnonzero(np.r_[True, np.diff(chunk_doc_idx) != 0])
    present = chunk_doc_idx[starts]
    out = np.full((chunk_scores.shape[0], n_docs), -np.inf, dtype=chunk_scores.dtype)
    out[:, present] = np.maximum.reduceat(chunk_scores, starts, axis=1)
    return out


def doc_rank_order(doc_ids: Sequence[str]) -> np.ndarray:
    """rank[i] = position of doc i in ascending-docid order (the tie-break key)."""
    order = np.argsort(np.asarray(doc_ids, dtype=object), kind="stable")
    rank = np.empty(len(doc_ids), dtype=np.int64)
    rank[order] = np.arange(len(doc_ids))
    return rank


def rank_row(scores: np.ndarray, tie_rank: np.ndarray, top_k: int | None) -> np.ndarray:
    """Indices of docs sorted by (-score, tie_rank), truncated to ``top_k`` (None = all).

    Ties at the truncation boundary are resolved correctly: every doc with score >= the k-th
    largest score is a candidate before the final lexsort.
    """
    n = scores.shape[0]
    if top_k is None or top_k >= n:
        cand = np.arange(n)
    else:
        kth = np.partition(scores, n - top_k)[n - top_k]
        cand = np.flatnonzero(scores >= kth)
    order = np.lexsort((tie_rank[cand], -scores[cand]))
    out = cand[order]
    return out if top_k is None else out[:top_k]


def rank_documents(
    doc_scores: np.ndarray, doc_ids: Sequence[str], top_k: int | None
) -> list[list[tuple[str, float]]]:
    """Rank each row of (Q, n_docs) scores. Returns, per query, [(docid, score), ...]."""
    tie = doc_rank_order(doc_ids)
    ids = np.asarray(doc_ids, dtype=object)
    rankings = []
    for row in doc_scores:
        idx = rank_row(row, tie, top_k)
        rankings.append([(ids[i], float(row[i])) for i in idx])
    return rankings


def blocks(n: int, size: int) -> Iterator[slice]:
    for s in range(0, n, size):
        yield slice(s, min(s + size, n))


class Scorer:
    """Holds the corpus matrix (on GPU for dense when ``device`` is given) and scores query blocks.

    Dense: fp32 matmul of L2-normalised matrices. Sparse: scipy CSR x CSC dot product (CPU).
    """

    def __init__(self, corpus_emb, device: str | None = None):
        self.sparse = sp.issparse(corpus_emb)
        self.device = device
        self.n_chunks = corpus_emb.shape[0]
        if self.sparse:
            self._c = sp.csr_matrix(corpus_emb, dtype=np.float32).T.tocsc()
        elif device is not None:
            import torch
            self._c = torch.as_tensor(np.asarray(corpus_emb, dtype=np.float32), device=device)
        else:
            self._c = np.asarray(corpus_emb, dtype=np.float32)

    def scores(self, q_emb) -> np.ndarray:
        if self.sparse:
            return sparse_scores(sp.csr_matrix(q_emb, dtype=np.float32), self._c)
        if self.device is not None:
            import torch
            q = torch.as_tensor(np.asarray(q_emb, dtype=np.float32), device=self.device)
            return (q @ self._c.T).cpu().numpy()
        return np.asarray(q_emb, dtype=np.float32) @ self._c.T


def maxp_plus_top3(chunk_scores: np.ndarray, chunk_doc_idx: np.ndarray, n_docs: int,
                   weight: float = 0.1) -> np.ndarray:
    """Exploratory aggregation: ``max + weight * mean(top-3 chunk scores)`` per document."""
    chunk_doc_idx = np.asarray(chunk_doc_idx)
    if len(chunk_doc_idx) and np.any(np.diff(chunk_doc_idx) < 0):
        raise ValueError("chunk_doc_idx must be non-decreasing (chunks contiguous per doc)")
    out = np.full((chunk_scores.shape[0], n_docs), -np.inf, dtype=np.float32)
    starts = np.flatnonzero(np.r_[True, np.diff(chunk_doc_idx) != 0]) if len(chunk_doc_idx) else []
    ends = list(starts[1:]) + [len(chunk_doc_idx)]
    for s, e in zip(starts, ends):
        seg = chunk_scores[:, s:e]
        top = -np.sort(-seg, axis=1)[:, :3]
        out[:, chunk_doc_idx[s]] = top[:, 0] + weight * top.mean(axis=1)
    return out
