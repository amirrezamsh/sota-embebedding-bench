"""Tiny deterministic fake encoders so the pipeline can be tested on CPU without any model."""
from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp


def _tok(text: str) -> list[str]:
    return text.lower().split()


def _h(tok: str, mod: int) -> int:
    return int.from_bytes(hashlib.md5(tok.encode()).digest()[:4], "little") % mod


class FakeDense:
    """Hashed bag-of-words, L2-normalised. Similar texts get similar vectors."""
    kind = "dense"

    def __init__(self, dim: int = 64, max_length: int = 50):
        self.dim, self.max_length = dim, max_length
        self.batches_seen: list[int] = []

    def raw_token_counts(self, texts: Sequence[str]) -> list[int]:
        return [len(_tok(t)) for t in texts]

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [min(n, self.max_length) for n in self.raw_token_counts(texts)]

    def encode_batch(self, texts: Sequence[str], is_query: bool) -> np.ndarray:
        self.batches_seen.append(len(texts))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in _tok(t)[: self.max_length]:
                out[i, _h(w, self.dim)] += 1.0
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norm, 1e-12)

    def environment(self) -> dict[str, Any]:
        return {"backend": "fake-dense"}

    def close(self) -> None:
        pass


class FakeSparse(FakeDense):
    kind = "sparse"

    def __init__(self, vocab: int = 512, max_length: int = 50):
        super().__init__(vocab, max_length)

    def encode_batch(self, texts: Sequence[str], is_query: bool) -> sp.csr_matrix:
        self.batches_seen.append(len(texts))
        rows, cols, vals = [], [], []
        for i, t in enumerate(texts):
            counts: dict[int, float] = {}
            for w in _tok(t)[: self.max_length]:
                c = _h(w, self.dim)
                counts[c] = counts.get(c, 0.0) + 1.0
            for c, v in counts.items():
                rows.append(i), cols.append(c), vals.append(v)
        return sp.csr_matrix((vals, (rows, cols)), shape=(len(texts), self.dim), dtype=np.float32)

    def environment(self) -> dict[str, Any]:
        return {"backend": "fake-sparse"}
