"""Encoder interface shared by the dense and sparse backends.

``encode_batch`` returns an ``np.ndarray`` (n, dim) float32 L2-normalised rows for dense models, or a
``scipy.sparse.csr_matrix`` (n, vocab) float32 for sparse models. Row order equals input order.
"""
from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np
import scipy.sparse as sp

Embeddings = np.ndarray | sp.csr_matrix


@runtime_checkable
class Encoder(Protocol):
    kind: str                       # "dense" | "sparse"
    max_length: int

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Token counts after truncation to ``max_length`` (used for batching and the truncation log)."""

    def raw_token_counts(self, texts: Sequence[str]) -> list[int]:
        """Token counts BEFORE truncation (to log how many inputs were truncated)."""

    def encode_batch(self, texts: Sequence[str], is_query: bool) -> Embeddings:
        """Encode one batch. Must be deterministic and independent of the other batch members."""

    def environment(self) -> dict[str, Any]:
        """Backend facts for protocol.json (attention impl, dtype, library versions, ...)."""

    def close(self) -> None:
        """Release GPU memory."""


def vstack(parts: list[Embeddings]) -> Embeddings:
    if not parts:
        raise ValueError("nothing to stack")
    if sp.issparse(parts[0]):
        return sp.vstack(parts, format="csr")
    return np.vstack(parts)


def take_rows(emb: Embeddings, idx: np.ndarray) -> Embeddings:
    return emb[idx]
