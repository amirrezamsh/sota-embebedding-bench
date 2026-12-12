"""Length-sorted, token-budget batching with an on-disk cache and batch-level checkpoints.

* Inputs are sorted by token length (longest first, so an OOM surfaces on batch 0) and packed so that
  ``batch_size * max_len_in_batch <= token_budget`` (padded cost), then restored to input order.
* Finished batches are checkpointed; a crashed long job resumes from the last completed batch.
* The final matrix is cached under a key derived from model revision, dataset hashes and the full
  protocol config. The timing pass bypasses the cache entirely (``use_cache=False``).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import scipy.sparse as sp

from .models.base import Embeddings, Encoder, vstack


def cache_key(**parts: object) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def plan_batches(lengths: Sequence[int], token_budget: int, max_batch: int = 256) -> list[list[int]]:
    """Group indices into batches. Longest first. A single over-budget item gets its own batch."""
    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for i in order:
        L = max(int(lengths[i]), 1)
        new_max = max(cur_max, L)           # sorted descending, so cur_max is the first item's length
        if cur and (len(cur) + 1) * new_max > token_budget or len(cur) >= max_batch:
            batches.append(cur)
            cur, new_max = [], L
        cur.append(i)
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


@dataclass
class EncodeStats:
    n_items: int
    n_batches: int
    n_truncated: int
    total_tokens: int
    resumed_batches: int = 0
    from_cache: bool = False


def _save_part(path: Path, part: Embeddings) -> None:
    if sp.issparse(part):
        sp.save_npz(path.with_suffix(".sparse.npz"), part)
    else:
        np.save(path.with_suffix(".dense.npy"), part)


def _load_part(path: Path) -> Embeddings | None:
    s, d = path.with_suffix(".sparse.npz"), path.with_suffix(".dense.npy")
    if s.exists():
        return sp.load_npz(s).tocsr()
    if d.exists():
        return np.load(d)
    return None


def encode_texts(
    encoder: Encoder,
    texts: Sequence[str],
    *,
    is_query: bool,
    token_budget: int,
    max_batch: int = 256,
    cache_dir: Path | None = None,
    key: str | None = None,
    use_cache: bool = True,
    on_batch: Callable[[int, int], None] | None = None,
) -> tuple[Embeddings, EncodeStats]:
    """Encode ``texts``; returns embeddings in input order plus stats."""
    n = len(texts)
    final = (cache_dir / f"{key}.final") if (cache_dir and key) else None
    if use_cache and final is not None:
        hit = _load_part(final)
        if hit is not None and hit.shape[0] == n:
            return hit, EncodeStats(n, 0, 0, 0, from_cache=True)

    raw = encoder.raw_token_counts(texts)
    lengths = [min(r, encoder.max_length) for r in raw]
    n_trunc = sum(1 for r in raw if r > encoder.max_length)
    batches = plan_batches(lengths, token_budget, max_batch)

    ckpt_dir = None
    if cache_dir and key:
        ckpt_dir = cache_dir / f"{key}.ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    parts: list[Embeddings] = []
    resumed = 0
    for b, idx in enumerate(batches):
        part = None
        if ckpt_dir is not None and use_cache:
            part = _load_part(ckpt_dir / f"b{b:06d}")
            if part is not None and part.shape[0] == len(idx):
                resumed += 1
            else:
                part = None
        if part is None:
            part = encoder.encode_batch([texts[i] for i in idx], is_query)
            if part.shape[0] != len(idx):
                raise RuntimeError(f"encoder returned {part.shape[0]} rows for {len(idx)} inputs")
            if ckpt_dir is not None and use_cache:
                _save_part(ckpt_dir / f"b{b:06d}", part)
        parts.append(part)
        if on_batch:
            on_batch(b + 1, len(batches))

    stacked = vstack(parts)
    order = np.concatenate([np.asarray(ix) for ix in batches]) if batches else np.array([], int)
    inverse = np.empty(n, dtype=np.int64)
    inverse[order] = np.arange(n)
    result = stacked[inverse]

    if final is not None and use_cache:
        _save_part(final, result)
        if ckpt_dir is not None:
            shutil.rmtree(ckpt_dir, ignore_errors=True)
    return result, EncodeStats(n, len(batches), n_trunc, int(sum(lengths)), resumed)


def load_final(cache_dir: Path, key: str) -> Embeddings | None:
    return _load_part(cache_dir / f"{key}.final")


def save_final(cache_dir: Path, key: str, emb: Embeddings) -> None:
    """Store an embedding matrix computed OUTSIDE the cache (e.g. by the timed pass)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    _save_part(cache_dir / f"{key}.final", emb)
