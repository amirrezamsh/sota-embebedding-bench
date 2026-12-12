"""Model backends. Heavy imports (torch, transformers) happen lazily inside the backends."""
from __future__ import annotations

from pathlib import Path

from ..config import ModelConfig


def load_encoder(cfg: ModelConfig, local_path: Path, device: str = "cuda", **kw):
    if cfg.kind == "dense":
        from .dense_st import DenseSTEncoder
        return DenseSTEncoder(cfg, local_path, device=device, **kw)
    if cfg.kind == "sparse":
        from .splade import SpladeEncoder
        return SpladeEncoder(cfg, local_path, device=device)
    raise ValueError(f"unknown model kind {cfg.kind!r}")
