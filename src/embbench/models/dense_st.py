"""Dense encoders (Qwen3-Embedding-8B, SweRankEmbed-Large) via sentence-transformers.

The sentence-transformers config encodes each model's official pooling / EOS handling, so we load
through it rather than re-implementing pooling. Query instruction formatting is done by the caller
(``ModelConfig.format_query``); ``prompt=""`` is passed so that no hidden default prompt is applied.
Embeddings are L2-normalised here in fp32.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..config import ModelConfig


def _flash_attn_available() -> bool:
    try:
        import flash_attn  # noqa: F401
        return True
    except Exception:
        return False


class DenseSTEncoder:
    kind = "dense"

    def __init__(self, cfg: ModelConfig, local_path: Path, device: str = "cuda",
                 attn_impl: str = "auto"):
        import torch
        from sentence_transformers import SentenceTransformer

        self.cfg, self.max_length, self.device = cfg, cfg.max_length, device
        dtype = getattr(torch, cfg.dtype)
        candidates = ([attn_impl] if attn_impl != "auto"
                      else (["flash_attention_2"] if _flash_attn_available() else []) + ["sdpa", None])
        last_err: Exception | None = None
        self.model = None
        self.attn_requested = None
        for impl in candidates:
            mk: dict[str, Any] = {"torch_dtype": dtype}
            if impl:
                mk["attn_implementation"] = impl
            try:
                self.model = SentenceTransformer(
                    str(local_path), device=device, trust_remote_code=cfg.trust_remote_code,
                    model_kwargs=mk,
                    tokenizer_kwargs={"padding_side": cfg.padding_side} if cfg.padding_side else {})
                self.attn_requested = impl
                break
            except (ValueError, ImportError, TypeError, RuntimeError) as e:   # unsupported attn impl
                last_err = e
                print(f"[dense] attn_implementation={impl!r} failed: {e!r}", flush=True)
                torch.cuda.empty_cache()
        if self.model is None:
            raise RuntimeError(f"could not load {cfg.name}") from last_err
        self.model.max_seq_length = cfg.max_length
        self.model.eval()
        # Embedding needs no KV cache. Some custom model code (SweRankEmbed's modeling_qwen.py) still calls the
        # removed ``Cache.get_usable_length`` whenever config.use_cache is true, which crashes the first forward.
        try:
            self.model[0].auto_model.config.use_cache = False
        except Exception:
            pass
        self.tokenizer = self.model.tokenizer
        self.default_prompt_name = getattr(self.model, "default_prompt_name", None)

    # --- token counting -------------------------------------------------------------------
    def raw_token_counts(self, texts: Sequence[str]) -> list[int]:
        enc = self.tokenizer(list(texts), add_special_tokens=True, truncation=False,
                             padding=False, verbose=False)
        return [len(x) for x in enc["input_ids"]]

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [min(n, self.max_length) for n in self.raw_token_counts(texts)]

    # --- encoding -------------------------------------------------------------------------
    def encode_batch(self, texts: Sequence[str], is_query: bool) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        texts = list(texts)
        with torch.inference_mode():
            emb = self.model.encode(texts, batch_size=len(texts), prompt="",
                                    convert_to_tensor=True, normalize_embeddings=False,
                                    show_progress_bar=False)
            emb = F.normalize(emb.float(), p=2, dim=1)
        return emb.cpu().numpy()

    def environment(self) -> dict[str, Any]:
        info: dict[str, Any] = {"backend": "sentence-transformers", "dtype": self.cfg.dtype,
                                "attn_requested": self.attn_requested,
                                "default_prompt_name": self.default_prompt_name,
                                "max_seq_length": self.model.max_seq_length}
        try:
            inner = self.model[0].auto_model
            info["attn_implementation"] = getattr(inner.config, "_attn_implementation", None)
            info["hidden_size"] = getattr(inner.config, "hidden_size", None)
        except Exception as e:  # custom-code models may differ
            info["attn_implementation"] = f"unknown ({e!r})"
        return info

    def close(self) -> None:
        import gc
        import torch
        del self.model
        gc.collect()
        torch.cuda.empty_cache()
