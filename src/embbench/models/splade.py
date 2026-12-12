"""SPLADE-Code-8B (naver) via its transformers path (custom ``Splade`` class, LoRA on Qwen3-8B).

Faithful to ``utils.splade_max``: rep = max over tokens of ``log(1 + ReLU(logits)) * attention_mask``,
computed in the model dtype (bf16). The README's example values (e.g. ``2.34375``) are bf16 values.

Memory: the reference ``forward`` materialises logits of shape (B, L, 151936); with a 16k-token batch
that is ~5 GB per intermediate and would not fit next to the 16 GB weights on a 24 GB GPU. We run the
backbone once and apply ``lm_head`` + log1p/ReLU + max over position chunks. This is arithmetically the
same per-position computation, only evaluated chunk-wise (verified against the reference forward in
``embbench smoke``).

Bidirectionality: the checkpoint relies on ``is_causal=false`` in its config. Whether the installed
transformers version honours that is checked by ``probe_bidirectional`` (run in ``smoke``); a model
that silently runs causal would give wrong results.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp

from ..config import ModelConfig

POS_CHUNK = 1024      # positions per lm_head chunk


class SpladeEncoder:
    kind = "sparse"

    def __init__(self, cfg: ModelConfig, local_path: Path, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM

        self.cfg, self.max_length, self.device = cfg, cfg.max_length, device
        self.splade = AutoModelForCausalLM.from_pretrained(str(local_path), trust_remote_code=True)
        self.splade.to(device).eval()
        self.tokenizer = self.splade.tokenizer
        self.vocab = self.splade.get_width()
        # PeftModel -> LoraModel -> Qwen3ForCausalLM (adapter layers injected, not merged)
        peft_model = self.splade.model
        self.lm = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model
        self.top_k_q, self.top_k_d = cfg.top_k_q, cfg.top_k_d
        self._torch = torch
        self.bidirectional_patch_applied = False
        probe = self.probe_bidirectional()
        if not probe["bidirectional"]:
            print(f"[splade] model runs CAUSAL despite is_causal=false ({probe}); patching", flush=True)
            self._patch_bidirectional()
            self.bidirectional_patch_applied = True
            probe = self.probe_bidirectional()
            if not probe["bidirectional"]:
                raise RuntimeError(f"could not make SPLADE-Code bidirectional: {probe}")
        self.bidirectional_probe = probe

    def _patch_bidirectional(self) -> None:
        """Fallback when the installed transformers ignores ``config.is_causal=False``: replace the
        causal mask by a padding-only mask and clear ``is_causal`` on attention modules. Self-verified by
        ``probe_bidirectional`` right after."""
        import transformers.models.qwen3.modeling_qwen3 as mq

        for m in self.lm.modules():
            if hasattr(m, "is_causal"):
                m.is_causal = False
        if getattr(mq.create_causal_mask, "_embbench_bidir", False):
            return

        def bidir_mask(*args, **kw):
            am = kw.get("attention_mask")
            if am is None or am.ndim != 2:
                return am
            impl = getattr(self.lm.config, "_attn_implementation", "sdpa")
            if impl == "flash_attention_2":
                return am if not bool(am.all()) else None
            return am[:, None, None, :].bool()          # sdpa: True = may attend

        bidir_mask._embbench_bidir = True
        mq.create_causal_mask = bidir_mask

    # --- token counting -------------------------------------------------------------------
    def raw_token_counts(self, texts: Sequence[str]) -> list[int]:
        enc = self.tokenizer(list(texts), add_special_tokens=True, truncation=False,
                             padding=False, verbose=False)
        return [len(x) for x in enc["input_ids"]]

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [min(n, self.max_length) for n in self.raw_token_counts(texts)]

    # --- encoding -------------------------------------------------------------------------
    def _reps_chunked(self, batch: dict) -> Any:
        """(B, V) SPLADE representations, bf16, via backbone + chunked lm_head."""
        torch = self._torch
        out = self.lm.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        hidden = out.last_hidden_state                                  # (B, L, H)
        mask = batch["attention_mask"]
        reps = []
        for b in range(hidden.shape[0]):
            h = hidden[b][mask[b].bool()]                               # real tokens only (L_b, H)
            best = None
            for s in range(0, h.shape[0], POS_CHUNK):
                lg = self.lm.lm_head(h[s:s + POS_CHUNK])
                v = torch.log1p(torch.relu(lg)).max(dim=0).values       # (V,)
                best = v if best is None else torch.maximum(best, v)
            reps.append(best)
        return torch.stack(reps)

    def _prune(self, reps: Any, k: int | None) -> Any:
        """Keep the k largest entries per row (same semantics as the repo's ``utils.top_k``)."""
        if not k or k <= 0:
            return reps
        torch = self._torch
        _, idx = reps.topk(k, dim=-1)
        mask = torch.zeros_like(reps, dtype=torch.bool)
        mask.scatter_(-1, idx, True)
        return reps * mask

    def encode_batch(self, texts: Sequence[str], is_query: bool) -> sp.csr_matrix:
        torch = self._torch
        texts = list(texts)
        batch = self.splade.create_batch_dict(texts, self.max_length)
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with torch.inference_mode():
            reps = self._reps_chunked(batch)
            reps = self._prune(reps, self.top_k_q if is_query else self.top_k_d)
            reps = reps.float()
            idx = reps.nonzero(as_tuple=False)
            rows, cols = idx[:, 0], idx[:, 1]
            vals = reps[rows, cols]
        return sp.csr_matrix((vals.cpu().numpy(), (rows.cpu().numpy(), cols.cpu().numpy())),
                             shape=(len(texts), self.vocab), dtype=np.float32)

    # --- GPU smoke checks (never run locally) -------------------------------------------------
    def reference_reps(self, texts: Sequence[str]) -> np.ndarray:
        """The repo's own forward path (full logits). Small inputs only."""
        torch = self._torch
        batch = self.splade.create_batch_dict(list(texts), self.max_length)
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with torch.inference_mode():
            return self.splade(**batch)[0].float().cpu().numpy()

    def probe_bidirectional(self) -> dict[str, Any]:
        """True bidirectionality check: hidden state at position 0 must change when LATER tokens change."""
        torch = self._torch
        tok = self.tokenizer
        a = tok("alpha beta gamma delta", return_tensors="pt", add_special_tokens=True).to(self.device)
        b = tok("alpha beta omega sigma", return_tensors="pt", add_special_tokens=True).to(self.device)
        with torch.inference_mode():
            ha = self.lm.model(**a).last_hidden_state[0, 0].float()
            hb = self.lm.model(**b).last_hidden_state[0, 0].float()
        diff = float((ha - hb).abs().max())
        return {"max_abs_diff_pos0": diff, "bidirectional": diff > 1e-3}

    def decode_top(self, texts: Sequence[str], k: int = 10) -> list[list[tuple[str, float]]]:
        """Top-k (token, weight) per text, for the README parity check and interpretability dumps."""
        m = self.encode_batch(texts, True).tocsr()
        inv = {v: t for t, v in self.tokenizer.vocab.items()}
        out = []
        for i in range(m.shape[0]):
            row = m.getrow(i)
            order = np.argsort(-row.data)[:k]
            out.append([(inv[int(row.indices[j])], float(row.data[j])) for j in order])
        return out

    def environment(self) -> dict[str, Any]:
        inner = self.lm.config
        return {"backend": "transformers-splade", "dtype": self.cfg.dtype,
                "attn_implementation": getattr(inner, "_attn_implementation", None),
                "config_is_causal": getattr(inner, "is_causal", None),
                "bidirectional_probe": getattr(self, "bidirectional_probe", None),
                "bidirectional_patch_applied": self.bidirectional_patch_applied,
                "vocab": self.vocab, "pos_chunk": POS_CHUNK,
                "top_k_q": self.top_k_q, "top_k_d": self.top_k_d}

    def close(self) -> None:
        import gc
        del self.splade, self.lm
        gc.collect()
        self._torch.cuda.empty_cache()
