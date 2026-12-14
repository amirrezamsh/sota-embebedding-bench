"""Sanity checks to run on the GPU server BEFORE the full matrix (PLAN.md section 11, step 8).

Generic checks (``check_*``) use only the Encoder interface and are unit-tested on CPU with fake
encoders. Model-specific checks (raw-transformers equivalence, SPLADE README parity) need the real
weights and are only ever executed on the server via ``embbench smoke``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from .config import ModelConfig

TOY_DOCS = {
    "factorial": "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)",
    "reverse": "def reverse(s):\n    return s[::-1]",
    "download": "import urllib.request\ndef download(url, path):\n    urllib.request.urlretrieve(url, path)",
}
TOY_QUERY = "compute the factorial of a number recursively"
TOY_TASK = "Given a function description, retrieve the Python function that implements it"


def _dense(x) -> np.ndarray:
    return x.toarray() if sp.issparse(x) else np.asarray(x)


def _scores(q, d) -> np.ndarray:
    return (q @ d.T).toarray() if sp.issparse(q) else np.asarray(q) @ np.asarray(d).T


def check_toy_ranking(enc, cfg: ModelConfig) -> dict[str, Any]:
    names = list(TOY_DOCS)
    d = enc.encode_batch([TOY_DOCS[n] for n in names], False)
    q = enc.encode_batch([cfg.format_query(TOY_QUERY, TOY_TASK)], True)
    sc = _scores(q, d)[0]
    top = names[int(np.argmax(sc))]
    return {"name": "toy_ranking", "ok": top == "factorial", "top": top,
            "scores": dict(zip(names, map(float, sc)))}


def check_numerics(enc, cfg: ModelConfig) -> dict[str, Any]:
    d = enc.encode_batch(list(TOY_DOCS.values()), False)
    arr = _dense(d)
    finite = bool(np.isfinite(arr).all())
    out: dict[str, Any] = {"name": "numerics", "finite": finite}
    if enc.kind == "dense":
        norms = np.linalg.norm(arr, axis=1)
        out.update(norm_min=float(norms.min()), norm_max=float(norms.max()),
                   ok=finite and bool(np.allclose(norms, 1.0, atol=1e-3)))
    else:
        out.update(nonnegative=bool((arr >= 0).all()), nnz_per_row=(arr != 0).sum(1).tolist(),
                   ok=finite and bool((arr >= 0).all()) and bool(((arr != 0).sum(1) > 0).all()))
    return out


def check_batch_independence(enc, tol_cos: float = 0.999) -> dict[str, Any]:
    """An item's embedding must not depend on what else is in its batch (padding / batch effects)."""
    texts = list(TOY_DOCS.values()) + ["short", "x " * 400]
    alone = [_dense(enc.encode_batch([t], False))[0] for t in texts]
    batched = _dense(enc.encode_batch(texts, False))
    cos = []
    for a, b in zip(alone, batched):
        den = float(np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
        cos.append(float(a @ b) / den)
    return {"name": "batch_independence", "ok": min(cos) > tol_cos, "min_cosine": min(cos),
            "max_abs_diff": float(max(np.abs(a - b).max() for a, b in zip(alone, batched)))}


def run_generic(enc, cfg: ModelConfig) -> list[dict[str, Any]]:
    return [check_toy_ranking(enc, cfg), check_numerics(enc, cfg), check_batch_independence(enc)]


# ---- model-specific (GPU only; not unit-tested) ---------------------------------------------------
def check_dense_raw_equivalence(cfg: ModelConfig, local_path, st_encoder, device="cuda",
                                tol: float = 0.999) -> dict[str, Any]:
    """sentence-transformers path vs plain transformers + last-token pooling (cosine > 0.999).
    The two 8B models cannot be resident together on a 24 GB GPU, so the ST model is freed first."""
    import gc

    import torch
    from transformers import AutoModel, AutoTokenizer

    texts = [cfg.format_query(TOY_QUERY, TOY_TASK)] + list(TOY_DOCS.values())
    ref = _dense(st_encoder.encode_batch(texts, True))
    st_encoder.close()
    gc.collect()
    torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(str(local_path), padding_side="left",
                                        trust_remote_code=cfg.trust_remote_code)
    model = AutoModel.from_pretrained(str(local_path), torch_dtype=torch.bfloat16,
                                      trust_remote_code=cfg.trust_remote_code).to(device).eval()
    with torch.inference_mode():
        batch = tok(texts, padding=True, truncation=True, max_length=cfg.max_length,
                    return_tensors="pt").to(device)
        # use_cache=False: embedding needs no KV cache, and SweRank's custom code calls the removed
        # Cache.get_usable_length whenever it is on (see DenseSTEncoder).
        h = model(**batch, use_cache=False).last_hidden_state[:, -1].float()
        raw = torch.nn.functional.normalize(h, dim=1).cpu().numpy()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    cos = [float(a @ b) for a, b in zip(ref, raw)]
    return {"name": "st_vs_raw_transformers", "ok": min(cos) > tol, "min_cosine": min(cos),
            "cosines": cos, "note": "left-padded last-token pooling; model freed between paths"}


README_QUERY = ("SELECT *\nFROM Student\nWHERE Age = (\nSELECT MAX(Age)\nFROM Student\n"
                "WHERE Group = 'specific_group'\n)\nAND Group = 'specific_group';")
README_TOP = ["Ġgroup", "Ġoldest", "Ġage", "_group", "ĠGroup", "ĠAge", "ĠMAX", "ĠStudent",
              "Ġspecific", "Ġstudent"]      # from the model card (naver/splade-code-8B README)


def check_splade_readme(enc) -> dict[str, Any]:
    """Reproduce the model card example: top-10 terms overlap and ~1120 active dims."""
    top = enc.decode_top([README_QUERY], 10)[0]
    got = [t for t, _ in top]
    overlap = len(set(got) & set(README_TOP))
    active = int(enc.encode_batch([README_QUERY], True).nnz)
    return {"name": "splade_readme_example", "ok": overlap >= 8 and 900 <= active <= 1350,
            "top10": top, "overlap_with_card": overlap, "active_dims": active,
            "card_active_dims": 1120}


def check_splade_vs_reference(enc, atol: float = 0.05) -> dict[str, Any]:
    """Chunked-lm_head path vs the repo's own forward (full logits) on a few short texts."""
    texts = [README_QUERY, *TOY_DOCS.values()]
    ours = enc.encode_batch(texts, True).toarray()
    ref = enc.reference_reps(texts)
    diff = float(np.abs(ours - ref).max())
    return {"name": "splade_chunked_vs_reference", "ok": diff <= atol, "max_abs_diff": diff,
            "atol": atol, "note": "bf16 values; tolerance covers kernel-order noise"}


def check_splade_bidirectional(enc) -> dict[str, Any]:
    probe = enc.probe_bidirectional()
    return {"name": "splade_bidirectional", "ok": bool(probe["bidirectional"]), **probe,
            "patch_applied": enc.bidirectional_patch_applied}
