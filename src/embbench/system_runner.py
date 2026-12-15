"""Experiment runner for framework systems (LlamaIndex). Reuses the harness's dataset loading, metrics,
timing helpers and result writer, so outputs are KE-schema-compatible and mix with the model runs in
``report``. Components are injected (``component_factory``) so everything is testable on CPU."""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import timing as T
from .config import DatasetConfig, SystemConfig
from .datasets import Dataset, load_dataset, sample_query_ids
from .metrics import summarize_run
from .systems.llamaindex_system import (FULL_RANKING_MAX_DOCS, TOP_K_DOCS_LARGE, LlamaIndexSystem)

PROTOCOL_VERSION = "embbench-system-1"
MAX_FULL_QUERIES = 2000     # LlamaIndex's in-memory retrieval is ~0.35 s/query at 6k docs: cap full-set runs

# (embed_model, reranker | None, token_counter | None)
Components = tuple[Any, Any, Callable | None]


@dataclass
class SystemRunOptions:
    system: str
    dataset: str
    data_root: Path = Path("/data")
    results_root: Path = Path("/results")
    device: str = "cuda"
    allow_cpu: bool = False
    query_limit: int | None = None          # smoke runs only (flagged, not a result)
    queries: str = "auto"                   # auto | full | subsets
    query_set: str | None = None            # name from configs/query_sets.yaml (overrides ``queries``)
    seed: int = 20261017
    timing_query_cap: int = 2000
    baseline_result: Path | None = None
    baseline_variant: str = "bm25"


def choose_queries(ds: Dataset, dcfg: DatasetConfig, opts: SystemRunOptions) -> tuple[list[str], str]:
    """Which query ids to evaluate, and the scope label recorded in the protocol."""
    all_ids = ds.query_ids
    if opts.query_set:
        from .query_sets import load_query_sets, resolve_ids
        sets = load_query_sets()
        if opts.query_set not in sets:
            raise ValueError(f"unknown query set {opts.query_set!r}; available: {list(sets)}")
        qs = sets[opts.query_set]
        ids = resolve_ids(qs, dcfg.name, ds.qrels)
        if opts.query_limit is not None:
            return ids[:opts.query_limit], f"smoke-first-{opts.query_limit}-of-{qs.name}"
        return ids, f"query-set:{qs.name}"
    if opts.query_limit is not None:
        return all_ids[:opts.query_limit], f"smoke-first-{opts.query_limit}"
    scope = opts.queries
    if scope == "auto":
        scope = "subsets" if (len(all_ids) > MAX_FULL_QUERIES and dcfg.subsets) else "full"
    if scope == "full":
        return all_ids, "full"
    if scope == "subsets":
        if not dcfg.subsets:
            raise ValueError(f"{dcfg.name} defines no subsets")
        union: set[str] = set()
        for s in dcfg.subsets:
            union |= set(sample_query_ids(all_ids, s["limit"], s["seed"]))
        return sorted(union), "subsets-union"
    raise ValueError(f"unknown query scope {opts.queries!r}")


def _load_baseline(path: Path, variant: str) -> dict[str, dict[str, float]]:
    import json
    return json.loads(Path(path).read_text("utf-8"))["per_query"][variant]


def run_system_experiment(
    opts: SystemRunOptions,
    scfg: SystemConfig,
    dcfg: DatasetConfig,
    *,
    component_factory: Callable[[SystemConfig, str], Components],
    dataset: Dataset | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    log = (lambda *a: print("[system]", *a, flush=True)) if verbose else (lambda *a: None)
    started = time.perf_counter()
    ds = dataset or load_dataset(Path(opts.data_root) / dcfg.dir, dcfg.name, dcfg.split,
                                 expected_sha256=dcfg.sha256)
    qids, scope = choose_queries(ds, dcfg, opts)
    qrels = {q: ds.qrels[q] for q in qids}
    log(f"{scfg.name} on {dcfg.name}: {len(ds.docs)} docs, {len(qids)}/{len(ds.queries)} queries ({scope})")

    # ---- pre-flight + component load ---------------------------------------------------------------
    snapshot = T.nvidia_smi_snapshot()
    on_gpu = opts.device.startswith("cuda")
    if on_gpu and not opts.allow_cpu:
        T.preflight_vram(scfg.weights_gib, headroom_gib=2.0, snapshot=snapshot)
    T.reset_peak_vram()
    with T.timed() as t_load:
        embed_model, reranker, token_counter = component_factory(scfg, opts.device)
    vram_after_load = T.peak_vram_bytes()
    log(f"components loaded in {t_load.seconds:.1f}s")

    # ---- corpus: chunk + embed + index (always from scratch: this IS the timed pass) ---------------------
    system = LlamaIndexSystem(scfg, ds, dcfg, embed_model, reranker, token_counter)
    T.reset_peak_vram()
    with T.timed() as t_build:
        stats = system.build()
    corpus_peak = T.peak_vram_bytes()
    log(f"built index: {stats.n_nodes} nodes in {t_build.seconds:.1f}s "
        f"(chunking {stats.chunk_seconds:.1f}s, truncated {stats.truncated_nodes}; code-split files "
        f"{stats.code_split_ok}, text-fallback {stats.code_split_fallback})")

    # ---- queries (retrieval is timed per query, in the same pass that produces the rankings) -----------
    for q in [ds.queries[x] for x in qids[:3]]:          # warm-up, discarded
        system.search(q)
    rankings: dict[str, list[dict]] = {}
    e2e_by_q: dict[str, float] = {}
    for qid in qids:
        with T.timed() as t:
            rankings[qid] = system.search(ds.queries[qid])
        e2e_by_q[qid] = t.seconds
    sample = qids if len(qids) <= opts.timing_query_cap else qids[:opts.timing_query_cap]
    enc_by_q: dict[str, float] = {}
    for qid in sample:
        with T.timed() as t:
            system.embed_query(ds.queries[qid])
        enc_by_q[qid] = t.seconds
    log(f"retrieved {len(qids)} queries")

    # ---- metrics ------------------------------------------------------------------------------------
    baseline = _load_baseline(opts.baseline_result, opts.baseline_variant) if opts.baseline_result else None
    summary: dict[str, dict] = {}
    per_query: dict[str, dict] = {}

    def add(name: str, ids: list[str]):
        base = {q: baseline[q] for q in ids} if baseline and set(ids) <= set(baseline) else None
        s, pq = summarize_run({q: qrels[q] for q in ids}, {q: rankings[q] for q in ids},
                              seed=opts.seed, baseline_per_query=base)
        summary[name], per_query[name] = s, pq

    if scope in ("full",) or scope.startswith("smoke"):
        add(scfg.name, qids)
    elif scope.startswith("query-set:"):
        from .query_sets import load_query_sets
        add(f"{scfg.name}@{load_query_sets()[opts.query_set].key}", qids)
    if opts.query_limit is None and not opts.query_set:
        for sub in dcfg.subsets:
            add(f"{scfg.name}@{sub['limit']}q", sample_query_ids(ds.query_ids, sub["limit"], sub["seed"]))
    log("nDCG@10 " + ", ".join(f"{k}={v['ndcg_at_10']:.4f}" for k, v in summary.items()))

    e2e = T.percentiles(list(e2e_by_q.values()))
    enc = T.percentiles(list(enc_by_q.values()))
    search_only = [max(e2e_by_q[q] - enc_by_q[q], 0.0) for q in sample]
    dim = len(system.embed_query("dimension probe"))
    timing = {
        "gpu": (snapshot.get("gpus") or [{}])[0].get("name") if on_gpu else "cpu",
        "model_load_s": t_load.seconds, "vram_after_load_bytes": vram_after_load,
        "corpus": {"seconds": t_build.seconds, "chunking_seconds": stats.chunk_seconds,
                   "embed_and_index_seconds": stats.index_seconds, "n_units": stats.n_nodes,
                   "tokens": stats.tokens, "truncated": stats.truncated_nodes, "from_cache": False,
                   "units_per_s": stats.n_nodes / t_build.seconds if t_build.seconds else None,
                   "tokens_per_s": stats.tokens / t_build.seconds if t_build.seconds else None,
                   "peak_vram_bytes": corpus_peak, "n_timed_passes": 1},
        "n_timing_queries": len(sample), "query_encode_repeats": 1,
        "query_encode_bs1": enc,
        "query_encode_throughput": {"queries_per_s": None, "note": "not measured (LlamaIndex embeds queries one by one)"},
        "search": T.percentiles(search_only),
        "end_to_end": e2e,
        "index": {"kind": "dense", "n_units": stats.n_nodes, "dim": dim,
                  "bytes_fp32": stats.n_nodes * dim * 4, "bytes_at_model_dtype": stats.n_nodes * dim * 4},
        "note": ("end_to_end = full LlamaIndex retrieve (query embedding + vector/BM25 + fusion + rerank + "
                 "document ranking) per query at batch size 1; 'search' is derived as end_to_end minus the "
                 "separately timed query embedding; corpus time includes chunking, embedding and index build. "
                 "model_load_s depends on OS page-cache state."),
    }
    for s in summary.values():
        s["attributed_p50_ms"], s["attributed_p95_ms"] = e2e["p50_ms"], e2e["p95_ms"]
        s["timing_basis"] = "full LlamaIndex retrieve per query (bs=1), excludes corpus indexing"

    q_trunc = 0
    if token_counter:
        qtexts = [(scfg.embedding.get("query_instruction") or "") + ds.queries[q] for q in qids]
        q_trunc = sum(1 for c in token_counter(qtexts) if c > scfg.embedding["max_length"])

    from importlib import metadata

    def ver(p):
        try:
            return metadata.version(p)
        except metadata.PackageNotFoundError:
            return None

    emb, rer = scfg.embedding, scfg.reranker
    depth = "all documents" if len(ds.docs) <= FULL_RANKING_MAX_DOCS else f"top {TOP_K_DOCS_LARGE}"
    protocol = {
        "version": PROTOCOL_VERSION, "run_kind": "primary", "variant": "primary", "variant_spec": {},
        "dataset": Path(dcfg.dir).name, "split": dcfg.split,
        "queries": len(qids), "split_queries": len(ds.queries), "query_ids": qids,
        "query_scope": scope, "query_limit_smoke": opts.query_limit,
        "documents": len(ds.docs), "passages": stats.n_nodes, "file_sha256": ds.file_sha256,
        "units": {"mode": f"chunk ({scfg.chunker['kind']})", "n_docs": stats.n_docs,
                  "n_units": stats.n_nodes, "docs_without_units": stats.docs_without_nodes,
                  "code_split_ok": stats.code_split_ok, "code_split_fallback": stats.code_split_fallback,
                  "chunker": scfg.chunker},
        "corpus_encode": {"n_units": stats.n_nodes, "tokens": stats.tokens, "truncated": stats.truncated_nodes,
                          "from_cache": False},
        "queries_truncated": q_trunc,
        "model": {"name": scfg.name, "hf_id": emb["hf_id"], "revision": emb["revision"],
                  "repos": scfg.pinned_repos(), "kind": "llamaindex-system", "license": emb.get("license", ""),
                  "dtype": "float32", "max_length": emb["max_length"],
                  "reranker": ({"hf_id": rer["hf_id"], "revision": rer["revision"]} if rer else None)},
        "system": {"name": scfg.name, "description": scfg.description, "embedding": emb,
                   "chunker": scfg.chunker, "retriever": scfg.retriever, "reranker": rer},
        "query_template": f"{emb.get('query_instruction') or ''}{{query}}", "task_instruction": None,
        "aggregation": "max over chunks (MaxP); reranked documents ranked first",
        "ranking_depth": depth, "tie_break": "score desc, docid asc", "token_budget": None,
        "seed": opts.seed,
        "encoder_env": {"backend": "llama-index", "device": opts.device,
                        "llama_index_core": ver("llama-index-core"),
                        "llama_index_embeddings_huggingface": ver("llama-index-embeddings-huggingface"),
                        "llama_index_retrievers_bm25": ver("llama-index-retrievers-bm25"),
                        "tree_sitter_language_pack": ver("tree-sitter-language-pack"),
                        "attn_implementation": "n/a (sentence-transformers default)"},
        "environment": T.capture_environment(), "preflight_nvidia_smi": snapshot,
        "baseline": ({"result": str(opts.baseline_result), "variant": opts.baseline_variant}
                     if opts.baseline_result else None),
        "contamination_note": ("CoSQA/CodeSearchNet are public and may overlap with these models' "
                               "training data [unverified]; the HDL set is private."),
    }
    return {"protocol": protocol, "queries_completed": len(qids), "summary": summary, "per_query": per_query,
            "qrels": qrels, "load_and_index_ms_this_invocation": (time.perf_counter() - started) * 1000,
            "sessions": [], "completed_at": datetime.now(timezone.utc).isoformat(), "timing": timing}
