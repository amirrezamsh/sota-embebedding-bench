"""End-to-end experiment: dataset -> units (docs/chunks) -> encode -> score -> metrics (+ timing)."""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import timing as T
from .chunking import chunk_text
from .config import DatasetConfig, ModelConfig, cache_root as default_cache_root
from .datasets import Dataset, load_dataset
from .encode import cache_key, encode_texts, load_final, plan_batches, save_final
from .metrics import evaluate_rankings, summarize_run, to_rankings
from .search import Scorer, blocks, doc_rank_order, maxp, maxp_plus_top3, rank_documents, rank_row

PROTOCOL_VERSION = "embbench-1"
FULL_RANKING_MAX_DOCS = 1000          # <= this many docs: return the full ranking (HDL has 119)
TOP_K_LARGE = 100                     # otherwise top 100 (enough for Recall@100)

# Variant registry. "primary" is the frozen protocol (PLAN.md 5). Everything else is an exploratory
# ablation and is labelled as such in every output.
VARIANTS: dict[str, dict[str, Any]] = {
    "primary": {},
    "no_instruction": {"template": "no_instruction"},
    "github_issue": {"template": "github_issue"},                      # SweRank built-in prompt
    "chunk4000": {"chunk_chars": 4000, "chunk_overlap": 400},          # HDL only
    "header_every_chunk": {"header_every_chunk": True},                # HDL only
    "whole_doc": {"whole": True},                                      # HDL only: truncated at max_length
    "no_title": {"no_title": True},
    "agg_max_plus_mean3": {"agg": "max_plus_mean3"},                   # HDL only
}


@dataclass
class RunOptions:
    model: str
    dataset: str
    variant: str = "primary"
    data_root: Path = Path("/data")
    results_root: Path = Path("/results")
    cache_root: Path | None = None
    device: str | None = "cuda"           # None -> CPU/numpy scoring (tests)
    do_eval: bool = True
    do_timing: bool = False
    allow_cpu: bool = False
    token_budget: int | None = None
    max_batch: int = 256
    seed: int = 20261017
    timing_query_cap: int = 2000
    timing_repeats: int = 3
    query_limit: int | None = None        # smoke runs only; recorded in the protocol
    baseline_result: Path | None = None   # KE result JSON for delta-vs-BM25
    baseline_variant: str = "bm25"
    attn_impl: str = "auto"


@dataclass
class Units:
    texts: list[str]
    chunk_doc_idx: np.ndarray
    doc_ids: list[str]
    info: dict[str, Any] = field(default_factory=dict)


def build_units(ds: Dataset, dcfg: DatasetConfig, variant: dict[str, Any]) -> Units:
    """Turn documents into retrieval units. Whole-doc mode: 1 unit per doc. Chunk mode: KE's chunker
    on ``title + "\\n" + text`` (title lands in chunk 0 only, exactly like KE)."""
    whole = variant.get("whole") or dcfg.mode == "whole"
    no_title = variant.get("no_title", False)
    texts: list[str] = []
    idx: list[int] = []
    cc = variant.get("chunk_chars", dcfg.chunk_chars)
    co = variant.get("chunk_overlap", dcfg.chunk_overlap)
    n_empty = 0
    for i, d in enumerate(ds.docs):
        body = d.text.strip() if no_title else d.full_text
        if whole:
            texts.append(body)
            idx.append(i)
            continue
        if variant.get("header_every_chunk"):
            header = f"{d.title}\n{d.id}\n"
            parts = [header + p.text for p in chunk_text(d.id, d.text, cc, co)]
        else:
            parts = [p.text for p in chunk_text(d.id, body, cc, co)]
        if not parts:
            n_empty += 1
        texts.extend(parts)
        idx.extend([i] * len(parts))
    return Units(texts, np.asarray(idx, dtype=np.int64), [d.id for d in ds.docs],
                 {"mode": "whole" if whole else "chunk", "chunk_chars": None if whole else cc,
                  "chunk_overlap": None if whole else co, "n_docs": len(ds.docs),
                  "n_units": len(texts), "docs_without_units": n_empty,
                  "title_included": not no_title,
                  "header_every_chunk": bool(variant.get("header_every_chunk"))})


def _aggregate(scores: np.ndarray, units: Units, how: str) -> np.ndarray:
    if how == "max_plus_mean3":
        return maxp_plus_top3(scores, units.chunk_doc_idx, len(units.doc_ids))
    return maxp(scores, units.chunk_doc_idx, len(units.doc_ids))


def search_all(scorer: Scorer, q_emb, units: Units, *, top_k: int | None, agg: str = "max",
               block: int = 256) -> dict[str, list]:
    """Score every query; returns rankings positionally (list per query)."""
    nq = q_emb.shape[0]
    out: list[list[tuple[str, float]]] = []
    for sl in blocks(nq, block):
        doc_scores = _aggregate(scorer.scores(q_emb[sl]), units, agg)
        out.extend(rank_documents(doc_scores, units.doc_ids, top_k))
    return out


def _load_baseline(path: Path, variant: str) -> dict[str, dict[str, float]]:
    import json
    return json.loads(Path(path).read_text("utf-8"))["per_query"][variant]


def run_experiment(
    opts: RunOptions,
    mcfg: ModelConfig,
    dcfg: DatasetConfig,
    *,
    encoder_factory: Callable[[ModelConfig], Any],
    dataset: Dataset | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run one (model, dataset, variant). Returns the result dict (see report.write_outputs)."""
    log = (lambda *a: print("[run]", *a, flush=True)) if verbose else (lambda *a: None)
    vspec = VARIANTS[opts.variant]
    if opts.variant not in ("primary", "no_instruction", "github_issue", "no_title") \
            and dcfg.mode != "chunk":
        raise ValueError(f"variant {opts.variant!r} is an HDL (chunked) ablation only")
    template_key = vspec.get("template")
    if template_key and template_key not in {"no_instruction", "github_issue"}:
        raise ValueError(template_key)
    if template_key:
        if template_key not in mcfg.ablation_templates:
            raise ValueError(f"model {mcfg.name} has no {template_key!r} ablation template")
        template = mcfg.ablation_templates[template_key]
    else:
        template = mcfg.query_template

    started = time.perf_counter()
    ds = dataset or load_dataset(Path(opts.data_root) / dcfg.dir, dcfg.name, dcfg.split,
                                 expected_sha256=dcfg.sha256)
    qids = ds.query_ids if opts.query_limit is None else ds.query_ids[:opts.query_limit]
    queries = [ds.queries[q] for q in qids]
    qrels = {q: ds.qrels[q] for q in qids}
    units = build_units(ds, dcfg, vspec)
    log(f"{dcfg.name}: {len(ds.docs)} docs -> {len(units.texts)} units, {len(qids)} queries")

    # ---- environment, pre-flight, model load -------------------------------------------------
    snapshot = T.nvidia_smi_snapshot()
    if not opts.allow_cpu:
        T.preflight_vram(mcfg.weights_gib, snapshot=snapshot)
    T.reset_peak_vram()
    with T.timed() as t_load:
        encoder = encoder_factory(mcfg)
    vram_after_load = T.peak_vram_bytes()
    env = T.capture_environment()
    enc_env = encoder.environment()
    log(f"model loaded in {t_load.seconds:.1f}s; encoder env: {enc_env}")

    token_budget = opts.token_budget or mcfg.token_budget
    cache_dir = Path(opts.cache_root or default_cache_root())
    base_key = dict(model=mcfg.pinned_repos(), dtype=mcfg.dtype, max_length=mcfg.max_length,
                    attn=enc_env.get("attn_implementation"), kind=mcfg.kind,
                    proto=PROTOCOL_VERSION)
    ckey = cache_key(role="corpus", ds=ds.file_sha256, units=units.info, top_k_d=mcfg.top_k_d,
                     **base_key)
    formatted = [mcfg.format_query(q, dcfg.task, template) for q in queries]
    qkey = cache_key(role="queries", ds=ds.file_sha256, qids=qids, formatted=formatted,
                     top_k_q=mcfg.top_k_q, **base_key)

    # ---- corpus encoding (timed from scratch when --timing, otherwise cached) -----------------
    timing: dict[str, Any] = {}
    if opts.do_timing:
        timing = _time_corpus(encoder, units, token_budget, opts, log)
        c_emb = timing.pop("_emb")
        save_final(cache_dir, ckey, c_emb)
        c_stats = timing["corpus"]
    else:
        c_emb, st = encode_texts(encoder, units.texts, is_query=False, token_budget=token_budget,
                                 max_batch=opts.max_batch, cache_dir=cache_dir, key=ckey,
                                 on_batch=_progress(log, "corpus"))
        c_stats = {"n_units": st.n_items, "tokens": st.total_tokens, "truncated": st.n_truncated,
                   "n_batches": st.n_batches, "from_cache": st.from_cache,
                   "resumed_batches": st.resumed_batches}
    q_emb, qst = encode_texts(encoder, formatted, is_query=True, token_budget=token_budget,
                              max_batch=opts.max_batch, cache_dir=cache_dir, key=qkey)
    log(f"encoded corpus {c_emb.shape} and queries {q_emb.shape}")

    # ---- scoring + metrics -----------------------------------------------------------------
    agg = vspec.get("agg", "max")
    top_k = None if len(ds.docs) <= FULL_RANKING_MAX_DOCS else TOP_K_LARGE
    scorer = Scorer(c_emb, device=opts.device if mcfg.kind == "dense" else None)
    result: dict[str, Any] = {}
    if opts.do_eval:
        ranked = search_all(scorer, q_emb, units, top_k=top_k, agg=agg)
        rankings = to_rankings(dict(zip(qids, ranked)))
        baseline_all = _load_baseline(opts.baseline_result, opts.baseline_variant) \
            if opts.baseline_result else None
        # KE's baseline may cover only a subset of queries (CSN): use it only where it is complete
        baseline = baseline_all if baseline_all and set(qids) <= set(baseline_all) else None
        name = mcfg.name if opts.variant == "primary" else f"{mcfg.name}+{opts.variant}"
        summary, per_query = summarize_run(qrels, rankings, seed=opts.seed,
                                           baseline_per_query=baseline)
        summaries = {name: summary}
        per_queries = {name: per_query}
        for sub in dcfg.subsets:
            if opts.query_limit is not None:
                continue
            sub_ids = ds.subset_query_ids(sub["limit"], sub["seed"])
            sub_name = f"{name}@{sub['limit']}q"
            s_sum, s_pq = summarize_run(
                {q: qrels[q] for q in sub_ids}, {q: rankings[q] for q in sub_ids}, seed=opts.seed,
                baseline_per_query=({q: baseline_all[q] for q in sub_ids}
                                    if baseline_all and set(sub_ids) <= set(baseline_all) else None))
            summaries[sub_name], per_queries[sub_name] = s_sum, s_pq
        result.update(summary=summaries, per_query=per_queries)
        log("nDCG@10 " + ", ".join(f"{k}={v['ndcg_at_10']:.4f}" for k, v in summaries.items()))

    # ---- remaining timing (query encode bs=1, throughput, search, index) ------------------------
    if opts.do_timing:
        timing.update(_time_queries_and_search(encoder, scorer, units, q_emb, formatted, qids,
                                               token_budget, top_k, agg, opts, log))
        timing["index"] = _index_footprint(c_emb, mcfg)
        timing["model_load_s"] = t_load.seconds
        timing["vram_after_load_bytes"] = vram_after_load
        timing["gpu"] = (snapshot.get("gpus") or [{}])[0].get("name") or env.get("device_name")
        timing["note"] = ("model_load_s depends on OS page-cache state (cold vs warm); "
                          "all other timings are synchronised and exclude cached embeddings")
        if "summary" in result:
            e2e = timing["end_to_end"]
            for s in result["summary"].values():
                s["attributed_p50_ms"], s["attributed_p95_ms"] = e2e["p50_ms"], e2e["p95_ms"]
                s["timing_basis"] = "query-encode(bs=1)+search, per query, excludes corpus encoding"

    if mcfg.kind == "sparse":
        result["sparse_stats"] = _sparse_stats(c_emb, q_emb)

    protocol = {
        "version": PROTOCOL_VERSION,
        "run_kind": "primary" if opts.variant == "primary" else "exploratory-ablation",
        "variant": opts.variant, "variant_spec": vspec,
        "dataset": Path(dcfg.dir).name, "split": dcfg.split,
        "queries": len(qids), "split_queries": len(ds.queries), "query_ids": qids,
        "query_limit_smoke": opts.query_limit,
        "documents": len(ds.docs), "passages": len(units.texts),
        "file_sha256": ds.file_sha256,
        "units": units.info, "corpus_encode": c_stats,
        "queries_truncated": qst.n_truncated,
        "model": {"name": mcfg.name, "hf_id": mcfg.hf_id, "revision": mcfg.revision,
                  "repos": mcfg.pinned_repos(), "kind": mcfg.kind, "license": mcfg.license,
                  "dtype": mcfg.dtype, "max_length": mcfg.max_length,
                  "top_k_q": mcfg.top_k_q, "top_k_d": mcfg.top_k_d},
        "query_template": template, "task_instruction": dcfg.task,
        "aggregation": agg if units.info["mode"] == "chunk" else "n/a (whole-document)",
        "ranking_depth": "all documents" if top_k is None else f"top {top_k}",
        "tie_break": "score desc, docid asc", "token_budget": token_budget,
        "seed": opts.seed, "encoder_env": enc_env, "environment": env,
        "preflight_nvidia_smi": snapshot,
        "baseline": ({"result": str(opts.baseline_result), "variant": opts.baseline_variant}
                     if opts.baseline_result else None),
        "contamination_note": ("CoSQA/CodeSearchNet are public and may overlap with these models' "
                               "training data [unverified]; the HDL set is private."),
    }
    result.update(protocol=protocol, queries_completed=len(qids), qrels=qrels,
                  load_and_index_ms_this_invocation=(time.perf_counter() - started) * 1000,
                  sessions=[], completed_at=datetime.now(timezone.utc).isoformat())
    if timing:
        result["timing"] = timing
    try:
        encoder.close()
    except Exception as e:  # never lose results because of cleanup
        log(f"encoder.close() failed: {e!r}")
    return result


# ------------------------------------------------------------------------------------------------
def _progress(log, what):
    last = [0.0]

    def cb(done, total):
        now = time.perf_counter()
        if done == total or now - last[0] > 30:
            last[0] = now
            log(f"{what}: batch {done}/{total}")
    return cb


def _time_corpus(encoder, units: Units, token_budget: int, opts: RunOptions, log) -> dict[str, Any]:
    """One timed pass over the whole corpus, always from scratch (cache bypassed)."""
    warm = units.texts[: max(3, min(8, len(units.texts)))]
    for _ in range(3):                                   # warm-up batches, discarded
        encoder.encode_batch(warm, False)
    T.reset_peak_vram()
    with T.timed() as t:
        emb, st = encode_texts(encoder, units.texts, is_query=False, token_budget=token_budget,
                               max_batch=opts.max_batch, use_cache=False,
                               on_batch=_progress(log, "corpus[timed]"))
    sec = t.seconds
    log(f"timed corpus encode: {sec:.1f}s for {st.n_items} units / {st.total_tokens} tokens")
    return {"_emb": emb, "corpus": {
        "seconds": sec, "n_units": st.n_items, "tokens": st.total_tokens,
        "truncated": st.n_truncated, "n_batches": st.n_batches, "from_cache": False,
        "units_per_s": st.n_items / sec if sec else None,
        "tokens_per_s": st.total_tokens / sec if sec else None,
        "peak_vram_bytes": T.peak_vram_bytes(), "warmup_batches": 3,
        "n_timed_passes": 1}}


def _time_queries_and_search(encoder, scorer, units, q_emb, formatted, qids, token_budget, top_k,
                             agg, opts: RunOptions, log) -> dict[str, Any]:
    rng = np.random.default_rng(opts.seed)
    n = len(formatted)
    pick = np.arange(n) if n <= opts.timing_query_cap else \
        np.sort(rng.choice(n, opts.timing_query_cap, replace=False))
    sample = [formatted[i] for i in pick]
    for q in sample[:3]:                                  # warm-up, discarded
        encoder.encode_batch([q], True)
    enc_runs = []
    for _ in range(max(1, opts.timing_repeats if n <= opts.timing_query_cap else 1)):
        secs = []
        for q in sample:
            with T.timed() as t:
                encoder.encode_batch([q], True)
            secs.append(t.seconds)
        enc_runs.append(secs)
    enc_first = enc_runs[0]
    enc_all = [s for run in enc_runs for s in run]

    with T.timed() as t_bulk:                             # throughput at the evaluation batching
        encode_texts(encoder, formatted, is_query=True, token_budget=token_budget,
                     max_batch=opts.max_batch, use_cache=False)
    tie = doc_rank_order(units.doc_ids)
    for i in pick[:3]:                                    # search warm-up
        scorer.scores(q_emb[i:i + 1])
    search_secs = []
    for i in pick:
        with T.timed() as t:
            ds_ = _aggregate(scorer.scores(q_emb[i:i + 1]), units, agg)
            rank_row(ds_[0], tie, top_k)
        search_secs.append(t.seconds)
    e2e = [a + b for a, b in zip(enc_first, search_secs)]
    return {
        "n_timing_queries": len(pick), "query_encode_repeats": len(enc_runs),
        "query_encode_bs1": T.percentiles(enc_all),
        "query_encode_throughput": {"queries": n, "seconds": t_bulk.seconds,
                                    "queries_per_s": n / t_bulk.seconds if t_bulk.seconds else None,
                                    "token_budget": token_budget},
        "search": T.percentiles(search_secs),
        "end_to_end": T.percentiles(e2e),
    }


def _index_footprint(c_emb, mcfg: ModelConfig) -> dict[str, Any]:
    import scipy.sparse as sp
    if sp.issparse(c_emb):
        c = c_emb.tocsr()
        nbytes = c.data.nbytes + c.indices.nbytes + c.indptr.nbytes
        return {"kind": "sparse", "n_units": c.shape[0], "vocab": c.shape[1], "nnz": int(c.nnz),
                "mean_nnz_per_unit": float(c.nnz / max(1, c.shape[0])), "bytes_csr": int(nbytes)}
    return {"kind": "dense", "n_units": c_emb.shape[0], "dim": c_emb.shape[1],
            "bytes_fp32": int(c_emb.size * 4),
            "bytes_at_model_dtype": int(c_emb.size * (2 if mcfg.dtype in ("bfloat16", "float16") else 4))}


def _sparse_stats(c_emb, q_emb) -> dict[str, Any]:
    def act(m):
        nnz = np.diff(m.tocsr().indptr)
        return {"mean_active_dims": float(nnz.mean()), "p50": float(np.percentile(nnz, 50)),
                "p95": float(np.percentile(nnz, 95)), "max": int(nnz.max())}
    return {"docs": act(c_emb), "queries": act(q_emb)}


def ablations_for(mcfg: ModelConfig, dcfg: DatasetConfig) -> list[str]:
    """Exploratory variants that make sense for this (model, dataset)."""
    out = [k for k in ("no_instruction", "github_issue") if k in mcfg.ablation_templates]
    out.append("no_title")
    if dcfg.mode == "chunk":
        out += ["chunk4000", "header_every_chunk", "whole_doc", "agg_max_plus_mean3"]
    return out
