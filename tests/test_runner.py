import json

import numpy as np
import pytest

from embbench.config import DatasetConfig, ModelConfig
from embbench.datasets import Dataset, Document
from embbench.report import report_markdown, run_id_for, write_outputs
from embbench.runner import RunOptions, VARIANTS, build_units, run_experiment
from tests.fakes import FakeDense, FakeSparse

FILLER = " ".join(f"filler{i}" for i in range(200))


def make_ds(n=30, long_docs=False):
    docs, queries, qrels = [], {}, {}
    for i in range(n):
        uniq = f"uniqA{i} uniqB{i} uniqC{i}"
        body = uniq + " " + (FILLER + "\n\n") * (6 if long_docs else 0)
        ext = ".v" if i % 3 == 0 else ".md"
        docs.append(Document(f"data/doc{i:03d}{ext}", f"title{i}", body))
    for i in range(n):
        qid = f"q{i:03d}"
        queries[qid] = f"need uniqA{i} uniqB{i}"
        qrels[qid] = {docs[i].id: 2, docs[(i + 1) % n].id: 1} if i % 2 == 0 else {docs[i].id: 1}
    return Dataset("syn", "test", docs, queries, qrels, {"corpus.jsonl": "x"})


def mcfg(kind="dense", **kw):
    base = dict(name="fake", kind=kind, hf_id="fake/model", revision="0" * 40, max_length=100000,
                query_template="Instruct: {task}\nQuery:{query}",
                ablation_templates={"no_instruction": "{query}"}, token_budget=4000)
    base.update(kw)
    return ModelConfig(**base)


def dcfg(mode="whole", **kw):
    return DatasetConfig(name="syn", dir="syn", split="test", mode=mode, task="find it",
                         sha256={}, subsets=kw.pop("subsets", []), **kw)


def opts(tmp_path, **kw):
    return RunOptions(model="fake", dataset="syn", results_root=tmp_path / "res",
                      cache_root=tmp_path / "cache", device=None, allow_cpu=True, **kw)


def test_whole_dense_end_to_end(tmp_path):
    ds = make_ds()
    r = run_experiment(opts(tmp_path), mcfg(), dcfg(), encoder_factory=lambda c: FakeDense(dim=8192, max_length=10**5),
                       dataset=ds, verbose=False)
    s = r["summary"]["fake"]
    # even queries have a 2nd relevant doc the query does not mention, so nDCG < 1 by design
    assert s["mrr_at_10"] == 1.0 and s["ndcg_at_10"] > 0.6
    assert r["protocol"]["passages"] == 30 and r["queries_completed"] == 30
    assert r["protocol"]["run_kind"] == "primary"
    assert r["protocol"]["ranking_depth"] == "all documents"
    assert "code_metrics" in s and "doc_metrics" in s


def test_chunk_mode_maxp_finds_doc_whose_match_is_in_late_chunk(tmp_path):
    ds = make_ds(long_docs=True)
    ds.docs[5] = Document(ds.docs[5].id, "t5", (FILLER + "\n\n") * 6 + "uniqA5 uniqB5 uniqC5")
    r = run_experiment(opts(tmp_path), mcfg(), dcfg("chunk"), encoder_factory=lambda c: FakeDense(dim=8192, max_length=10**5),
                       dataset=ds, verbose=False)
    assert r["protocol"]["passages"] > 30 and r["protocol"]["units"]["mode"] == "chunk"
    assert r["per_query"]["fake"]["q005"]["mrr_at_10"] == 1.0


def test_sparse_run_reports_sparse_stats_and_index(tmp_path):
    r = run_experiment(opts(tmp_path, do_timing=True, timing_repeats=1), mcfg("sparse"), dcfg(),
                       encoder_factory=lambda c: FakeSparse(vocab=65536, max_length=10**5),
                       dataset=make_ds(), verbose=False)
    assert r["summary"]["fake"]["mrr_at_10"] == 1.0
    assert r["sparse_stats"]["docs"]["mean_active_dims"] > 0
    assert r["timing"]["index"]["kind"] == "sparse" and r["timing"]["index"]["nnz"] > 0


def test_timing_pass_always_reencodes_and_fills_cache(tmp_path):
    enc1 = FakeDense(dim=8192, max_length=10**5)
    run_experiment(opts(tmp_path, do_timing=True, timing_repeats=2), mcfg(), dcfg(),
                   encoder_factory=lambda c: enc1, dataset=make_ds(), verbose=False)
    # second timing run must encode again even though the cache is populated
    enc2 = FakeDense(dim=8192, max_length=10**5)
    r = run_experiment(opts(tmp_path, do_timing=True, timing_repeats=2), mcfg(), dcfg(),
                       encoder_factory=lambda c: enc2, dataset=make_ds(), verbose=False)
    assert sum(enc2.batches_seen) >= 30 and r["timing"]["corpus"]["from_cache"] is False
    t = r["timing"]
    assert t["query_encode_bs1"]["n"] == 60 and t["search"]["n"] == 30
    assert t["end_to_end"]["p50_ms"] >= 0 and r["summary"]["fake"]["attributed_p50_ms"] >= 0
    # a normal (non-timing) run afterwards is served from the cache
    enc3 = FakeDense(dim=8192, max_length=10**5)
    r3 = run_experiment(opts(tmp_path), mcfg(), dcfg(), encoder_factory=lambda c: enc3,
                        dataset=make_ds(), verbose=False)
    assert r3["protocol"]["corpus_encode"]["from_cache"] is True
    assert enc3.batches_seen == []                         # corpus AND queries served from cache


def test_cache_invalidated_by_config_change(tmp_path):
    enc = FakeDense(dim=8192, max_length=10**5)
    run_experiment(opts(tmp_path), mcfg(), dcfg(), encoder_factory=lambda c: enc, dataset=make_ds(),
                   verbose=False)
    enc2 = FakeDense(dim=8192, max_length=10**5)
    r = run_experiment(opts(tmp_path), mcfg(max_length=99999), dcfg(), encoder_factory=lambda c: enc2,
                       dataset=make_ds(), verbose=False)
    assert r["protocol"]["corpus_encode"]["from_cache"] is False


def test_ablation_variants(tmp_path):
    ds = make_ds(long_docs=True)
    f = lambda c: FakeDense(dim=8192, max_length=10**5)
    base = run_experiment(opts(tmp_path), mcfg(), dcfg("chunk"), encoder_factory=f, dataset=ds, verbose=False)
    for v in ("chunk4000", "header_every_chunk", "agg_max_plus_mean3", "no_title", "whole_doc"):
        r = run_experiment(opts(tmp_path, variant=v), mcfg(), dcfg("chunk"), encoder_factory=f,
                           dataset=ds, verbose=False)
        assert r["protocol"]["run_kind"] == "exploratory-ablation"
        assert f"fake+{v}" in r["summary"]
    r = run_experiment(opts(tmp_path, variant="no_instruction"), mcfg(), dcfg("chunk"), encoder_factory=f,
                       dataset=ds, verbose=False)
    assert r["protocol"]["query_template"] == "{query}"
    assert base["protocol"]["query_template"].startswith("Instruct:")
    with pytest.raises(ValueError, match="no 'github_issue'|has no"):
        run_experiment(opts(tmp_path, variant="github_issue"), mcfg(), dcfg("chunk"), encoder_factory=f,
                       dataset=ds, verbose=False)
    with pytest.raises(ValueError, match="HDL"):
        run_experiment(opts(tmp_path, variant="chunk4000"), mcfg(), dcfg("whole"), encoder_factory=f,
                       dataset=ds, verbose=False)


def test_subsets_and_baseline_delta(tmp_path):
    ds = make_ds()
    base_pq = {q: {"ndcg_at_10": 0.5} for q in ds.queries}
    bp = tmp_path / "ke.json"
    bp.write_text(json.dumps({"per_query": {"bm25": base_pq}}))
    r = run_experiment(opts(tmp_path, baseline_result=bp), mcfg(),
                       dcfg(subsets=[{"limit": 10, "seed": 1}]),
                       encoder_factory=lambda c: FakeDense(dim=8192, max_length=10**5), dataset=ds, verbose=False)
    assert set(r["summary"]) == {"fake", "fake@10q"}
    assert len(r["per_query"]["fake@10q"]) == 10
    assert r["summary"]["fake"]["ndcg_delta_vs_bm25_95ci"]["mean"] > 0.3


def test_smoke_limit_is_flagged_and_outputs_written(tmp_path):
    r = run_experiment(opts(tmp_path, query_limit=5), mcfg(), dcfg(),
                       encoder_factory=lambda c: FakeDense(dim=8192, max_length=10**5), dataset=make_ds(), verbose=False)
    assert r["queries_completed"] == 5 and r["protocol"]["query_limit_smoke"] == 5
    rid = run_id_for("fake", "syn", "primary", smoke=True)
    out = write_outputs(tmp_path / "res", rid, r)
    j = json.loads((out / f"{rid}.json").read_text("utf-8"))
    assert {"protocol", "queries_completed", "summary", "per_query", "qrels",
            "load_and_index_ms_this_invocation", "sessions", "completed_at"} <= set(j)
    assert "SMOKE RUN" in (out / f"{rid}.md").read_text("utf-8")
    assert (out / f"{rid}.protocol.json").exists()


def test_markdown_contains_timing_table(tmp_path):
    r = run_experiment(opts(tmp_path, do_timing=True, timing_repeats=1), mcfg(), dcfg(),
                       encoder_factory=lambda c: FakeDense(dim=8192, max_length=10**5), dataset=make_ds(), verbose=False)
    md = report_markdown("x", r)
    assert "## Timing" in md and "End-to-end per query" in md and "PRIMARY" in md


def test_variant_registry_names():
    assert "primary" in VARIANTS and "agg_max_plus_mean3" in VARIANTS


def test_build_units_hdl_style_counts():
    ds = make_ds(long_docs=True)
    u = build_units(ds, dcfg("chunk"), {})
    assert len(u.texts) == len(u.chunk_doc_idx) and np.all(np.diff(u.chunk_doc_idx) >= 0)
    assert u.texts[0].startswith("title0\n")          # KE: title only in chunk 0
    assert sum(t.startswith("title0\n") for t in u.texts) == 1
