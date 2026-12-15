import json

import pytest

pytest.importorskip("llama_index.core")
pytest.importorskip("llama_index.retrievers.bm25")
pytest.importorskip("tree_sitter_language_pack")

from embbench import system_runner as SR  # noqa: E402
from embbench import timing as T  # noqa: E402
from embbench.compare import build_comparison  # noqa: E402
from embbench.config import DatasetConfig, load_datasets, load_systems  # noqa: E402
from embbench.datasets import Dataset, Document  # noqa: E402
from embbench.report import report_markdown, write_outputs  # noqa: E402
from tests.test_llamaindex_system import (PromoteReranker, StubEmbed, ambient_grammars, dcfg,  # noqa: E402,F401
                                          make_ds, offline_tokenizer)


def opts(tmp_path, **kw):
    return SR.SystemRunOptions(system="s", dataset="syn", results_root=tmp_path / "res", device="cpu", **kw)


def factory(rerank=False):
    def make(scfg, device):
        return StubEmbed(), (PromoteReranker("code/reverse.py") if rerank and scfg.reranker else None), \
            (lambda texts: [len(t.split()) for t in texts])
    return make


def run(tmp_path, name="llamaindex-default", ds=None, dc=None, **kw):
    return SR.run_system_experiment(opts(tmp_path, **kw), load_systems()[name], dc or dcfg(),
                                    component_factory=factory(rerank=True), dataset=ds or make_ds(),
                                    verbose=False)


def test_default_system_end_to_end_ke_schema(tmp_path):
    r = run(tmp_path)
    assert {"protocol", "queries_completed", "summary", "per_query", "qrels",
            "load_and_index_ms_this_invocation", "sessions", "completed_at", "timing"} <= set(r)
    s = r["summary"]["llamaindex-default"]
    assert s["mrr_at_10"] > 0.5 and "ndcg_95ci" in s and s["attributed_p50_ms"] >= 0
    p = r["protocol"]
    assert p["run_kind"] == "primary" and p["model"]["kind"] == "llamaindex-system"
    assert p["query_scope"] == "full" and p["ranking_depth"] == "all documents"
    assert p["file_sha256"] == {} or isinstance(p["file_sha256"], dict)
    t = r["timing"]
    assert t["corpus"]["n_units"] == p["passages"] and t["corpus"]["units_per_s"] > 0
    assert t["end_to_end"]["n"] == 3 and t["query_encode_bs1"]["n"] == 3 and t["search"]["n"] == 3
    assert t["index"]["kind"] == "dense" and t["index"]["dim"] == 4096


def test_hybrid_rerank_system_records_config_and_code_split_counts(tmp_path):
    r = run(tmp_path, "llamaindex-code-hybrid-rerank")
    p = r["protocol"]
    assert p["system"]["reranker"]["hf_id"] == "BAAI/bge-reranker-base"
    assert p["units"]["code_split_ok"] >= 3 and p["units"]["code_split_fallback"] == 1
    assert p["encoder_env"]["backend"] == "llama-index"
    assert r["summary"]["llamaindex-code-hybrid-rerank"]["ndcg_at_10"] > 0


def test_outputs_markdown_and_comparison(tmp_path):
    r = run(tmp_path, "llamaindex-code-hybrid-rerank")
    rid = "llamaindex-code-hybrid-rerank__syn__primary"
    out = write_outputs(tmp_path / "res", rid, r)
    md = (out / f"{rid}.md").read_text("utf-8")
    assert "Reranker: `BAAI/bge-reranker-base`" in md and "Code splitting:" in md and "## Timing" in md
    assert json.loads((out / f"{rid}.json").read_text("utf-8"))["protocol"]["system"]["name"]
    assert "PRIMARY" in report_markdown(rid, r)
    # comparison table accepts system runs alongside model runs (dataset name must match a config)
    r["protocol"]["dataset"] = "hdl-instantiation"
    write_outputs(tmp_path / "cmp", "x__hdl-instantiation__primary", r)
    md = build_comparison(tmp_path / "cmp", load_datasets())
    assert "llamaindex-code-hybrid-rerank" in md and "## Timing" in md


def test_truncation_counted_with_token_counter(tmp_path):
    def f(scfg, device):
        return StubEmbed(), None, (lambda texts: [900 for _ in texts])      # every chunk "900 tokens" > 512
    r = SR.run_system_experiment(opts(tmp_path), load_systems()["llamaindex-default"], dcfg(),
                                 component_factory=f, dataset=make_ds(), verbose=False)
    assert r["protocol"]["corpus_encode"]["truncated"] == r["protocol"]["passages"]
    assert r["protocol"]["queries_truncated"] == len(r["protocol"]["query_ids"])


def test_smoke_flag_and_query_scope(tmp_path, monkeypatch):
    r = run(tmp_path, query_limit=2)
    assert r["queries_completed"] == 2 and r["protocol"]["query_limit_smoke"] == 2
    assert r["protocol"]["query_scope"].startswith("smoke")
    # many queries + subsets -> union of the subsets, and only @Nq summary rows
    ds = make_ds()
    big = Dataset("syn", "test", ds.docs, {f"q{i:03d}": f"query text {i} factorial" for i in range(40)},
                  {f"q{i:03d}": {"code/factorial.py": 1} for i in range(40)}, {})
    dc = DatasetConfig(name="syn", dir="syn", split="test", mode="chunk", task="t", sha256={},
                       subsets=[{"limit": 5, "seed": 1}, {"limit": 8, "seed": 2}])
    monkeypatch.setattr(SR, "MAX_FULL_QUERIES", 10)
    ids, scope = SR.choose_queries(big, dc, opts(tmp_path))
    assert scope == "subsets-union" and 8 <= len(ids) <= 13
    r = SR.run_system_experiment(opts(tmp_path), load_systems()["llamaindex-default"], dc,
                                 component_factory=factory(), dataset=big, verbose=False)
    assert set(r["summary"]) == {"llamaindex-default@5q", "llamaindex-default@8q"}
    assert len(r["per_query"]["llamaindex-default@5q"]) == 5
    # forcing full on a big set is allowed explicitly
    assert SR.choose_queries(big, dc, opts(tmp_path, queries="full"))[1] == "full"
    with pytest.raises(ValueError):
        SR.choose_queries(big, dcfg(), opts(tmp_path, queries="subsets"))


def test_baseline_delta_on_subsets_only_where_covered(tmp_path):
    ds = make_ds()
    bp = tmp_path / "ke.json"
    bp.write_text(json.dumps({"per_query": {"bm25": {q: {"ndcg_at_10": 0.1} for q in ds.queries}}}))
    r = run(tmp_path, baseline_result=bp)
    assert "ndcg_delta_vs_bm25_95ci" in r["summary"]["llamaindex-default"]


def test_gpu_preflight_blocks_when_vram_is_taken(tmp_path, monkeypatch):
    snap = {"gpus": [{"index": 0, "name": "X", "driver": "1", "total_mib": 24576, "used_mib": 24000,
                      "free_mib": 576}], "compute_apps": ["1, ollama, 24000"]}
    monkeypatch.setattr(T, "nvidia_smi_snapshot", lambda: snap)
    o = SR.SystemRunOptions(system="s", dataset="syn", results_root=tmp_path, device="cuda")
    with pytest.raises(T.PreflightError):
        SR.run_system_experiment(o, load_systems()["llamaindex-default"], dcfg(),
                                 component_factory=factory(), dataset=make_ds(), verbose=False)


def test_empty_doc_gets_no_nodes_but_still_ranked(tmp_path):
    ds = make_ds()
    ds.docs.append(Document("docs/empty.md", "", "   "))
    r = run(tmp_path, ds=ds)
    assert r["protocol"]["units"]["docs_without_units"] == 1
