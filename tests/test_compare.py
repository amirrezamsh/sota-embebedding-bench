import json
from pathlib import Path

from embbench.compare import build_comparison
from embbench.config import load_datasets


def fake_run(root, model, dataset, kind="primary", variant="primary", timing=True):
    name = model if variant == "primary" else f"{model}+{variant}"
    s = {"ndcg_at_10": .5, "recall_at_10": .6, "recall_at_100": .9, "mrr_at_10": .55}
    r = {"protocol": {"dataset": dataset, "run_kind": kind, "model": {"name": model}},
         "summary": {name: s, **({f"{name}@100q": s} if dataset == "csn-python" else {})}}
    if timing:
        r["timing"] = {"gpu": "RTX", "corpus": {"seconds": 10, "units_per_s": 5.0},
                       "query_encode_bs1": {"p50_ms": 20}, "search": {"p50_ms": 1.0},
                       "end_to_end": {"p50_ms": 21, "p95_ms": 30},
                       "index": {"kind": "dense", "bytes_fp32": 2**20}}
    rid = f"{model}__{dataset}__{variant}"
    (root / rid).mkdir(parents=True)
    (root / rid / f"{rid}.json").write_text(json.dumps(r))


def test_comparison_sections(tmp_path):
    fake_run(tmp_path, "m1", "hdl-instantiation")
    fake_run(tmp_path, "m1", "hdl-instantiation", kind="exploratory-ablation", variant="chunk4000")
    fake_run(tmp_path, "m1", "csn-python")
    (tmp_path / "m1__x__primary__smoke").mkdir()
    ke_dir = tmp_path / "ke" / "inst-sql-74q-gpu-v8"
    ke_dir.mkdir(parents=True)
    ks = {"ndcg_at_10": .39, "recall_at_10": .62, "recall_at_100": .97, "mrr_at_10": .7}
    (ke_dir / "inst-sql-74q-gpu-v8.json").write_text(json.dumps({"summary": {"bm25": ks}}))
    md = build_comparison(tmp_path, load_datasets(), tmp_path / "ke")
    assert "KE bm25" in md and "## Timing" in md and "Exploratory ablations" in md
    assert "m1+chunk4000 on hdl-instantiation" in md
    assert "100-query subset" in md          # csn subset row present


def test_rows_sorted_by_ndcg_desc_within_each_query_set(tmp_path):
    for model, nd in [("low", .30), ("high", .90), ("mid", .60)]:
        fake_run(tmp_path, model, "hdl-instantiation")
        p = tmp_path / f"{model}__hdl-instantiation__primary" / f"{model}__hdl-instantiation__primary.json"
        r = json.loads(p.read_text())
        r["summary"][model]["ndcg_at_10"] = nd
        p.write_text(json.dumps(r))
    ke_dir = tmp_path / "ke" / "inst-sql-74q-gpu-v8"
    ke_dir.mkdir(parents=True)
    ke = {v: {"ndcg_at_10": nd, "recall_at_10": .6, "recall_at_100": .9, "mrr_at_10": .5}
          for v, nd in [("bm25", .39), ("nimble_k50_ranking", .70)]}
    (ke_dir / "inst-sql-74q-gpu-v8.json").write_text(json.dumps({"summary": ke}))
    md = build_comparison(tmp_path, load_datasets(), tmp_path / "ke")
    sec = md.split("## hdl-instantiation")[1].split("\n## ")[0]
    order = [ln.split("|")[1].strip().split(" ")[0] for ln in sec.splitlines() if ln.startswith("| ") and "System" not in ln]
    assert order == ["high", "KE", "mid", "KE", "low"]
    vals = [float(ln.split("|")[2]) for ln in sec.splitlines() if ln.startswith("| ") and "System" not in ln]
    assert vals == sorted(vals, reverse=True)


def test_csn_sorted_within_each_scope_not_across(tmp_path):
    for model, full, sub in [("a", .5, .9), ("b", .6, .4)]:
        fake_run(tmp_path, model, "csn-python")
        p = tmp_path / f"{model}__csn-python__primary" / f"{model}__csn-python__primary.json"
        r = json.loads(p.read_text())
        r["summary"][model] = {**r["summary"][model], "ndcg_at_10": full}
        r["summary"][f"{model}@100q"] = {**r["summary"][f"{model}@100q"], "ndcg_at_10": sub}
        p.write_text(json.dumps(r))
    md = build_comparison(tmp_path, load_datasets())
    sec = md.split("## csn-python")[1].split("\n## ")[0]
    rows = [ln.split("|")[1].strip() for ln in sec.splitlines() if ln.startswith("| ") and "System" not in ln]
    assert rows == ["b (full set)", "a (full set)", "a (100-query subset)", "b (100-query subset)"]


def test_query_set_section_rescores_full_runs_and_adds_ke_rows(tmp_path, monkeypatch):
    from embbench import compare, query_sets

    ids = [f"q{i}" for i in range(4)]
    qs = query_sets.QuerySet(
        name="tiny", key="t4", dataset="csn-python", ids_file="x", n_queries=4, sha256="-",
        source={"ke_run": "ke-run"},
        ke_reference=[{"label": "KE best", "ndcg_at_10": .95, "recall_at_10": .9, "recall_at_100": .99,
                       "mrr_at_10": .9}])
    monkeypatch.setattr(query_sets, "load_query_sets", lambda: {"tiny": qs})
    monkeypatch.setattr(query_sets, "load_query_ids", lambda q: ids)

    def per_q(vals):
        return {f"q{i}": {"ndcg_at_10": v, "recall_at_10": v, "recall_at_100": 1.0, "precision_at_10": v,
                          "mrr_at_10": v} for i, v in enumerate(vals)}

    # "full" scored 6 queries (4 in the set + 2 outside it); only the 4 in the set may count: mean(.2,.4,.6,.8)=.5
    full = per_q([.2, .4, .6, .8]) | {"q8": {k: 0.0 for k in per_q([0])["q0"]}, "q9": {k: 0.0 for k in per_q([0])["q0"]}}
    fake_run(tmp_path, "full", "csn-python")
    p = tmp_path / "full__csn-python__primary" / "full__csn-python__primary.json"
    r = json.loads(p.read_text())
    r["per_query"] = {"full": full}
    p.write_text(json.dumps(r))
    # a run that only has a 2-query subset cannot be rescored and must be left out
    fake_run(tmp_path, "partial", "csn-python")
    p2 = tmp_path / "partial__csn-python__primary" / "partial__csn-python__primary.json"
    r2 = json.loads(p2.read_text())
    r2["per_query"] = {"partial@100q": per_q([1, 1])}
    p2.write_text(json.dumps(r2))

    md = compare.build_comparison(tmp_path, load_datasets(), tmp_path / "no-ke")
    sec = md[md.index("on KE's 4-query set"):]
    sec = sec[:sec.index("## Timing")]
    assert "| full | 0.500 [" in sec and "rescored from its full run (6 queries)" in sec
    assert "partial" not in sec
    assert sec.index("KE best") < sec.index("| full |")        # sorted by nDCG@10 descending
