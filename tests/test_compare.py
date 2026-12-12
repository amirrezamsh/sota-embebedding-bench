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
