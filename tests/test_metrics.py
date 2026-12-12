import gzip
import json
from pathlib import Path

import pytest

from embbench.metrics import bootstrap, evaluate_rankings, summarize_run, to_rankings

FIX = json.load(gzip.open(Path(__file__).parent / "fixtures" / "ke_hdl_run.json.gz", "rt",
                          encoding="utf-8"))


def ke_rankings(variant):
    return {q: [{"docid": d, "score": 0.0} for d in docs]
            for q, docs in FIX["variants"][variant]["rankings"].items()}


@pytest.mark.parametrize("variant", ["bm25", "nimble_k20_ranking"])
def test_parity_with_ke_per_query(variant):
    """Same qrels + same stored KE ranking => identical per-query metrics to KE's own output."""
    got = evaluate_rankings(FIX["qrels"], ke_rankings(variant))
    want = FIX["variants"][variant]["per_query"]
    assert set(got) == set(want) == set(FIX["qrels"])
    for q in want:
        for k, v in want[q].items():
            assert got[q][k] == pytest.approx(v, abs=1e-9), (q, k)


@pytest.mark.parametrize("variant", ["bm25", "nimble_k20_ranking"])
def test_parity_with_ke_summary_incl_ci_and_code_doc_split(variant):
    base = evaluate_rankings(FIX["qrels"], ke_rankings("bm25"))
    summary, _ = summarize_run(FIX["qrels"], ke_rankings(variant), baseline_per_query=base)
    want = FIX["variants"][variant]["summary"]
    for k in ("ndcg_at_10", "recall_at_10", "recall_at_100", "precision_at_10", "mrr_at_10"):
        assert summary[k] == pytest.approx(want[k], abs=1e-9)
    for ci in ("ndcg_95ci", "ndcg_delta_vs_bm25_95ci"):
        for field in ("mean", "low", "high"):
            assert summary[ci][field] == pytest.approx(want[ci][field], abs=1e-9)
    for split in ("code_metrics", "doc_metrics"):
        if split in want:
            assert summary[split]["queries"] == want[split]["queries"]
            for k in ("ndcg_at_10", "recall_at_10", "mrr_at_10"):
                assert summary[split][k] == pytest.approx(want[split][k], abs=1e-9)


def test_empty_ranking_counts_as_zero_and_ids_must_match():
    qrels = {"q": {"a": 1}}
    assert evaluate_rankings(qrels, {"q": []})["q"]["ndcg_at_10"] == 0.0
    with pytest.raises(ValueError):
        evaluate_rankings(qrels, {"other": []})


def test_perfect_and_miss():
    qrels = {"q": {"a": 2, "b": 1}}
    perfect = evaluate_rankings(qrels, to_rankings({"q": [("a", 1.0), ("b", 0.5), ("c", 0.1)]}))
    assert perfect["q"]["ndcg_at_10"] == pytest.approx(1.0)
    assert perfect["q"]["mrr_at_10"] == 1.0 and perfect["q"]["recall_at_10"] == 1.0
    miss = evaluate_rankings(qrels, to_rankings({"q": [("c", 1.0), ("a", 0.5)]}))
    assert miss["q"]["mrr_at_10"] == 0.5          # first relevant at rank 2
    # graded gain: placing grade-1 doc first scores lower than grade-2 first
    swapped = evaluate_rankings(qrels, to_rankings({"q": [("b", 1.0), ("a", 0.5)]}))
    assert swapped["q"]["ndcg_at_10"] < 1.0


def test_mrr_ignores_beyond_rank_10():
    docs = [f"d{i}" for i in range(12)]
    r = evaluate_rankings({"q": {"d11": 1}}, to_rankings({"q": [(d, 0.0) for d in docs]}))
    assert r["q"]["mrr_at_10"] == 0.0 and r["q"]["recall_at_100"] == 1.0


def test_bootstrap_deterministic_and_bounds():
    a = bootstrap([0.0, 0.5, 1.0, 0.25], samples=2000)
    assert a == bootstrap([0.0, 0.5, 1.0, 0.25], samples=2000)
    assert a["low"] <= a["mean"] <= a["high"]
    with pytest.raises(ValueError):
        bootstrap([])


def test_baseline_must_cover_queries():
    with pytest.raises(ValueError, match="baseline"):
        summarize_run({"q": {"a": 1}}, {"q": [{"docid": "a", "score": 1}]}, baseline_per_query={})
