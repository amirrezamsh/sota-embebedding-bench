"""Retrieval metrics. ``evaluate_rankings`` and ``bootstrap`` are ported VERBATIM from Knowledge
Explorer (knowledge_explorer/benchmark/run.py) so numbers are directly comparable with KE's tables.
``summarize_run`` re-implements the metric-related part of KE's ``summarize`` (same keys / formulas).

A ranking is ``{qid: [{"docid": str, "score": float}, ...]}`` in rank order (best first).
"""
from __future__ import annotations

import statistics
from typing import Iterable

from .chunking import is_code_docid

METRIC_KEYS = ("ndcg_at_10", "recall_at_10", "recall_at_100", "precision_at_10", "mrr_at_10")


# ---- VERBATIM from KE run.py (evaluate_rankings, bootstrap) -----------------------------------
def evaluate_rankings(qrels, rankings):
    """BEIR-compatible trec_eval metrics, with empty-query runs counted as zero."""
    import pytrec_eval

    if set(qrels) != set(rankings):
        raise ValueError("Evaluation requires exactly one run for every labeled query")
    # Export ordinal scores after deterministic tie-breaking: trec_eval must evaluate
    # the exact ordering we return, rather than reordering probability ties itself.
    runs = {
        qid: {row["docid"]: float(len(rows) - rank) for rank, row in enumerate(rows)}
        for qid, rows in rankings.items()
    }
    measured = pytrec_eval.RelevanceEvaluator(
        qrels, {"ndcg_cut.10", "recall.10,100", "P.10"}
    ).evaluate(runs)
    result = {}
    for qid, rows in rankings.items():
        values = measured.get(qid, {})
        mrr = next(
            (
                1 / rank
                for rank, row in enumerate(rows[:10], 1)
                if qrels[qid].get(row["docid"], 0) > 0
            ),
            0.0,
        )
        result[qid] = {
            "ndcg_at_10": values.get("ndcg_cut_10", 0.0),
            "recall_at_10": values.get("recall_10", 0.0),
            "recall_at_100": values.get("recall_100", 0.0),
            "precision_at_10": values.get("P_10", 0.0),
            "mrr_at_10": mrr,
        }
    return result


def bootstrap(values, seed=20261017, samples=10000):
    import numpy as np

    values = np.asarray(values, dtype=float)
    if not len(values):
        raise ValueError("Bootstrap requires queries")
    indices = np.random.default_rng(seed).integers(0, len(values), size=(samples, len(values)))
    low, high = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high)}
# ---- end verbatim -----------------------------------------------------------------------------


def to_rankings(pairs: dict[str, list[tuple[str, float]]]) -> dict[str, list[dict]]:
    """search.rank_documents output -> evaluate_rankings input."""
    return {q: [{"docid": d, "score": s} for d, s in rows] for q, rows in pairs.items()}


def mean_metrics(per_query: dict[str, dict[str, float]], qids: Iterable[str]) -> dict[str, float]:
    qids = list(qids)
    return {k: statistics.mean(per_query[q][k] for q in qids) for k in METRIC_KEYS}


def summarize_run(
    qrels: dict[str, dict[str, int]],
    rankings: dict[str, list[dict]],
    *,
    seed: int = 20261017,
    baseline_per_query: dict[str, dict[str, float]] | None = None,
    code_docids: set[str] | None = None,
) -> tuple[dict, dict]:
    """Return ``(summary, per_query)`` with KE's keys: metric means, ``ndcg_95ci``,
    ``ndcg_delta_vs_bm25_95ci`` (only if a baseline is given), and ``code_metrics`` / ``doc_metrics``
    (positives split by code-file vs document, as in KE)."""
    query_ids = list(qrels)
    per_query = evaluate_rankings(qrels, {q: rankings[q] for q in query_ids})
    summary: dict = mean_metrics(per_query, query_ids)
    ndcg = [per_query[q]["ndcg_at_10"] for q in query_ids]
    summary["ndcg_95ci"] = bootstrap(ndcg, seed)
    if baseline_per_query is not None:
        missing = set(query_ids) - set(baseline_per_query)
        if missing:
            raise ValueError(f"baseline lacks {len(missing)} queries")
        summary["ndcg_delta_vs_bm25_95ci"] = bootstrap(
            [per_query[q]["ndcg_at_10"] - baseline_per_query[q]["ndcg_at_10"] for q in query_ids],
            seed)
    summary["mean_returned_documents"] = statistics.mean(len(rankings[q]) for q in query_ids)

    if code_docids is None:
        code_docids = {d for rels in qrels.values() for d in rels if is_code_docid(d)}
    qrels_code = {q: r for q in query_ids
                  if (r := {d: g for d, g in qrels[q].items() if g > 0 and d in code_docids})}
    qrels_docs = {q: r for q in query_ids
                  if (r := {d: g for d, g in qrels[q].items() if g > 0 and d not in code_docids})}
    for name, sub in (("code_metrics", qrels_code), ("doc_metrics", qrels_docs)):
        if sub:
            ev = evaluate_rankings(sub, {q: rankings[q] for q in sub})
            summary[name] = {"queries": len(sub), **mean_metrics(ev, sub)}
    return summary, per_query
