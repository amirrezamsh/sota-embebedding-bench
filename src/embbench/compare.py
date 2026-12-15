"""Combined comparison tables (quality + timing) across all runs in a results dir, with KE's
published numbers as reference rows. Exploratory ablations are kept in a separate section.
Quality rows are sorted by nDCG@10, best first, within each query set (full / subsets)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import query_sets as query_sets_mod
from .config import DatasetConfig
from .metrics import METRIC_KEYS, bootstrap

KE_VARIANT_ORDER = ["bm25", "sql_only", "nimble_k20_ranking", "nimble_k50_ranking"]


def _load_runs(results_root: Path) -> list[dict[str, Any]]:
    runs = []
    for p in sorted(Path(results_root).glob("*/*.json")):
        if p.name.endswith(".protocol.json") or "__smoke" in p.parent.name:
            continue
        try:
            r = json.loads(p.read_text("utf-8"))
        except json.JSONDecodeError:
            continue
        if "protocol" in r and "summary" in r and "model" in r["protocol"]:
            runs.append(r)
    return runs


def _row(label: str, s: dict, extra: str = "") -> str:
    return (f"| {label} | {s['ndcg_at_10']:.3f} | {s['recall_at_10']:.3f} | "
            f"{s['recall_at_100']:.3f} | {s['mrr_at_10']:.3f} |{extra}")


def _ranked(entries: list[tuple[str, dict]]) -> list[str]:
    """Table rows sorted by nDCG@10, best first (ties: label order, so output is deterministic)."""
    return [_row(label, s) for label, s in sorted(entries, key=lambda e: (-e[1]["ndcg_at_10"], e[0]))]


def _rows_for_query_set(runs: list[dict[str, Any]], qs, ids: list[str]) -> list[dict[str, Any]]:
    """One row per system evaluated on ``qs`` plus KE's reference rows.

    A run that was executed on the set carries a ``<name>@<key>`` summary row. A run over a larger query set that
    contains every id (the full CSN runs of SweRank / SPLADE) is *rescored* from its stored per-query metrics: the
    same numbers a run on just these queries would give, because per-query scores do not depend on the other queries.
    """
    idset = set(ids)
    rows: list[dict[str, Any]] = []
    for r in runs:
        name = r["protocol"]["model"]["name"]
        key = f"{name}@{qs.key}"
        if key in r["summary"]:
            s = r["summary"][key]
            rows.append({"label": name, "how": "run on this set", "n": len(ids), "s": s,
                         "ci": s.get("ndcg_95ci")})
            continue
        pq = r.get("per_query", {}).get(name)
        if pq and idset <= set(pq):
            means = {k: sum(pq[q][k] for q in ids) / len(ids) for k in METRIC_KEYS}
            rows.append({"label": name, "how": f"rescored from its full run ({len(pq)} queries)", "n": len(ids),
                         "s": means, "ci": bootstrap([pq[q]["ndcg_at_10"] for q in ids])})
    for ref in qs.ke_reference:
        rows.append({"label": ref["label"], "how": "KE summary doc (no per-query file)", "n": qs.n_queries, "s": ref,
                     "ci": None})
    return sorted(rows, key=lambda x: (-x["s"]["ndcg_at_10"], x["label"]))


def _query_set_sections(runs: list[dict[str, Any]], datasets: dict[str, DatasetConfig]) -> list[str]:
    try:
        sets = query_sets_mod.load_query_sets()
    except FileNotFoundError:
        return []
    out: list[str] = []
    for qs in sets.values():
        dcfg = datasets.get(qs.dataset)
        prim = [r for r in runs if dcfg and r["protocol"]["dataset"] == Path(dcfg.dir).name
                and r["protocol"]["run_kind"] == "primary"]
        try:
            ids = query_sets_mod.load_query_ids(qs)
        except (FileNotFoundError, ValueError):
            continue
        rows = _rows_for_query_set(prim, qs, ids)
        if not any(x["how"] != "KE summary doc (no per-query file)" for x in rows):
            continue
        out += [f"## {qs.dataset} on KE's {qs.n_queries}-query set (`{qs.name}`)", "",
                f"The {qs.n_queries:,} queries KE completed in `{qs.source.get('ke_run', '?')}` (an interrupted run over "
                "a shuffled query list: effectively a random sample, not the seeded 100/500 subsets above). Systems "
                "that ran the whole split are rescored on exactly these ids from their stored per-query scores. KE's "
                "numbers are copied from its summary document.", "",
                "| System | nDCG@10 [95% CI] | Recall@10 | Recall@100 | MRR@10 | Source |",
                "|---|---:|---:|---:|---:|---|"]
        for x in rows:
            s, ci = x["s"], x["ci"]
            ndcg = f"{s['ndcg_at_10']:.3f}" + (f" [{ci['low']:.3f}, {ci['high']:.3f}]" if ci else "")
            out.append(f"| {x['label']} | {ndcg} | {s['recall_at_10']:.3f} | {s['recall_at_100']:.3f} | "
                       f"{s['mrr_at_10']:.3f} | {x['how']} |")
        out.append("")
    return out


def build_comparison(results_root: Path, datasets: dict[str, DatasetConfig],
                     ke_results_dir: Path | None = None) -> str:
    runs = _load_runs(results_root)
    out = ["# Embedding retrievers vs Knowledge Explorer", "",
           "Same corpus bytes, query ids, qrels and metric code (see each run's protocol file). "
           "KE columns that have no embedding analogue (candidate recall, LLM calls) are omitted. "
           "One-time corpus encoding cost and per-query latency are reported separately in the "
           "timing table.", ""]
    for dname, dcfg in datasets.items():
        prim = [r for r in runs if r["protocol"]["dataset"] == Path(dcfg.dir).name
                and r["protocol"]["run_kind"] == "primary"]
        if not prim:
            continue
        out += [f"## {dname}", "", "| System | nDCG@10 | Recall@10 | Recall@100 | MRR@10 |", "|---|---:|---:|---:|---:|"]
        scopes = [("", "full set")] + [(f"@{s['limit']}q", f"{s['limit']}-query subset") for s in dcfg.subsets]
        for suffix, scope_label in scopes:
            rows = []        # (label, summary); sorted within this query set, never across query sets
            for r in prim:
                key = r["protocol"]["model"]["name"] + suffix
                if key in r["summary"]:
                    rows.append((f"{r['protocol']['model']['name']} ({scope_label})", r["summary"][key]))
            ke = dcfg.ke_reference
            if ke and ("" if ke["scope"] == "full" else ke["scope"]) == suffix and ke_results_dir:
                kp = Path(ke_results_dir) / ke["run"] / f"{ke['run']}.json"
                if kp.exists():
                    ks = json.loads(kp.read_text("utf-8"))["summary"]
                    for v in KE_VARIANT_ORDER:
                        if v in ks:
                            rows.append((f"KE {v} ({scope_label})", ks[v]))
            out += _ranked(rows)
        out.append("")

    out += _query_set_sections(runs, datasets)

    timed = [r for r in runs if "timing" in r and r["protocol"]["run_kind"] == "primary"]
    if timed:
        out += ["## Timing (server GPU only; do not mix hardware)", "",
                "| Model | Dataset | GPU | Corpus encode | Units/s | Query enc p50 (bs=1) | Search p50 | "
                "End-to-end p50 / p95 | Index |", "|---|---|---|---:|---:|---:|---:|---:|---|"]
        for r in timed:
            t, m, idx = r["timing"], r["protocol"]["model"]["name"], r["timing"]["index"]
            size = (f"{idx['bytes_fp32'] / 2**20:.0f} MiB dense" if idx["kind"] == "dense"
                    else f"{idx['bytes_csr'] / 2**20:.0f} MiB sparse, nnz {idx['nnz']}")
            out.append(f"| {m} | {r['protocol']['dataset']} | {t.get('gpu')} | {t['corpus']['seconds']:.0f} s | "
                       f"{t['corpus']['units_per_s']:.1f} | {t['query_encode_bs1']['p50_ms']:.0f} ms | "
                       f"{t['search']['p50_ms']:.1f} ms | {t['end_to_end']['p50_ms']:.0f} / "
                       f"{t['end_to_end']['p95_ms']:.0f} ms | {size} |")
        out.append("")

    abl = [r for r in runs if r["protocol"]["run_kind"] != "primary"]
    if abl:
        out += ["## Exploratory ablations (NOT part of the frozen protocol)", "",
                "| Run | nDCG@10 | Recall@10 | Recall@100 | MRR@10 |", "|---|---:|---:|---:|---:|"]
        out += _ranked([(f"{(n := next(iter(r['summary'])))} on {r['protocol']['dataset']}", r["summary"][n])
                        for r in abl])
        out.append("")
    return "\n".join(out)
