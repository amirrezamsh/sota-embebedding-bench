"""Combined comparison tables (quality + timing) across all runs in a results dir, with KE's
published numbers as reference rows. Exploratory ablations are kept in a separate section."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import DatasetConfig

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
            rows = []
            for r in prim:
                key = r["protocol"]["model"]["name"] + suffix
                if key in r["summary"]:
                    rows.append(_row(f"{r['protocol']['model']['name']} ({scope_label})", r["summary"][key]))
            ke = dcfg.ke_reference
            if ke and ("" if ke["scope"] == "full" else ke["scope"]) == suffix and ke_results_dir:
                kp = Path(ke_results_dir) / ke["run"] / f"{ke['run']}.json"
                if kp.exists():
                    ks = json.loads(kp.read_text("utf-8"))["summary"]
                    for v in KE_VARIANT_ORDER:
                        if v in ks:
                            rows.append(_row(f"KE {v} ({scope_label})", ks[v]))
            out += rows
        out.append("")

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
        for r in abl:
            name = next(iter(r["summary"]))
            out.append(_row(f"{name} on {r['protocol']['dataset']}", r["summary"][name]))
        out.append("")
    return "\n".join(out)
