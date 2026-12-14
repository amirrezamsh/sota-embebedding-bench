"""Result writers. Layout matches KE: ``<results>/<run-id>/<run-id>.{json,md,protocol.json}``.

JSON top-level keys follow KE's schema (protocol, queries_completed, summary, per_query, qrels,
load_and_index_ms_this_invocation, sessions, completed_at) plus ``timing`` / ``sparse_stats``.
``protocol.file_sha256`` is emitted identically to KE so its dashboard can identify the dataset.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def run_id_for(model: str, dataset: str, variant: str, *, smoke: bool = False) -> str:
    rid = f"{model}__{dataset}__{variant}"
    return rid + "__smoke" if smoke else rid


def _fmt(x: Any, spec: str = ".3f") -> str:
    return "—" if x is None else format(x, spec)


def _gib(b: int | None) -> str:
    return "—" if b is None else f"{b / 2**30:.2f} GiB"


def _ms(d: dict | None, key: str) -> str:
    return "—" if not d or key not in d else f"{d[key]:.1f}"


def report_markdown(run_id: str, result: dict[str, Any]) -> str:
    p = result["protocol"]
    m = p["model"]
    kind = "PRIMARY (frozen protocol)" if p["run_kind"] == "primary" else \
        f"EXPLORATORY ABLATION: `{p['variant']}` (not part of the frozen protocol)"
    lines = [f"# {run_id}", "", f"**{kind}**", "",
             f"- Model: `{m['hf_id']}` @ `{m['revision'][:12]}` ({m['dtype']}, {m['kind']}, "
             f"license {m['license']})",
             f"- Dataset: `{p['dataset']}` split `{p['split']}`: {p['queries']}/{p['split_queries']} "
             f"queries, {p['documents']} documents, {p['passages']} retrieval units "
             f"({p['units']['mode']})",
             f"- Aggregation: {p['aggregation']}; ranking depth: {p['ranking_depth']}; "
             f"ties: {p['tie_break']}",
             f"- Query template: `{p['query_template']!r}`",
             f"- Attention: `{p['encoder_env'].get('attn_implementation')}`; "
             f"max_length {m['max_length']}"
             + (f"; token budget {p['token_budget']}" if p.get("token_budget") else ""),
             f"- Truncated inputs: corpus {p['corpus_encode'].get('truncated')}, "
             f"queries {p['queries_truncated']}"]
    sysd = p.get("system")
    if sysd:
        r = sysd.get("reranker")
        lines += [f"- System: {sysd['description']}",
                  f"- Chunker: `{sysd['chunker']}`",
                  f"- Retriever: `{sysd['retriever']}`",
                  f"- Reranker: " + (f"`{r['hf_id']}` @ `{r['revision'][:12]}` (top {r['top_n_in']} chunks)"
                                     if r else "none"),
                  f"- Code splitting: {p['units'].get('code_split_ok')} files parsed, "
                  f"{p['units'].get('code_split_fallback')} fell back to the text splitter"]
    if p.get("query_scope") not in (None, "full") and not p.get("query_limit_smoke"):
        lines.append(f"- Query scope: **{p['query_scope']}** ({p['queries']} of {p['split_queries']} queries; "
                     f"the full set is infeasible for this system, see summary rows with an `@Nq` suffix)")
    if p.get("query_limit_smoke"):
        lines.append(f"- **SMOKE RUN limited to {p['query_limit_smoke']} queries: not a result**")
    lines.append("")
    if "summary" in result:
        lines += ["## Quality", "",
                  "| Variant | nDCG@10 [95% CI] | Recall@10 | Recall@100 | P@10 | MRR@10 | Δ vs BM25 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, s in result["summary"].items():
            ci = s["ndcg_95ci"]
            d = s.get("ndcg_delta_vs_bm25_95ci")
            delta = "—" if not d else f"{d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"
            lines.append(f"| {name} | {s['ndcg_at_10']:.3f} [{ci['low']:.3f}, {ci['high']:.3f}] | "
                         f"{s['recall_at_10']:.3f} | {s['recall_at_100']:.3f} | "
                         f"{s['precision_at_10']:.3f} | {s['mrr_at_10']:.3f} | {delta} |")
        split_rows = [(n, s) for n, s in result["summary"].items() if "code_metrics" in s
                      or "doc_metrics" in s]
        if split_rows:
            lines += ["", "## Code vs. document positives", "",
                      "| Variant | Code q | Code nDCG@10 / Rec@10 / MRR@10 | Doc q | "
                      "Doc nDCG@10 / Rec@10 / MRR@10 |", "|---|---:|---|---:|---|"]
            for n, s in split_rows:
                def cell(k):
                    v = s.get(k)
                    return ("0", "—") if not v else (str(v["queries"]),
                        f"{v['ndcg_at_10']:.3f} / {v['recall_at_10']:.3f} / {v['mrr_at_10']:.3f}")
                (cq, cm), (dq, dm) = cell("code_metrics"), cell("doc_metrics")
                lines.append(f"| {n} | {cq} | {cm} | {dq} | {dm} |")
        lines.append("")
    t = result.get("timing")
    if t:
        c, idx = t["corpus"], t["index"]
        lines += ["## Timing", "", f"GPU: {t.get('gpu')}. {t['note']}", "",
                  "| Measure | Value |", "|---|---:|",
                  f"| Model load | {t['model_load_s']:.1f} s, VRAM after load {_gib(t['vram_after_load_bytes'])} |",
                  f"| Corpus encoding | {c['seconds']:.1f} s for {c['n_units']} units / {c['tokens']} tokens "
                  f"({_fmt(c['units_per_s'], '.1f')} units/s, {_fmt(c['tokens_per_s'], '.0f')} tok/s), "
                  f"peak VRAM {_gib(c['peak_vram_bytes'])}, 1 timed pass |",
                  f"| Query encode (bs=1) | p50 {_ms(t['query_encode_bs1'], 'p50_ms')} ms / "
                  f"p95 {_ms(t['query_encode_bs1'], 'p95_ms')} ms (n={t['query_encode_bs1'].get('n')}) |",
                  f"| Query encode throughput | {_fmt(t['query_encode_throughput']['queries_per_s'], '.1f')} queries/s |",
                  f"| Search | p50 {_ms(t['search'], 'p50_ms')} ms / p95 {_ms(t['search'], 'p95_ms')} ms |",
                  f"| End-to-end per query | p50 {_ms(t['end_to_end'], 'p50_ms')} ms / "
                  f"p95 {_ms(t['end_to_end'], 'p95_ms')} ms |"]
        if idx["kind"] == "dense":
            lines.append(f"| Index | {idx['n_units']} x {idx['dim']} dense, {idx['bytes_fp32'] / 2**20:.1f} MiB fp32 |")
        else:
            lines.append(f"| Index | {idx['n_units']} units, nnz {idx['nnz']} "
                         f"(mean {idx['mean_nnz_per_unit']:.0f}/unit), {idx['bytes_csr'] / 2**20:.1f} MiB CSR |")
        lines.append("")
    if "sparse_stats" in result:
        s = result["sparse_stats"]
        lines += ["## Sparse representation", "",
                  f"- Documents/chunks: mean {s['docs']['mean_active_dims']:.0f} active dims "
                  f"(p95 {s['docs']['p95']:.0f}, max {s['docs']['max']})",
                  f"- Queries: mean {s['queries']['mean_active_dims']:.0f} active dims "
                  f"(p95 {s['queries']['p95']:.0f}, max {s['queries']['max']})", ""]
    lines += ["## Notes", "", f"- {p['contamination_note']}", ""]
    return "\n".join(lines)


def write_outputs(results_root: Path, run_id: str, result: dict[str, Any]) -> Path:
    out = Path(results_root) / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run_id}.json").write_text(json.dumps(result, indent=1, default=str), "utf-8")
    (out / f"{run_id}.protocol.json").write_text(
        json.dumps({"protocol": result["protocol"], "created_at": result["completed_at"]},
                   indent=1, default=str), "utf-8")
    (out / f"{run_id}.md").write_text(report_markdown(run_id, result), "utf-8")
    return out
