"""embbench CLI: verify-datasets | download | run | smoke | report."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path

from . import config as C
from .datasets import DatasetError, load_dataset


def _names(arg: str, available: dict) -> list[str]:
    if arg == "none":
        return []
    if arg == "all":
        return list(available)
    names = [a.strip() for a in arg.split(",") if a.strip()]
    unknown = [n for n in names if n not in available]
    if unknown:
        raise SystemExit(f"unknown name(s) {unknown}; available: {list(available)}")
    return names


def cmd_verify(args) -> int:
    root = Path(args.data) if args.data else C.data_root()
    bad = 0
    for name, d in C.load_datasets().items():
        try:
            ds = load_dataset(root / d.dir, name, d.split, expected_sha256=d.sha256)
        except (DatasetError, OSError) as e:
            print(f"FAIL {name}: {e}")
            bad += 1
            continue
        pos = sum(len(v) for v in ds.qrels.values())
        print(f"OK   {name}: {len(ds.docs)} docs, {len(ds.queries)} evaluated queries, {pos} qrels; "
              f"hashes match PLAN.md")
    print("ALL DATASETS VERIFIED" if not bad else f"{bad} DATASET(S) FAILED. Aborting.")
    return 1 if bad else 0


def cmd_download(args) -> int:
    from . import hub
    models, systems = C.load_models(), C.load_systems()
    paths: dict = {}
    mnames = _names(args.models, models)
    if mnames:
        paths.update(hub.download_all([models[n] for n in mnames]))
    snames = _names(args.systems, systems)
    if snames:
        paths.update(hub.download_systems([systems[n] for n in snames]))
    print(json.dumps(paths, indent=1))
    return 0


def _system_components(scfg, device):
    """Real LlamaIndex components from the pinned local snapshots (offline)."""
    from . import hub
    from .systems import llamaindex_system as L

    paths = hub.system_model_paths(scfg, offline=True)
    embed = L.load_embed_model(scfg, paths["embedding"], device)
    reranker = L.load_reranker(scfg, paths["reranker"], device) if scfg.reranker else None
    return embed, reranker, L.make_token_counter(paths["embedding"])


def cmd_run_system(args) -> int:
    from . import report, system_runner as SR

    systems, datasets = C.load_systems(), C.load_datasets()
    snames, dnames = _names(args.system, systems), _names(args.dataset, datasets)
    qset = None
    if args.query_set:
        from .query_sets import load_query_sets
        qsets = load_query_sets()
        if args.query_set not in qsets:
            raise SystemExit(f"unknown query set {args.query_set!r}; available: {list(qsets)}")
        qset = qsets[args.query_set]
        if dnames != [qset.dataset]:
            raise SystemExit(f"--query-set {qset.name} belongs to dataset {qset.dataset!r}; use --dataset {qset.dataset}")
    rc = 0
    for sname in snames:
        scfg = systems[sname]
        for dname in dnames:
            dcfg = datasets[dname]
            variant = f"primary__{qset.name}" if qset else "primary"     # never overwrites the full / subset run
            rid = report.run_id_for(sname, dname, variant, smoke=bool(args.smoke))
            out_dir = C.results_root() / rid
            if (out_dir / f"{rid}.json").exists() and not args.force:
                print(f"[cli] skip {rid} (exists; use --force)")
                continue
            baseline = None
            if args.ke_results and dcfg.ke_reference:
                ref = dcfg.ke_reference["run"]
                cand = Path(args.ke_results) / ref / f"{ref}.json"
                baseline = cand if cand.exists() else None
            opts = SR.SystemRunOptions(
                system=sname, dataset=dname, data_root=C.data_root(), results_root=C.results_root(),
                device=args.device, allow_cpu=args.allow_cpu, query_limit=args.smoke or None,
                queries=args.queries, query_set=args.query_set, baseline_result=baseline)
            try:
                result = SR.run_system_experiment(opts, scfg, dcfg, component_factory=_system_components)
            except Exception as e:     # keep going with the rest of the matrix, report at the end
                print(f"[cli] FAILED {rid}: {e!r}", file=sys.stderr, flush=True)
                traceback.print_exc()          # always show where: `PermissionError(13)` alone is undiagnosable
                if args.fail_fast:
                    raise
                rc = 1
                continue
            print(f"[cli] wrote {report.write_outputs(C.results_root(), rid, result)}", flush=True)
    return rc


def _factory(args):
    from .hub import local_model_path
    from .models import load_encoder

    def make(cfg):
        path = local_model_path(cfg, offline=True)
        kw = {"attn_impl": args.attn} if cfg.kind == "dense" else {}
        return load_encoder(cfg, path, device=args.device, **kw)
    return make


def cmd_run(args) -> int:
    from . import report, runner

    models, datasets = C.load_models(), C.load_datasets()
    mnames, dnames = _names(args.model, models), _names(args.dataset, datasets)
    if len(mnames) > 1:        # one process per model => VRAM is fully released between models
        rc = 0
        for m in mnames:
            cmd = [sys.executable, "-m", "embbench.cli"] + [a for a in sys.argv[1:]]
            cmd[cmd.index("--model") + 1] = m
            print(f"[cli] === {m} ===", flush=True)
            rc |= subprocess.call(cmd)
        return rc

    mcfg = models[mnames[0]]
    rc = 0
    for dname in dnames:
        dcfg = datasets[dname]
        variants = [args.variant]
        if args.variant == "ablations":
            variants = runner.ablations_for(mcfg, dcfg)
        for variant in variants:
            rid = report.run_id_for(mcfg.name, dname, variant, smoke=bool(args.smoke))
            out_dir = C.results_root() / rid
            if (out_dir / f"{rid}.json").exists() and not args.force:
                print(f"[cli] skip {rid} (exists; use --force)")
                continue
            baseline = None
            if args.ke_results and dcfg.ke_reference:
                ref = dcfg.ke_reference["run"]
                cand = Path(args.ke_results) / ref / f"{ref}.json"
                baseline = cand if cand.exists() else None
            opts = runner.RunOptions(
                model=mcfg.name, dataset=dname, variant=variant, data_root=C.data_root(),
                results_root=C.results_root(), cache_root=C.cache_root(), device=args.device,
                do_eval=not args.timing_only, do_timing=args.timing or args.timing_only,
                allow_cpu=args.allow_cpu, token_budget=args.token_budget,
                query_limit=args.smoke or None, baseline_result=baseline, attn_impl=args.attn)
            try:
                result = runner.run_experiment(opts, mcfg, dcfg, encoder_factory=_factory(args))
            except Exception as e:     # keep going with the rest of the matrix, report at the end
                print(f"[cli] FAILED {rid}: {e!r}", file=sys.stderr, flush=True)
                if args.fail_fast:
                    raise
                rc = 1
                continue
            if args.timing_only:
                result.setdefault("summary", {})
            path = report.write_outputs(C.results_root(), rid, result) if "summary" in result and \
                result["summary"] else _write_timing_only(rid, result)
            print(f"[cli] wrote {path}", flush=True)
    return rc


def _write_timing_only(rid, result) -> Path:
    from . import report
    out = Path(C.results_root()) / rid
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{rid}.json").write_text(json.dumps(result, indent=1, default=str), "utf-8")
    (out / f"{rid}.protocol.json").write_text(
        json.dumps({"protocol": result["protocol"], "created_at": result["completed_at"]},
                   indent=1, default=str), "utf-8")
    return out


def cmd_smoke(args) -> int:
    from . import smoke, timing as T
    from .hub import local_model_path
    from .models import load_encoder

    mcfg = C.load_models()[args.model]
    if not args.allow_cpu:
        T.preflight_vram(mcfg.weights_gib)
    path = local_model_path(mcfg, offline=True)
    kw = {"attn_impl": args.attn} if mcfg.kind == "dense" else {}
    enc = load_encoder(mcfg, path, device=args.device, **kw)
    results = [{"name": "environment", "ok": True, **enc.environment()}]
    results += smoke.run_generic(enc, mcfg)
    if mcfg.kind == "sparse":
        results += [smoke.check_splade_bidirectional(enc), smoke.check_splade_readme(enc),
                    smoke.check_splade_vs_reference(enc)]
    elif not args.skip_raw:       # frees the encoder, so it must come last
        results.append(smoke.check_dense_raw_equivalence(mcfg, path, enc, device=args.device))
    out = C.results_root() / f"smoke__{mcfg.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, default=str), "utf-8")
    for r in results:
        print(("PASS " if r["ok"] else "FAIL ") + r["name"], {k: v for k, v in r.items()
              if k not in ("name", "ok") and not isinstance(v, (dict, list))})
    return 0 if all(r["ok"] for r in results) else 1


def cmd_report(args) -> int:
    from .compare import build_comparison
    md = build_comparison(C.results_root(), C.load_datasets(),
                          Path(args.ke_results) if args.ke_results else None)
    out = C.results_root() / "comparison.md"
    out.write_text(md, "utf-8")
    print(f"wrote {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="embbench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("verify-datasets", help="check dataset files against the PLAN.md hashes")
    p.add_argument("--data", help="data root (default $EMBBENCH_DATA or /data)")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("download", help="fetch pinned model revisions into the HF cache (online)")
    p.add_argument("--models", default="all", help="name, comma list, all, or none")
    p.add_argument("--systems", default="none", help="framework systems' helper models + tokenizer "
                   "vocab: name, comma list, all, or none")
    p.set_defaults(fn=cmd_download)

    def common(p):
        p.add_argument("--device", default="cuda")
        p.add_argument("--attn", default="auto", help="auto|flash_attention_2|sdpa (dense models)")
        p.add_argument("--allow-cpu", action="store_true", help="skip the GPU pre-flight (smoke only)")

    p = sub.add_parser("run", help="encode, score and (optionally) time one or more experiments")
    p.add_argument("--model", required=True, help="name, comma list, or all")
    p.add_argument("--dataset", required=True, help="name, comma list, or all")
    p.add_argument("--variant", default="primary",
                   help="primary | an ablation name | ablations (all exploratory variants)")
    p.add_argument("--timing", action="store_true", help="also run the timing protocol")
    p.add_argument("--timing-only", action="store_true", help="timing protocol without metrics")
    p.add_argument("--smoke", type=int, default=0, help="limit to N queries (flagged, not a result)")
    p.add_argument("--token-budget", type=int)
    p.add_argument("--force", action="store_true", help="re-run even if the result exists")
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument("--ke-results", help="KE remote-results/results dir, for delta-vs-BM25")
    common(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("run-system", help="run a framework system (LlamaIndex) on a dataset")
    p.add_argument("--system", required=True, help="name, comma list, or all (see configs/systems.yaml)")
    p.add_argument("--dataset", required=True, help="name, comma list, or all")
    p.add_argument("--device", default="cuda", help="cuda or cpu (the helper models are small; cpu works)")
    p.add_argument("--allow-cpu", action="store_true", help="skip the GPU pre-flight")
    p.add_argument("--smoke", type=int, default=0, help="limit to N queries (flagged, not a result)")
    p.add_argument("--query-set", help="evaluate only the ids of a named set in configs/query_sets.yaml "
                                       "(e.g. ke-6647); written to <system>__<dataset>__primary__<set>")
    p.add_argument("--queries", default="auto", choices=["auto", "full", "subsets"],
                   help="auto: full set unless >2000 queries (then the seeded subsets)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument("--ke-results", help="KE remote-results/results dir, for delta-vs-BM25")
    p.set_defaults(fn=cmd_run_system)

    p = sub.add_parser("smoke", help="GPU sanity checks (PLAN.md step 8); run before the full matrix")
    p.add_argument("--model", required=True)
    p.add_argument("--skip-raw", action="store_true", help="skip the (slow) raw-transformers path")
    common(p)
    p.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("report", help="build results/comparison.md from all runs")
    p.add_argument("--ke-results")
    p.set_defaults(fn=cmd_report)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
