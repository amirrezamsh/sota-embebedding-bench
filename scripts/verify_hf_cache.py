#!/usr/bin/env python
"""Read-only check: is every pinned model fully present in the HF cache?

For each pinned repo (models.yaml, plus systems.yaml when present) the script asks the Hub for the
exact file list / sizes / sha256 of the pinned commit and compares it with
``$HF_HOME/hub/models--ORG--NAME/snapshots/<commit>/``. HF only links a file into ``snapshots/`` after
it finished downloading; unfinished ones stay as ``blobs/*.incomplete``.

Per file: OK | MISSING | WRONG_SIZE | CORRUPT (only with --deep, which hashes LFS files).
Exit code 0 = everything complete, 1 = something is missing/partial. Nothing is modified or deleted.

    python scripts/verify_hf_cache.py [--hf-home DIR] [--deep] [--only SUBSTR]
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import os
import shutil
import sys
from pathlib import Path

GIB = 1024 ** 3


def fmt(n: int) -> str:
    return f"{n / GIB:7.2f} GiB" if n >= 1024 ** 2 * 100 else f"{n / 1024 ** 2:7.2f} MiB"


def fetch_expected(repo: str, revision: str, patterns: list[str] | None = None) -> dict[str, dict]:
    """{filename: {"size": int, "sha256": str | None}} for the pinned commit (Hub API, metadata only)."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    out = {}
    for s in info.siblings or []:
        if patterns and not any(fnmatch.fnmatch(s.rfilename, p) for p in patterns):
            continue
        out[s.rfilename] = {"size": s.size, "sha256": s.lfs.sha256 if s.lfs else None}
    return out


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_repo(hub: Path, repo: str, revision: str, expected: dict[str, dict], deep: bool = False) -> dict:
    """Classify every expected file. Returns a report dict (no printing)."""
    root = hub / ("models--" + repo.replace("/", "--"))
    snap = root / "snapshots" / revision
    files, need = {}, 0
    for name, meta in sorted(expected.items()):
        p = snap / name
        if not (p.exists() or p.is_symlink()):
            status, have = "MISSING", None
        elif not p.exists():                      # dangling symlink: blob gone
            status, have = "MISSING", None
        else:
            have = p.stat().st_size               # follows the symlink to the blob
            if meta["size"] is not None and have != meta["size"]:
                status = "WRONG_SIZE"
            elif deep and meta["sha256"] and sha256_of(p) != meta["sha256"]:
                status = "CORRUPT"
            else:
                status = "OK"
        if status != "OK":
            need += max((meta["size"] or 0) - (have or 0), 0) if status != "CORRUPT" else (meta["size"] or 0)
        files[name] = {"status": status, "have": have, "expected": meta["size"]}
    blobs = root / "blobs"
    partials = sorted((b.name, b.stat().st_size) for b in blobs.glob("*.incomplete")) if blobs.is_dir() else []
    bad = [n for n, f in files.items() if f["status"] != "OK"]
    if not root.exists():
        state = "NOT DOWNLOADED"
    elif bad:
        state = "INCOMPLETE"
    else:
        state = "COMPLETE"
    return {"repo": repo, "revision": revision, "state": state, "files": files, "bad": bad,
            "partials": partials, "bytes_needed": need, "total": sum(m["size"] or 0 for m in expected.values())}


def wanted_repos() -> list[tuple[str, str, list[str] | None]]:
    """(repo, revision, allow_patterns) for everything `embbench download` would fetch."""
    from embbench.config import load_models

    out: list[tuple[str, str, list[str] | None]] = [
        (r, v, None) for m in load_models().values() for r, v in m.pinned_repos()]
    try:                                           # systems exist only on the llamaindex branch
        from embbench.config import load_systems
        from embbench.hub import SYSTEM_MODEL_PATTERNS
        for s in load_systems().values():
            for attr in ("embedding", "reranker"):
                comp = getattr(s, attr, None)
                if comp:
                    out.append((comp["hf_id"], comp["revision"], list(SYSTEM_MODEL_PATTERNS)))
    except (ImportError, AttributeError, KeyError, FileNotFoundError):
        pass
    seen, uniq = set(), []
    for r, v, p in out:
        if (r, v) not in seen:
            seen.add((r, v))
            uniq.append((r, v, p))
    return uniq


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-home", default=os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    ap.add_argument("--deep", action="store_true", help="also verify sha256 of every LFS file (slow, reads all bytes)")
    ap.add_argument("--only", default="", help="only repos whose id contains this substring")
    a = ap.parse_args(argv)
    hf_home = Path(a.hf_home)
    hub = hf_home / "hub"
    print(f"HF cache: {hub}")
    usage_path = hf_home if hf_home.exists() else hf_home.parent
    du = shutil.disk_usage(usage_path)
    print(f"Disk    : {fmt(du.free)} free of {fmt(du.total)}\n")

    reports, need = [], 0
    for repo, rev, pats in wanted_repos():
        if a.only and a.only not in repo:
            continue
        try:
            exp = fetch_expected(repo, rev, pats)
        except Exception as e:                      # network / auth / bad revision
            print(f"[ERROR] {repo}@{rev[:12]}: cannot read Hub metadata: {type(e).__name__}: {e}\n")
            reports.append({"state": "ERROR"})
            continue
        r = check_repo(hub, repo, rev, exp, deep=a.deep)
        reports.append(r)
        need += r["bytes_needed"]
        n_ok = len(r["files"]) - len(r["bad"])
        print(f"[{r['state']}] {repo} @ {rev[:12]}  ({n_ok}/{len(r['files'])} files OK, {fmt(r['total'])} total)")
        for name in r["bad"]:
            f = r["files"][name]
            have = "-" if f["have"] is None else f"{f['have']:,}"
            print(f"    {f['status']:<10} {name}  have={have}  expected={f['expected']:,}")
        for name, size in r["partials"]:
            print(f"    partial    blobs/{name}  {fmt(size)} (resumes on next download)")
        print()

    bad = [r for r in reports if r["state"] != "COMPLETE"]
    print("-" * 70)
    if not bad:
        print("ALL COMPLETE.")
    else:
        print(f"{len(bad)} repo(s) not complete. Still to download: about {fmt(need)}  (free: {fmt(du.free)})")
        if need > du.free:
            print(f"NOT ENOUGH DISK: short by about {fmt(need - du.free)}. Free space first, then re-run `download`.")
        else:
            print("Re-run `download`: finished files are skipped, partial ones resume.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
