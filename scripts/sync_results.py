"""Pull new/changed result files from the GPU server via ``scp -O`` (pattern copied from KE's
remote-results/sync.py). Embedding caches (``.embcache``) are skipped: they are large and local to the server.

    python scripts/sync_results.py [--host H] [--remote-dir D] [--local-dir results] [--dry-run]
"""
from __future__ import annotations

import argparse
import re
import shlex
import subprocess
from pathlib import Path

DEFAULT_HOST = "chipnexus-eda-srv1"
# ASSUMPTION: the repo lives next to knowledge-explorer on the server. Override with --remote-dir.
DEFAULT_REMOTE_DIR = "/home/amousavi/sota-embedding-bench/results"
_ENTRY_RE = re.compile(r"^(\d+)\t(.+)$")
SKIP_TOP_LEVEL = {".embcache"}


def scan_remote(host: str, remote_dir: str) -> list[tuple[int, str]]:
    cmd = f"find {shlex.quote(remote_dir)} -type f -printf '%s\\t%P\\n'"
    proc = subprocess.run(["ssh", host, cmd], text=True, encoding="utf-8", errors="replace",
                          stdout=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"remote scan failed (exit {proc.returncode})")
    out = []
    for line in proc.stdout.splitlines():
        m = _ENTRY_RE.match(line.rstrip("\r"))
        if m and m.group(2).split("/")[0] not in SKIP_TOP_LEVEL:
            out.append((int(m.group(1)), m.group(2)))
    return sorted(out, key=lambda x: x[1])


def find_missing(remote: list[tuple[int, str]], local_dir: Path) -> tuple[list[str], int]:
    missing, skipped = [], 0
    for size, rel in remote:
        p = local_dir / Path(*rel.split("/"))
        if p.is_file() and p.stat().st_size == size:
            skipped += 1
        else:
            missing.append(rel)
    return missing, skipped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    ap.add_argument("--local-dir", default="results")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    local = Path(a.local_dir)
    remote_base = a.remote_dir.rstrip("/")
    entries = scan_remote(a.host, remote_base)
    missing, skipped = find_missing(entries, local)
    print(f"{len(entries)} remote file(s): {skipped} up to date, {len(missing)} to download")
    for rel in missing:
        if a.dry_run:
            print("[dry-run]", rel)
            continue
        dest = local / Path(*rel.split("/"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["scp", "-O", f"{a.host}:{remote_base}/{rel}", str(dest)])
        if r.returncode != 0:
            raise RuntimeError(f"scp failed for {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
