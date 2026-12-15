"""Pull new/changed result files from the GPU server. Embedding caches (``.embcache``) are skipped: they are
large and local to the server.

Uses at most TWO ssh connections however many files there are: one to list the remote files, one that streams
all missing files as a single ``tar``. (One ``scp`` per file meant one SSO login per file through NetBird.)
Exits non-zero if anything that was asked for did not arrive.

    python scripts/sync_results.py [--host H] [--remote-dir D] [--local-dir results] [--dry-run]
"""
from __future__ import annotations

import argparse
import re
import shlex
import shutil
import subprocess
import tarfile
import threading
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


def extract_stream(stream, expected: dict[str, int], local_dir: Path, got: list[str] | None = None) -> list[str]:
    """Write the regular files of a tar *stream* into ``local_dir``; return the relative names written
    (also appended to ``got`` as they complete, so progress survives an interrupted stream).

    Only names listed in ``expected`` are accepted (so a hostile or odd archive cannot write elsewhere), and each
    file is written to ``<name>.part`` and renamed, so an interrupted transfer never leaves a truncated result.
    """
    got = [] if got is None else got
    with tarfile.open(fileobj=stream, mode="r|") as tf:
        for m in tf:
            rel = m.name[2:] if m.name.startswith("./") else m.name
            if not m.isfile() or rel not in expected:
                continue
            dest = local_dir / Path(*rel.split("/"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            with tf.extractfile(m) as src, open(part, "wb") as out:
                shutil.copyfileobj(src, out)
            if m.size != expected[rel]:
                print(f"note: {rel} changed on the server since the listing ({expected[rel]} -> {m.size} bytes)")
            part.replace(dest)
            got.append(rel)
    return got


def download(host: str, remote_base: str, rels: list[str], expected: dict[str, int], local_dir: Path) -> list[str]:
    """Fetch ``rels`` with ONE ssh connection (``tar`` on the server, names sent on stdin)."""
    cmd = f"tar -C {shlex.quote(remote_base)} -cf - -T -"
    proc = subprocess.Popen(["ssh", host, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def feed() -> None:
        try:
            proc.stdin.write(("\n".join(rels) + "\n").encode("utf-8"))
            proc.stdin.close()
        except OSError:
            pass
    threading.Thread(target=feed, daemon=True).start()
    got: list[str] = []
    try:
        extract_stream(proc.stdout, expected, local_dir, got)
    except (tarfile.TarError, EOFError, OSError) as e:
        proc.kill()
        print(f"transfer interrupted: {type(e).__name__}: {e}")
    rc = proc.wait()
    if rc != 0:
        print(f"ssh/tar exited with code {rc}")
    return got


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
    if a.dry_run:
        for rel in missing:
            print("[dry-run]", rel)
        return 0
    if not missing:
        return 0
    sizes = {rel: size for size, rel in entries}
    got = download(a.host, remote_base, missing, sizes, local)
    lost = [r for r in missing if r not in got]
    print(f"downloaded {len(got)}/{len(missing)} file(s) into {local}")
    if lost:
        print("NOT downloaded (run again):", *lost, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
