"""verify_hf_cache.py against a fake HF cache layout (no network, no models)."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_hf_cache.py"
spec = importlib.util.spec_from_file_location("verify_hf_cache", SCRIPT)
vh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vh)

REV = "a" * 40


def _put(hub: Path, repo: str, name: str, data: bytes) -> None:
    """Mimic HF layout: blob named by sha256, snapshot entry is a link to it."""
    root = hub / ("models--" + repo.replace("/", "--"))
    blob = root / "blobs" / hashlib.sha256(data).hexdigest()
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(data)
    link = root / "snapshots" / REV / name
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(blob, link)
    except (OSError, NotImplementedError):      # Windows without symlink privilege: a copy checks the same things
        link.write_bytes(data)


def _meta(data: bytes, lfs: bool = True) -> dict:
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest() if lfs else None}


def test_complete(tmp_path):
    _put(tmp_path, "o/m", "w.safetensors", b"weights")
    _put(tmp_path, "o/m", "config.json", b"{}")
    r = vh.check_repo(tmp_path, "o/m", REV, {"w.safetensors": _meta(b"weights"), "config.json": _meta(b"{}", False)})
    assert r["state"] == "COMPLETE" and r["bad"] == [] and r["bytes_needed"] == 0


def test_missing_file_and_incomplete_blob(tmp_path):
    _put(tmp_path, "o/m", "config.json", b"{}")
    (tmp_path / "models--o--m" / "blobs" / "deadbeef.incomplete").write_bytes(b"x" * 10)
    r = vh.check_repo(tmp_path, "o/m", REV, {"config.json": _meta(b"{}", False), "w.safetensors": {"size": 100, "sha256": "x"}})
    assert r["state"] == "INCOMPLETE"
    assert r["files"]["w.safetensors"]["status"] == "MISSING"
    assert r["bad"] == ["w.safetensors"]
    assert r["partials"] == [("deadbeef.incomplete", 10)]
    assert r["bytes_needed"] == 100


def test_wrong_size_is_flagged(tmp_path):
    _put(tmp_path, "o/m", "w.bin", b"abc")                       # truncated copy of a 10-byte file
    r = vh.check_repo(tmp_path, "o/m", REV, {"w.bin": {"size": 10, "sha256": None}})
    assert r["files"]["w.bin"] == {"status": "WRONG_SIZE", "have": 3, "expected": 10}
    assert r["bytes_needed"] == 7


def test_deep_detects_same_size_corruption(tmp_path):
    _put(tmp_path, "o/m", "w.bin", b"abcd")
    good = {"size": 4, "sha256": hashlib.sha256(b"wxyz").hexdigest()}   # same size, different content
    assert vh.check_repo(tmp_path, "o/m", REV, {"w.bin": good})["state"] == "COMPLETE"      # size-only passes
    deep = vh.check_repo(tmp_path, "o/m", REV, {"w.bin": good}, deep=True)
    assert deep["files"]["w.bin"]["status"] == "CORRUPT" and deep["state"] == "INCOMPLETE"


def test_not_downloaded(tmp_path):
    r = vh.check_repo(tmp_path, "o/never", REV, {"a.json": {"size": 5, "sha256": None}})
    assert r["state"] == "NOT DOWNLOADED" and r["bytes_needed"] == 5


def test_dangling_symlink_counts_as_missing(tmp_path):
    _put(tmp_path, "o/m", "w.bin", b"abc")
    if not (tmp_path / "models--o--m" / "snapshots" / REV / "w.bin").is_symlink():
        pytest.skip("symlinks not available")
    for b in (tmp_path / "models--o--m" / "blobs").iterdir():
        b.unlink()
    r = vh.check_repo(tmp_path, "o/m", REV, {"w.bin": {"size": 3, "sha256": None}})
    assert r["files"]["w.bin"]["status"] == "MISSING"


def test_main_exit_codes_and_disk_warning(tmp_path, monkeypatch, capsys):
    _put(tmp_path / "hub", "o/ok", "c.json", b"{}")
    monkeypatch.setattr(vh, "wanted_repos", lambda: [("o/ok", REV, None), ("o/bad", REV, None)])
    exp = {"o/ok": {"c.json": _meta(b"{}", False)}, "o/bad": {"w.bin": {"size": 10 ** 18, "sha256": None}}}
    monkeypatch.setattr(vh, "fetch_expected", lambda repo, rev, pats=None: exp[repo])
    code = vh.main(["--hf-home", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 1
    assert "[COMPLETE] o/ok" in out and "[NOT DOWNLOADED] o/bad" in out and "NOT ENOUGH DISK" in out

    monkeypatch.setattr(vh, "wanted_repos", lambda: [("o/ok", REV, None)])
    assert vh.main(["--hf-home", str(tmp_path)]) == 0
    assert "ALL COMPLETE" in capsys.readouterr().out


def test_only_filter_and_api_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(vh, "wanted_repos", lambda: [("o/a", REV, None), ("o/b", REV, None)])

    def boom(repo, rev, pats=None):
        raise ConnectionError("offline")
    monkeypatch.setattr(vh, "fetch_expected", boom)
    assert vh.main(["--hf-home", str(tmp_path), "--only", "o/a"]) == 1
    out = capsys.readouterr().out
    assert "cannot read Hub metadata" in out and "o/b" not in out
