import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("sync_results", Path(__file__).parents[1] / "scripts" / "sync_results.py")
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)


def test_find_missing(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f.json").write_text("12345")
    (tmp_path / "a" / "g.md").write_text("xx")
    missing, skipped = sync.find_missing([(5, "a/f.json"), (9, "a/g.md"), (1, "b/h.json")], tmp_path)
    assert skipped == 1 and missing == ["a/g.md", "b/h.json"]      # size change + new file


# --- one-connection download (tar stream) -----------------------------------------------------------------------
import io
import tarfile

import pytest


def make_tar(files: dict[str, bytes], prefix: str = "") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(prefix + name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_extract_stream_writes_expected_files_only(tmp_path):
    data = make_tar({"run/a.json": b"AAAA", "run/b.md": b"BB", "../evil.txt": b"x", "/abs.txt": b"y", "other/c": b"z"},
                    prefix="./")
    expected = {"run/a.json": 4, "run/b.md": 2}
    got = sync.extract_stream(io.BytesIO(data), expected, tmp_path / "out")
    assert sorted(got) == ["run/a.json", "run/b.md"]
    assert (tmp_path / "out" / "run" / "a.json").read_bytes() == b"AAAA"
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "out" / "other").exists()
    assert not list((tmp_path / "out").rglob("*.part"))                         # no leftovers


def test_extract_stream_keeps_finished_files_when_stream_is_cut(tmp_path):
    data = make_tar({"a.json": b"1" * 600, "b.json": b"2" * 5000})
    cut = data[: 512 + 1024 + 512 + 2000]                                         # a.json complete, b.json truncated
    got: list[str] = []
    with pytest.raises((tarfile.TarError, EOFError)):
        sync.extract_stream(io.BytesIO(cut), {"a.json": 600, "b.json": 5000}, tmp_path, got)
    assert got == ["a.json"] and (tmp_path / "a.json").read_bytes() == b"1" * 600
    assert not (tmp_path / "b.json").exists()                                     # truncated file never appears as final


def test_download_uses_a_single_ssh_call_and_reports_missing(tmp_path, monkeypatch, capsys):
    calls, sent = [], {}

    class Stdin:
        def write(self, b): sent["names"] = b
        def close(self): pass

    class Proc:
        def __init__(self, cmd, **kw):
            calls.append(cmd)
            self.stdin, self.stdout = Stdin(), io.BytesIO(make_tar({"r/a.json": b"AA"}))   # server "lost" r/b.md
        def wait(self): return 0
        def kill(self): pass

    monkeypatch.setattr(sync.subprocess, "Popen", Proc)
    got = sync.download("host", "/data/my results", ["r/a.json", "r/b.md"], {"r/a.json": 2, "r/b.md": 3}, tmp_path)
    assert len(calls) == 1 and calls[0][:2] == ["ssh", "host"]
    assert "tar -C '/data/my results' -cf - -T -" in calls[0][2]
    import time; time.sleep(0.1)                                                  # feeder thread
    assert sent["names"] == b"r/a.json\nr/b.md\n"
    assert got == ["r/a.json"]
