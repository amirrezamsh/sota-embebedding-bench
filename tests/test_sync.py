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
