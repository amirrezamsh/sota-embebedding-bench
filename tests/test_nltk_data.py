"""NLTK >= 3.10 refuses hard-linked data files; the Docker image's bundled LlamaIndex data has st_nlink == 2."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from embbench.systems import llamaindex_system as ls


def make_data(root: Path, hardlink: bool) -> Path:
    d = root / "nltk_cache"
    (d / "corpora" / "stopwords").mkdir(parents=True)
    (d / "corpora" / "stopwords" / "english").write_text("a\nthe\n")
    if hardlink:
        try:
            os.link(d / "corpora" / "stopwords" / "english", root / "other_name")     # what uv's cache does
        except OSError:
            pytest.skip("hard links not available")
    return d


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    (tmp_path / "hf").mkdir()
    monkeypatch.delenv("NLTK_DATA", raising=False)
    return tmp_path


def test_noop_when_data_is_not_hardlinked(env, monkeypatch):
    monkeypatch.setenv("NLTK_DATA", str(make_data(env, hardlink=False)))
    assert ls.prepare_nltk_data() is None
    assert os.environ["NLTK_DATA"].endswith("nltk_cache")                  # untouched


def test_copies_hardlinked_data_and_points_nltk_at_the_copy(env, monkeypatch):
    src = make_data(env, hardlink=True)
    monkeypatch.setenv("NLTK_DATA", str(src))
    out = ls.prepare_nltk_data()
    assert out == str(env / "hf" / "nltk_data") and os.environ["NLTK_DATA"] == out
    f = Path(out) / "corpora" / "stopwords" / "english"
    assert f.read_text() == "a\nthe\n" and f.stat().st_nlink == 1
    assert (src / "corpora" / "stopwords" / "english").stat().st_nlink == 2   # source untouched
    # idempotent: a second call reuses the copy (even though NLTK_DATA now points at it, it has no hard links)
    assert ls.prepare_nltk_data() is None and os.environ["NLTK_DATA"] == out


def test_falls_back_to_temp_dir_when_hf_home_unwritable(env, monkeypatch, tmp_path):
    monkeypatch.setenv("NLTK_DATA", str(make_data(env, hardlink=True)))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf" / "nltk_data" / "corpora"))   # a path that cannot be a dir root
    (tmp_path / "hf" / "nltk_data").mkdir()
    (tmp_path / "hf" / "nltk_data" / "corpora").write_text("i am a file")
    out = ls.prepare_nltk_data()
    assert out is not None and (Path(out) / "corpora" / "stopwords" / "english").is_file()


REAL = """
import os, sys
from embbench.systems import llamaindex_system as ls
if sys.argv[1] == "fix":
    print("prepared:", ls.prepare_nltk_data())
from llama_index.core.utils import GlobalsHelper
GlobalsHelper().punkt_tokenizer
print("NLTK OK")
"""


def test_real_llamaindex_nltk_with_hardlinked_data_needs_the_fix(env):
    pytest.importorskip("llama_index.core")
    import llama_index.core
    bundled = Path(llama_index.core.__file__).parent / "_static" / "nltk_cache"
    if not bundled.is_dir():
        pytest.skip("no bundled NLTK data")
    import shutil
    data = env / "nltk_cache"
    shutil.copytree(bundled, data)
    try:
        os.link(data / "corpora" / "stopwords" / "english", env / "second_link")
    except OSError:
        pytest.skip("hard links not available")
    child_env = {**os.environ, "NLTK_DATA": str(data), "HF_HOME": str(env / "hf"),
                 "PYTHONPATH": str(Path(ls.__file__).parents[2]) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    run = lambda mode: subprocess.run([sys.executable, "-c", REAL, mode], env=child_env, capture_output=True, text=True)
    broken = run("nofix")
    assert broken.returncode != 0 and "multiply-linked" in broken.stderr          # the bug, reproduced
    fixed = run("fix")
    assert fixed.returncode == 0 and "NLTK OK" in fixed.stdout, fixed.stderr[-600:]
