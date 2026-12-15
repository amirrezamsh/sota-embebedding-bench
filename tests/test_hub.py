import json

import pytest

from embbench import hub
from embbench.config import load_models


def fake_snapshots(tmp_path, monkeypatch):
    cfg = load_models()["splade-code-8b"]
    splade = tmp_path / "hub" / "snapshots" / cfg.revision
    base = tmp_path / "hub2" / "snapshots" / cfg.base_model["revision"]
    (splade / "lora").mkdir(parents=True)
    (base).mkdir(parents=True)
    (splade / "lora" / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3-8B", "r": 8}))
    (splade / "splade.py").write_text("# custom code")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(hub, "snapshot", lambda repo, rev, **kw: splade if repo == cfg.hf_id else base)
    return cfg, splade, base


def test_materialize_pins_base_model_and_is_idempotent(tmp_path, monkeypatch):
    cfg, splade, base = fake_snapshots(tmp_path, monkeypatch)
    out = hub.materialize_splade(cfg)
    conf = json.loads((out / "lora" / "adapter_config.json").read_text())
    assert conf["base_model_name_or_path"] == str(base)          # no floating Qwen/Qwen3-8B
    assert conf["r"] == 8
    meta = json.loads((out / "materialized.json").read_text())
    assert meta["adapter_base_originally"] == "Qwen/Qwen3-8B"
    assert (out / "splade.py").read_text() == "# custom code"
    # source snapshot untouched
    assert json.loads((splade / "lora" / "adapter_config.json").read_text())[
        "base_model_name_or_path"] == "Qwen/Qwen3-8B"
    assert hub.materialize_splade(cfg) == out


def test_assert_pinned(tmp_path):
    p = tmp_path / "abc"
    hub.assert_pinned(p, "abc")
    with pytest.raises(RuntimeError):
        hub.assert_pinned(p, "def")


def test_model_configs_have_pinned_40_hex_revisions():
    for cfg in load_models().values():
        for _, rev in cfg.pinned_repos():
            assert len(rev) == 40 and int(rev, 16) >= 0


# --- tree-sitter grammars: prefetched online into the volume, only loaded (never downloaded) at run time ------------
import sys
import types


def fake_tslp(monkeypatch, present=(), parser_error=None):
    calls = {"configure": [], "download": [], "get_parser": []}
    have = set(present)
    mod = types.ModuleType("tree_sitter_language_pack")
    mod.configure = lambda cache_dir=None: calls["configure"].append(cache_dir)
    mod.downloaded_languages = lambda: sorted(have)

    def download(names):
        calls["download"].append(list(names))
        have.update(names)
        return len(names)

    def get_parser(name):
        calls["get_parser"].append(name)
        if parser_error:
            raise parser_error
        return object()
    mod.download, mod.get_parser = download, get_parser
    monkeypatch.setitem(sys.modules, "tree_sitter_language_pack", mod)
    return calls


def test_require_tree_sitter_uses_volume_cache_and_never_downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("EMBBENCH_TS_CACHE", raising=False)
    calls = fake_tslp(monkeypatch, present=["python", "vhdl", "systemverilog"])
    assert hub.require_tree_sitter(["vhdl", None, "python", "python"]) == ["python", "vhdl"]
    assert calls["configure"] == [str(tmp_path / "hf" / "tree_sitter_language_pack")]
    assert calls["get_parser"] == ["python", "vhdl"] and calls["download"] == []
    monkeypatch.setenv("EMBBENCH_TS_CACHE", str(tmp_path / "elsewhere"))          # explicit override wins
    hub.require_tree_sitter(["python"])
    assert calls["configure"][-1] == str(tmp_path / "elsewhere")


def test_require_tree_sitter_missing_grammar_raises_with_the_fix_and_does_not_download(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    calls = fake_tslp(monkeypatch, present=["python"])
    with pytest.raises(RuntimeError, match=r"\['vhdl'\].*download --models none --systems all"):
        hub.require_tree_sitter(["python", "vhdl"])
    assert calls["download"] == []


def test_require_tree_sitter_library_that_cannot_load_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    fake_tslp(monkeypatch, present=["python"], parser_error=OSError("GLIBC_2.38 not found"))
    with pytest.raises(OSError, match="GLIBC"):
        hub.require_tree_sitter(["python"])


def test_prefetch_downloads_only_what_is_missing_then_verifies(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    calls = fake_tslp(monkeypatch, present=["python"])
    assert hub.prefetch_tree_sitter(["python", "vhdl", "systemverilog"]) == ["python", "systemverilog", "vhdl"]
    assert calls["download"] == [["systemverilog", "vhdl"]]
    assert sorted(calls["get_parser"]) == ["python", "systemverilog", "vhdl"]
    calls["download"].clear()
    hub.prefetch_tree_sitter(["python", "vhdl"])                                   # second run: nothing to fetch
    assert calls["download"] == []


def test_code_languages_covers_hdl_and_python():
    assert {"python", "systemverilog", "vhdl"} <= set(hub.code_languages())
