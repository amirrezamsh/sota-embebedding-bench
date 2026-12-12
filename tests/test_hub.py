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
