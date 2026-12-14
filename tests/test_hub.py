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


# --- custom code that auto_map points at ANOTHER repo (SweRankEmbed-Large) ---------------------------------

SWE_AUTO_MAP = {
    "AutoModel": "Alibaba-NLP/gte-Qwen2-7B-instruct--modeling_qwen.Qwen2Model",
    "AutoModelForCausalLM": "Alibaba-NLP/gte-Qwen2-7B-instruct--modeling_qwen.Qwen2ForCausalLM",
}


def _snap(tmp_path, auto_map, with_module=True):
    cfg = load_models()["swerank-embed-large"]
    snap = tmp_path / "hub" / "snapshots" / cfg.revision
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"model_type": "qwen2", "auto_map": auto_map}))
    (snap / "model.safetensors").write_bytes(b"weights")
    if with_module:
        (snap / "modeling_qwen.py").write_text("# local copy")
    return cfg, snap


def test_foreign_auto_map_detection():
    assert hub.foreign_auto_map({"auto_map": SWE_AUTO_MAP}) == SWE_AUTO_MAP
    assert hub.foreign_auto_map({"auto_map": {"AutoModel": "splade.Splade"}}) == {}
    assert hub.foreign_auto_map({}) == {}


def test_local_code_rewrites_auto_map_and_links_weights(tmp_path, monkeypatch):
    cfg, snap = _snap(tmp_path, SWE_AUTO_MAP)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    try:
        out = hub.materialize_local_code(cfg, snap)
    except OSError:
        pytest.skip("symlinks not available")
    conf = json.loads((out / "config.json").read_text())
    assert conf["auto_map"] == {"AutoModel": "modeling_qwen.Qwen2Model",
                                "AutoModelForCausalLM": "modeling_qwen.Qwen2ForCausalLM"}
    assert conf["model_type"] == "qwen2"
    assert (out / "model.safetensors").read_bytes() == b"weights"      # linked, not re-downloaded
    assert (out / "model.safetensors").is_symlink()
    assert (out / "modeling_qwen.py").read_text() == "# local copy"
    assert json.loads((snap / "config.json").read_text())["auto_map"] == SWE_AUTO_MAP   # source untouched
    assert json.loads((out / "materialized.json").read_text())["auto_map_originally"] == SWE_AUTO_MAP
    assert hub.materialize_local_code(cfg, snap) == out                # idempotent


def test_local_code_noop_when_auto_map_is_already_local(tmp_path, monkeypatch):
    cfg, snap = _snap(tmp_path, {"AutoModel": "modeling_qwen.Qwen2Model"})
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    assert hub.materialize_local_code(cfg, snap) == snap


def test_local_code_refuses_when_module_not_in_snapshot(tmp_path, monkeypatch):
    cfg, snap = _snap(tmp_path, SWE_AUTO_MAP, with_module=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    with pytest.raises(RuntimeError, match="modeling_qwen.py is not in the pinned snapshot"):
        hub.materialize_local_code(cfg, snap)


def test_local_model_path_uses_materialized_dir_for_remote_code_models(tmp_path, monkeypatch):
    cfg, snap = _snap(tmp_path, SWE_AUTO_MAP)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(hub, "snapshot", lambda repo, rev, **kw: snap)
    try:
        p = hub.local_model_path(cfg, offline=True)
    except OSError:
        pytest.skip("symlinks not available")
    assert p != snap and "localcode" in p.name


# --- SPLADE tokenizer_config written by transformers 5 (extra_special_tokens is a list) ------------------------

V5_TOK = {"add_prefix_space": False, "backend": "tokenizers", "eos_token": "<|im_end|>", "is_local": False,
          "extra_special_tokens": ["<|im_start|>", "<|im_end|>"], "tokenizer_class": "Qwen2Tokenizer"}


def test_fix_tokenizer_config_renames_list_to_additional_special_tokens(tmp_path):
    p = tmp_path / "tokenizer_config.json"
    p.write_text(json.dumps(V5_TOK))
    assert hub.fix_tokenizer_config(p) is True
    conf = json.loads(p.read_text())
    assert "extra_special_tokens" not in conf
    assert conf["additional_special_tokens"] == ["<|im_start|>", "<|im_end|>"]
    assert conf["eos_token"] == "<|im_end|>" and conf["tokenizer_class"] == "Qwen2Tokenizer"   # rest untouched
    assert hub.fix_tokenizer_config(p) is False                                                  # idempotent


def test_fix_tokenizer_config_merges_and_ignores_dicts_and_missing(tmp_path):
    p = tmp_path / "tokenizer_config.json"
    p.write_text(json.dumps({"additional_special_tokens": ["<a>"], "extra_special_tokens": ["<a>", "<b>"]}))
    hub.fix_tokenizer_config(p)
    assert json.loads(p.read_text())["additional_special_tokens"] == ["<a>", "<b>"]
    p.write_text(json.dumps({"extra_special_tokens": {"x": "<x>"}}))                              # 4.x style: keep
    assert hub.fix_tokenizer_config(p) is False
    assert hub.fix_tokenizer_config(tmp_path / "nope.json") is False


def test_materialize_splade_rewrites_tokenizer_config(tmp_path, monkeypatch):
    cfg, splade, base = fake_snapshots(tmp_path, monkeypatch)
    (splade / "tokenizer_config.json").write_text(json.dumps(V5_TOK))
    out = hub.materialize_splade(cfg)
    assert "additional_special_tokens" in json.loads((out / "tokenizer_config.json").read_text())
    assert "extra_special_tokens" in json.loads((splade / "tokenizer_config.json").read_text())   # source untouched
    assert json.loads((out / "materialized.json").read_text())["compat"] == hub.MATERIALIZE_COMPAT


def test_materialize_splade_rebuilds_dir_made_by_older_code(tmp_path, monkeypatch):
    cfg, splade, base = fake_snapshots(tmp_path, monkeypatch)
    (splade / "tokenizer_config.json").write_text(json.dumps(V5_TOK))
    out = hub.materialize_splade(cfg)
    # simulate the directory a previous version left behind (no compat field, unfixed tokenizer config)
    (out / "materialized.json").write_text(json.dumps({"splade_repo": cfg.hf_id}))
    (out / "tokenizer_config.json").write_text(json.dumps(V5_TOK))
    assert hub.materialize_splade(cfg) == out
    assert "additional_special_tokens" in json.loads((out / "tokenizer_config.json").read_text())
