"""Pinned-revision model download and local materialisation.

Everything is loaded from *local snapshot directories* produced here, never from a hub id:

* guarantees the pinned commit is what runs (the naver/splade-code-8B custom code ignores
  ``revision=`` and would otherwise fetch ``Qwen/Qwen3-8B`` from ``main``);
* lets runs happen with ``HF_HUB_OFFLINE=1``.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from .config import ModelConfig


def hf_home() -> Path:
    return Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))


def snapshot(repo: str, revision: str, *, allow_patterns: list[str] | None = None,
             offline: bool | None = None) -> Path:
    """Local dir of ``repo`` at exactly ``revision`` (downloads unless offline)."""
    from huggingface_hub import snapshot_download

    if offline is None:
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    path = snapshot_download(repo, revision=revision, allow_patterns=allow_patterns,
                             cache_dir=str(hf_home() / "hub"), local_files_only=offline)
    return Path(path)


def assert_pinned(path: Path, revision: str) -> None:
    """HF snapshot dirs are named by commit sha; refuse anything else."""
    if path.name != revision:
        raise RuntimeError(f"snapshot {path} is not pinned revision {revision}")


MATERIALIZE_COMPAT = 2      # bump when materialize_splade's output changes; older dirs are rebuilt


def fix_tokenizer_config(path: Path) -> bool:
    """naver/splade-code-8B's tokenizer_config.json was written by transformers 5, which stores
    ``"extra_special_tokens": [<list>]``. transformers 4.x expects a dict there and crashes with
    ``'list' object has no attribute 'keys'``. 4.x spells the same thing ``additional_special_tokens``.
    Rewrites ``path`` in place; returns True if it changed anything."""
    if not path.is_file():
        return False
    conf = json.loads(path.read_text("utf-8"))
    extra = conf.get("extra_special_tokens")
    if not isinstance(extra, list):
        return False
    merged = list(conf.get("additional_special_tokens") or [])
    merged += [t for t in extra if t not in merged]
    del conf["extra_special_tokens"]
    conf["additional_special_tokens"] = merged
    path.write_text(json.dumps(conf, indent=2, ensure_ascii=False), "utf-8")
    return True


def materialize_splade(cfg: ModelConfig, *, offline: bool | None = None) -> Path:
    """Build a self-contained dir for naver/splade-code-8B whose LoRA adapter points at the *pinned
    local* Qwen3-8B snapshot. Returns the dir to pass to ``AutoModelForCausalLM.from_pretrained``.

    Idempotent. The original ``base_model_name_or_path`` is recorded in ``materialized.json``.
    """
    assert cfg.base_model is not None
    splade_dir = snapshot(cfg.hf_id, cfg.revision, offline=offline)
    base_dir = snapshot(cfg.base_model["hf_id"], cfg.base_model["revision"], offline=offline)
    assert_pinned(splade_dir, cfg.revision)
    assert_pinned(base_dir, cfg.base_model["revision"])

    out = hf_home() / "materialized" / f"splade-code-8B-{cfg.revision[:12]}-qwen3-{cfg.base_model['revision'][:12]}"
    marker = out / "materialized.json"
    if marker.is_file():
        if json.loads(marker.read_text("utf-8")).get("compat") == MATERIALIZE_COMPAT:
            return out
        shutil.rmtree(out)                                  # built by an older version of this code: rebuild
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(splade_dir, tmp, symlinks=False)       # resolves HF cache symlinks into real files
    tokenizer_fixed = fix_tokenizer_config(tmp / "tokenizer_config.json")
    ac = tmp / "lora" / "adapter_config.json"
    conf = json.loads(ac.read_text("utf-8"))
    original = conf.get("base_model_name_or_path")
    conf["base_model_name_or_path"] = str(base_dir)
    ac.write_text(json.dumps(conf, indent=2), "utf-8")
    (tmp / "materialized.json").write_text(json.dumps({
        "splade_repo": cfg.hf_id, "splade_revision": cfg.revision,
        "base_repo": cfg.base_model["hf_id"], "base_revision": cfg.base_model["revision"],
        "base_dir": str(base_dir), "adapter_base_originally": original,
        "tokenizer_config_rewritten": tokenizer_fixed, "compat": MATERIALIZE_COMPAT}, indent=2), "utf-8")
    tmp.rename(out)
    return out


def foreign_auto_map(config: dict) -> dict:
    """``auto_map`` entries of the form ``"other/repo--module.Class"``: transformers fetches such code from
    *another* repo's latest commit at load time (unpinned, and impossible offline)."""
    out = {}
    for key, val in (config.get("auto_map") or {}).items():
        refs = [val] if isinstance(val, str) else list(val or [])
        if any(isinstance(r, str) and "--" in r for r in refs):
            out[key] = val
    return out


def _local_ref(ref):
    if isinstance(ref, str) and "--" in ref:
        return ref.split("--", 1)[1]
    return ref


def materialize_local_code(cfg: ModelConfig, snap: Path) -> Path:
    """If the model's ``config.json`` points its custom code at a *different* repo (SweRankEmbed-Large says
    ``Alibaba-NLP/gte-Qwen2-7B-instruct--modeling_qwen.Qwen2Model`` although it ships its own
    ``modeling_qwen.py``), return a dir that uses the copy inside the pinned snapshot instead.

    The dir holds symlinks to the snapshot's files (no weight bytes are copied) plus a rewritten
    ``config.json``. Returns ``snap`` unchanged when no rewrite is needed. Idempotent.
    """
    config = json.loads((snap / "config.json").read_text("utf-8"))
    foreign = foreign_auto_map(config)
    if not foreign:
        return snap
    for key, val in foreign.items():
        for ref in ([val] if isinstance(val, str) else val):
            module = _local_ref(ref).rsplit(".", 1)[0]
            if not (snap / f"{module}.py").is_file():
                raise RuntimeError(f"{cfg.name}: config.json auto_map[{key!r}]={ref!r} points at another repo and "
                                   f"{module}.py is not in the pinned snapshot, so it cannot be used offline")
    out = hf_home() / "materialized" / f"{cfg.name}-{cfg.revision[:12]}-localcode"
    if (out / "materialized.json").is_file():
        return out
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    for src in sorted(snap.rglob("*")):
        if src.is_dir():
            continue
        dest = tmp / src.relative_to(snap)
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(src.resolve(), dest)
    new_map = {k: ([_local_ref(r) for r in v] if isinstance(v, list) else _local_ref(v))
               for k, v in config["auto_map"].items()}
    (tmp / "config.json").unlink()
    (tmp / "config.json").write_text(json.dumps({**config, "auto_map": new_map}, indent=2), "utf-8")
    (tmp / "materialized.json").write_text(json.dumps({
        "repo": cfg.hf_id, "revision": cfg.revision, "snapshot": str(snap),
        "auto_map_originally": config["auto_map"]}, indent=2), "utf-8")
    tmp.rename(out)
    return out


def local_model_path(cfg: ModelConfig, *, offline: bool | None = None) -> Path:
    if cfg.name == "splade-code-8b":
        return materialize_splade(cfg, offline=offline)
    p = snapshot(cfg.hf_id, cfg.revision, offline=offline)
    assert_pinned(p, cfg.revision)
    if cfg.trust_remote_code:
        return materialize_local_code(cfg, p)
    return p


def download_all(cfgs: list[ModelConfig]) -> dict[str, str]:
    """Fill the HF cache with every pinned revision. Online step."""
    paths = {}
    for cfg in cfgs:
        print(f"[download] {cfg.name}: {cfg.pinned_repos()}", flush=True)
        paths[cfg.name] = str(local_model_path(cfg, offline=False))
    return paths
