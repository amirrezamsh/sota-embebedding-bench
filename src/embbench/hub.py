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
        return out
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(splade_dir, tmp, symlinks=False)       # resolves HF cache symlinks into real files
    ac = tmp / "lora" / "adapter_config.json"
    conf = json.loads(ac.read_text("utf-8"))
    original = conf.get("base_model_name_or_path")
    conf["base_model_name_or_path"] = str(base_dir)
    ac.write_text(json.dumps(conf, indent=2), "utf-8")
    (tmp / "materialized.json").write_text(json.dumps({
        "splade_repo": cfg.hf_id, "splade_revision": cfg.revision,
        "base_repo": cfg.base_model["hf_id"], "base_revision": cfg.base_model["revision"],
        "base_dir": str(base_dir), "adapter_base_originally": original}, indent=2), "utf-8")
    tmp.rename(out)
    return out


def local_model_path(cfg: ModelConfig, *, offline: bool | None = None) -> Path:
    if cfg.name == "splade-code-8b":
        return materialize_splade(cfg, offline=offline)
    p = snapshot(cfg.hf_id, cfg.revision, offline=offline)
    assert_pinned(p, cfg.revision)
    return p


def download_all(cfgs: list[ModelConfig]) -> dict[str, str]:
    """Fill the HF cache with every pinned revision. Online step."""
    paths = {}
    for cfg in cfgs:
        print(f"[download] {cfg.name}: {cfg.pinned_repos()}", flush=True)
        paths[cfg.name] = str(local_model_path(cfg, offline=False))
    return paths
