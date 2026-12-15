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


# ---- framework systems (LlamaIndex): small helper models + the tokenizer vocab its splitter needs ------------
# Skip duplicate weight formats (onnx / pytorch_model.bin): ~1.2 GB instead of ~3.5 GB for the two models.
SYSTEM_MODEL_PATTERNS = ["*.json", "*.txt", "*.safetensors", "*.model", "1_Pooling/*", "modules.json"]


def system_model_paths(scfg, *, offline: bool | None = None) -> dict[str, Path]:
    """Local snapshot dirs of a system's pinned HF models: ``{"embedding": path[, "reranker": path]}``."""
    out = {}
    for role, spec in (("embedding", scfg.embedding), ("reranker", scfg.reranker)):
        if not spec:
            continue
        p = snapshot(spec["hf_id"], spec["revision"], allow_patterns=SYSTEM_MODEL_PATTERNS, offline=offline)
        assert_pinned(p, spec["revision"])
        out[role] = p
    return out


def prefetch_tiktoken() -> str:
    """LlamaIndex's default SentenceSplitter tokenizer is tiktoken ``cl100k_base`` (gpt-3.5-turbo), whose
    vocabulary is downloaded on first use. Do that during the online ``download`` step so offline runs work.
    The cache dir comes from ``TIKTOKEN_CACHE_DIR`` (set to /models/tiktoken in the image)."""
    cache = os.environ.get("TIKTOKEN_CACHE_DIR")
    if cache:
        Path(cache).mkdir(parents=True, exist_ok=True)
    import tiktoken
    tiktoken.encoding_for_model("gpt-3.5-turbo")
    return cache or "(tiktoken default temp cache)"


# ---- tree-sitter grammars (LlamaIndex CodeSplitter) ---------------------------------------------------------------
# tree-sitter-language-pack >= 1.x ships only a small core; each language grammar is a compiled library DOWNLOADED on
# first use from the package's GitHub release into a per-user cache (~/.cache/... or %LOCALAPPDATA%). In the container
# that cache is not writable (uid without a home), so every grammar silently failed to load and the "code-aware"
# chunker fell back to plain text for all files. We fetch the grammars once, online, into the model volume and only
# ever *load* them at run time.

def tree_sitter_cache_dir() -> Path:
    return Path(os.environ.get("EMBBENCH_TS_CACHE") or (hf_home() / "tree_sitter_language_pack"))


def _tslp():
    import tree_sitter_language_pack as tslp

    d = tree_sitter_cache_dir()
    d.mkdir(parents=True, exist_ok=True)
    tslp.configure(cache_dir=str(d))
    return tslp


def require_tree_sitter(languages) -> list[str]:
    """Point the package at our cache and check every language is present AND loads. Never downloads."""
    langs = sorted({lang for lang in languages if lang})
    tslp = _tslp()
    have = set(tslp.downloaded_languages())
    missing = [lang for lang in langs if lang not in have]
    if missing:
        raise RuntimeError(
            f"tree-sitter grammar(s) {missing} are not in {tree_sitter_cache_dir()}. Fetch them once (online) with: "
            "HF_HUB_OFFLINE=0 docker compose run --rm bench download --models none --systems all")
    for lang in langs:
        tslp.get_parser(lang)                  # raises if the compiled library cannot be loaded on this platform
    return langs


def prefetch_tree_sitter(languages) -> list[str]:
    """Online step: download the grammars into our cache, then verify they load."""
    langs = sorted({lang for lang in languages if lang})
    tslp = _tslp()
    missing = [lang for lang in langs if lang not in set(tslp.downloaded_languages())]
    if missing:
        tslp.download(missing)
    return require_tree_sitter(langs)


def code_languages() -> list[str]:
    """Every language the code-aware chunker can be asked for: file-extension map + each dataset's default."""
    from .config import load_datasets
    from .systems.llamaindex_system import EXT_LANGUAGE

    langs = set(EXT_LANGUAGE.values())
    langs |= {d.code_language for d in load_datasets().values() if getattr(d, "code_language", None)}
    return sorted(langs)


def download_systems(scfgs) -> dict[str, dict[str, str]]:
    paths = {}
    for scfg in scfgs:
        print(f"[download] system {scfg.name}: {scfg.pinned_repos()}", flush=True)
        paths[scfg.name] = {k: str(v) for k, v in system_model_paths(scfg, offline=False).items()}
    print(f"[download] tiktoken vocabulary cached in {prefetch_tiktoken()}", flush=True)
    if any(sc.chunker.get("kind") == "code_aware" for sc in scfgs):
        langs = prefetch_tree_sitter(code_languages())
        print(f"[download] tree-sitter grammars {langs} cached in {tree_sitter_cache_dir()}", flush=True)
    return paths
