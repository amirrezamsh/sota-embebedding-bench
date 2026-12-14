"""Loading of configs/models.yaml and configs/datasets.yaml."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _candidate_dirs() -> list[Path]:
    return [
        # source checkout / editable install: src/embbench/config.py -> <repo root>/configs
        Path(__file__).resolve().parents[2] / "configs",
        # Docker image: the package lives in site-packages, the configs are copied to /app/configs
        Path("/app/configs"),
        Path.cwd() / "configs",
    ]


def _config_dir() -> Path:
    env = os.environ.get("EMBBENCH_CONFIG_DIR")
    if env:
        return Path(env)
    candidates = _candidate_dirs()
    for c in candidates:
        if (c / "datasets.yaml").is_file():
            return c
    raise FileNotFoundError(
        "configs/ not found (looked in: " + ", ".join(str(c) for c in candidates)
        + "). Set EMBBENCH_CONFIG_DIR to the directory holding datasets.yaml and models.yaml.")


@dataclass(frozen=True)
class ModelConfig:
    name: str
    kind: str                       # "dense" | "sparse"
    hf_id: str
    revision: str
    dtype: str = "bfloat16"
    max_length: int = 8192
    trust_remote_code: bool = False
    query_template: str = "{query}"
    pooling: str | None = None
    padding_side: str | None = None
    base_model: dict[str, Any] | None = None
    loader: str | None = None
    weights_gib: float = 16.0
    token_budget: int = 16384
    top_k_q: int | None = None
    top_k_d: int | None = None
    ablation_templates: dict[str, str] = field(default_factory=dict)
    license: str = ""

    def format_query(self, query: str, task: str, template: str | None = None) -> str:
        return (template or self.query_template).format(task=task, query=query)

    def pinned_repos(self) -> list[tuple[str, str]]:
        repos = [(self.hf_id, self.revision)]
        if self.base_model:
            repos.append((self.base_model["hf_id"], self.base_model["revision"]))
        return repos


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    dir: str
    split: str
    mode: str                       # "whole" | "chunk"
    task: str
    sha256: dict[str, str]
    chunk_chars: int = 2000
    chunk_overlap: int = 200
    subsets: list[dict[str, Any]] = field(default_factory=list)
    ke_reference: dict[str, str] | None = None
    code_language: str | None = None


@dataclass(frozen=True)
class SystemConfig:
    """A full retrieval pipeline built with a framework (see configs/systems.yaml)."""
    name: str
    kind: str                       # "llamaindex"
    description: str
    embedding: dict[str, Any]
    chunker: dict[str, Any]
    retriever: dict[str, Any]
    reranker: dict[str, Any] | None = None
    weights_gib: float = 2.0

    def pinned_repos(self) -> list[tuple[str, str]]:
        repos = [(self.embedding["hf_id"], self.embedding["revision"])]
        if self.reranker:
            repos.append((self.reranker["hf_id"], self.reranker["revision"]))
        return repos


def _load_yaml(name: str) -> dict[str, Any]:
    with open(_config_dir() / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_models() -> dict[str, ModelConfig]:
    out = {}
    for name, raw in _load_yaml("models.yaml")["models"].items():
        raw = dict(raw)
        raw.pop("license_note", None)
        out[name] = ModelConfig(name=name, **raw)
    return out


def load_datasets() -> dict[str, DatasetConfig]:
    out = {}
    for name, raw in _load_yaml("datasets.yaml")["datasets"].items():
        raw = dict(raw)
        raw["task"] = " ".join(str(raw["task"]).split())
        out[name] = DatasetConfig(name=name, **raw)
    return out


def load_systems() -> dict[str, SystemConfig]:
    out = {}
    for name, raw in _load_yaml("systems.yaml")["systems"].items():
        raw = dict(raw)
        raw["description"] = " ".join(str(raw["description"]).split())
        out[name] = SystemConfig(name=name, **raw)
    return out


def data_root() -> Path:
    return Path(os.environ.get("EMBBENCH_DATA", "/data"))


def results_root() -> Path:
    return Path(os.environ.get("EMBBENCH_RESULTS", "/results"))


def cache_root() -> Path:
    return Path(os.environ.get("EMBBENCH_CACHE", "/results/.embcache"))
