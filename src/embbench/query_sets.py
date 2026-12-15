"""Named query-id lists (configs/query_sets.yaml): restrict a run or a comparison to a fixed set of queries.

The ids are verified on load (count + sha256 of the sorted ids), and every id must exist in the dataset with at least
one relevant document, so a stale or edited list can never silently change what a number means.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .config import _config_dir, _load_yaml


@dataclass(frozen=True)
class QuerySet:
    name: str
    key: str                         # suffix of summary rows: "<system>@<key>"
    dataset: str
    ids_file: str
    n_queries: int
    sha256: str
    source: dict[str, Any] = field(default_factory=dict)
    ke_reference: list[dict[str, Any]] = field(default_factory=list)


def load_query_sets() -> dict[str, QuerySet]:
    return {name: QuerySet(name=name, **raw) for name, raw in _load_yaml("query_sets.yaml")["query_sets"].items()}


def ids_digest(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def load_query_ids(qs: QuerySet, config_dir: Path | None = None) -> list[str]:
    """The set's ids, sorted, after checking the file against the recorded count and hash."""
    path = (config_dir or _config_dir()) / qs.ids_file
    ids = [ln.strip() for ln in path.read_text("utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate query ids")
    if len(ids) != qs.n_queries:
        raise ValueError(f"{path}: {len(ids)} ids, expected {qs.n_queries}")
    if ids_digest(ids) != qs.sha256:
        raise ValueError(f"{path}: sha256 of the ids does not match query_sets.yaml ({qs.name}); the list was edited")
    return sorted(ids)


def resolve_ids(qs: QuerySet, dataset_name: str, available: Iterable[str],
                config_dir: Path | None = None) -> list[str]:
    """``load_query_ids`` plus the check that the set belongs to this dataset and every id is evaluable."""
    if dataset_name != qs.dataset:
        raise ValueError(f"query set {qs.name!r} is for dataset {qs.dataset!r}, not {dataset_name!r}")
    ids = load_query_ids(qs, config_dir)
    missing = sorted(set(ids) - set(available))
    if missing:
        raise ValueError(f"query set {qs.name!r}: {len(missing)} ids are not evaluable in {dataset_name} "
                         f"(first: {missing[:5]})")
    return ids
