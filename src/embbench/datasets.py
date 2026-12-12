"""BEIR-layout dataset loader with hash verification and KE-identical validation.

Layout under ``<data_root>/<dataset dir>/``::

    corpus.jsonl        {"_id", "title", "text", ...}
    queries.jsonl       {"_id", "text"}
    qrels/<split>.tsv   header ``query-id<TAB>corpus-id<TAB>score``

The validation mirrors Knowledge Explorer's ``load_dataset`` hard failures (PLAN.md section 2):
duplicate ``_id``, whitespace in ``_id``, missing qrels header, qrels referencing an unknown
query/doc, a query with no positive grade, duplicate query texts.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

QRELS_HEADER = ["query-id", "corpus-id", "score"]


class DatasetError(ValueError):
    """Raised on any validation or hash failure. Never caught silently."""


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        """``title + "\\n" + text`` stripped: the BEIR convention and what KE feeds its chunker."""
        return (self.title + "\n" + self.text).strip()


@dataclass
class Dataset:
    name: str
    split: str
    docs: list[Document]
    queries: dict[str, str]                 # only queries that have qrels, in sorted-id order
    qrels: dict[str, dict[str, int]]
    file_sha256: dict[str, str] = field(default_factory=dict)

    @property
    def query_ids(self) -> list[str]:
        return list(self.queries)

    def subset_query_ids(self, limit: int, seed: int) -> list[str]:
        return sample_query_ids(self.query_ids, limit, seed)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify_hashes(root: Path, expected: dict[str, str]) -> dict[str, str]:
    """Return the actual hashes; raise DatasetError listing every mismatch or missing file."""
    actual: dict[str, str] = {}
    problems: list[str] = []
    for rel, want in expected.items():
        p = root / rel
        if not p.is_file():
            problems.append(f"missing: {p}")
            continue
        got = sha256_file(p)
        actual[rel] = got
        if got != want:
            problems.append(f"hash mismatch for {rel}: expected {want}, got {got}")
    if problems:
        raise DatasetError("; ".join(problems))
    return actual


def sample_query_ids(query_ids: list[str], limit: int | None, seed: int) -> list[str]:
    """KE ``load_dataset`` subset logic: sort, then ``sorted(Random(seed).sample(ids, limit))``."""
    ids = sorted(query_ids)
    if limit is None or limit >= len(ids):
        return ids
    return sorted(random.Random(seed).sample(ids, limit))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise DatasetError(f"{path}:{lineno}: invalid JSON: {e}") from e
    return rows


def _check_id(kind: str, value: Any, path: Path) -> str:
    if not isinstance(value, str) or not value:
        raise DatasetError(f"{path}: {kind} _id must be a non-empty string, got {value!r}")
    if any(c.isspace() for c in value):
        raise DatasetError(f"{path}: whitespace in {kind} _id {value!r}")
    return value


def _check_text(row: dict[str, Any], path: Path, ident: str) -> None:
    """KE: text must be a str, title (optional) must be a str."""
    if not isinstance(row.get("text"), str) or not isinstance(row.get("title", ""), str):
        raise DatasetError(f"{path}: invalid text/title for {ident!r}")


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    if not lines or lines[0].split("\t") != QRELS_HEADER:
        raise DatasetError(f"{path}: missing or wrong qrels header (want {QRELS_HEADER})")
    qrels: dict[str, dict[str, int]] = {}
    for lineno, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise DatasetError(f"{path}:{lineno}: expected 3 tab-separated fields, got {len(parts)}")
        qid, did, score = parts
        try:
            grade = int(score)
        except ValueError as e:
            raise DatasetError(f"{path}:{lineno}: non-integer score {score!r}") from e
        if did in qrels.setdefault(qid, {}):
            raise DatasetError(f"{path}:{lineno}: duplicate qrel ({qid}, {did})")
        if grade < 0:
            raise DatasetError(f"{path}:{lineno}: negative grade {grade}")
        qrels[qid][did] = grade
    return qrels


def load_dataset(
    root: Path,
    name: str,
    split: str = "test",
    expected_sha256: dict[str, str] | None = None,
) -> Dataset:
    """Load + validate one dataset. Pass ``expected_sha256`` to enforce the PLAN hashes."""
    root = Path(root)
    corpus_p, queries_p = root / "corpus.jsonl", root / "queries.jsonl"
    qrels_p = root / "qrels" / f"{split}.tsv"

    hashes: dict[str, str] = {}
    if expected_sha256:
        hashes = verify_hashes(root, expected_sha256)
    else:
        for rel, p in (("corpus.jsonl", corpus_p), ("queries.jsonl", queries_p),
                       (f"qrels/{split}.tsv", qrels_p)):
            if not p.is_file():
                raise DatasetError(f"missing: {p}")
            hashes[rel] = sha256_file(p)

    docs: list[Document] = []
    seen_docs: set[str] = set()
    for row in _read_jsonl(corpus_p):
        did = _check_id("corpus", row.get("_id"), corpus_p)
        if did in seen_docs:
            raise DatasetError(f"{corpus_p}: duplicate corpus _id {did!r}")
        seen_docs.add(did)
        _check_text(row, corpus_p, did)
        docs.append(Document(did, row.get("title", ""), row["text"]))

    all_queries: dict[str, str] = {}
    for row in _read_jsonl(queries_p):
        qid = _check_id("query", row.get("_id"), queries_p)
        if qid in all_queries:
            raise DatasetError(f"{queries_p}: duplicate query _id {qid!r}")
        _check_text(row, queries_p, qid)
        all_queries[qid] = row["text"]

    qrels = read_qrels(qrels_p)
    for qid, rel in qrels.items():
        if qid not in all_queries:
            raise DatasetError(f"{qrels_p}: qrels reference unknown query {qid!r}")
        for did in rel:
            if did not in seen_docs:
                raise DatasetError(f"{qrels_p}: qrels reference unknown doc {did!r}")
        if not any(g > 0 for g in rel.values()):
            raise DatasetError(f"{qrels_p}: query {qid!r} has no positive grade")

    # Evaluated queries = those with qrels, sorted by id (KE: ``query_ids = sorted(qrels)``).
    queries = {qid: all_queries[qid] for qid in sorted(qrels)}
    texts: dict[str, str] = {}
    for qid, text in queries.items():
        if text in texts:
            raise DatasetError(f"duplicate query text for {texts[text]!r} and {qid!r}")
        texts[text] = qid

    return Dataset(name=name, split=split, docs=docs, queries=queries, qrels=qrels,
                   file_sha256=hashes)
