import json
import random

import pytest

from embbench.datasets import (DatasetError, load_dataset, sample_query_ids, sha256_file,
                               verify_hashes)


def make(tmp_path, docs=None, queries=None, qrels=None, header="query-id\tcorpus-id\tscore"):
    docs = docs if docs is not None else [{"_id": "d1", "title": "T", "text": "x"},
                                          {"_id": "d2", "title": "", "text": "y"}]
    queries = queries if queries is not None else [{"_id": "q1", "text": "alpha"},
                                                   {"_id": "q2", "text": "beta"}]
    qrels = qrels if qrels is not None else [("q1", "d1", 2), ("q2", "d2", 1)]
    (tmp_path / "qrels").mkdir(exist_ok=True)
    (tmp_path / "corpus.jsonl").write_text("\n".join(map(json.dumps, docs)) + "\n", "utf-8")
    (tmp_path / "queries.jsonl").write_text("\n".join(map(json.dumps, queries)) + "\n", "utf-8")
    lines = ([header] if header else []) + [f"{q}\t{d}\t{s}" for q, d, s in qrels]
    (tmp_path / "qrels" / "test.tsv").write_text("\n".join(lines) + "\n", "utf-8")
    return tmp_path


def test_happy_path(tmp_path):
    ds = load_dataset(make(tmp_path), "t")
    assert [d.id for d in ds.docs] == ["d1", "d2"]
    assert ds.query_ids == ["q1", "q2"]
    assert ds.docs[0].full_text == "T\nx"
    assert ds.docs[1].full_text == "y"          # empty title: no leading newline
    assert set(ds.file_sha256) == {"corpus.jsonl", "queries.jsonl", "qrels/test.tsv"}


def test_only_queries_with_qrels_are_evaluated(tmp_path):
    root = make(tmp_path, queries=[{"_id": "q1", "text": "a"}, {"_id": "q2", "text": "b"},
                                   {"_id": "zz", "text": "no qrels"}])
    assert load_dataset(root, "t").query_ids == ["q1", "q2"]


@pytest.mark.parametrize("kwargs,msg", [
    (dict(docs=[{"_id": "d1", "text": "a"}, {"_id": "d1", "text": "b"}]), "duplicate corpus"),
    (dict(docs=[{"_id": "d 1", "text": "a"}, {"_id": "d2", "text": "b"}]), "whitespace"),
    (dict(header=None), "header"),
    (dict(qrels=[("q1", "nope", 1), ("q2", "d2", 1)]), "unknown doc"),
    (dict(qrels=[("ghost", "d1", 1), ("q2", "d2", 1)]), "unknown query"),
    (dict(qrels=[("q1", "d1", 0), ("q2", "d2", 1)]), "no positive"),
    (dict(queries=[{"_id": "q1", "text": "same"}, {"_id": "q2", "text": "same"}]),
     "duplicate query text"),
    (dict(queries=[{"_id": "q1", "text": "a"}, {"_id": "q1", "text": "b"}]), "duplicate query _id"),
    (dict(qrels=[("q1", "d1", 1), ("q1", "d1", 1), ("q2", "d2", 1)]), "duplicate qrel"),
])
def test_validation_failures(tmp_path, kwargs, msg):
    with pytest.raises(DatasetError, match=msg):
        load_dataset(make(tmp_path, **kwargs), "t")


def test_hash_verification(tmp_path):
    root = make(tmp_path)
    good = {"corpus.jsonl": sha256_file(root / "corpus.jsonl")}
    assert verify_hashes(root, good) == good
    with pytest.raises(DatasetError, match="mismatch"):
        verify_hashes(root, {"corpus.jsonl": "0" * 64})
    with pytest.raises(DatasetError, match="missing"):
        verify_hashes(root, {"nope.jsonl": "0" * 64})
    with pytest.raises(DatasetError, match="mismatch"):
        load_dataset(root, "t", expected_sha256={"queries.jsonl": "0" * 64})


def test_sampler_matches_ke_formula():
    ids = [f"q{i}" for i in range(1000)]
    want = sorted(random.Random(20261017).sample(sorted(ids), 500))
    assert sample_query_ids(ids[::-1], 500, 20261017) == want       # input order irrelevant
    assert sample_query_ids(ids, None, 1) == sorted(ids)
    assert sample_query_ids(ids, 5000, 1) == sorted(ids)


@pytest.mark.parametrize("kwargs,msg", [
    (dict(docs=[{"_id": "d1", "text": 5}, {"_id": "d2", "text": "y"}]), "invalid text"),
    (dict(docs=[{"_id": "d1"}, {"_id": "d2", "text": "y"}]), "invalid text"),
    (dict(qrels=[("q1", "d1", -1), ("q2", "d2", 1)]), "negative grade"),
])
def test_ke_strict_text_and_grades(tmp_path, kwargs, msg):
    with pytest.raises(DatasetError, match=msg):
        load_dataset(make(tmp_path, **kwargs), "t")
