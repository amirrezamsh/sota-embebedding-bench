import numpy as np
import pytest
import scipy.sparse as sp

from embbench.search import (dense_scores, doc_rank_order, maxp, rank_documents, rank_row,
                             sparse_scores)


def test_maxp_groups_chunks():
    scores = np.array([[0.1, 0.9, 0.3, 0.2, 0.5]], dtype=np.float32)
    out = maxp(scores, np.array([0, 0, 1, 1, 1]), 3)
    assert out[0, 0] == pytest.approx(0.9)
    assert out[0, 1] == pytest.approx(0.5)
    assert out[0, 2] == -np.inf          # doc with no chunks ranks last


def test_maxp_identity_shortcut_and_validation():
    s = np.random.rand(2, 4).astype(np.float32)
    assert maxp(s, np.arange(4), 4) is s
    with pytest.raises(ValueError):
        maxp(s, np.array([0, 1, 0, 1]), 2)       # non-contiguous
    with pytest.raises(ValueError):
        maxp(s, np.array([0, 1]), 2)             # wrong width


def test_tie_break_is_ascending_docid():
    ids = ["b", "a", "c", "d"]
    tie = doc_rank_order(ids)
    scores = np.array([1.0, 1.0, 1.0, 0.5], dtype=np.float32)
    idx = rank_row(scores, tie, None)
    assert [ids[i] for i in idx] == ["a", "b", "c", "d"]


def test_topk_boundary_ties_resolved_by_docid():
    ids = ["d", "c", "b", "a", "z"]
    tie = doc_rank_order(ids)
    scores = np.array([0.5, 0.5, 0.5, 0.5, 0.9], dtype=np.float32)
    idx = rank_row(scores, tie, 3)
    # z first, then the two smallest docids among the four-way tie
    assert [ids[i] for i in idx] == ["z", "a", "b"]


def test_topk_matches_full_sort_prefix():
    rng = np.random.default_rng(0)
    ids = [f"doc{i:03d}" for i in rng.permutation(200)]
    scores = np.round(rng.random(200), 1).astype(np.float32)   # many ties
    tie = doc_rank_order(ids)
    full = rank_row(scores, tie, None)
    for k in (1, 10, 57, 199, 200, 500):
        assert list(rank_row(scores, tie, k)) == list(full[:k])


def test_rank_documents_returns_ids_and_scores():
    r = rank_documents(np.array([[0.2, 0.8]], dtype=np.float32), ["x", "y"], 1)
    assert r == [[("y", pytest.approx(0.8))]]


def test_dense_and_sparse_scores_agree():
    rng = np.random.default_rng(1)
    q = rng.random((3, 10)).astype(np.float32)
    c = rng.random((5, 10)).astype(np.float32)
    d = dense_scores(q, c)
    s = sparse_scores(sp.csr_matrix(q), sp.csr_matrix(c).T.tocsc())
    assert np.allclose(d, s, atol=1e-5)


def test_maxp_plus_top3():
    from embbench.search import maxp_plus_top3
    s = np.array([[0.9, 0.5, 0.1, 0.3]], dtype=np.float32)
    out = maxp_plus_top3(s, np.array([0, 0, 0, 1]), 3)
    assert out[0, 0] == pytest.approx(0.9 + 0.1 * np.mean([0.9, 0.5, 0.1]))
    assert out[0, 1] == pytest.approx(0.3 + 0.1 * 0.3)
    assert out[0, 2] == -np.inf
