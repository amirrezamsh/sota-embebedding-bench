import numpy as np

from embbench.encode import cache_key, encode_texts, plan_batches
from tests.fakes import FakeDense, FakeSparse


def test_plan_batches_respects_budget_and_covers_all():
    lengths = [5, 100, 3, 50, 50, 7, 1000, 2]
    batches = plan_batches(lengths, token_budget=120, max_batch=4)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(len(lengths)))
    for b in batches:
        mx = max(lengths[i] for i in b)
        assert len(b) == 1 or len(b) * mx <= 120
        assert len(b) <= 4
    assert batches[0] == [6]                      # longest first, over-budget item alone


def test_plan_batches_empty():
    assert plan_batches([], 100) == []


def test_encode_restores_input_order_and_is_batch_independent():
    texts = ["a b c", "x", "q w e r t y u", "hello world", "z z z z"]
    enc = FakeDense()
    out, stats = encode_texts(enc, texts, is_query=False, token_budget=8)
    assert stats.n_batches > 1
    ref = FakeDense().encode_batch(texts, False)      # one big batch
    assert np.allclose(out, ref)


def test_truncation_counted():
    enc = FakeDense(max_length=3)
    _, stats = encode_texts(enc, ["a b", "a b c d e", "a b c d"], is_query=False, token_budget=100)
    assert stats.n_truncated == 2


def test_cache_hit_and_checkpoint_resume(tmp_path):
    texts = [f"word{i} common" for i in range(10)]
    key = cache_key(model="m", n=10)
    enc = FakeDense()
    a, s1 = encode_texts(enc, texts, is_query=False, token_budget=6, cache_dir=tmp_path, key=key)
    assert not s1.from_cache
    enc2 = FakeDense()
    b, s2 = encode_texts(enc2, texts, is_query=False, token_budget=6, cache_dir=tmp_path, key=key)
    assert s2.from_cache and enc2.batches_seen == []
    assert np.array_equal(a, b)
    # bypassing the cache always re-encodes (timing pass)
    enc3 = FakeDense()
    encode_texts(enc3, texts, is_query=False, token_budget=6, cache_dir=tmp_path, key=key,
                 use_cache=False)
    assert enc3.batches_seen


def test_resume_after_crash(tmp_path):
    texts = [f"w{i} x" for i in range(9)]
    key = cache_key(model="crash")

    class Crashy(FakeDense):
        def encode_batch(self, t, q):
            if len(self.batches_seen) == 2:
                raise RuntimeError("boom")
            return super().encode_batch(t, q)

    try:
        encode_texts(Crashy(), texts, is_query=False, token_budget=4, cache_dir=tmp_path, key=key)
    except RuntimeError:
        pass
    good = FakeDense()
    out, stats = encode_texts(good, texts, is_query=False, token_budget=4, cache_dir=tmp_path,
                              key=key)
    assert stats.resumed_batches == 2
    assert np.allclose(out, FakeDense().encode_batch(texts, False))


def test_sparse_roundtrip(tmp_path):
    texts = ["a b", "c d e", "f"]
    key = cache_key(model="sp")
    a, _ = encode_texts(FakeSparse(), texts, is_query=True, token_budget=4, cache_dir=tmp_path,
                        key=key)
    b, s = encode_texts(FakeSparse(), texts, is_query=True, token_budget=4, cache_dir=tmp_path,
                        key=key)
    assert s.from_cache and (a != b).nnz == 0
    assert np.allclose(a.toarray(), FakeSparse().encode_batch(texts, True).toarray())
