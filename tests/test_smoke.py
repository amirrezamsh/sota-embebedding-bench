from embbench.config import ModelConfig
from embbench import smoke
from tests.fakes import FakeDense, FakeSparse

CFG = ModelConfig(name="f", kind="dense", hf_id="f", revision="0" * 40,
                  query_template="Instruct: {task}\nQuery:{query}")


def test_generic_checks_pass_on_good_dense_encoder():
    res = smoke.run_generic(FakeDense(dim=4096, max_length=10**5), CFG)
    assert [r["name"] for r in res] == ["toy_ranking", "numerics", "batch_independence"]
    assert all(r["ok"] for r in res), res


def test_generic_checks_pass_on_sparse_encoder():
    res = smoke.run_generic(FakeSparse(vocab=65536, max_length=10**5),
                            ModelConfig(name="s", kind="sparse", hf_id="s", revision="0" * 40))
    assert all(r["ok"] for r in res), res


def test_batch_independence_detects_batch_dependent_encoder():
    class Leaky(FakeDense):
        def encode_batch(self, texts, is_query):
            out = super().encode_batch(texts, is_query)
            out[:, 0] += 0.5 * (len(texts) - 1)          # depends on batch size
            return out / (abs(out).sum(1, keepdims=True) + 1e-9)
    r = smoke.check_batch_independence(Leaky(dim=4096, max_length=10**5))
    assert not r["ok"]


def test_numerics_detects_unnormalised_and_nan():
    class Bad(FakeDense):
        def encode_batch(self, texts, is_query):
            return super().encode_batch(texts, is_query) * 3
    assert not smoke.check_numerics(Bad(dim=4096, max_length=10**5), CFG)["ok"]

    class Nan(FakeDense):
        def encode_batch(self, texts, is_query):
            o = super().encode_batch(texts, is_query)
            o[0, 0] = float("nan")
            return o
    assert not smoke.check_numerics(Nan(dim=4096, max_length=10**5), CFG)["ok"]


def test_toy_ranking_detects_wrong_ranking():
    class Const(FakeDense):
        def encode_batch(self, texts, is_query):
            import numpy as np
            o = np.zeros((len(texts), 8), dtype="float32")
            o[:, 0] = 1.0
            if not is_query:
                o[0, 0], o[0, 1] = 0.0, 1.0          # factorial doc orthogonal to the query
            return o
    assert not smoke.check_toy_ranking(Const(), CFG)["ok"]
