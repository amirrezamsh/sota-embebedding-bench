"""configs/query_sets.yaml: named query-id lists (KE's 6,647 completed CSN queries) and how runs use them."""
import dataclasses
import json
from pathlib import Path

import pytest

from embbench import cli
from embbench import query_sets as Q
from embbench import system_runner as SR
from embbench.config import load_systems
from tests.test_llamaindex_system import StubEmbed, dcfg, make_ds   # noqa: F401
from tests.test_system_runner import factory, offline_tokenizer, ambient_grammars  # noqa: F401


def test_shipped_ke_6647_set_is_intact():
    qs = Q.load_query_sets()["ke-6647"]
    ids = Q.load_query_ids(qs)
    assert len(ids) == 6647 == qs.n_queries and ids == sorted(set(ids)) and qs.dataset == "csn-python"
    assert qs.key == "ke6647" and qs.source["ke_run"] == "codesearchnet-py-test-full-claude-sonnet-5-5-v5"
    labels = [r["label"] for r in qs.ke_reference]
    assert "KE bm25" in labels and "KE nimble k50 + gate" in labels
    best = max(qs.ke_reference, key=lambda r: r["ndcg_at_10"])
    assert best["label"] == "KE nimble k50 + gate" and best["ndcg_at_10"] == 0.7065     # as in KE's summary doc


def test_edited_or_wrong_sized_id_list_is_rejected(tmp_path):
    qs = dataclasses.replace(Q.load_query_sets()["ke-6647"], ids_file=str(tmp_path / "ids.txt"))
    ids = Q.load_query_ids(Q.load_query_sets()["ke-6647"])
    (tmp_path / "ids.txt").write_text("\n".join(ids) + "\n")
    assert Q.load_query_ids(qs) == ids                                              # same content: fine
    (tmp_path / "ids.txt").write_text("\n".join(ids[:-1]) + "\n")
    with pytest.raises(ValueError, match="6646 ids, expected 6647"):
        Q.load_query_ids(qs)
    (tmp_path / "ids.txt").write_text("\n".join(ids[:-1] + ["q99999"]) + "\n")      # right count, one id swapped
    with pytest.raises(ValueError, match="sha256"):
        Q.load_query_ids(qs)
    (tmp_path / "ids.txt").write_text("\n".join(ids[:-1] + [ids[0]]) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        Q.load_query_ids(qs)


def test_resolve_checks_dataset_and_evaluability():
    qs = Q.load_query_sets()["ke-6647"]
    with pytest.raises(ValueError, match="is for dataset 'csn-python'"):
        Q.resolve_ids(qs, "cosqa-dedup", [])
    with pytest.raises(ValueError, match="6647 ids are not evaluable"):
        Q.resolve_ids(qs, "csn-python", [])
    ids = Q.load_query_ids(qs)
    assert Q.resolve_ids(qs, "csn-python", set(ids) | {"extra"}) == ids


@pytest.fixture
def tiny_set(tmp_path, monkeypatch):
    """A 2-query set over the synthetic dataset (name 'syn'), registered in place of the real yaml."""
    ids = ["q1", "q3"]
    f = tmp_path / "ids.txt"
    f.write_text("\n".join(ids) + "\n")
    qs = Q.QuerySet(name="tiny", key="tk", dataset="syn", ids_file=str(f), n_queries=2, sha256=Q.ids_digest(ids))
    monkeypatch.setattr(Q, "load_query_sets", lambda: {"tiny": qs})
    return qs


def run_set(tmp_path, **kw):
    o = SR.SystemRunOptions(system="s", dataset="syn", results_root=tmp_path / "res", device="cpu",
                            query_set="tiny", **kw)
    return SR.run_system_experiment(o, load_systems()["llamaindex-default"], dcfg(),
                                    component_factory=factory(), dataset=make_ds(), verbose=False)


def test_run_on_a_query_set_scores_exactly_those_ids_under_one_named_row(tmp_path, tiny_set):
    r = run_set(tmp_path)
    assert list(r["summary"]) == ["llamaindex-default@tk"]                          # no bare / @100q rows
    assert sorted(r["per_query"]["llamaindex-default@tk"]) == ["q1", "q3"]
    p = r["protocol"]
    assert p["query_scope"] == "query-set:tiny" and p["queries"] == 2 and p["query_ids"] == ["q1", "q3"]
    assert sorted(r["qrels"]) == ["q1", "q3"] and r["queries_completed"] == 2


def test_query_set_with_smoke_takes_the_first_ids_and_is_flagged(tmp_path, tiny_set):
    r = run_set(tmp_path, query_limit=1)
    assert r["protocol"]["query_scope"] == "smoke-first-1-of-tiny" and r["protocol"]["query_ids"] == ["q1"]
    assert list(r["summary"]) == ["llamaindex-default"]                               # smoke rows keep the plain name


def test_unknown_query_set_and_wrong_dataset_fail_clearly(tmp_path, tiny_set, monkeypatch):
    o = SR.SystemRunOptions(system="s", dataset="syn", results_root=tmp_path, device="cpu", query_set="nope")
    with pytest.raises(ValueError, match="unknown query set 'nope'"):
        SR.choose_queries(make_ds(), dcfg(), o)
    wrong = dataclasses.replace(tiny_set, dataset="other")
    monkeypatch.setattr(Q, "load_query_sets", lambda: {"tiny": wrong})
    with pytest.raises(ValueError, match="is for dataset 'other'"):
        run_set(tmp_path)


def test_cli_query_set_needs_its_dataset_and_parses():
    a = cli.build_parser().parse_args(["run-system", "--system", "all", "--dataset", "csn-python",
                                       "--query-set", "ke-6647"])
    assert a.query_set == "ke-6647" and a.fn is cli.cmd_run_system
    with pytest.raises(SystemExit, match="belongs to dataset 'csn-python'"):
        cli.main(["run-system", "--system", "all", "--dataset", "cosqa-dedup", "--query-set", "ke-6647"])
    with pytest.raises(SystemExit, match="belongs to dataset 'csn-python'"):
        cli.main(["run-system", "--system", "all", "--dataset", "all", "--query-set", "ke-6647"])
    with pytest.raises(SystemExit, match="unknown query set"):
        cli.main(["run-system", "--system", "all", "--dataset", "csn-python", "--query-set", "typo"])


def test_cli_writes_a_set_run_to_its_own_folder_never_over_the_subset_run(tmp_path, monkeypatch, tiny_set):
    from embbench import config as C
    result = run_set(tmp_path)                                         # a real (stub-embedder) result dict
    real_ds = dataclasses.replace(tiny_set, dataset="csn-python")
    monkeypatch.setattr(Q, "load_query_sets", lambda: {"tiny": real_ds})
    monkeypatch.setattr(C, "results_root", lambda: tmp_path / "out")
    seen = []
    monkeypatch.setattr(SR, "run_system_experiment", lambda o, *a, **k: seen.append(o) or result)
    assert cli.main(["run-system", "--system", "llamaindex-default", "--dataset", "csn-python",
                     "--query-set", "tiny"]) == 0
    assert seen[0].query_set == "tiny"
    assert (tmp_path / "out" / "llamaindex-default__csn-python__primary__tiny"
            / "llamaindex-default__csn-python__primary__tiny.json").is_file()
    assert not (tmp_path / "out" / "llamaindex-default__csn-python__primary").exists()
    assert cli.main(["run-system", "--system", "llamaindex-default", "--dataset", "csn-python",
                     "--query-set", "tiny", "--smoke", "1"]) == 0
    assert (tmp_path / "out" / "llamaindex-default__csn-python__primary__tiny__smoke").is_dir()
