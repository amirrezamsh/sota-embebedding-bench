import json
import os
from pathlib import Path

import pytest

from embbench import cli
from embbench.config import load_datasets, load_models

DATA = Path(__file__).parents[1] / "datasets"


def test_parser_covers_plan_commands():
    p = cli.build_parser()
    for argv in (["verify-datasets"], ["download", "--models", "all"],
                 ["run", "--model", "all", "--dataset", "all"],
                 ["run", "--model", "m", "--dataset", "d", "--timing-only"],
                 ["smoke", "--model", "m"], ["report"]):
        assert p.parse_args(argv).fn


def test_names_validation():
    assert cli._names("all", {"a": 1, "b": 2}) == ["a", "b"]
    assert cli._names("a,b", {"a": 1, "b": 2}) == ["a", "b"]
    with pytest.raises(SystemExit):
        cli._names("zzz", {"a": 1})


@pytest.mark.skipif(not (DATA / "csn-python" / "corpus.jsonl").exists(), reason="no datasets")
def test_verify_datasets_real_data(monkeypatch, capsys):
    monkeypatch.setenv("EMBBENCH_DATA", str(DATA))
    assert cli.main(["verify-datasets"]) == 0
    assert "ALL DATASETS VERIFIED" in capsys.readouterr().out


def test_verify_datasets_aborts_on_tampered_data(tmp_path, monkeypatch, capsys):
    for name, d in load_datasets().items():
        (tmp_path / d.dir / "qrels").mkdir(parents=True)
        (tmp_path / d.dir / "corpus.jsonl").write_text('{"_id":"a","text":"b"}\n')
        (tmp_path / d.dir / "queries.jsonl").write_text('{"_id":"q","text":"b"}\n')
        (tmp_path / d.dir / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq\ta\t1\n")
    assert cli.main(["verify-datasets", "--data", str(tmp_path)]) == 1
    assert "hash mismatch" in capsys.readouterr().out


def test_all_ablations_defined_for_every_model_dataset_pair():
    from embbench.runner import VARIANTS, ablations_for
    for m in load_models().values():
        for d in load_datasets().values():
            for v in ablations_for(m, d):
                assert v in VARIANTS
    # SweRank gets the github_issue ablation; Qwen3 and SPLADE do not
    d = load_datasets()["cosqa-dedup"]
    assert "github_issue" in ablations_for(load_models()["swerank-embed-large"], d)
    assert "github_issue" not in ablations_for(load_models()["qwen3-embedding-8b"], d)
    assert "chunk4000" not in ablations_for(load_models()["qwen3-embedding-8b"], d)


def test_parser_has_system_commands():
    p = cli.build_parser()
    a = p.parse_args(["run-system", "--system", "all", "--dataset", "hdl-instantiation", "--device", "cpu", "--smoke", "5"])
    assert a.fn is cli.cmd_run_system and a.smoke == 5 and a.queries == "auto"
    a = p.parse_args(["download", "--models", "none", "--systems", "all"])
    assert cli._names(a.models, load_models()) == [] and len(cli._names(a.systems, __import__("embbench.config", fromlist=["x"]).load_systems())) == 2


def test_download_systems_only_does_not_touch_models(monkeypatch, capsys):
    from embbench import hub
    calls = {}
    monkeypatch.setattr(hub, "download_all", lambda cfgs: calls.setdefault("models", cfgs) and {})
    monkeypatch.setattr(hub, "download_systems", lambda cfgs: calls.setdefault("systems", [c.name for c in cfgs]) and {})
    assert cli.main(["download", "--models", "none", "--systems", "llamaindex-default"]) == 0
    assert "models" not in calls and calls["systems"] == ["llamaindex-default"]
