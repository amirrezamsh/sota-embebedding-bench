import pytest

from embbench.timing import PreflightError, percentiles, preflight_vram, timed


def test_percentiles():
    p = percentiles([0.001, 0.002, 0.003, 0.004, 0.100])
    assert p["n"] == 5 and p["p50_ms"] == pytest.approx(3.0)
    assert p["max_ms"] == pytest.approx(100.0)
    assert percentiles([]) == {"n": 0}


def test_timed_measures_nonnegative():
    with timed() as t:
        sum(range(1000))
    assert t.seconds >= 0


SNAP = {"gpus": [{"index": 0, "name": "X", "driver": "1", "total_mib": 24576, "used_mib": 20000,
                  "free_mib": 4576}], "compute_apps": ["123, ollama, 20000"]}


def test_preflight_aborts_when_vram_held_by_other_process():
    with pytest.raises(PreflightError, match="Ollama"):
        preflight_vram(16, snapshot=SNAP)


def test_preflight_non_strict_warns(capsys):
    preflight_vram(16, strict=False, snapshot=SNAP)
    assert "WARNING" in capsys.readouterr().err


def test_preflight_passes_with_free_gpu():
    snap = {"gpus": [{**SNAP["gpus"][0], "used_mib": 100, "free_mib": 24000}], "compute_apps": []}
    assert preflight_vram(16, snapshot=snap) is snap


def test_preflight_requires_gpu():
    with pytest.raises(PreflightError, match="no GPU"):
        preflight_vram(16, snapshot={})
