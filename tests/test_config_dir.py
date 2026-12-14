"""Regression: inside the Docker image the package sits in site-packages, so the repo-relative lookup
(parents[2]/configs) pointed at /opt/conda/lib/python3.11/configs and verify-datasets crashed."""
import pytest

from embbench import config as C


def make_configs(root):
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "datasets.yaml").write_text("datasets: {}\n")
    return root / "configs"


def test_env_override_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBBENCH_CONFIG_DIR", str(tmp_path / "x"))
    assert C._config_dir() == tmp_path / "x"


def test_falls_back_to_later_candidate_when_repo_relative_path_is_wrong(tmp_path, monkeypatch):
    """Simulates the installed layout: the first candidate does not exist, /app/configs does."""
    monkeypatch.delenv("EMBBENCH_CONFIG_DIR", raising=False)
    app_configs = make_configs(tmp_path / "app")
    monkeypatch.setattr(C, "_candidate_dirs", lambda: [tmp_path / "site-packages" / "configs", app_configs])
    assert C._config_dir() == app_configs


def test_clear_error_when_nothing_found(tmp_path, monkeypatch):
    monkeypatch.delenv("EMBBENCH_CONFIG_DIR", raising=False)
    monkeypatch.setattr(C, "_candidate_dirs", lambda: [tmp_path / "a", tmp_path / "b"])
    with pytest.raises(FileNotFoundError, match="EMBBENCH_CONFIG_DIR"):
        C._config_dir()


def test_source_checkout_still_resolves_and_configs_load(monkeypatch):
    monkeypatch.delenv("EMBBENCH_CONFIG_DIR", raising=False)
    assert (C._config_dir() / "datasets.yaml").is_file()
    assert "hdl-instantiation" in C.load_datasets() and "qwen3-embedding-8b" in C.load_models()
