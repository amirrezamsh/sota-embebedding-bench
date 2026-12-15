"""The real model loaders can only run on the server (torch + weights). Here we verify, with recording
stand-ins, exactly which arguments they hand to LlamaIndex: pinned local paths, instructions, no remote code."""
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("llama_index.core")

from embbench.config import load_systems  # noqa: E402
from embbench.systems import llamaindex_system as L  # noqa: E402


def test_embed_model_loader_arguments(monkeypatch):
    seen = {}

    class Rec:
        def __init__(self, **kw):
            seen.update(kw)

    mod = types.ModuleType("llama_index.embeddings.huggingface")
    mod.HuggingFaceEmbedding = Rec
    monkeypatch.setitem(sys.modules, "llama_index.embeddings.huggingface", mod)
    cfg = load_systems()["llamaindex-default"]
    L.load_embed_model(cfg, Path("/models/snap/5c38"), "cpu")
    assert seen["model_name"].replace("\\", "/") == "/models/snap/5c38"      # local pinned snapshot, not a hub id
    assert seen["trust_remote_code"] is False and seen["normalize"] is True
    assert seen["query_instruction"].startswith("Represent this sentence for searching")
    assert seen["text_instruction"] is None                                 # documents get no instruction
    assert seen["max_length"] == 512 and seen["embed_batch_size"] == 32 and seen["device"] == "cpu"


def test_llamaindex_cache_dir_is_writable_location_not_home(monkeypatch, tmp_path):
    """Container uid has no $HOME: LlamaIndex's default ~/.cache/llama_index -> PermissionError(13)."""
    seen = {}

    class Rec:
        def __init__(self, **kw):
            seen.update(kw)

    mod = types.ModuleType("llama_index.embeddings.huggingface")
    mod.HuggingFaceEmbedding = Rec
    monkeypatch.setitem(sys.modules, "llama_index.embeddings.huggingface", mod)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("LLAMA_INDEX_CACHE_DIR", raising=False)
    L.load_embed_model(load_systems()["llamaindex-default"], Path("/m/x"), "cpu")
    assert Path(seen["cache_folder"]) == tmp_path / "hf" / "llama_index" and Path(seen["cache_folder"]).is_dir()
    from llama_index.core.utils import get_cache_dir
    assert Path(get_cache_dir()) == tmp_path / "hf" / "llama_index"          # LlamaIndex itself now agrees
    monkeypatch.setenv("LLAMA_INDEX_CACHE_DIR", str(tmp_path / "custom"))      # an explicit setting wins
    assert L.llama_cache_dir() == str(tmp_path / "custom")


def test_reranker_loader_refuses_remote_code_and_checks_max_length(monkeypatch):
    seen = {}

    class Rec:
        def __init__(self, **kw):
            seen.update(kw)

    import llama_index.core.postprocessor as pp
    monkeypatch.setattr(pp, "SentenceTransformerRerank", Rec)
    cfg = load_systems()["llamaindex-code-hybrid-rerank"]
    L.load_reranker(cfg, Path("/models/snap/2cfc"), "cpu")
    assert seen["trust_remote_code"] is False                               # LlamaIndex defaults this to True
    assert seen["top_n"] == 50 and seen["model"].replace("\\", "/") == "/models/snap/2cfc"
    bad = load_systems()["llamaindex-code-hybrid-rerank"]
    object.__setattr__(bad, "reranker", {**bad.reranker, "max_length": 256})
    with pytest.raises(ValueError, match="hard-codes"):
        L.load_reranker(bad, Path("/x"), "cpu")


def test_system_configs_are_pinned_and_consistent():
    for s in load_systems().values():
        for _, rev in s.pinned_repos():
            assert len(rev) == 40 and int(rev, 16) >= 0
        assert s.embedding["max_length"] == 512
        assert s.chunker["kind"] in ("sentence", "code_aware") and s.retriever["kind"] in ("vector", "hybrid_rrf")
