import hashlib
import re

import pytest

pytest.importorskip("llama_index.core")
pytest.importorskip("llama_index.retrievers.bm25")
pytest.importorskip("tree_sitter_language_pack")

import numpy as np  # noqa: E402
from llama_index.core.embeddings import BaseEmbedding  # noqa: E402
from llama_index.core.schema import MetadataMode  # noqa: E402
from llama_index.core.utils import set_global_tokenizer  # noqa: E402
from pydantic import PrivateAttr  # noqa: E402

from embbench.config import DatasetConfig, load_systems  # noqa: E402
from embbench.datasets import Dataset, Document  # noqa: E402
from embbench.systems.llamaindex_system import (LlamaIndexSystem, language_for,  # noqa: E402
                                                rank_documents)


@pytest.fixture(autouse=True)
def offline_tokenizer():
    """SentenceSplitter's default tokenizer (tiktoken) downloads its vocab on first use: keep tests offline."""
    set_global_tokenizer(lambda s: s.split())


@pytest.fixture(autouse=True)
def ambient_grammars(monkeypatch):
    """Unit tests use whatever grammars the machine already has; the volume-cache logic has its own tests
    (test_hub.py) and the tests below that need the real check replace this."""
    from embbench import hub
    monkeypatch.setattr(hub, "require_tree_sitter", lambda languages: sorted(x for x in languages if x))


class StubEmbed(BaseEmbedding):
    """Hashed bag-of-words stand-in for a real embedding model; records every text it embeds."""
    dim: int = 4096
    _seen: list = PrivateAttr(default_factory=list)

    def _emb(self, t):
        v = np.zeros(self.dim, dtype=np.float32)
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            v[int.from_bytes(hashlib.md5(w.encode()).digest()[:4], "little") % self.dim] += 1
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def _get_query_embedding(self, q):
        self._seen.append(("q", q))
        return self._emb(q)

    async def _aget_query_embedding(self, q):
        return self._get_query_embedding(q)

    def _get_text_embedding(self, t):
        self._seen.append(("d", t))
        return self._emb(t)


PY = "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)\n"
PY2 = "def reverse_string(s):\n    return s[::-1]\n"
VHDL = ("library ieee;\nuse ieee.std_logic_1164.all;\nentity uart is\n  port (clk : in std_logic);\n"
        "end entity uart;\narchitecture rtl of uart is\nbegin\nend architecture rtl;\n")
TEMPLATE = "```verilog\n\nuart_0 your_instance_name (\n  .clk(clk),\n  .rx(rx)\n);\n\n```\n"   # like the real Xilinx templates: fenced, bare instantiation
LONG_DOC = "\n\n".join(f"Paragraph {i} about uart baud rate generation and clock dividers. " * 3
                      for i in range(90))


def make_ds():
    docs = [Document("code/factorial.py", "factorial fn", PY),
            Document("code/reverse.py", "", PY2),
            Document("rtl/uart.vhd", "uart core", VHDL),
            Document("rtl/uart_tmpl.v", "uart template", TEMPLATE),
            Document("docs/uart_manual.md", "UART manual", LONG_DOC)]
    queries = {"q1": "compute factorial recursively", "q2": "reverse a string",
               "q3": "uart baud rate clock divider manual"}
    qrels = {"q1": {"code/factorial.py": 1}, "q2": {"code/reverse.py": 1},
             "q3": {"docs/uart_manual.md": 1}}
    return Dataset("syn", "test", docs, queries, qrels, {})


def dcfg(code_language=None):
    return DatasetConfig(name="syn", dir="syn", split="test", mode="chunk", task="t", sha256={},
                         code_language=code_language)


def system(name, embed=None, reranker=None, token_counter=None, **kw):
    return LlamaIndexSystem(cfg=load_systems()[name], ds=kw.pop("ds", make_ds()), dcfg=kw.pop("dcfg", dcfg()),
                            embed_model=embed or StubEmbed(), reranker=reranker, token_counter=token_counter)


def test_language_for():
    d = dcfg("python")
    assert language_for("a/b.v", d) == "systemverilog" and language_for("x.VHD", d) == "vhdl"
    assert language_for("opaque_id_17", d) == "python"          # CoSQA/CSN-style ids
    assert language_for("docs/readme.md", dcfg()) is None
    assert language_for("docs/readme.md", d) == "python"        # dataset default applies to non-code ext too


def test_default_system_retrieves_and_ranks_all_docs():
    s = system("llamaindex-default")
    s.build()
    rows = s.search("compute factorial recursively")
    assert [r["docid"] for r in rows][0] == "code/factorial.py"
    assert sorted(r["docid"] for r in rows) == sorted(d.id for d in s.ds.docs)   # full ranking (small corpus)


def test_doc_id_never_reaches_the_embedder_or_the_reranker_text():
    emb = StubEmbed()
    s = system("llamaindex-default", embed=emb)
    s.build()
    s.search("reverse a string")
    seen = " ".join(t for _, t in emb._seen)
    assert "reverse.py" not in seen and "uart_manual" not in seen and "code/" not in seen
    node = s.nodes[0]
    assert "code/" not in node.get_content(metadata_mode=MetadataMode.EMBED)
    assert node.metadata["docid"]            # still available for mapping chunks back to documents


def test_title_prepended_once_in_first_chunk_only():
    s = system("llamaindex-default")
    s.build_nodes()
    manual = [n for n in s.nodes if n.metadata["docid"] == "docs/uart_manual.md"]
    assert len(manual) > 1
    assert manual[0].text.startswith("UART manual\n") and not any("UART manual" in n.text for n in manual[1:])


def test_code_aware_splits_parsable_code_and_falls_back_on_templates():
    s = system("llamaindex-code-hybrid-rerank")
    s.build_nodes()
    assert s.stats.code_split_ok >= 3                      # 2 python + 1 vhdl
    assert s.stats.code_split_fallback == 1                # unparsable Verilog instantiation template
    tmpl = [n for n in s.nodes if n.metadata["docid"] == "rtl/uart_tmpl.v"]
    assert tmpl and "your_instance_name" in tmpl[0].text      # still indexed through the text splitter
    fact = [n for n in s.nodes if n.metadata["docid"] == "code/factorial.py"]
    assert fact[0].text.startswith("factorial fn\n")       # title kept, added AFTER parsing the raw code


def test_hybrid_runs_without_any_llm_or_openai(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = system("llamaindex-code-hybrid-rerank")
    s.build()
    rows = s.search("uart baud rate clock divider manual")
    assert rows[0]["docid"] == "docs/uart_manual.md"


class PromoteReranker:
    """Stand-in cross-encoder: gives the highest score to chunks of one chosen doc."""
    def __init__(self, docid):
        self.docid, self.calls = docid, []

    def postprocess_nodes(self, nodes, query_bundle=None):
        self.calls.append((len(nodes), query_bundle.query_str))
        out = []
        for n in nodes:
            n.score = 10.0 if n.node.metadata["docid"] == self.docid else 0.1
            out.append(n)
        return sorted(out, key=lambda n: -n.score)


def test_reranked_docs_rank_above_non_reranked_and_top_n_is_respected():
    rr = PromoteReranker("code/reverse.py")
    s = system("llamaindex-code-hybrid-rerank", reranker=rr)
    s.build()
    rows = s.search("compute factorial recursively")
    assert rows[0]["docid"] == "code/reverse.py"           # the reranker decides
    n_in, q = rr.calls[0]
    assert n_in <= s.cfg.reranker["top_n_in"] and q == "compute factorial recursively"
    assert sorted(r["docid"] for r in rows) == sorted(d.id for d in s.ds.docs)


class FakeNode:
    def __init__(self, docid, score):
        class N: pass
        self.node, self.score = N(), score
        self.node.metadata = {"docid": docid}


def test_rank_documents_tiers_ties_and_depth():
    fused = [FakeNode("b", 0.9), FakeNode("a", 0.9), FakeNode("c", 0.8), FakeNode("b", 0.1)]
    rer = [FakeNode("c", 5.0)]
    rows = rank_documents(fused, rer, ["a", "b", "c", "d", "e"], None)
    assert [r["docid"] for r in rows] == ["c", "a", "b", "d", "e"]     # reranked, then ties by docid, then unseen
    assert rank_documents(fused, None, ["a", "b", "c", "d"], 2) == [
        {"docid": "a", "score": 0.9}, {"docid": "b", "score": 0.9}]     # depth cuts, max over chunks, docid ties


def test_token_and_truncation_stats():
    counter = lambda texts: [len(t.split()) * 100 for t in texts]       # force > 512 on every non-trivial chunk
    s = system("llamaindex-default", token_counter=counter)
    s.build_nodes()
    assert s.stats.n_nodes == len(s.nodes) and s.stats.truncated_nodes > 0
    assert s.stats.tokens <= 512 * s.stats.n_nodes


def test_embedding_text_is_chunk_text_only():
    emb = StubEmbed()
    s = system("llamaindex-default", embed=emb)
    s.build()
    docs_embedded = {t for k, t in emb._seen if k == "d"}
    assert docs_embedded == {n.text for n in s.nodes}                   # nothing added, nothing missing


def test_code_aware_checks_grammars_for_exactly_the_languages_in_the_corpus(monkeypatch):
    from embbench import hub
    seen = {}
    monkeypatch.setattr(hub, "require_tree_sitter", lambda languages: seen.setdefault("langs", set(languages)))
    system("llamaindex-code-hybrid-rerank").build_nodes()
    assert seen["langs"] == {"python", "vhdl", "systemverilog", None}    # None = the .md manual (no grammar needed)
    seen.clear()
    system("llamaindex-default").build_nodes()
    assert not seen                                                       # sentence chunker never needs grammars


def test_missing_grammar_is_an_error_not_a_silent_text_fallback(monkeypatch):
    from embbench import hub

    def boom(languages):
        raise RuntimeError("tree-sitter grammar(s) ['python'] are not in /models/tree_sitter_language_pack")
    monkeypatch.setattr(hub, "require_tree_sitter", boom)
    s = system("llamaindex-code-hybrid-rerank")
    with pytest.raises(RuntimeError, match="not in /models/tree_sitter_language_pack"):
        s.build_nodes()
    assert s.stats.code_split_fallback == 0 and not s.nodes


def test_splitter_that_cannot_be_constructed_is_an_error_but_a_parse_failure_is_a_fallback(monkeypatch):
    import llama_index.core.node_parser as np_

    def bad_ctor(*a, **k):
        raise ValueError("Could not get parser for language python")      # what the container run printed 50 times
    monkeypatch.setattr(np_, "CodeSplitter", bad_ctor)
    s = system("llamaindex-code-hybrid-rerank")
    with pytest.raises(ValueError, match="Could not get parser"):
        s.build_nodes()
    assert s.stats.code_split_fallback == 0                               # NOT counted as "a file that did not parse"
