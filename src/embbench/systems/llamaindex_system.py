"""LlamaIndex retrieval system: chunk -> embed -> (hybrid) retrieve -> (rerank) -> document ranking.

Everything framework-specific lives here so the rest of the harness (dataset loading, metrics, reports,
timing) is reused unchanged. Heavy / model-dependent parts are injected (``embed_model``, ``reranker``,
``token_counter``) so the pipeline is unit-testable on CPU with stubs; the real components come from
``load_embed_model`` / ``load_reranker`` (server only).

Deliberate decisions, each guarded by a test:
* The document id is stored as node metadata but EXCLUDED from embedding and rerank text. LlamaIndex
  otherwise prepends node metadata to the text it embeds, which would leak file paths to this system only.
* The title is prepended to the text before chunking (title lands in the first chunk only), exactly like the
  other models and KE. CodeSplitter gets the RAW code (a title line breaks parsing); the title is then
  prepended to its first piece.
* No LLM is ever used: ``QueryFusionRetriever`` is given a MockLLM (it otherwise resolves an OpenAI LLM) and
  query rewriting is off (``num_queries=1``).
* Document score = max over its chunks (MaxP), same as the rest of the harness. After reranking, reranked
  documents rank above non-reranked ones; ties break by docid ascending.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from ..config import DatasetConfig, SystemConfig
from ..datasets import Dataset

# Same grammar choices as KE (formats.HDL_PARSER_SUFFIXES): SystemVerilog's grammar also parses Verilog.
EXT_LANGUAGE = {".v": "systemverilog", ".vh": "systemverilog", ".sv": "systemverilog",
                ".svh": "systemverilog", ".vhd": "vhdl", ".vhdl": "vhdl", ".py": "python"}
FULL_RANKING_MAX_DOCS = 1000      # corpora up to this size: rank every document (HDL has 119)
TOP_K_DOCS_LARGE = 100            # larger corpora: top 100 documents (enough for Recall@100)
DOC_ID_KEY = "docid"


def llama_cache_dir() -> str:
    """A writable cache dir for LlamaIndex. Its default is ``~/.cache/llama_index``, but the container runs as an
    arbitrary uid (EMBBENCH_UID) that has no home directory, so mkdir on ``/.cache`` fails with PermissionError(13).
    Honours an existing LLAMA_INDEX_CACHE_DIR; otherwise uses ``$HF_HOME/llama_index`` (the writable model volume)."""
    d = os.environ.get("LLAMA_INDEX_CACHE_DIR") or str(Path(os.environ.get("HF_HOME") or tempfile.gettempdir()) / "llama_index")
    os.environ["LLAMA_INDEX_CACHE_DIR"] = d
    Path(d).mkdir(parents=True, exist_ok=True)
    return d


def _has_multilinked_files(root: Path) -> bool:
    return any(p.is_file() and p.stat().st_nlink > 1 for p in root.rglob("*"))


def prepare_nltk_data() -> str | None:
    """Make LlamaIndex's bundled NLTK data readable by NLTK >= 3.10.

    LlamaIndex's SentenceSplitter reads NLTK data (stopwords, punkt) that ships inside the llama-index-core wheel.
    NLTK 3.10's path-security layer (``pathsec``) refuses any data file with more than one hard link. ``uv pip
    install`` hard-links files from its cache, so inside our Docker image every bundled file has ``st_nlink == 2`` and
    NLTK raises ``PermissionError: Security Violation [pathsec.open] ... refusing multiply-linked file``.

    If (and only if) the data directory contains such files, copy it to ``$HF_HOME/nltk_data`` (a real copy, one
    link per file) and point ``NLTK_DATA`` there. Returns the directory used, or None when nothing was needed.
    Must run before LlamaIndex first touches NLTK (it reads ``NLTK_DATA`` lazily at that point).
    """
    import llama_index.core

    llama_cache_dir()
    src = Path(os.environ["NLTK_DATA"]) if os.environ.get("NLTK_DATA") else \
        Path(llama_index.core.__file__).resolve().parent / "_static" / "nltk_cache"
    if not src.is_dir() or not _has_multilinked_files(src):
        return None
    base = Path(os.environ.get("HF_HOME") or tempfile.gettempdir())
    for dest in (base / "nltk_data", Path(tempfile.gettempdir()) / "embbench_nltk_data"):
        try:
            if not (dest.is_dir() and any(dest.iterdir()) and not _has_multilinked_files(dest)):
                tmp = dest.with_name(dest.name + f".tmp{os.getpid()}")
                shutil.rmtree(tmp, ignore_errors=True)
                shutil.copytree(src, tmp, symlinks=False)           # copy2 per file: new inode, st_nlink == 1
                shutil.rmtree(dest, ignore_errors=True)
                tmp.rename(dest)
            os.environ["NLTK_DATA"] = str(dest)
            return str(dest)
        except OSError:
            continue                                                 # unwritable location: try the next one
    raise RuntimeError(f"NLTK data under {src} has hard-linked files and no writable place to copy it to")


def language_for(doc_id: str, dcfg: DatasetConfig) -> str | None:
    """Tree-sitter language for a document, or None (use the sentence splitter)."""
    dot = doc_id.rfind(".")
    ext = doc_id[dot:].lower() if dot != -1 else ""
    return EXT_LANGUAGE.get(ext) or dcfg.code_language


@dataclass
class IndexStats:
    n_docs: int = 0
    n_nodes: int = 0
    docs_without_nodes: int = 0
    code_split_ok: int = 0
    code_split_fallback: int = 0
    tokens: int = 0
    truncated_nodes: int = 0
    chunk_seconds: float = 0.0
    index_seconds: float = 0.0


@dataclass
class LlamaIndexSystem:
    cfg: SystemConfig
    ds: Dataset
    dcfg: DatasetConfig
    embed_model: Any
    reranker: Any | None = None
    token_counter: Callable[[Sequence[str]], list[int]] | None = None
    stats: IndexStats = field(default_factory=IndexStats)
    nodes: list = field(default_factory=list)

    # ---- chunking -------------------------------------------------------------------------------
    def build_nodes(self) -> list:
        from llama_index.core.node_parser import CodeSplitter, SentenceSplitter
        from llama_index.core.schema import TextNode

        prepare_nltk_data()
        ch = self.cfg.chunker
        sentence = SentenceSplitter(chunk_size=ch["chunk_size"], chunk_overlap=ch["chunk_overlap"])
        code_aware = ch["kind"] == "code_aware"
        if code_aware:                                   # fail LOUDLY: a missing grammar must not become a fallback
            from .. import hub
            hub.require_tree_sitter({language_for(d.id, self.dcfg) for d in self.ds.docs if d.text.strip()})
        splitters: dict[str, Any] = {}
        t0 = time.perf_counter()
        nodes: list[TextNode] = []
        st = self.stats
        st.n_docs = len(self.ds.docs)

        for d in self.ds.docs:
            pieces: list[str] | None = None
            lang = language_for(d.id, self.dcfg) if code_aware else None
            if lang and d.text.strip():
                if lang not in splitters:           # outside the try: a broken splitter setup is an error, not a fallback
                    splitters[lang] = CodeSplitter(
                        language=lang, chunk_lines=ch["code_chunk_lines"],
                        chunk_lines_overlap=ch["code_chunk_lines_overlap"],
                        max_chars=ch["code_max_chars"])
                try:
                    pieces = [p for p in splitters[lang].split_text(d.text) if p.strip()]
                    if pieces and d.title.strip():
                        pieces[0] = d.title + "\n" + pieces[0]
                    st.code_split_ok += 1
                except Exception:           # unparsable file (e.g. vendor instantiation templates)
                    st.code_split_fallback += 1
                    pieces = None
            if pieces is None:
                pieces = [p for p in sentence.split_text(d.full_text) if p.strip()]
            if not pieces:
                st.docs_without_nodes += 1
            for i, text in enumerate(pieces):
                node = TextNode(text=text, id_=f"{d.id}#{i}", metadata={DOC_ID_KEY: d.id})
                node.excluded_embed_metadata_keys = [DOC_ID_KEY]     # no path leakage into embeddings
                node.excluded_llm_metadata_keys = [DOC_ID_KEY]
                nodes.append(node)
        st.chunk_seconds = time.perf_counter() - t0
        st.n_nodes = len(nodes)
        if self.token_counter and nodes:
            counts = self.token_counter([n.text for n in nodes])
            limit = self.cfg.embedding["max_length"]
            st.tokens = int(sum(min(c, limit) for c in counts))
            st.truncated_nodes = sum(1 for c in counts if c > limit)
        self.nodes = nodes
        return nodes

    # ---- index + retrievers ------------------------------------------------------------------------
    def build(self) -> IndexStats:
        """Chunk, embed and index the corpus. Always from scratch (this is the timed corpus pass)."""
        from llama_index.core import VectorStoreIndex

        self.build_nodes()
        if not self.nodes:
            raise ValueError("no nodes produced; empty corpus")
        t0 = time.perf_counter()
        self.index = VectorStoreIndex(self.nodes, embed_model=self.embed_model,
                                      show_progress=False)
        self._retriever = self._make_retriever()
        self.stats.index_seconds = time.perf_counter() - t0
        return self.stats

    def _candidates_k(self) -> int:
        k = self.cfg.retriever["candidate_chunks"]
        return len(self.nodes) if len(self.ds.docs) <= FULL_RANKING_MAX_DOCS else min(k, len(self.nodes))

    def _make_retriever(self):
        k = self._candidates_k()
        vector = self.index.as_retriever(similarity_top_k=k)
        kind = self.cfg.retriever["kind"]
        if kind == "vector":
            return vector
        if kind == "hybrid_rrf":
            from llama_index.core.llms import MockLLM
            from llama_index.core.retrievers import QueryFusionRetriever
            from llama_index.retrievers.bm25 import BM25Retriever

            bm25 = BM25Retriever.from_defaults(nodes=self.nodes, similarity_top_k=k)
            return QueryFusionRetriever([vector, bm25], similarity_top_k=k, num_queries=1,
                                        mode="reciprocal_rerank", use_async=False,
                                        llm=MockLLM())          # never an OpenAI LLM
        raise ValueError(f"unknown retriever kind {kind!r}")

    # ---- querying ---------------------------------------------------------------------------------
    def embed_query(self, query: str):
        return self.embed_model.get_query_embedding(query)

    def retrieve_chunks(self, query: str) -> tuple[list, list | None]:
        """(fused/vector candidates best-first, reranked candidates best-first or None)."""
        from llama_index.core.schema import QueryBundle

        fused = sorted(self._retriever.retrieve(query), key=lambda n: -(n.score or 0.0))
        if self.reranker is None:
            return fused, None
        top_n = self.cfg.reranker["top_n_in"]
        reranked = self.reranker.postprocess_nodes(fused[:top_n], query_bundle=QueryBundle(query))
        return fused, sorted(reranked, key=lambda n: -(n.score or 0.0))

    def rank_documents(self, fused: list, reranked: list | None) -> list[dict]:
        return rank_documents(fused, reranked, [d.id for d in self.ds.docs],
                              None if len(self.ds.docs) <= FULL_RANKING_MAX_DOCS else TOP_K_DOCS_LARGE)

    def search(self, query: str) -> list[dict]:
        fused, reranked = self.retrieve_chunks(query)
        return self.rank_documents(fused, reranked)


def _best_per_doc(nodes: Sequence) -> dict[str, float]:
    best: dict[str, float] = {}
    for n in nodes:
        did, s = n.node.metadata[DOC_ID_KEY], float(n.score or 0.0)
        if did not in best or s > best[did]:
            best[did] = s
    return best


def rank_documents(fused: Sequence, reranked: Sequence | None, all_doc_ids: Sequence[str],
                   depth: int | None) -> list[dict]:
    """Chunk candidates -> ranked document rows ``{"docid", "score"}`` (best first).

    Order: reranked docs (by reranker score), then the remaining retrieved docs (by retrieval score), then,
    when ``depth`` is None (full ranking), every other document by docid. Ties break by docid ascending.
    """
    rer = _best_per_doc(reranked) if reranked else {}
    ret = {d: s for d, s in _best_per_doc(fused).items() if d not in rer}
    rows = [{"docid": d, "score": s} for d, s in sorted(rer.items(), key=lambda x: (-x[1], x[0]))]
    rows += [{"docid": d, "score": s} for d, s in sorted(ret.items(), key=lambda x: (-x[1], x[0]))]
    if depth is None:
        seen = set(rer) | set(ret)
        rows += [{"docid": d, "score": 0.0} for d in sorted(all_doc_ids) if d not in seen]
    else:
        rows = rows[:depth]
    return rows


# ---- real components (server only; never imported by the CPU tests) ----------------------------------
def load_embed_model(cfg: SystemConfig, local_path: Path, device: str):
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    e = cfg.embedding
    return HuggingFaceEmbedding(
        model_name=str(local_path), device=device, max_length=e["max_length"], normalize=True,
        cache_folder=llama_cache_dir(),
        query_instruction=e.get("query_instruction"), text_instruction=e.get("text_instruction"),
        embed_batch_size=e["embed_batch_size"], trust_remote_code=False)


def load_reranker(cfg: SystemConfig, local_path: Path, device: str):
    from llama_index.core.postprocessor import SentenceTransformerRerank
    from llama_index.core.postprocessor.sbert_rerank import DEFAULT_SENTENCE_TRANSFORMER_MAX_LENGTH

    r = cfg.reranker
    llama_cache_dir()
    if r["max_length"] != DEFAULT_SENTENCE_TRANSFORMER_MAX_LENGTH:
        raise ValueError("LlamaIndex hard-codes the reranker max_length; config must match it")
    # NOTE: LlamaIndex defaults trust_remote_code=True here; we refuse remote code.
    return SentenceTransformerRerank(model=str(local_path), top_n=r["top_n_in"], device=device,
                                     trust_remote_code=False)


def make_token_counter(local_path: Path) -> Callable[[Sequence[str]], list[int]]:
    """Token counts with the embedder's own tokenizer (no truncation), to log truncation honestly."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(local_path))

    def count(texts: Sequence[str]) -> list[int]:
        enc = tok(list(texts), add_special_tokens=True, truncation=False, padding=False, verbose=False)
        return [len(x) for x in enc["input_ids"]]
    return count
