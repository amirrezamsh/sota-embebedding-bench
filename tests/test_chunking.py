import os
from pathlib import Path

import pytest

from embbench.chunking import chunk_text, is_code_docid, validate_chunking
from embbench.datasets import load_dataset


def test_short_text_single_chunk():
    ch = chunk_text("a.md", "hello world")
    assert len(ch) == 1 and ch[0].text == "hello world" and ch[0].start == 0


def test_empty_and_whitespace_yield_nothing():
    assert chunk_text("a", "") == []
    assert chunk_text("a", "   \n\n  ") == []


def test_chunks_cover_text_with_overlap_and_bounded_size():
    text = "\n\n".join(f"paragraph {i} " + "x" * 300 for i in range(40))
    ch = chunk_text("p", text, 2000, 200)
    assert len(ch) > 1
    assert ch[0].start == 0 and ch[-1].end == len(text)
    for a, b in zip(ch, ch[1:]):
        assert b.start < a.end                    # overlap
        assert b.start > a.start                  # progress
    assert all(len(c.text) <= 2000 for c in ch)
    assert all(c.text == text[c.start:c.end] for c in ch)


def test_utf8_byte_bound():
    ch = chunk_text("u", "é" * 5000, 2000, 200)
    assert all(len(c.text.encode()) <= 4000 for c in ch)


def test_ids_deterministic_and_path_dependent():
    t = "word " * 1000
    assert [c.id for c in chunk_text("a", t)] == [c.id for c in chunk_text("a", t)]
    assert chunk_text("a", t)[0].id != chunk_text("b", t)[0].id


def test_validation():
    with pytest.raises(ValueError):
        validate_chunking(100, 10)
    with pytest.raises(ValueError):
        validate_chunking(2000, 1000)


def test_is_code_docid():
    assert is_code_docid("data/x/axi.v") and is_code_docid("a/B.VHD") and is_code_docid("f.py")
    assert not is_code_docid("data/doc.pdf") and not is_code_docid("README.md")
    assert not is_code_docid("noext") and not is_code_docid("dir.v/file")


ROOT = Path(os.environ.get("EMBBENCH_DATA", Path(__file__).parents[1] / "datasets"))


@pytest.mark.skipif(not (ROOT / "hdl-instantiation" / "corpus.jsonl").exists(),
                    reason="datasets not present")
def test_hdl_noncode_chunk_count_matches_ke():
    """KE reports 3,254 passages = 196 Tree-sitter code chunks + 3,058 chunk_text passages (46 code
    modules, 73 non-code docs). A verbatim port must reproduce 3,058."""
    ds = load_dataset(ROOT / "hdl-instantiation", "hdl")
    code = [d for d in ds.docs if is_code_docid(d.id)]
    assert len(code) == 46
    n = sum(len(chunk_text(d.id, d.full_text, 2000, 200)) for d in ds.docs if not is_code_docid(d.id))
    assert n == 3254 - 196
