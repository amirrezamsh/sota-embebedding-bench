"""Parity with Knowledge Explorer's evaluated query sets (ids copied from KE protocol files).

Needs the real datasets under ./datasets (or $EMBBENCH_DATA); skipped otherwise.
"""
import json
import os
from pathlib import Path

import pytest

from embbench.config import load_datasets
from embbench.datasets import load_dataset

FIX = json.loads((Path(__file__).parent / "fixtures" / "ke_query_ids.json").read_text("utf-8"))
ROOT = Path(os.environ.get("EMBBENCH_DATA", Path(__file__).parents[1] / "datasets"))
needs_data = pytest.mark.skipif(not (ROOT / "csn-python" / "corpus.jsonl").exists(),
                                reason="datasets not present")


def _load(name):
    c = load_datasets()[name]
    return c, load_dataset(ROOT / c.dir, name, c.split, expected_sha256=c.sha256)


@needs_data
@pytest.mark.parametrize("name", ["hdl-instantiation", "cosqa-dedup"])
def test_full_query_set_equals_ke(name):
    _, ds = _load(name)
    assert ds.query_ids == FIX[name]["query_ids"]


@needs_data
def test_csn_100_subset_equals_ke_v5_run():
    c, ds = _load("csn-python")
    sub = next(s for s in c.subsets if s["limit"] == 100)
    assert ds.subset_query_ids(sub["limit"], sub["seed"]) == FIX["csn-python-100"]["query_ids"]


@needs_data
def test_csn_full_set_size_and_500_subset_is_distinct_sample():
    c, ds = _load("csn-python")
    assert len(ds.queries) == 21127
    s500 = ds.subset_query_ids(500, 20261017)
    assert len(s500) == 500 and set(s500) != set(FIX["csn-python-100"]["query_ids"])
