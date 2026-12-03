"""The cut op's index page writer against the engine's own (design 23.1 F1,
ruling 89): serving-roofline's dsa_pagewrite.page_write gives the uint8 index
pool the bytes kv_cache_append.scatter_rows gives it, every byte, run with
this tree's scatter_rows. serving-roofline keeps the same test against a
recorded copy of scatter_rows (tests/stock/streamindex_topk); the first test
here fails when this tree's files leave that copy, so a change on either side
fails one of them.

The serving-roofline tree comes from MK_SERVING_ROOFLINE or
TPU_MK_PROGRAM_ROOT (the folder holding bottomup/); without one the tests
skip.
"""

import hashlib
import importlib.util
import os
import sys

import pytest

jax = pytest.importorskip("jax")

ROOT = os.environ.get("MK_SERVING_ROOFLINE") or os.environ.get("TPU_MK_PROGRAM_ROOT")
HERE = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "src",
    "vllm_torchtpu",
    "kernels",
    "deepseek_v4",
    "streamindex_topk",
)
pytestmark = pytest.mark.skipif(
    not ROOT or not os.path.isfile(os.path.join(ROOT, "tests", "test_dsa_idxwrite.py")),
    reason="no serving-roofline tree with tests/test_dsa_idxwrite.py",
)


def _sr_test():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    spec = importlib.util.spec_from_file_location(
        "sr_test_dsa_idxwrite", os.path.join(ROOT, "tests", "test_dsa_idxwrite.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stock_files_equal_the_recorded_copy():
    """This tree's scatter_rows files are the copy serving-roofline tests."""
    sr = _sr_test()
    for nm, sha in sr.STOCK_SHA256.items():
        with open(os.path.join(HERE, nm), "rb") as f:
            got = hashlib.sha256(f.read()).hexdigest()
        assert got == sha, (
            f"{nm} differs from serving-roofline's recorded copy: rerun "
            "test_page_write_equals_this_trees_scatter_rows and refresh the copy"
        )


@pytest.mark.parametrize("case", ["il1", "il4"])
def test_page_write_equals_this_trees_scatter_rows(case, monkeypatch):
    """serving-roofline's equality test, with this tree's kv_cache_append as
    the engine's writer."""
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
        kv_cache_append,
    )

    sr = _sr_test()
    sr.test_page_write_equals_stock_scatter_rows(kv_cache_append, case)
