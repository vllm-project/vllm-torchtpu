# SPDX-License-Identifier: Apache-2.0
"""q38 HC2-B P-AR384: the B1 served form (Q38_FORM=b1, module root src/vllm_torchtpu/_forms/b1/vllm_torchtpu) carries the
same H8 row-cap port as src/ (T2B COLLHC d5e5597020: MAX_ROWS_LIMIT 384, explicit cap, rs / ag halves).

The behavioural checks live in tests/q38_t2b/test_tp8_h8_collhc.py and import the src/ copy. The b1 form is the copy the
B1 served engine imports, so this file pins the two copies byte for byte: a drift in either copy fails here, and the src/
checks then no longer speak for the b1 form. Pure file reads; no JAX.
"""
from __future__ import annotations

import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2] / "src" / "vllm_torchtpu"
B1 = ROOT / "_forms" / "b1" / "vllm_torchtpu"
FILES = (
    "kernels/collectives/tp8_hier_all_reduce.py",
    "kernels/collectives/tp8_ar_decode_fn.py",
    "layers/adapter/tp_ar_decode.py",
)


@pytest.mark.parametrize("rel", FILES)
def test_b1_form_copy_is_byte_identical(rel):
    assert (B1 / rel).read_bytes() == (ROOT / rel).read_bytes(), f"_forms/b1/{rel} differs from src/{rel}"


def test_b1_form_has_the_384_cap():
    text = (B1 / "kernels/collectives/tp8_hier_all_reduce.py").read_text()
    assert "\nMAX_ROWS_LIMIT = 384\n" in text
    assert "\nMAX_ROWS = 256\n" in text  # the default cap is unchanged
    fn = (B1 / "kernels/collectives/tp8_ar_decode_fn.py").read_text()
    assert "h8.MAX_ROWS_LIMIT" in fn and "max_rows=max_rows_" in fn
