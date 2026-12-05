# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill record gather: the gate cases' numpy reference against
``physical_ids`` on CPU; on a TPU host ``gather_logical`` and ``physical_ids``
+ ``gather`` against the reference."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_gather as pg

from . import prefill_cases as cases

ID_OPERANDS = ("sel", "count", "split", "piece", "tables", "shift")


@pytest.mark.cpu_test
@pytest.mark.parametrize("layout", ["single", "packed"])
@pytest.mark.parametrize("banks", [1, 2])
def test_reference_matches_physical_ids(layout, banks):
    """The reference reads the records ``physical_ids`` addresses."""
    case = cases.gather_case(64, 8192, 64, banks, layout)
    ids = np.asarray(
        pg.physical_ids(
            *(jnp.asarray(case[k]) for k in ID_OPERANDS),
            page=cases.PAGE,
            pool_records=case["pool_records"],
        )
    )
    rows = np.concatenate(
        [np.asarray(case["pool_words"]), np.asarray(case["win_rec"])], axis=0
    )
    want = np.where((ids >= 0)[..., None], rows[np.maximum(ids, 0)], 0)
    words, _ = cases.gather_reference(case)
    np.testing.assert_array_equal(words, want)
    assert (case["piece"] < 0).any() == (layout == "packed")


@pytest.mark.parametrize("layout", ["single", "packed"])
@pytest.mark.parametrize("banks", [1, 2])
@pytest.mark.parametrize("prefix", [0, 8192])
def test_gather_logical_matches_reference(prefix, banks, layout):
    """``gather_logical`` (ids translated in the SparseCore gather) and
    ``physical_ids`` + ``gather`` against the numpy gather."""
    if jax.devices()[0].platform != "tpu":
        pytest.skip("SparseCore kernel")
    case = cases.gather_case(64, prefix, 64, banks, layout)
    id_ops = tuple(jnp.asarray(case[k]) for k in ID_OPERANDS)
    pool_records = case["pool_records"]
    word_banks, scale_banks = case["word_banks"], case["scale_banks"]
    want_w, want_s = cases.gather_reference(case)
    assert np.abs(want_s).max() > 0
    ids = jax.jit(
        functools.partial(pg.physical_ids, page=cases.PAGE, pool_records=pool_records)
    )(*id_ops)
    words, scales = jax.jit(pg.gather)(word_banks, scale_banks, ids)
    np.testing.assert_array_equal(np.asarray(words), want_w)
    np.testing.assert_array_equal(np.asarray(scales), want_s)
    logical = functools.partial(
        pg.gather_logical, page=cases.PAGE, pool_records=pool_records, return_ids=True
    )
    words, scales, logical_ids = jax.jit(logical)(word_banks, scale_banks, *id_ops)
    np.testing.assert_array_equal(np.asarray(logical_ids), np.asarray(ids))
    np.testing.assert_array_equal(np.asarray(words), want_w)
    np.testing.assert_array_equal(np.asarray(scales), want_s)
