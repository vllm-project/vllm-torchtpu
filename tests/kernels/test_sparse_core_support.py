# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Which TPUs the SparseCore kernels target, and their TensorCore fallback."""

from unittest import mock

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.sparse_core import ragged_gather_v2 as ragged_gather_v2_mod
from vllm_torchtpu.kernels.sparse_core import support
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2 import config, wrapper


@pytest.mark.parametrize(
    ("chip", "expected"),
    [
        (pltpu.ChipVersion.TPU_V5P, True),
        (pltpu.ChipVersion.TPU_V6E, True),
        (pltpu.ChipVersion.TPU_7, True),
        (pltpu.ChipVersion.TPU_7X, True),
        (pltpu.ChipVersion.TPU_V5E, False),  # No SparseCore.
        (pltpu.ChipVersion.TPU_8I, False),  # Not validated.
        (pltpu.ChipVersion.TPU_8T, False),  # Not validated.
    ],
)
def test_get_sparse_core_info(chip, expected):
    info = pltpu.get_tpu_info_for_chip(chip, 1)
    sc_info = support.get_sparse_core_info(info)
    assert (sc_info is not None) is expected
    if expected:
        assert sc_info is info.sparse_core


@pytest.mark.parametrize(
    ("chip", "logs"),
    [
        (pltpu.ChipVersion.TPU_8I, True),  # SparseCore, not validated.
        (pltpu.ChipVersion.TPU_V5E, False),  # No SparseCore.
        (pltpu.ChipVersion.TPU_7X, False),  # Validated.
    ],
)
def test_get_sparse_core_info_logs_fallback(monkeypatch, chip, logs):
    logger = mock.Mock()
    monkeypatch.setattr(support, "logger", logger)
    support.get_sparse_core_info(pltpu.get_tpu_info_for_chip(chip, 1))
    if logs:
        logger.info_once.assert_called_once()
        msg, logged_chip = logger.info_once.call_args.args
        assert "falling back to TensorCore" in msg
        assert logged_chip == chip
    else:
        logger.info_once.assert_not_called()


def test_get_sparse_core_info_reads_current_tpu(monkeypatch):
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(support.pltpu, "get_tpu_info", lambda: info)
    assert support.get_sparse_core_info() is info.sparse_core


def test_get_sparse_core_info_on_non_tpu_host(monkeypatch):
    def _raise():
        raise ValueError("Unsupported TPU device kind: cpu")

    monkeypatch.setattr(support.pltpu, "get_tpu_info", _raise)
    assert support.get_sparse_core_info() is None


def test_ragged_gather_v2_falls_back_on_unvalidated_chip(monkeypatch):
    # TPU8i reports a SparseCore, but these kernels are not validated on it.
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_8I, 1)
    assert info.sparse_core is not None
    monkeypatch.setattr(support.pltpu, "get_tpu_info", lambda: info)
    x = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)
    indices = jnp.array([3, 1, 7, 0], dtype=jnp.int32)

    out = ragged_gather_v2_mod.ragged_gather_v2(
        x, indices, jnp.array([0], jnp.int32), jnp.array([4], jnp.int32)
    )

    np.testing.assert_array_equal(np.asarray(out), np.asarray(x)[[3, 1, 7, 0]])


@pytest.mark.parametrize("invalid", [(), (3084,)], ids=["all_valid", "one_invalid"])
def test_ragged_gather_reduce_v2_padded_reads_stay_in_routes(invalid):
    # 1026 tokens at top-4 on TPU7x: the last of four row partitions holds 1020
    # routes (1019 valid with route 3084 invalid), read in whole row chunks as
    # 1024, past the 4104 routes.
    routes = 1026 * 4
    cfg = config.Config(
        input_size=routes,
        hidden_size=4096,
        source_rows=routes,
        reduce_group_size=4,
        in_dtype=jnp.bfloat16,
        core_axis_name="core",
        subcore_axis_name="subcore",
        tpu_info=pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    mask = np.arange(cfg.padded_input_size) < routes
    mask[list(invalid)] = False
    scalar, _ = wrapper._preprocess_scalar_data(
        jnp.arange(routes, dtype=jnp.int32), jnp.asarray(mask), cfg
    )
    num_partitions, chunk = cfg.num_row_partitions, cfg.row_chunk_size
    slots = np.asarray(scalar.sorted_by_validity).reshape(num_partitions, -1)
    valid = np.asarray(scalar.num_src_rows_per_row_partition)[:num_partitions]
    for p, rows in enumerate(valid.tolist()):
        start = p * cfg.row_partition_size
        want = start + np.flatnonzero(mask[start : start + cfg.row_partition_size])
        reads = slots[p, : -(-rows // chunk) * chunk]
        np.testing.assert_array_equal(reads[:rows], want)
        assert reads.min() >= 0 and reads.max() < routes, (p, reads.max())
