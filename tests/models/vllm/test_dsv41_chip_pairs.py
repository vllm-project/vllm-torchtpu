# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The static chip-pair table the paired output projection selects from."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.collectives.util import chip_mate
from vllm_torchtpu.kernels.deepseek_v41 import output_projection
from vllm_torchtpu.models.vllm.deepseek_v41.common.chip_groups import (
    chip_groups,
    pair_table,
)

pytestmark = pytest.mark.cpu_test


def _devices(coords):
    return [SimpleNamespace(coords=c) for c in coords]


def test_pair_table_of_chip_groups():
    # Mesh order interleaves the chips, as an EP mesh in rank order may.
    devices = _devices(
        [(0, 0, 0), (0, 0, 0), (0, 1, 0), (0, 1, 0)]
        + [(1, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 0)]
    )
    devices[2], devices[4] = devices[4], devices[2]
    groups = chip_groups(devices)
    assert groups == ((0, 1), (3, 4), (2, 5), (6, 7))
    assert pair_table(groups) == (
        (1, 0),
        (0, 1),
        (5, 0),
        (4, 0),
        (3, 1),
        (2, 1),
        (7, 0),
        (6, 1),
    )


def test_chip_groups_refuse_a_single_core_chip():
    with pytest.raises(ValueError):
        chip_groups(_devices([(0, 0, 0), (0, 0, 0), (1, 0, 0)]))


def test_pair_table_refuses_groups_that_are_not_pairs():
    with pytest.raises(ValueError):
        pair_table(((0, 1, 2, 3),))


def test_chip_mate_selects_every_rank():
    pairs = pair_table(((0, 1), (4, 5), (2, 3), (6, 7)))
    select = jax.jit(lambda me: jnp.stack(chip_mate(me, pairs)))
    for rank, entry in enumerate(pairs):
        assert tuple(int(v) for v in select(jnp.int32(rank))) == entry


def test_pair_head_columns_are_each_halfs_first_groups():
    width = 8192 // 8
    heads = [output_projection.pair_head_columns(half) for half in (0, 1)]
    assert heads == [
        (0, output_projection.PAIR_HEAD_GROUPS * width),
        (4 * width, (4 + output_projection.PAIR_HEAD_GROUPS) * width),
    ]
