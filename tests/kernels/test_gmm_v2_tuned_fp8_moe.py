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
"""The grouped matmul's tuned FP8 MoE tiling and rhs-scale hoist are off
unless the caller passes gmm_v2's tuned_fp8_moe: other callers keep the default
tiles and the default order of scaling and accumulating.

The expected tiles are what calculate_tiling returns on TPU7x: the default ones
with tuned_fp8_moe off, the tuned schedule with it on."""

import inspect
from unittest.mock import Mock

import jax.numpy as jnp
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.megablox import gmm_v2, tuned_block_sizes

FP8 = jnp.float8_e4m3fn
VMEM = int(64 * 1024 * 1024 * 0.9)


@pytest.fixture(autouse=True)
def _tpu7x(monkeypatch):
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(gmm_v2.pltpu, "get_tpu_info", lambda: info)


def _tiles(rows, k, n, groups, fuse_act, tuned):
    """An FP8 MoE projection with per-channel weight scales and an fp8 lhs."""
    lhs = gmm_v2.InputConfigs(quant_dtype=FP8, quant_block_size=512, dtype=jnp.bfloat16)
    rhs = gmm_v2.InputConfigs(
        quant_dtype=FP8, quant_block_size=k, dtype=FP8, has_scale=True
    )
    dims = gmm_v2.Dimensions(
        size_m=rows,
        size_k=k,
        size_n=n,
        size_group=groups,
        size_lhs_group=groups,
        size_lhs_sublane=16,
    )
    t = gmm_v2.calculate_tiling(dims, lhs, rhs, VMEM, fuse_act, tuned)
    cfgs = gmm_v2.GmmConfigs(
        tiles=t,
        dims=dims,
        lhs_cfgs=lhs,
        rhs_cfgs=rhs,
        out_dtype=jnp.bfloat16,
        acc_dtype=jnp.bfloat16,
        zero_init=False,
        fuse_act=fuse_act,
        tuned_fp8_moe=tuned,
    )
    return (t.tile_m, t.tile_k, t.tile_n, t.bucket_base), gmm_v2.hoist_rhs_scale(cfgs)


# rows, (k, n), groups, fuse_act, default tiles, tuned tiles. Qwen3-30B-A3B's
# gate/up projection at TP8 (128 experts, 2 x 128 padded columns) for 16 and
# 64 tokens (fewer than 32 rows per group: 2 buckets); the same shapes at 64
# groups with 64 rows per group (4 buckets) and with 200 rows per group, fused
# (8 buckets) and not (tile_m doubled); Qwen3.5's gate/up at 80 expert slots
# for 8 tokens and its down projection at 64 slots for 16 tokens (one entry of
# each tuned table).
CASES = [
    (128, (2048, 256), 128, "silu", (128, 2048, 128, 128), (128, 2048, 128, 64)),
    (512, (2048, 256), 128, "silu", (512, 2048, 128, 128), (128, 2048, 128, 64)),
    (4096, (2048, 256), 64, None, (512, 2048, 256, 128), (256, 2048, 256, 64)),
    (12800, (2048, 256), 64, "silu", (512, 2048, 128, 128), (512, 2048, 128, 64)),
    (12800, (2048, 256), 64, None, (512, 2048, 256, 128), (512, 2048, 256, 128)),
    (80, (4096, 2048), 80, "silu", (80, 4096, 1024, 80), (64, 4096, 1024, 16)),
    (160, (1024, 4096), 64, None, (128, 1024, 4096, 128), (64, 1024, 4096, 32)),
]


def test_the_default_is_mains_tiling_and_order():
    for fn in (gmm_v2.gmm_v2, gmm_v2.calculate_tiling, gmm_v2.make_gmm_configs):
        assert inspect.signature(fn).parameters["tuned_fp8_moe"].default is False
    assert gmm_v2.GmmConfigs.__dataclass_fields__["tuned_fp8_moe"].default is False


@pytest.mark.parametrize("rows,kn,groups,fuse,main,_tuned", CASES)
def test_off_keeps_mains_tiles_and_scales_each_block(
    rows, kn, groups, fuse, main, _tuned
):
    tiles, hoist = _tiles(rows, *kn, groups, fuse, False)
    assert tiles == main
    assert hoist is False


@pytest.mark.parametrize("rows,kn,groups,fuse,_main,tuned", CASES)
def test_on_takes_the_tuned_tiles_and_hoists_the_scale(
    rows, kn, groups, fuse, _main, tuned
):
    tiles, hoist = _tiles(rows, *kn, groups, fuse, True)
    assert tiles == tuned
    # One per-channel rhs block spans the k tile, which holds several 512-wide
    # lhs blocks: the case where the hoist changes the bf16 rounding.
    assert hoist is True


def test_every_tuned_table_entry_is_a_row_count_gmm_v2_passes():
    """gmm_v2 pads the bf16 rows to their sublane tile before it asks for tiles,
    and an entry's bucket base must cover that tile, so a key that is not a
    multiple of it, or a smaller bucket base, could never be selected."""
    sublane = gmm_v2.pltpu.get_tpu_info().get_sublane_tiling(jnp.bfloat16)
    assert sublane == 16
    table = tuned_block_sizes.TUNED_FP8_MOE_TILES
    assert len(table) == 36
    for (rows, _, _, _), (tile_m, bucket_base) in table.items():
        assert gmm_v2.align_to(rows, sublane) == rows
        assert bucket_base >= sublane and tile_m <= rows


# rows, k, n, fuse_act: Qwen3.5's fused gate/up (k 4096, n 2048, SiLU) and down
# (k 1024, n 4096) projections at 80 rows, then that row count with another
# shape or activation.
@pytest.mark.parametrize(
    "rows,k,n,fuse,entry",
    [
        (80, 4096, 2048, "silu", (64, 16)),
        (80, 1024, 4096, None, (16, 16)),
        (80, 4096, 2048, "swigluoai", None),
        (80, 4096, 2048, None, None),
        (80, 1024, 4096, "silu", None),
        (80, 2048, 4096, None, None),
        (80, 1024, 2048, None, None),
        (48, 1024, 4096, None, None),
    ],
    ids=[
        "gate_up",
        "down",
        "gate_up_other_activation",
        "gate_up_unfused",
        "down_fused",
        "other_k",
        "other_n",
        "no_row_entry",
    ],
)
def test_the_tuned_tiles_are_keyed_on_rows_shape_and_activation(
    rows, k, n, fuse, entry
):
    """A table entry applies only to the projection it was tuned for: its row
    count, contracting and output widths, and fused activation."""
    assert tuned_block_sizes.get_tuned_fp8_moe_tiles(rows, k, n, fuse) == entry
    tiles, _ = _tiles(rows, k, n, 64, fuse, True)
    if entry is not None:
        assert (tiles[0], tiles[3]) == entry
    else:
        # The tuned regime's own tiles, not either 80-row entry.
        assert (tiles[0], tiles[3]) not in {(64, 16), (16, 16)}


def test_a_tuned_table_miss_is_logged_with_its_key(monkeypatch):
    """A shape without an entry takes the heuristic tiles and says so once,
    with its key; a shape with an entry logs nothing."""
    log = Mock()
    monkeypatch.setattr(tuned_block_sizes, "logger", log)
    assert tuned_block_sizes.get_tuned_fp8_moe_tiles(80, 1024, 4096, None) == (16, 16)
    log.warning_once.assert_not_called()
    assert tuned_block_sizes.get_tuned_fp8_moe_tiles(48, 1024, 4096, None) is None
    log.warning_once.assert_called_once()
    assert "(48, 1024, 4096, None)" in log.warning_once.call_args.args[0]


def test_a_tuned_entry_that_does_not_fit_is_logged(monkeypatch):
    """An entry calculate_tiling cannot take (here a tile taller than the
    rows) falls back to the heuristic tiles and says so once, with the entry
    and its key; an entry that fits logs nothing."""
    log = Mock()
    monkeypatch.setattr(gmm_v2, "logger", log)
    tiles, _ = _tiles(80, 1024, 4096, 64, None, True)
    assert (tiles[0], tiles[3]) == (16, 16)
    log.warning_once.assert_not_called()
    monkeypatch.setitem(
        tuned_block_sizes.TUNED_FP8_MOE_TILES, (80, 1024, 4096, None), (96, 16)
    )
    tiles, _ = _tiles(80, 1024, 4096, 64, None, True)
    assert (tiles[0], tiles[3]) != (96, 16)
    log.warning_once.assert_called_once()
    message = log.warning_once.call_args.args[0]
    assert "(96, 16)" in message and "(80, 1024, 4096, None)" in message
