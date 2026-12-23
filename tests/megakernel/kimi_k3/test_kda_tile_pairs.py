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
"""The KDA tile body's ``pair_bufs`` mode against the per-tile one (CPU, Pallas
TPU interpret mode), called as the stage KDA layer calls it: four head groups
in each unit's block of tiles (their order reversed every other unit), the
first computing every group's update rates, each passing its weights to the
next and the last continuing into the next unit, the tiles shared over grid
steps at odd boundaries, a partial last tile and a checkpoint, and a second
sequence starting at a pair's odd tile after a partial one."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k
from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_stage

pytestmark = pytest.mark.cpu_test

GROUPS, COUNT, WIDTH, HIDDEN = 4, 2, 384, 7168


def _kernel(
    seg_ref,
    hidden_ref,
    fb_ref,
    proj_ref,
    conv_ref,
    alog_ref,
    dt_ref,
    norm_ref,
    rec_in,
    hist_in,
    outw_ref,
    ratew_ref,
    attended_ref,
    rec_out,
    hist_out,
    rec_at,
    hist_at,
    partial_ref,
    *scratch,
    tiles,
    steps,
    units,
    paired,
):
    step = pl.program_id(0)
    unit, step = step // steps, step % steps
    pair_count = 3 + len(k.kda_pair_prepared_scratch_shapes(128))
    pair_bufs = scratch[-pair_count:] if paired else None
    scratch = scratch[:-pair_count] if paired else scratch
    *scratch, rate_w_vmem, rates_vmem = scratch
    weight_vmem, partial_bufs, partial_sems, rec_vmem, hist_vmem, *kda_scratch = scratch

    @pl.when((unit == 0) & (step == 0))
    def load_rate_weight():
        copy = pltpu.make_async_copy(ratew_ref, rate_w_vmem, kda_scratch[-1].at[0])
        copy.start()
        copy.wait()

    lo = step * GROUPS * tiles // steps
    hi = (step + 1) * GROUPS * tiles // steps

    @pl.loop(0, GROUPS)
    def head_group(order):
        def group(order):
            return jnp.where(unit % 2 == 0, order, GROUPS - 1 - order)

        g = group(order)
        begin = jnp.clip(lo - order * tiles, 0, tiles)
        end = jnp.clip(hi - order * tiles, 0, tiles)
        starts = (begin == 0) & (end > 0)
        base = unit * tiles
        heads = pl.ds(g * WIDTH, WIDTH)
        following = group(jnp.minimum(order + 1, GROUPS - 1))
        next_refs = tuple(
            family.at[following]
            for family in (fb_ref, proj_ref, conv_ref, alog_ref, dt_ref, norm_ref)
        )
        k.kda_prefill_tiled_body(
            hidden_ref,
            fb_ref.at[g],
            proj_ref.at[g],
            conv_ref.at[g],
            alog_ref.at[g],
            dt_ref.at[g],
            norm_ref.at[g],
            rec_in.at[:, g],
            hist_in.at[:, g],
            attended_ref.at[:, heads],
            rec_out.at[:, g],
            hist_out.at[:, g],
            *kda_scratch[:8],
            rec_vmem.at[g],
            hist_vmem.at[g],
            *kda_scratch[8:],
            tile=128,
            decay_lower_bound=-5.0,
            epsilon=1e-5,
            checkpoint=(rec_at.at[:, g], hist_at.at[:, g]),
            segments=(seg_ref, COUNT),
            tiles=(
                base + begin,
                base + end,
                starts & (unit == 0),
                (end == tiles) & (begin < end) & (unit == units - 1),
                (unit == 0) & (step == 0) & (order == 0),
                starts & ((unit == 0) | (order > 0)),
            ),
            block_tiles=(base, tiles),
            projection=(
                outw_ref.at[heads],
                weight_vmem,
                partial_ref.at[g],
                partial_bufs,
                partial_sems,
            ),
            rates=(rate_w_vmem, rates_vmem, order == 0, g, GROUPS, 0),
            next_group=(
                next_refs + (outw_ref.at[pl.ds(following * WIDTH, WIDTH)],),
                order < GROUPS - 1,
                order > 0,
                partial_ref.at[group(jnp.maximum(order - 1, 0))],
                (order == GROUPS - 1) & (unit < units - 1),
                (order == 0) & (unit > 0),
            ),
            pair_bufs=pair_bufs,
            pair_schedule=k.KdaPairSchedule(
                prefill_stage.KDA_EARLY_COLUMNS,
                prefill_stage.KDA_INPUT_BEHIND,
                prefill_stage.KDA_OUTPUT_BEHIND,
                prefill_stage.KDA_OUTPUT_LEAD,
                prefill_stage.KDA_EARLY_POPS_FIRST,
                prefill_stage.KDA_EARLY_POPS_AFTER,
            )
            if paired
            else None,
        )


def _run(inputs, rows, steps, paired, units=1):
    tiles = rows // 128 // units
    weights = (
        ((128, 384), jnp.bfloat16),
        ((HIDDEN, 1536), jnp.bfloat16),
        ((4, 3, 3, 128), jnp.float32),
        ((3, 1), jnp.float32),
        ((3, 128), jnp.float32),
        ((8, 128), jnp.float32),
    )
    kda_scratch = k.kda_prefill_tiled_scratch_shapes(
        HIDDEN + 128,
        128,
        *(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in weights),
    )
    scratch = (
        pltpu.VMEM((WIDTH, HIDDEN), jnp.bfloat16),
        pltpu.VMEM((2, 128, HIDDEN), jnp.bfloat16),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.VMEM((GROUPS, 3, 128, 128), jnp.float32),
        pltpu.VMEM((GROUPS, 3, 3, 3, 128), jnp.bfloat16),
        *kda_scratch[:8],
        *kda_scratch[10:],
        pltpu.VMEM((HIDDEN, 128), jnp.bfloat16),
        pltpu.VMEM((tiles * 128, 128), jnp.bfloat16),
    )
    if paired:
        scratch += (
            pltpu.VMEM((2, 128, 1536), jnp.bfloat16),
            pltpu.VMEM((2, 128, WIDTH), jnp.bfloat16),
            *k.kda_pair_prepared_scratch_shapes(128),
            pltpu.VMEM((3, 3, 3, 128), jnp.bfloat16),
        )
    state = (COUNT, GROUPS)
    out_shape = (
        jax.ShapeDtypeStruct((rows, GROUPS * WIDTH), jnp.bfloat16),
        jax.ShapeDtypeStruct((*state, 3, 128, 128), jnp.float32),
        jax.ShapeDtypeStruct((*state, 3, 3, 3, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((*state, 3, 128, 128), jnp.float32),
        jax.ShapeDtypeStruct((*state, 3, 3, 3, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((GROUPS, rows, HIDDEN), jnp.bfloat16),
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    with pltpu.force_tpu_interpret_mode():
        call = pl.pallas_call(
            functools.partial(
                _kernel, tiles=tiles, steps=steps, units=units, paired=paired
            ),
            out_shape=out_shape,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(units * steps,),
                in_specs=(hbm,) * (len(inputs) - 1),
                out_specs=(hbm,) * len(out_shape),
                scratch_shapes=scratch,
            ),
        )
        return [np.asarray(x.astype(jnp.float32)) for x in call(*inputs)]


@pytest.mark.parametrize(
    ("rows", "steps", "split", "units"),
    [(512, 5, 0, 1), (1024, 7, 0, 1), (512, 5, 384, 1), (1024, 5, 512, 2)],
)
def test_tile_pairs_match_single_tiles(rows, steps, split, units):
    rng = np.random.default_rng(0)

    def normal(shape, scale=1.0, dtype=jnp.bfloat16):
        return jnp.asarray(rng.standard_normal(shape) * scale, dtype)

    segments = np.zeros(5 * COUNT, np.int32)
    if split:  # a partial pair's even tile, then a sequence from its odd tile
        segments[:COUNT] = (0, split)
        segments[COUNT : 2 * COUNT] = (split - 12, rows - split - 12)
        segments[2 * COUNT : 3 * COUNT] = (128, 0)  # checkpoints
    else:
        segments[COUNT] = rows - 12  # the second slot unused
        segments[2 * COUNT] = 256  # a checkpoint
    inputs = (
        jnp.asarray(segments),
        normal((rows, HIDDEN + 128)),
        normal((GROUPS, 128, 384), 0.1),
        normal((GROUPS, HIDDEN, 1664), 0.02),
        normal((GROUPS, 4, 3, 3, 128), 0.5, jnp.float32),
        normal((GROUPS, 3, 1), 0.5, jnp.float32),
        normal((GROUPS, 3, 128), 0.5, jnp.float32),
        normal((GROUPS, 8, 128), 1.0, jnp.float32),
        normal((COUNT, GROUPS, 3, 128, 128), 0.1, jnp.float32),
        normal((COUNT, GROUPS, 3, 3, 3, 128)),
        normal((GROUPS * WIDTH, HIDDEN), 0.02),
        normal((HIDDEN, 128), 0.02),
    )
    single = _run(inputs, rows, steps, paired=False, units=units)
    pairs = _run(inputs, rows, steps, paired=True, units=units)
    for name, a, b in zip(
        ("attended", "rec", "hist", "rec_at", "hist_at", "partial"), single, pairs
    ):
        np.testing.assert_array_equal(a, b, err_msg=name)
