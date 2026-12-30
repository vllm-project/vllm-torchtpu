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
"""GDN v3 verify-window tiles at a served unified-pool geometry.

One TP4 core of Qwen3.8 (4 kq / 32 v heads, head dim 128) on an fp8 pool
of 512-byte token rows with a bf16 recurrent state: one checkpoint is 2048
token rows (1 MiB) followed by the fp32 conv state, in blocks of 2304 rows
(the conv region holds the conv state widened by three drafts), so several
sequences fit in one verify tile. window_tile must reproduce
wrapper.inner_kernel bit for bit, outputs and every pool byte, including
partial windows, padded and fresh slots, prefill chunks after the windowed
segment, and rollback across steps; and so at the other head geometries,
state dtypes and window sizes it admits.
"""

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.qwen3_5.experimental.kernels.gdn import config, wrapper

pytestmark = pytest.mark.tpu_test

N_KQ, N_V, D, KERNEL_SIZE = 4, 32, 128, 4
DIM = N_KQ * D * 2 + N_V * D
ROW = (4, 128)  # one 512-byte fp8 token row
BLOCK_ROWS = 2304
SEQS = 12


class Geometry(NamedTuple):
    """The GDN heads of one core."""

    n_kq: int
    n_v: int

    @property
    def dim(self) -> int:
        return (2 * self.n_kq + self.n_v) * D


SERVED = Geometry(N_KQ, N_V)


def _pool(seed: int, num_blocks: int, block_rows: int = BLOCK_ROWS) -> jax.Array:
    """fp8 pool whose bytes read back as small finite bf16 and fp32
    values."""
    rng = np.random.default_rng(seed)
    shape = (num_blocks, block_rows, *ROW)
    raw = rng.integers(0, 0x3B, size=shape, dtype=np.uint8)
    raw |= (rng.integers(0, 2, size=raw.shape, dtype=np.uint8) << 7).astype(np.uint8)
    return jax.lax.bitcast_convert_type(jnp.asarray(raw), jnp.float8_e4m3fn)


def _weights(seed: int, geo: Geometry = SERVED, conv_bias: bool = False) -> dict:
    keys = iter(jax.random.split(jax.random.key(seed), 3))
    bias = None
    if conv_bias:
        bias = 0.5 * jax.random.normal(jax.random.key(seed + 1), (geo.dim,))
        bias = bias.astype(jnp.bfloat16)
    return dict(
        conv_weight=(
            0.5 * jax.random.normal(next(keys), (geo.dim, 1, KERNEL_SIZE))
        ).astype(jnp.bfloat16),
        conv_bias=bias,
        a_log=jax.random.normal(next(keys), (geo.n_v,)),
        dt_bias=jax.random.normal(next(keys), (geo.n_v,)),
    )


def _step(
    seed: int,
    num_spec: int,
    lens,
    dist,
    fresh=(),
    offsets=None,
    num_tokens=None,
    geo: Geometry = SERVED,
) -> dict:
    """One call's activations and metadata; `lens` are tokens per sequence."""
    window = num_spec + 1
    seqs = len(lens)
    lens = np.asarray(lens)
    live = np.arange(seqs) < dist[-1]
    qsl = np.zeros(seqs + 1, np.int32)
    qsl[1:] = np.cumsum(np.where(live, lens, 0))
    num_tokens = int(qsl[-1]) if num_tokens is None else num_tokens
    history = np.where(np.isin(np.arange(seqs), fresh), 0, 1000)
    keys = iter(jax.random.split(jax.random.key(seed), 3))
    step = dict(
        qkv=jax.random.normal(next(keys), (num_tokens, geo.dim)).astype(jnp.bfloat16),
        b=jax.random.normal(next(keys), (num_tokens, geo.n_v)).astype(jnp.bfloat16),
        a=jax.random.normal(next(keys), (num_tokens, geo.n_v)).astype(jnp.bfloat16),
        query_start_loc=jnp.asarray(qsl),
        distribution=jnp.asarray(dist, jnp.int32),
        seq_lens=jnp.asarray(np.where(live, history + lens, 0), jnp.int32),
        state_indices=jnp.asarray(1 + np.arange(seqs) * window, jnp.int32),
        num_spec_tokens=num_spec,
    )
    if num_spec:
        # Checkpoint blocks of a sequence deliberately not in window order.
        ckpts = 1 + np.arange(seqs)[:, None] * window + np.arange(window)[::-1]
        step["ckpt_indices"] = jnp.asarray(ckpts, jnp.int32)
        step["read_offsets"] = jnp.asarray(
            np.zeros(seqs) if offsets is None else offsets, jnp.int32
        )
    return step


def _call(marks: dict[str, bool] | None, **args):
    """Runs fused_conv1d_gdn. Each of `marks`, a kernel-name part such as
    "wt" (window_tile computes the verify windows), must first appear in the
    name of a kernel in the call's trace if True, and in none if False."""
    if marks is not None:
        eqns = wrapper.fused_conv1d_gdn.trace(**args).jaxpr.eqns
        names = [eqn.params["name"] for eqn in eqns if "pallas" in eqn.primitive.name]
        for mark, present in marks.items():
            assert any(f"_{mark}" in name for name in names) is present, (mark, names)
    return wrapper.fused_conv1d_gdn(**args)


def _pooled_call(
    pool,
    step,
    weights,
    geo: Geometry = SERVED,
    recurrent_dtype=jnp.bfloat16,
    marks: dict[str, bool] | None = None,
):
    return _call(
        marks,
        states=pool,
        n_kq=geo.n_kq,
        n_v=geo.n_v,
        d_k=D,
        d_v=D,
        kernel_size=KERNEL_SIZE,
        recurrent_dtype=jnp.dtype(recurrent_dtype),
        conv_dtype=jnp.dtype(jnp.float32),
        **step,
        **weights,
    )


def _dense_call(
    states, step, weights, geo: Geometry = SERVED, marks: dict[str, bool] | None = None
):
    step = dict(step)
    # Dense spec decoding addresses checkpoints as base slot + position.
    step.pop("ckpt_indices", None)
    return _call(
        marks,
        states=states,
        n_kq=geo.n_kq,
        n_v=geo.n_v,
        d_k=D,
        d_v=D,
        kernel_size=KERNEL_SIZE,
        **step,
        **weights,
    )


def _dense_states(seed: int, slots: int, geo: Geometry, state_dtype) -> tuple:
    keys = iter(jax.random.split(jax.random.key(seed), 2))
    return (
        0.5 * jax.random.normal(next(keys), (slots, KERNEL_SIZE - 1, geo.dim)),
        (0.1 * jax.random.normal(next(keys), (slots, geo.n_v, D, D))).astype(
            state_dtype
        ),
    )


def _assert_same(got, want, what):
    for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        g, w = np.asarray(g), np.asarray(w)
        np.testing.assert_array_equal(g.view(np.uint8), w.view(np.uint8), err_msg=what)


W = 4  # 3-token drafts
SCHEDULES = {
    # Full windows, then mixed acceptance rolls each sequence back to a
    # different checkpoint, then full windows again.
    "verify_full": (
        3,
        [
            dict(lens=[W] * SEQS, dist=(SEQS,) * 3),
            dict(lens=[W] * SEQS, dist=(SEQS,) * 3, offsets=np.arange(SEQS) % W),
            dict(lens=[W] * SEQS, dist=(SEQS,) * 3, offsets=np.arange(SEQS) * 3 % W),
        ],
    ),
    # 1-4 token windows, a fresh slot, and padded slots past the live ones.
    "verify_partial": (
        3,
        [
            dict(
                lens=[4, 1, 3, 2, 4, 4, 1, 2, 3, 4, 4, 4],
                dist=(9, 9, 9),
                fresh=(4,),
                num_tokens=48,
            ),
            dict(
                lens=[2, 4, 1, 4, 3, 1, 4, 2, 4, 4, 4, 4],
                dist=(10, 10, 10),
                offsets=[3, 0, 2, 1, 2, 0, 0, 1, 3, 0, 0, 0],
                num_tokens=48,
            ),
        ],
    ),
    # Verify windows followed by prefill chunks in the PER_SEQ segment.
    "verify_prefill": (
        3,
        [
            dict(
                lens=[4, 2, 4, 1, 3, 4, 37, 70],
                dist=(6, 8, 8),
                fresh=(7,),
                num_tokens=128,
            ),
            dict(
                lens=[4, 4, 1, 4, 2, 4, 4, 12],
                dist=(7, 8, 8),
                offsets=[1, 3, 0, 0, 2, 0, 0, 0],
                num_tokens=128,
            ),
        ],
    ),
    # One-token decode: full batch, then padded slots and a fresh one.
    "decode": (
        0,
        [
            dict(lens=[1] * SEQS, dist=(SEQS,) * 3),
            dict(lens=[1] * SEQS, dist=(10, 10, 10), fresh=(3,), num_tokens=SEQS),
            dict(lens=[1] * 6 + [9, 33], dist=(6, 8, 8), num_tokens=48),
        ],
    ),
    # The 4-host operating point: 24 sequences per engine, full windows,
    # then every rollback offset.
    "verify_served": (
        3,
        [
            dict(lens=[W] * 24, dist=(24,) * 3),
            dict(lens=[W] * 24, dist=(24,) * 3, offsets=np.arange(24) % W),
        ],
    ),
    # An odd live count leaves a padded slot in the last tile; a lone live
    # sequence pads the only tile. Like the served request arrays, the
    # per-sequence arrays cover whole tiles.
    "verify_odd": (
        3,
        [dict(lens=[W] * 24, dist=(23,) * 3, offsets=np.arange(24) % W, num_tokens=96)],
    ),
    "verify_one": (
        3,
        [dict(lens=[3, 1, 1, 1], dist=(1, 1, 1), offsets=[2, 0, 0, 0], num_tokens=4)],
    ),
}


def test_window_tile_runs_the_served_verify_tiles():
    f32, bf16 = jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16)
    cfg = config.GDNConfig(
        mode=config.GDNMode.BATCHED,
        dtypes=config.Dtypes(
            act_in=f32, act_out=bf16, compute=f32, recurrent_state=bf16, conv_state=f32
        ),
        batch_size=96,
        dim_size=DIM,
        kernel_size=KERNEL_SIZE,
        tile_size=2,
        num_kq_heads=N_KQ,
        num_v_heads=N_V,
        kq_head_dim=D,
        v_head_dim=D,
        window_size=W,
        is_shared=True,
        window_tile=True,
    )
    assert cfg.per_head_windows
    assert cfg.get_scratch_shape_dict()["window_scratch_refs"] is not None
    # Without the switch, for one-token decodes and prefill chunks, KDA and
    # head dims other than 128, the tiles keep inner_kernel.
    for other in (
        dict(window_tile=False),
        dict(window_size=1),
        dict(mode=config.GDNMode.PER_SEQ, window_size=1),
        dict(attention_mode=config.AttentionMode.KDA),
        dict(kq_head_dim=256, dim_size=2 * N_KQ * 256 + N_V * D),
        dict(v_head_dim=256, dim_size=2 * N_KQ * D + N_V * 256),
    ):
        other_cfg = dataclasses.replace(cfg, **other)
        assert not other_cfg.per_head_windows
        assert other_cfg.get_scratch_shape_dict()["window_scratch_refs"] is None
    for geometry, geo in GEOMETRIES.items():
        geo_cfg = dataclasses.replace(
            cfg, num_kq_heads=geo.n_kq, num_v_heads=geo.n_v, dim_size=geo.dim
        )
        assert geo_cfg.per_head_windows is (geometry in WINDOW_GEOMETRIES)


@pytest.mark.parametrize("schedule", sorted(SCHEDULES))
def test_window_tile_matches_inner_kernel(schedule):
    num_spec, steps = SCHEDULES[schedule]
    seqs = len(steps[0]["lens"])
    weights = _weights(5)
    pool = _pool(6, 1 + seqs * (num_spec + 1) + 1)
    ref_pool = jnp.array(pool, copy=True)
    for i, spec in enumerate(steps):
        step = _step(30 + i, num_spec, **spec)
        # One-token decodes have no verify windows.
        on = dict(step, window_tile=True)
        pool, out = _pooled_call(pool, on, weights, marks={"wt": num_spec > 0})
        ref_pool, ref_out = _pooled_call(ref_pool, step, weights, marks={"wt": False})
        _assert_same((out, pool), (ref_out, ref_pool), f"{schedule} step {i}")


@pytest.mark.parametrize("state_dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("schedule", ["verify_partial", "verify_prefill"])
def test_dense_window_tile_matches_inner_kernel(schedule, state_dtype):
    num_spec, steps = SCHEDULES[schedule]
    seqs = len(steps[0]["lens"])
    states = _dense_states(3, 1 + seqs * (num_spec + 1), SERVED, state_dtype)
    ref_states = jax.tree.map(lambda x: jnp.array(x, copy=True), states)
    weights = _weights(4)
    for i, spec in enumerate(steps):
        step = _step(20 + i, num_spec, **spec)
        on = dict(step, window_tile=True)
        states, out = _dense_call(states, on, weights, marks={"wt": True})
        ref_states, ref_out = _dense_call(
            ref_states, step, weights, marks={"wt": False}
        )
        _assert_same((out, states), (ref_out, ref_states), f"{schedule} step {i}")


# Heads of one core by value heads per key head: 8 (the served geometry), 2
# (16 kq / 32 v heads, and 4 / 8), 4 (4 / 16) and 3 (8 / 24) run
# window_tile; 2 kq / 8 v heads (12 qkv rows, not whole vector registers)
# stays on inner_kernel.
GEOMETRIES = {
    "kq4_v32": Geometry(4, 32),
    "kq16_v32": Geometry(16, 32),
    "kq4_v8": Geometry(4, 8),
    "kq4_v16": Geometry(4, 16),
    "kq8_v24": Geometry(8, 24),
    "kq2_v8": Geometry(2, 8),
}
WINDOW_GEOMETRIES = sorted(set(GEOMETRIES) - {"kq2_v8"})


def _block_rows(geo: Geometry, recurrent_dtype, num_spec: int) -> int:
    """Pool rows of one state block as the unified pool lays them out: the
    recurrent state, then the conv state widened by the drafts, in a
    power-of-two region."""
    recurrent = geo.n_v * D * D * jnp.dtype(recurrent_dtype).itemsize // 512
    conv = (KERNEL_SIZE - 1 + num_spec) * geo.dim // 128
    return recurrent + (1 << (conv - 1).bit_length())


def _geometry_steps(num_spec: int) -> list[dict]:
    """Eight sequences: windows of 1 to `num_spec + 1` tokens with a fresh
    slot, a prefill chunk after them and a padded slot; then full windows
    resuming from every checkpoint."""
    w = num_spec + 1
    lens = [1 + s % w for s in range(6)]
    return [
        dict(
            lens=[*lens, 21, w],
            dist=(6, 7, 7),
            fresh=(2,),
            num_tokens=sum(lens) + 24,
        ),
        dict(
            lens=[w] * 6 + [5, w],
            dist=(6, 7, 7),
            offsets=[s % w for s in range(6)] + [0, 0],
            num_tokens=6 * w + 8,
        ),
    ]


@pytest.mark.parametrize(
    "geometry,recurrent_dtype,num_spec",
    [
        *(
            (geometry, dtype, num_spec)
            for geometry in WINDOW_GEOMETRIES
            for dtype, num_spec in (
                (jnp.float32, 1),
                (jnp.float32, 7),
                (jnp.bfloat16, 3),
            )
        ),
        ("kq2_v8", jnp.float32, 3),
    ],
)
def test_window_tile_geometries_match_inner_kernel(geometry, recurrent_dtype, num_spec):
    """Pooled windows with a conv bias, at every admitted head ratio and
    window size 2, 4 and 8, on fp32 (the pool's default) and bf16 recurrent
    states."""
    geo = GEOMETRIES[geometry]
    steps = _geometry_steps(num_spec)
    seqs = len(steps[0]["lens"])
    block_rows = _block_rows(geo, recurrent_dtype, num_spec)
    weights = _weights(21, geo, conv_bias=True)
    pool = _pool(22, 1 + seqs * (num_spec + 1) + 1, block_rows)
    ref_pool = jnp.array(pool, copy=True)
    for i, spec in enumerate(steps):
        step = _step(23 + i, num_spec, geo=geo, **spec)
        on = dict(step, window_tile=True)
        runs = {"wt": geometry in WINDOW_GEOMETRIES}
        pool, out = _pooled_call(pool, on, weights, geo, recurrent_dtype, runs)
        ref_pool, ref_out = _pooled_call(
            ref_pool, step, weights, geo, recurrent_dtype, {"wt": False}
        )
        _assert_same((out, pool), (ref_out, ref_pool), f"{geometry} step {i}")


@pytest.mark.parametrize("num_spec", [1, 7])
@pytest.mark.parametrize("geometry", WINDOW_GEOMETRIES)
def test_dense_window_tile_geometries_match_inner_kernel(geometry, num_spec):
    geo = GEOMETRIES[geometry]
    steps = _geometry_steps(num_spec)
    seqs = len(steps[0]["lens"])
    states = _dense_states(24, 1 + seqs * (num_spec + 1), geo, jnp.float32)
    ref_states = jax.tree.map(lambda x: jnp.array(x, copy=True), states)
    weights = _weights(25, geo, conv_bias=True)
    for i, spec in enumerate(steps):
        step = _step(26 + i, num_spec, geo=geo, **spec)
        on = dict(step, window_tile=True)
        states, out = _dense_call(states, on, weights, geo, {"wt": True})
        ref_states, ref_out = _dense_call(ref_states, step, weights, geo, {"wt": False})
        _assert_same((out, states), (ref_out, ref_states), f"{geometry} step {i}")


def test_dense_multi_tile_windows_with_conv_bias_match_inner_kernel():
    """4-token windows of 12 sequences in three tiles of 4, with a conv bias
    and fp32 dense states at 4 kq / 8 v heads: the multi-tile spec-window
    shapes of tests/kernels/test_gdn_attention_v3.py."""
    geo = GEOMETRIES["kq4_v8"]
    num_spec, steps = SCHEDULES["verify_full"]
    states = _dense_states(34, 1 + SEQS * (num_spec + 1), geo, jnp.float32)
    ref_states = jax.tree.map(lambda x: jnp.array(x, copy=True), states)
    weights = _weights(35, geo, conv_bias=True)
    for i, spec in enumerate(steps):
        step = dict(_step(36 + i, num_spec, geo=geo, **spec), decode_tile_size=4)
        on = dict(step, window_tile=True)
        states, out = _dense_call(states, on, weights, geo, {"wt": True})
        ref_states, ref_out = _dense_call(ref_states, step, weights, geo, {"wt": False})
        _assert_same((out, states), (ref_out, ref_states), f"step {i}")


@pytest.mark.parametrize("schedule", sorted(SCHEDULES))
def test_packed_tokens_match_per_token_tiles(schedule):
    # Packed activations change only the operand layout: verify windows and
    # prefill chunks after them keep every bit. One-token decodes have no
    # verify windows and keep per-token tiles.
    num_spec, steps = SCHEDULES[schedule]
    seqs = len(steps[0]["lens"])
    weights = _weights(7)
    pool = _pool(8, 1 + seqs * (num_spec + 1) + 1)
    ref_pool = jnp.array(pool, copy=True)
    for i, spec in enumerate(steps):
        step = dict(_step(40 + i, num_spec, **spec), window_tile=True)
        on, packed = dict(step, packed_tokens=True), {"packed": num_spec > 0}
        pool, out = _pooled_call(pool, on, weights, marks=packed)
        ref_pool, ref_out = _pooled_call(
            ref_pool, step, weights, marks={"packed": False}
        )
        _assert_same((out, pool), (ref_out, ref_pool), f"{schedule} step {i}")


# Verify-window tiles of the single-launch tests: inner_kernel's, then
# window_tile's on per-token and on packed activations.
TILES = {
    "inner": {},
    "window": dict(window_tile=True),
    "window_packed": dict(window_tile=True, packed_tokens=True),
}


@pytest.mark.parametrize("tiles", sorted(TILES))
@pytest.mark.parametrize("schedule", sorted(SCHEDULES))
def test_single_launch_matches_two_launches(schedule, tiles):
    # One kernel running both segments keeps every bit of the two calls.
    num_spec, steps = SCHEDULES[schedule]
    seqs = len(steps[0]["lens"])
    weights = _weights(9)
    pool = _pool(10, 1 + seqs * (num_spec + 1) + 1)
    ref_pool = jnp.array(pool, copy=True)
    for i, spec in enumerate(steps):
        step = dict(_step(50 + i, num_spec, **spec), **TILES[tiles])
        on = dict(step, single_launch=True)
        pool, out = _pooled_call(pool, on, weights, marks={"and_per_seq": True})
        ref_pool, ref_out = _pooled_call(
            ref_pool, step, weights, marks={"and_per_seq": False}
        )
        _assert_same((out, pool), (ref_out, ref_pool), f"{schedule} step {i}")


@pytest.mark.parametrize("knobs", ["packed", "single", "packed_single"])
def test_dense_packed_and_single_launch_match(knobs):
    num_spec, steps = SCHEDULES["verify_prefill"]
    seqs = len(steps[0]["lens"])
    states = _dense_states(11, 1 + seqs * (num_spec + 1), SERVED, jnp.bfloat16)
    ref_states = jax.tree.map(lambda x: jnp.array(x, copy=True), states)
    options = dict(packed_tokens=knobs != "single", single_launch=knobs != "packed")
    marks = {"packed": knobs != "single", "and_per_seq": knobs != "packed"}
    weights = _weights(12)
    for i, spec in enumerate(steps):
        step = dict(_step(60 + i, num_spec, **spec), window_tile=True)
        on = dict(step, **options)
        states, out = _dense_call(states, on, weights, marks=marks)
        ref_states, ref_out = _dense_call(
            ref_states, step, weights, marks=dict.fromkeys(marks, False)
        )
        _assert_same((out, states), (ref_out, ref_states), f"{knobs} step {i}")


def _state_bytes(pool, block, recurrent_dtype=jnp.bfloat16):
    """Raw bytes of the recurrent and conv states of state block `block`: the
    pool rows that two-slot checkpoints keep the window's tokens after."""
    recurrent = N_V * D * D * jnp.dtype(recurrent_dtype).itemsize // 512
    rows = recurrent + (KERNEL_SIZE - 1) * DIM * 4 // 512
    return np.asarray(pool).view(np.uint8)[block, :rows].reshape(-1)


# Each schedule starts slots fresh: a new request in a reused slot whose read
# code still counts the previous request's pending tokens (two or three), in
# a window accepted whole and in one accepted in part, whose start state the
# next window replays from; slot 7 of "mixed" has a one-token window, the
# others four tokens.
TWO_SLOT_SCHEDULES = {
    # The 4-host operating point: full windows, every acceptance count.
    "served": dict(
        seqs=24,
        lens=lambda t, s: W,
        live=24,
        fresh=lambda t: (16, 19) if t == 3 else (),
    ),
    # 1-4 token windows (one-token windows commit), padded tail slots.
    "mixed": dict(
        seqs=12,
        lens=lambda t, s: 1 + (3 * s + t) % W,
        live=10,
        fresh=lambda t: {2: (3,), 3: (7, 8)}.get(t, ()),
    ),
    # Verify windows followed by prefill chunks of resuming sequences.
    "prefill": dict(
        seqs=8,
        lens=lambda t, s: (37, 70)[s - 6] if s >= 6 else W,
        live=8,
        fresh=lambda t: (4, 5) if t == 2 else (),
    ),
}


# Options of the two-slot calls; "inner_ref" options compute the one-block-
# per-position reference with wrapper.inner_kernel instead of window_tile.
TWO_SLOT_KNOBS = {
    "plain": {},
    "inner_ref": {},
    "packed": dict(packed_tokens=True),
    "single": dict(single_launch=True),
    "packed_single": dict(packed_tokens=True, single_launch=True),
    # Every decode path on, as served.
    "served_inner_ref": dict(packed_tokens=True, single_launch=True, paired_heads=True),
}


def _check_two_slot_steps(
    schedule, knobs, boundaries, recurrent_dtype=jnp.bfloat16, conv_bias=False
):
    """Two state blocks per sequence plus recomputation of accepted tokens
    give the same outputs, and the same committed state bytes, as one block
    per window position, over steps covering every acceptance count; with
    `knobs` on the two-slot calls only. A fresh slot starts from zero state,
    as in the reference, and recomputes none of the tokens its stale read
    code counts. With `boundaries`, windows also complete mamba blocks at
    every window position: a block completed strictly inside the window
    receives the state bytes of the one-block-per-position checkpoint at
    that position (a row that names the null block 0 there stores nothing,
    and block 0 keeps its bytes), and a window whose last token completes
    the pair's block 0 leaves its last state there. After a fresh window
    accepted in part, the next window replays from that zero start state."""
    spec = TWO_SLOT_SCHEDULES[schedule]
    seqs, live = spec["seqs"], spec["live"]
    windowed = 6 if schedule == "prefill" else live
    ckpt4 = 1 + np.arange(seqs)[:, None] * W + np.arange(W)[None]
    # Per sequence: the pair (deliberately not in order), then a block a
    # boundary inside the window completes.
    blocks2 = 1 + np.arange(seqs)[:, None] * 3 + np.array([1, 0, 2])[None]
    block_rows = _block_rows(SERVED, recurrent_dtype, 3)
    pool4 = _pool(7, 1 + seqs * W + 1, block_rows)
    raw2 = np.asarray(_pool(8, 1 + seqs * 3 + 1, block_rows)).view(np.uint8).copy()
    raw4 = np.asarray(pool4).view(np.uint8)
    for s in range(seqs):
        raw2[blocks2[s, 0]] = raw4[ckpt4[s, 0]]
    null_block = raw2[0].copy()
    pool2 = jax.lax.bitcast_convert_type(jnp.asarray(raw2), jnp.float8_e4m3fn)
    weights = _weights(9, conv_bias=conv_bias)

    def state_bytes(pool, block):
        return _state_bytes(pool, block, recurrent_dtype)

    offsets = np.zeros(seqs, np.int32)
    codes = np.zeros(seqs, np.int32)
    pending = {}  # sequence -> committed one-block state bytes awaiting a replay
    null_rows = 0
    for t in range(6):
        lens = np.array([spec["lens"](t, s) for s in range(seqs)])
        fresh = spec["fresh"](t)
        # The fresh slots keep their stale codes, with tokens pending.
        assert all(codes[s] >= 2 for s in fresh), (schedule, t, codes)
        # Window position whose state a mamba block boundary needs: none,
        # every position strictly inside the window, then the last one.
        bpos = np.full(seqs, -1)
        if boundaries:
            for s in range(windowed):
                bpos[s] = (s + 2 * t) % (lens[s] + 1) - 1
        inside = (bpos >= 0) & (bpos < lens - 1)
        # Every third of those rows names the null block 0 for the boundary.
        snapshot = inside & ((np.arange(seqs) + t) % 3 != 0)
        null_rows += int((inside & ~snapshot).sum())
        ckpt2 = np.stack(
            [blocks2[:, 0], blocks2[:, 1], np.where(snapshot, blocks2[:, 2], 0), bpos],
            axis=1,
        )
        dist = (windowed, live, live)
        step = _step(40 + t, 3, lens, dist, fresh, num_tokens=int(lens.sum()))
        step4 = dict(step, ckpt_indices=jnp.asarray(ckpt4, jnp.int32))
        step4["read_offsets"] = jnp.asarray(offsets)
        step2 = dict(step, ckpt_indices=jnp.asarray(ckpt2, jnp.int32))
        step2["read_offsets"] = jnp.asarray(codes)
        # Two-slot windows run window_tile whatever `window_tile` says.
        step4["window_tile"] = "inner_ref" not in knobs
        marks4 = {"2slot": False, "wt": step4["window_tile"]}
        pool4, out4 = _pooled_call(
            pool4, step4, weights, SERVED, recurrent_dtype, marks4
        )
        options = TWO_SLOT_KNOBS[knobs]
        step2 = dict(step2, two_slot_ckpts=True, **options)
        marks2 = {
            "2slot": True,
            "packed": options.get("packed_tokens", False),
            "and_per_seq": options.get("single_launch", False),
            "pairs": options.get("paired_heads", False),
        }
        pool2, out2 = _pooled_call(
            pool2, step2, weights, SERVED, recurrent_dtype, marks2
        )
        _assert_same(out2, out4, f"{schedule} step {t} outputs")
        np.testing.assert_array_equal(
            np.asarray(pool2).view(np.uint8)[0],
            null_block,
            err_msg=f"{schedule} step {t} null block 0",
        )
        drafts = np.where(np.arange(seqs) < windowed, lens - 1, 0)
        # Each window's start block: block 1 when its last token completes
        # block 0, else the one its code names.
        ends = (drafts > 0) & (bpos == drafts)
        start = np.where(ends, 1, codes & 1)
        for s, want in pending.items():
            if lens[s] == 1 or s in fresh:
                # A one-token window commits to block 0 (checked below); a
                # new request drops the previous one's pending tokens.
                continue
            # The start state a replay rebuilt is the committed checkpoint.
            got = state_bytes(pool2, blocks2[s, start[s]])
            np.testing.assert_array_equal(got, want, err_msg=f"{schedule} {t} s{s}")
        pending = {}
        for s in range(live):
            accepted = (s + t) % (drafts[s] + 1)
            if drafts[s] and snapshot[s]:
                # The snapshot, whatever the acceptance.
                np.testing.assert_array_equal(
                    state_bytes(pool2, blocks2[s, 2]),
                    state_bytes(pool4, ckpt4[s, bpos[s]]),
                    err_msg=f"{schedule} step {t} s{s} boundary state",
                )
            if ends[s]:
                np.testing.assert_array_equal(
                    state_bytes(pool2, blocks2[s, 0]),
                    state_bytes(pool4, ckpt4[s, drafts[s]]),
                    err_msg=f"{schedule} step {t} s{s} boundary last state",
                )
            if drafts[s] == 0:
                committed, nxt = ckpt4[s, 0], 0
                last = blocks2[s, 0]
            elif accepted == drafts[s]:
                committed, nxt = ckpt4[s, accepted], 1 - start[s]
                last = blocks2[s, nxt]
            else:
                committed, nxt = ckpt4[s, accepted], start[s] + 2 * (accepted + 1)
                last = None
            if last is None:
                pending[s] = state_bytes(pool4, committed)
            else:
                np.testing.assert_array_equal(
                    state_bytes(pool2, last),
                    state_bytes(pool4, committed),
                    err_msg=f"{schedule} step {t} s{s} last state",
                )
            offsets[s] = accepted if drafts[s] else 0
            codes[s] = nxt
    assert null_rows or not boundaries, schedule


@pytest.mark.parametrize("boundaries", [False, True])
@pytest.mark.parametrize("knobs", sorted(TWO_SLOT_KNOBS))
@pytest.mark.parametrize("schedule", sorted(TWO_SLOT_SCHEDULES))
def test_two_slot_checkpoints_match_window_checkpoints(schedule, knobs, boundaries):
    _check_two_slot_steps(schedule, knobs, boundaries)


@pytest.mark.parametrize("boundaries", [False, True])
@pytest.mark.parametrize("schedule", sorted(TWO_SLOT_SCHEDULES))
def test_two_slot_checkpoints_on_fp32_states_with_a_conv_bias(schedule, boundaries):
    """The unified pool's default fp32 recurrent state, whose conv state and
    window tokens sit twice as far into the block, and a conv bias."""
    _check_two_slot_steps(schedule, "plain", boundaries, jnp.float32, conv_bias=True)


def test_two_slot_checkpoints_refuse_a_block_without_room_for_the_tokens():
    # Blocks of 2240 rows keep the conv state (2168 rows) but not the window's
    # tokens after it.
    seqs = 4
    raw = np.zeros((1 + seqs * 3, 2240, *ROW), np.uint8)
    pool = jax.lax.bitcast_convert_type(jnp.asarray(raw), jnp.float8_e4m3fn)
    blocks2 = 1 + np.arange(seqs)[:, None] * 3 + np.array([1, 0, 2])[None]
    ckpt2 = np.concatenate(
        [blocks2[:, :2], np.zeros((seqs, 1)), -np.ones((seqs, 1))], 1
    )
    step = _step(1, 3, [W] * seqs, (seqs,) * 3)
    step.update(ckpt_indices=jnp.asarray(ckpt2, jnp.int32), two_slot_ckpts=True)
    with pytest.raises(ValueError, match="2294 lane rows per state block"):
        _pooled_call(pool, step, _weights(1))


# Paired value heads (the path gdn_paired_heads): the switch on against off,
# from the same inputs, must keep every output and pool bit.

PAIRED_KNOBS = {
    "plain": dict(window_tile=True),
    "packed_single": dict(window_tile=True, packed_tokens=True, single_launch=True),
}


@pytest.mark.parametrize("knobs", sorted(PAIRED_KNOBS))
@pytest.mark.parametrize("schedule", sorted(SCHEDULES))
def test_paired_heads_match_single_heads(schedule, knobs):
    """One block per window position: 1-4 token windows, fresh and padded
    slots, prefill chunks after the windows, one-token decodes."""
    num_spec, steps = SCHEDULES[schedule]
    seqs = len(steps[0]["lens"])
    weights = _weights(11)
    pool = _pool(12, 1 + seqs * (num_spec + 1) + 1)
    ref_pool = jnp.array(pool, copy=True)
    for i, spec in enumerate(steps):
        step = dict(_step(60 + i, num_spec, **spec), **PAIRED_KNOBS[knobs])
        on, pairs = dict(step, paired_heads=True), {"pairs": num_spec > 0}
        pool, out = _pooled_call(pool, on, weights, marks=pairs)
        ref_pool, ref_out = _pooled_call(
            ref_pool, step, weights, marks={"pairs": False}
        )
        _assert_same((out, pool), (ref_out, ref_pool), f"{schedule} step {i}")


@pytest.mark.parametrize("num_spec", [1, 7])
@pytest.mark.parametrize("geometry", WINDOW_GEOMETRIES)
def test_paired_heads_geometries_match_single_heads(geometry, num_spec):
    """Every admitted ratio of value to key heads (an odd ratio keeps one head
    per dot) at windows of 2 and 8 tokens, on an fp32 recurrent state with a
    conv bias."""
    geo = GEOMETRIES[geometry]
    steps = _geometry_steps(num_spec)
    seqs = len(steps[0]["lens"])
    block_rows = _block_rows(geo, jnp.float32, num_spec)
    weights = _weights(27, geo, conv_bias=True)
    pool = _pool(28, 1 + seqs * (num_spec + 1) + 1, block_rows)
    ref_pool = jnp.array(pool, copy=True)
    for i, spec in enumerate(steps):
        step = dict(_step(29 + i, num_spec, geo=geo, **spec), window_tile=True)
        on = dict(step, paired_heads=True)
        pool, out = _pooled_call(pool, on, weights, geo, jnp.float32, {"pairs": True})
        ref_pool, ref_out = _pooled_call(
            ref_pool, step, weights, geo, jnp.float32, {"pairs": False}
        )
        _assert_same((out, pool), (ref_out, ref_pool), f"{geometry} step {i}")


PAIRED_TWO_SLOT = {
    "served": dict(TWO_SLOT_SCHEDULES["served"], fresh=lambda t: ()),
    # Slots 3 and 7 start fresh at steps 0 and 3: a new request in a reused
    # slot, whose blocks still hold the previous request's states.
    "mixed": dict(
        TWO_SLOT_SCHEDULES["mixed"], fresh=lambda t: (3, 7) if t in (0, 3) else ()
    ),
    "prefill": dict(
        TWO_SLOT_SCHEDULES["prefill"], fresh=lambda t: (2,) if t == 1 else ()
    ),
}


def _two_slot_paired_steps(pool, schedule, knobs, boundaries, weights, seed, edit=None):
    """Six two-slot steps of `schedule` from `pool`, with paired heads on one
    copy and off on the other; every step's outputs and pool bytes must
    match. Windows complete mamba blocks at every position when
    `boundaries`; the acceptance pattern covers every count, so later steps
    recompute pending tokens. `edit(step)` may change a step's inputs."""
    spec = PAIRED_TWO_SLOT[schedule]
    seqs, live = spec["seqs"], spec["live"]
    windowed = 6 if schedule == "prefill" else live
    blocks2 = 1 + np.arange(seqs)[:, None] * 3 + np.array([1, 0, 2])[None]
    ref_pool = jnp.array(pool, copy=True)
    codes = np.zeros(seqs, np.int32)
    for t in range(6):
        lens = np.array([spec["lens"](t, s) for s in range(seqs)])
        fresh = spec["fresh"](t)
        codes[list(fresh)] = 0
        bpos = np.full(seqs, -1)
        if boundaries:
            for s in range(windowed):
                bpos[s] = (s + 2 * t) % (lens[s] + 1) - 1
        inside = (bpos >= 0) & (bpos < lens - 1)
        ckpt2 = np.stack(
            [blocks2[:, 0], blocks2[:, 1], np.where(inside, blocks2[:, 2], 0), bpos],
            axis=1,
        )
        step = _step(
            seed + t, 3, lens, (windowed, live, live), fresh, num_tokens=int(lens.sum())
        )
        step.update(
            ckpt_indices=jnp.asarray(ckpt2, jnp.int32),
            read_offsets=jnp.asarray(codes),
            two_slot_ckpts=True,
            **PAIRED_KNOBS[knobs],
        )
        if edit is not None:
            step = edit(step)
        on = dict(step, paired_heads=True)
        pool, out = _pooled_call(pool, on, weights, marks={"pairs": True})
        ref_pool, ref_out = _pooled_call(
            ref_pool, step, weights, marks={"pairs": False}
        )
        _assert_same((out, pool), (ref_out, ref_pool), f"{schedule} step {t}")
        # The next read codes, as the scheduler sets them.
        drafts = np.where(np.arange(seqs) < windowed, lens - 1, 0)
        ends = (drafts > 0) & (bpos == drafts)
        start = np.where(ends, 1, codes & 1)
        for s in range(live):
            accepted = (s + t) % (drafts[s] + 1)
            if drafts[s] == 0:
                codes[s] = 0
            elif accepted == drafts[s]:
                codes[s] = 1 - start[s]
            else:
                codes[s] = start[s] + 2 * (accepted + 1)


@pytest.mark.parametrize("boundaries", [False, True])
@pytest.mark.parametrize("knobs", sorted(PAIRED_KNOBS))
@pytest.mark.parametrize("schedule", sorted(PAIRED_TWO_SLOT))
def test_paired_heads_two_slot_match_single_heads(schedule, knobs, boundaries):
    """Two-slot checkpoints: replays of every pending count, 1-4 token
    windows (one-token windows commit to block 0), fresh slots, boundary
    snapshots inside the window and windows ending on block 0, padded
    slots, prefill chunks after the windows."""
    seqs = PAIRED_TWO_SLOT[schedule]["seqs"]
    pool = _pool(13, 1 + seqs * 3 + 1)
    _two_slot_paired_steps(pool, schedule, knobs, boundaries, _weights(14), 70)


RECURRENT_ROWS = 2048  # pool rows of one bf16 recurrent state


def _encode_states(states: jax.Array) -> jax.Array:
    """[n, N_V, D, D] BF16 head states -> the [n, RECURRENT_ROWS, 128] uint32
    words of their recurrent regions, packed as window_tile stores them."""

    def kernel(state_ref, word_ref):
        for head in range(N_V):
            word_ref[0, head] = pltpu.bitcast(state_ref[0, head], jnp.uint32)

    n = states.shape[0]
    words = pl.pallas_call(
        kernel,
        grid=(n,),
        in_specs=[pl.BlockSpec((1, N_V, D, D), lambda i: (i, 0, 0, 0))],
        out_specs=pl.BlockSpec((1, N_V, D // 2, D), lambda i: (i, 0, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((n, N_V, D // 2, D), jnp.uint32),
    )(states)
    return words.reshape(n, RECURRENT_ROWS, D)


def _decode_states(words: jax.Array) -> jax.Array:
    """Inverse of `_encode_states`: the BF16 values window_tile reads
    (before its FP32 cast)."""

    def kernel(word_ref, state_ref):
        for head in range(N_V):
            state_ref[0, head] = pltpu.bitcast(word_ref[0, head], jnp.bfloat16)

    n = words.shape[0]
    return pl.pallas_call(
        kernel,
        grid=(n,),
        in_specs=[pl.BlockSpec((1, N_V, D // 2, D), lambda i: (i, 0, 0, 0))],
        out_specs=pl.BlockSpec((1, N_V, D, D), lambda i: (i, 0, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((n, N_V, D, D), jnp.bfloat16),
    )(words.reshape(n, N_V, D // 2, D))


def _with_states(pool, blocks, bits: np.ndarray) -> jax.Array:
    """`pool` whose state blocks `blocks` hold the BF16 head states with bit
    patterns `bits` [len(blocks), N_V, D, D] (uint16); checks that they read
    back bit for bit. A pool row's uint32 word spans one lane's 4 fp8
    sublanes, as the kernel's granule view packs it."""
    states = jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.bfloat16)
    # Bytes move as words: no float conversion touches them.
    words = jax.lax.bitcast_convert_type(jnp.moveaxis(pool, -2, -1), jnp.uint32)
    encoded = _encode_states(states)
    words = words.at[np.asarray(blocks), :RECURRENT_ROWS].set(encoded)
    back = _decode_states(words[np.asarray(blocks), :RECURRENT_ROWS])
    np.testing.assert_array_equal(np.asarray(back).view(np.uint16), bits)
    raw = jax.lax.bitcast_convert_type(words, pool.dtype)
    return jnp.moveaxis(raw, -1, -2)


def _special_bits(rng, n: int) -> np.ndarray:
    """[n, N_V, D, D] BF16 bit patterns, one kind per block in turn: random
    normal values; signed zeros (whole heads of -0.0 and +0.0, and a mix);
    subnormals (whole heads, and a mix); large finite values (whole heads of
    +-max, and a mix); random finite bit patterns of every exponent."""
    shape = (N_V, D, D)
    normal = np.asarray(
        jnp.asarray(0.1 * rng.standard_normal((n,) + shape), jnp.float32).astype(
            jnp.bfloat16
        )
    ).view(np.uint16)
    out = normal.copy()
    for b in range(n):
        sign = (rng.integers(0, 2, shape) << 15).astype(np.uint16)
        pick = rng.random(shape)
        kind = b % 5
        if kind == 1:
            out[b, :8] = 0x8000
            out[b, 8:16] = 0
            mix = np.where(pick < 0.5, 0x8000, np.where(pick < 0.75, 0, out[b]))
            out[b, 16:] = mix[16:]
        elif kind == 2:
            sub = sign | rng.integers(1, 0x80, shape).astype(np.uint16)
            out[b, :16] = sub[:16]
            out[b, 16:] = np.where(pick < 0.1, sub, out[b])[16:]
        elif kind == 3:
            big = sign | rng.integers(0x7E00, 0x7F80, shape).astype(np.uint16)
            out[b, :8] = (sign | 0x7F7F)[:8]
            out[b, 8:] = np.where(pick < 0.02, big, out[b])[8:]
        elif kind == 4:
            exponent = rng.integers(0, 255, shape).astype(np.uint16) << 7
            out[b] = sign | exponent | rng.integers(0, 0x80, shape).astype(np.uint16)
    return out


def _nonfinite_bits(rng, n: int) -> np.ndarray:
    choice = np.array([0x7FC0, 0xFFC0, 0x7F80, 0xFF80, 0x7F81, 0x7FFF], np.uint16)
    return choice[rng.integers(0, len(choice), (n, N_V, D, D))]


def _nonfinite_padding_rows(step):
    """Non-finite qkv, b and a rows past the last live token, which the
    kernel must never read: copy_in moves only each slot's live rows."""
    end = int(np.asarray(step["query_start_loc"])[-1])
    step = dict(step)
    for name, value in (("qkv", jnp.nan), ("b", jnp.inf), ("a", -jnp.inf)):
        step[name] = step[name].at[end:].set(value)
    return step


@pytest.mark.parametrize("knobs", sorted(PAIRED_KNOBS))
def test_paired_heads_special_states(knobs):
    """States holding -0.0, subnormals, large finite values and random finite
    BF16 values in the live slots, non-finite values in the blocks of padded
    and unused slots: two-slot (1-4 token windows, fresh slots, boundaries)
    and one block per window position. Activation rows past the last live
    token are non-finite too, which both forms must treat alike."""
    rng = np.random.default_rng(15)
    # Two-slot, 12 slots, 10 live: slots 10 and 11 are padded.
    seqs, live = PAIRED_TWO_SLOT["mixed"]["seqs"], PAIRED_TWO_SLOT["mixed"]["live"]
    pool = _pool(16, 1 + seqs * 3 + 1)
    used = np.arange(1, 1 + live * 3)
    idle = np.concatenate([[0], np.arange(1 + live * 3, 1 + seqs * 3 + 1)])
    pool = _with_states(pool, used, _special_bits(rng, len(used)))
    pool = _with_states(pool, idle, _nonfinite_bits(rng, len(idle)))
    _two_slot_paired_steps(
        pool, "mixed", knobs, True, _weights(17), 80, edit=_nonfinite_padding_rows
    )
    # One block per window position: verify_partial's slots 10 and 11 stay
    # padded (slot 9 is padded in the first step only).
    num_spec, steps = SCHEDULES["verify_partial"]
    seqs, live = len(steps[0]["lens"]), max(spec["dist"][0] for spec in steps)
    pool = _pool(18, 1 + seqs * (num_spec + 1) + 1)
    used = np.arange(1, 1 + live * (num_spec + 1))
    idle = np.concatenate([[0], np.arange(1 + live * (num_spec + 1), pool.shape[0])])
    pool = _with_states(pool, used, _special_bits(rng, len(used)))
    pool = _with_states(pool, idle, _nonfinite_bits(rng, len(idle)))
    ref_pool = jnp.array(pool, copy=True)
    weights = _weights(19)
    for i, spec in enumerate(steps):
        step = dict(_step(90 + i, num_spec, **spec), **PAIRED_KNOBS[knobs])
        step = _nonfinite_padding_rows(step)
        on = dict(step, paired_heads=True)
        pool, out = _pooled_call(pool, on, weights, marks={"pairs": True})
        ref_pool, ref_out = _pooled_call(
            ref_pool, step, weights, marks={"pairs": False}
        )
        _assert_same((out, pool), (ref_out, ref_pool), f"verify_partial step {i}")
