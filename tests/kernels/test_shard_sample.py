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
"""The per-shard Gumbel-max / greedy sampling kernel (kernels/sample/shard_sample.py).

The noise is checked bit-for-bit against the torch counter uniforms; the kernel
against its XLA reference (interpret mode on a CPU-only backend, compiled on
TPU) and against a float64 oracle; the per-shard picks reduced across shards
against one full-vocabulary draw.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.kernels.sample import shard_sample as ss
from vllm_torchtpu.layers.adapter.sample import counter_uniform, top_k_top_p

K = 256
TILE = 512


def _inputs(m, v, *, seed=0, num_padding=0):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((m, K)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((v, K)) * (3.0 / np.sqrt(K)), jnp.bfloat16)
    temps = np.resize(np.array([1.0, 0.0, 0.6, 1.3, 1e-6, 2.0, 0.8, 1.0]), m)
    return (
        x,
        w,
        jnp.asarray(temps, jnp.float32),
        jnp.array([int(rng.integers(-(2**31), 2**31 - 1))], jnp.int32),
        jnp.array([0], jnp.int32),
        jnp.array([num_padding], jnp.int32),
    )


def _oracle(x, w, temps, counter, vocab_start, num_padding, *, v_total):
    """float64 picks over bf16 logits; noise from the torch counter uniforms."""
    exact = np.asarray(x, np.float64) @ np.asarray(w, np.float64).T
    # Rounded to bf16 as the kernel rounds its f32 accumulation.
    logits = np.asarray(jnp.asarray(exact, jnp.bfloat16), np.float64)
    m, v = logits.shape
    logits[:, v - int(num_padding[0]) :] = -np.inf
    rows = torch.arange(m, dtype=torch.int32)[:, None]
    cols = torch.arange(v, dtype=torch.int32)[None]
    idx = rows * v_total + int(vocab_start[0]) + cols
    u = counter_uniform.counter_uniform_at(torch.tensor(int(counter[0])), idx)
    u = np.clip(u.numpy().astype(np.float64), 1.1754944e-38, 1.0 - 1.1920929e-07)
    t = np.asarray(temps, np.float64)
    gumbel = -np.log(-np.log(u))
    noisy = logits / np.where(t <= ss.SAMPLING_EPS, 1.0, t)[:, None] + gumbel
    start = int(vocab_start[0])
    return np.argmax(noisy, 1) + start, np.argmax(logits, 1) + start, noisy, logits


def _ids(out):
    out = np.asarray(out)
    return out[1], out[3]


def _check_against_oracle(out, args, v_total):
    best, top, noisy, logits = _oracle(*args, v_total=v_total)
    sampled, greedy = _ids(out)
    start = int(args[4][0])
    rows = np.arange(len(best))
    # A pick may differ only on a tie at f32 resolution.
    gap = noisy[rows, best - start] - noisy[rows, sampled - start]
    assert np.all((sampled == best) | (gap < 1e-5)), (sampled, best)
    # Ties of the greedy max go to the lowest id, as np.argmax picks.
    np.testing.assert_array_equal(greedy, top)
    np.testing.assert_array_equal(
        np.asarray(out)[2].view(np.float32), logits.max(1).astype(np.float32)
    )


def test_noise_matches_the_torch_counter_uniforms():
    for seed in (0, 42, -7):
        counter = counter_uniform.initial_counter(seed)
        idx = np.concatenate(
            [np.arange(4096), np.array([2**31 - 1, -(2**31), -1, 131071 * 31])]
        ).astype(np.int32)
        want = counter_uniform.counter_uniform_at(
            torch.tensor(counter, dtype=torch.int32), torch.from_numpy(idx)
        ).numpy()
        k1, k2 = ss.counter_keys(jnp.int32(counter))
        h = ss.fmix32(ss.fmix32(jnp.asarray(idx) ^ k1) + k2)
        got = jax.lax.shift_right_logical(h, 8).astype(jnp.float32) / 16777216.0
        np.testing.assert_array_equal(np.asarray(got), want)


def test_sample_shard_takes_the_sampler_operand_forms():
    x, w, temps, counter, start, pad = _inputs(8, 2 * TILE)
    out = jax.eval_shape(
        functools.partial(ss.sample_shard, v_total=4 * TILE),
        x,
        w,
        temps[:, None],
        counter[0],
        start[0],
        pad[0],
    )
    assert out.shape == (ss.OUT_WIDTH, 8) and out.dtype == jnp.int32


def test_supported_shapes():
    assert ss.supported(32, 16384, 2688)
    assert ss.supported(8, 16384, 2688)
    assert not ss.supported(64, 16384, 2688)
    assert not ss.supported(32, 16384 + 128, 2688)
    assert not ss.supported(32, 16384, 2688 + 64)
    assert not ss.supported(32, 16384, 16384)  # the ring outgrows VMEM
    assert not ss.supported(8, 1920, 256, tile_v=192)  # tiles of whole lanes


def test_sampling_eps_matches_the_sampler():
    assert ss.SAMPLING_EPS == top_k_top_p.SAMPLING_EPS


def test_reference_matches_the_oracle():
    args = _inputs(8, 2048, num_padding=37)
    out = ss.reference(*args, v_total=4 * 2048)
    _check_against_oracle(out, args, 4 * 2048)


@pytest.mark.parametrize("m", [8, 16])
def test_interpret_matches_reference(m):
    if jax.default_backend() != "cpu":
        pytest.skip("interpret mode runs in a CPU-only process")
    from jax.experimental.pallas import tpu as pltpu

    args = _inputs(m, 4 * TILE, seed=m, num_padding=100)
    want = ss.reference(*args, v_total=8 * 4 * TILE)
    with pltpu.force_tpu_interpret_mode():
        got = ss.shard_sample(*args, v_total=8 * 4 * TILE, tile_v=TILE)
    got, want = np.asarray(got), np.asarray(want)
    np.testing.assert_array_equal(got[1::2], want[1::2])
    # The noisy value may round differently where XLA contracts x * (1/T) + G.
    np.testing.assert_allclose(
        got[::2].view(np.float32), want[::2].view(np.float32), rtol=1e-6
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("m", ss.ROW_BUCKETS)
@pytest.mark.parametrize("num_padding", [0, 300])
def test_tpu_kernel_matches_the_oracle(m, num_padding):
    v, v_total = 8 * TILE, 8 * 8 * TILE
    for seed in range(3):
        args = list(_inputs(m, v, seed=seed, num_padding=num_padding))
        args[4] = jnp.array([3 * v], jnp.int32)
        out = ss.shard_sample(*args, v_total=v_total, tile_v=TILE)
        assert out.shape == (ss.OUT_WIDTH, m)
        _check_against_oracle(out, args, v_total)


@pytest.mark.tpu_test
def test_tpu_shards_reduce_to_one_full_vocab_draw():
    m, shards, v = 16, 4, 4 * TILE
    x, w, temps, counter, _, _ = _inputs(m, shards * v, seed=5)
    run = functools.partial(ss.shard_sample, v_total=shards * v, tile_v=TILE)
    outs = np.stack(
        [
            np.asarray(
                run(
                    x,
                    w[r * v : (r + 1) * v],
                    temps,
                    counter,
                    jnp.array([r * v], jnp.int32),
                    jnp.array([0], jnp.int32),
                )
            )
            for r in range(shards)
        ]
    )  # [shards, 4, m]
    rows = np.arange(m)
    sample_shard = np.argmax(outs[:, 0].view(np.float32), axis=0)
    greedy_shard = np.argmax(outs[:, 2].view(np.float32), axis=0)
    full = np.asarray(
        run(x, w, temps, counter, jnp.array([0], jnp.int32), jnp.array([0], jnp.int32))
    )
    np.testing.assert_array_equal(outs[sample_shard, 1, rows], full[1])
    np.testing.assert_array_equal(outs[greedy_shard, 3, rows], full[3])
