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
"""The Mamba-2 mixer's fused ragged prefill scan against its chunked path."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.mamba.ops import mamba_mixer2

H, P, G, N, K = 8, 64, 1, 128, 4
INTERMEDIATE = H * P
CONV = INTERMEDIATE + 2 * G * N


def _run(args, token_buckets):
    fn = functools.partial(
        mamba_mixer2.run_jax_mamba_mixer_local,
        tped_intermediate_size=INTERMEDIATE,
        tped_conv_size=CONV,
        tped_dt_size=H,
        num_heads=H,
        head_dim=P,
        n_groups=G,
        d_state=N,
        kernel_size=K,
        chunk_size=64,
        rms_norm_eps=1e-5,
        token_buckets=token_buckets,
        interpret=True,
    )
    return jax.jit(fn)(*args)


def _mixed_batch():
    rng = np.random.default_rng(0)
    num_tokens, num_slots = 256, 9
    # Three decode rows, a chunked prefill continuing from its cached state,
    # two fresh prefills, then padding rows; slot 0 aliases an inactive entry
    # and the last entry carries -1.
    lens = [1, 1, 1, 70, 120, 50]
    qsl = np.zeros(9, np.int32)
    qsl[1 : len(lens) + 1] = np.cumsum(lens)
    qsl[len(lens) + 1 :] = qsl[len(lens)]
    prior = np.array([9, 4, 7, 100, 0, 0, 0, 0])
    args = (
        jnp.asarray(
            rng.standard_normal((num_tokens, INTERMEDIATE + CONV + H)) * 0.5,
            jnp.bfloat16,
        ),
        jnp.asarray(rng.standard_normal((num_slots, K - 1, CONV)), jnp.float32),
        jnp.asarray(rng.standard_normal((num_slots, N, H * P)) * 0.3, jnp.float32),
        jnp.asarray(rng.standard_normal((CONV, 1, K)) * 0.5, jnp.bfloat16),
        jnp.asarray(rng.standard_normal((CONV,)) * 0.1, jnp.bfloat16),
        -jnp.exp(jnp.asarray(rng.uniform(-1.0, 2.0, H), jnp.float32)),
        jnp.asarray(rng.standard_normal(H), jnp.float32),
        jnp.asarray(rng.standard_normal(H) * 0.3, jnp.float32),
        jnp.asarray(1.0 + 0.1 * rng.standard_normal(INTERMEDIATE), jnp.bfloat16),
        jnp.asarray([3, 1, 7, 2, 5, 4, 0, -1], jnp.int32),
        jnp.asarray(qsl),
        jnp.asarray([3, 3, len(lens)], jnp.int32),
        jnp.asarray(np.array(lens + [0, 0]) + prior, jnp.int32),
    )
    return args, qsl, lens


# Without buckets the step runs the decode lax.cond; with them its 256 tokens
# are past the decode bucket (16 for 8 requests) and it runs the prefill alone.
@pytest.mark.parametrize("token_buckets", [(), (16, 256)])
def test_ragged_prefill_matches_chunked_path(monkeypatch, token_buckets):
    args, qsl, lens = _mixed_batch()
    assert mamba_mixer2._use_ragged_ssd(
        num_heads=H,
        head_dim=P,
        n_groups=G,
        d_state=N,
        dtype=jnp.bfloat16,
        state_dtype=jnp.float32,
        interpret=True,
    )
    conv_r, state_r, y_r = _run(args, token_buckets)
    monkeypatch.setattr(mamba_mixer2, "_use_ragged_ssd", lambda **_: False)
    conv_c, state_c, y_c = _run(args, token_buckets)

    live = int(qsl[len(lens)])
    y_r = np.asarray(y_r, np.float32)[:live]
    y_c = np.asarray(y_c, np.float32)[:live]
    # Same math, different f32 association: within a bf16 ulp or so.
    np.testing.assert_allclose(y_r, y_c, atol=2e-2 * np.abs(y_c).max(), rtol=2e-2)
    assert np.abs(y_r - y_c).mean() < 1e-3 * np.abs(y_c).mean()
    np.testing.assert_array_equal(np.asarray(conv_r), np.asarray(conv_c))
    state_r, state_c = np.asarray(state_r), np.asarray(state_c)
    for slot in (3, 1, 7, 2, 5, 4):
        np.testing.assert_allclose(
            state_r[slot], state_c[slot], atol=1e-5 * np.abs(state_c).max(), rtol=1e-4
        )
    # Slot 0 (inactive entry) and slots no entry names keep their contents.
    original = np.asarray(args[2])
    for slot in (0, 6, 8):
        np.testing.assert_array_equal(state_r[slot], original[slot])


def test_prefill_conv_kernel_matches_xla_conv(monkeypatch):
    # Past the decode bucket the conv runs ragged_conv1d_pallas, reading the
    # transposed projection; it must match the XLA conv bit for bit.
    args, _, _ = _mixed_batch()
    got = _run(args, (16, 256))
    monkeypatch.setattr(mamba_mixer2, "_conv_block_tokens", lambda **_: None)
    want = _run(args, (16, 256))
    for g, w in zip(got, want):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w))
