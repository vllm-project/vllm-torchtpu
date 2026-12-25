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
"""`mla_q_prep` against the XLA ops it replaces, bit for bit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.mla import q_prep
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_quantized_matmul,
)

HEADS, NOPE, ROPE, LKV = 64, 192, 64, 512


def _inputs(num_tokens, seed=0):
    keys = jax.random.split(jax.random.key(seed), 3)
    q = 2 * jax.random.normal(keys[0], (num_tokens, HEADS * (NOPE + ROPE)))
    w_uk_t = 0.05 * jax.random.normal(keys[1], (HEADS, NOPE, LKV))
    positions = jax.random.randint(keys[2], (num_tokens,), 0, 9216)
    inv_freq = 8e6 ** (-jnp.arange(0, ROPE, 2) / ROPE)
    angles = positions[:, None] * inv_freq[None, :]
    cos = jnp.cos(angles).astype(jnp.bfloat16)
    sin = jnp.sin(angles).astype(jnp.bfloat16)
    return q.astype(jnp.bfloat16), w_uk_t.astype(jnp.bfloat16), cos, sin


def _xla_reference(q, w_uk_t, cos, sin):
    """The torch ops' chain: head-batched bmm, GPT-J rope in f32."""
    q = q.reshape(q.shape[0], HEADS, NOPE + ROPE)
    q_nope_t = jnp.swapaxes(q[..., :NOPE], 0, 1)
    ql_nope = jnp.einsum(
        "htd,hdl->htl", q_nope_t, w_uk_t, preferred_element_type=jnp.float32
    )
    ql_nope = jnp.swapaxes(ql_nope.astype(q.dtype), 0, 1)
    x = q[..., NOPE:].astype(jnp.float32)
    c = cos[:, None].astype(jnp.float32)
    s = sin[:, None].astype(jnp.float32)
    x1, x2 = x[..., ::2], x[..., 1::2]
    q_pe = jnp.stack((x1 * c - x2 * s, x2 * c + x1 * s), -1).reshape(x.shape)
    return ql_nope, q_pe.astype(q.dtype)


def _cos_sin_pairs(cos, sin):
    return jnp.stack((cos, sin), -1).reshape(cos.shape[0], ROPE)


@pytest.mark.parametrize("num_tokens", [16, 48, 64, 1024, 5])
def test_matches_xla_chain_bitwise(num_tokens):
    q, w_uk_t, cos, sin = _inputs(num_tokens)
    ql_nope, q_pe = q_prep.mla_q_prep(
        q, w_uk_t, _cos_sin_pairs(cos, sin), rope_dim=ROPE
    )
    want_ql, want_pe = _xla_reference(q, w_uk_t, cos, sin)
    np.testing.assert_array_equal(np.asarray(ql_nope), np.asarray(want_ql))
    np.testing.assert_array_equal(np.asarray(q_pe), np.asarray(want_pe))


def test_rotation_pairs_are_not_swappable():
    """A kernel that mixed up cos and sin, or the pair order, fails here."""
    q, w_uk_t, cos, sin = _inputs(64, seed=1)
    _, q_pe = q_prep.mla_q_prep(q, w_uk_t, _cos_sin_pairs(sin, cos), rope_dim=ROPE)
    _, want_pe = _xla_reference(q, w_uk_t, cos, sin)
    assert not np.array_equal(np.asarray(q_pe), np.asarray(want_pe))


@pytest.mark.parametrize(
    "num_heads, head_dim, rope_dim, supported",
    [
        (64, 256, 64, True),
        (16, 256, 64, True),
        (8, 256, 64, False),
        (64, 192, 64, False),
        (64, 256, 63, False),
        (64, 384, 192, False),
    ],
)
def test_supports_q_prep(num_heads, head_dim, rope_dim, supported):
    assert q_prep.supports_q_prep(num_heads, head_dim, rope_dim) is supported


Q_LORA = 2048


def _latent_inputs(num_tokens, seed=0):
    """A normed latent, and a per-channel FP8 q_b weight `(k, n)` with scales."""
    keys = jax.random.split(jax.random.key(seed), 3)
    q_c = jax.random.normal(keys[0], (num_tokens, Q_LORA)) * jax.random.uniform(
        keys[1], (1, Q_LORA), minval=0.2, maxval=3.0
    )
    w = 0.02 * jax.random.normal(keys[2], (Q_LORA, HEADS * (NOPE + ROPE)))
    w_q, w_scale = quantize_tensor(w, jnp.float8_e4m3fn, dim=0)
    return q_c.astype(jnp.bfloat16), w_q, w_scale.reshape(-1)


@pytest.mark.parametrize("num_tokens", [16, 48, 64, 512, 1024, 5])
def test_qb_q_prep_matches_projection_then_q_prep_bitwise(num_tokens):
    q_c, w_q, w_scale = _latent_inputs(num_tokens)
    _, w_uk_t, cos, sin = _inputs(num_tokens)
    cos_sin = _cos_sin_pairs(cos, sin)
    ql_nope, q_pe = q_prep.mla_qb_q_prep(
        q_c, w_q, w_scale, w_uk_t, cos_sin, rope_dim=ROPE
    )
    q = xla_quantized_matmul(q_c, w_q, w_scale)
    want_ql, want_pe = q_prep.mla_q_prep(q, w_uk_t, cos_sin, rope_dim=ROPE)
    np.testing.assert_array_equal(np.asarray(ql_nope), np.asarray(want_ql))
    np.testing.assert_array_equal(np.asarray(q_pe), np.asarray(want_pe))


def test_qb_q_prep_applies_both_scales():
    """A kernel that dropped the weight's column scales fails here."""
    q_c, w_q, w_scale = _latent_inputs(64, seed=2)
    _, w_uk_t, cos, sin = _inputs(64, seed=2)
    cos_sin = _cos_sin_pairs(cos, sin)
    ql_nope, _ = q_prep.mla_qb_q_prep(q_c, w_q, w_scale, w_uk_t, cos_sin, rope_dim=ROPE)
    q = xla_quantized_matmul(q_c, w_q, jnp.ones_like(w_scale))
    unscaled_ql, _ = q_prep.mla_q_prep(q, w_uk_t, cos_sin, rope_dim=ROPE)
    assert not np.array_equal(np.asarray(ql_nope), np.asarray(unscaled_ql))


def test_qb_q_prep_scheduling_group_tags_the_kernel():
    """The kernel, and only the kernel, carries the group: a quantize op in
    the group would join the indexer's path to its top-k, with gaps."""
    q_c, w_q, w_scale = _latent_inputs(16)
    _, w_uk_t, cos, sin = _inputs(16)
    args = (q_c, w_q, w_scale, w_uk_t, _cos_sin_pairs(cos, sin))
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        text = export.export(
            jax.jit(
                lambda *a: q_prep.mla_qb_q_prep(
                    *a, rope_dim=ROPE, scheduling_group_id=1234
                )
            ),
            platforms=("tpu",),
        )(*args).mlir_module()
    tagged = [line for line in text.splitlines() if "_scheduling_group_id" in line]
    assert len(tagged) == 1 and "tpu_custom_call" in tagged[0], tagged
    assert '"1234"' in tagged[0]


@pytest.mark.parametrize(
    "num_heads, head_dim, rope_dim, q_lora_rank, lkv_dim, supported",
    [
        (64, 256, 64, 2048, 512, True),
        (64, 256, 64, 1536, 512, True),
        (64, 256, 64, 1000, 512, False),
        (64, 256, 64, 3072, 512, False),
        (64, 384, 64, 2048, 512, False),
        (64, 256, 64, 2048, 1024, False),
        (8, 256, 64, 2048, 512, False),
    ],
)
def test_supports_qb_q_prep(
    num_heads, head_dim, rope_dim, q_lora_rank, lkv_dim, supported
):
    assert (
        q_prep.supports_qb_q_prep(num_heads, head_dim, rope_dim, q_lora_rank, lkv_dim)
        is supported
    )


IDX_HEADS, IDX_HEAD_DIM = 32, 128


def _indexer_reference(q, cos, sin):
    """The torch ops' chain: split, GPT-J rope of the leading lanes, cat."""
    q = q.reshape(q.shape[0], IDX_HEADS, IDX_HEAD_DIM)
    x = q[..., :ROPE].astype(jnp.float32)
    c = cos[:, None].astype(jnp.float32)
    s = sin[:, None].astype(jnp.float32)
    x1, x2 = x[..., ::2], x[..., 1::2]
    q_pe = jnp.stack((x1 * c - x2 * s, x2 * c + x1 * s), -1).reshape(x.shape)
    return jnp.concatenate([q_pe.astype(q.dtype), q[..., ROPE:]], -1)


@pytest.mark.parametrize("num_tokens", [16, 64, 1024, 5])
def test_rope_heads_matches_xla_chain_bitwise(num_tokens):
    _, _, cos, sin = _inputs(num_tokens)
    q = 2 * jax.random.normal(
        jax.random.key(3), (num_tokens, IDX_HEADS * IDX_HEAD_DIM)
    ).astype(jnp.bfloat16)
    got = q_prep.rope_heads(
        q, _cos_sin_pairs(cos, sin), num_heads=IDX_HEADS, rope_dim=ROPE
    )
    want = _indexer_reference(q, cos, sin)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize(
    "num_heads, head_dim, rope_dim, supported",
    [
        (32, 128, 64, True),
        (16, 128, 128, True),
        (8, 128, 64, False),
        (32, 256, 64, False),
        (32, 128, 63, False),
    ],
)
def test_supports_rope_heads(num_heads, head_dim, rope_dim, supported):
    assert q_prep.supports_rope_heads(num_heads, head_dim, rope_dim) is supported
