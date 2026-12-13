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
"""Tests for pack_latent (TPU_MLA_PACK_LATENT).

The kernel's cache words are bit for bit the served graph's: `rms_norm`'s ops
on the latent, the NeoX rope of k_pe in bf16, the fp8 cast at k_scale 1 and
`pack_tokens`, compiled as torch_tpu compiles the served graph (no XLA excess
precision, so every bf16 cast is a rounding). On a TPU at GLM-5.2's buckets;
on CPU in interpret mode at a small step.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla import pack_latent
from vllm_torchtpu.kernels.mla.kv_cache_utils import pack_tokens

FP8 = jnp.float8_e4m3fn
# GLM-5.2's q/kv_a projection: q latent, kv latent, rope key.
Q_RANK, KV_RANK, ROPE = 2048, 512, 64
WIDTH = Q_RANK + KV_RANK + ROPE
EPS = 1e-5


def _on_tpu() -> bool:
    return jax.devices()[0].platform == "tpu"


@pytest.fixture
def tpu():
    if not _on_tpu():
        pytest.skip("needs a TPU")


def _operands(tokens, seed=0):
    """A projection output (some latent rows large enough to clamp in fp8),
    the norm weight and per-token [cos | sin] rows of a real rope table."""
    rng = np.random.default_rng(seed)
    qkv = rng.standard_normal((tokens, WIDTH), np.float32)
    qkv[:, Q_RANK : Q_RANK + KV_RANK] *= 0.05 * (1 + 3 * rng.random((tokens, 1)))
    qkv[:, Q_RANK + KV_RANK :] *= 2.0
    w = rng.standard_normal(KV_RANK).astype(np.float32) * 0.5
    w[::11] *= 30.0
    inv_freq = 1.0 / (1e6 ** (np.arange(0, ROPE, 2) / ROPE))
    ang = rng.integers(0, 65536, tokens)[:, None] * inv_freq[None]
    cos_sin = np.concatenate([np.cos(ang), np.sin(ang)], -1)
    return (
        jnp.asarray(qkv, jnp.bfloat16),
        jnp.asarray(w, jnp.bfloat16),
        jnp.asarray(cos_sin, jnp.bfloat16),
    )


def _inv_rms(qkv):
    x = qkv[:, Q_RANK : Q_RANK + KV_RANK].astype(jnp.float32)
    return jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS)


def _served_words(qkv, w, cos_sin, inv_rms=None):
    """The served graph: rms_norm, the k_pe rope, the fp8 cast, pack_tokens.
    `inv_rms` replaces the norm's own statistic where given."""
    if inv_rms is None:
        inv_rms = _inv_rms(qkv)
    kv = qkv[:, Q_RANK : Q_RANK + KV_RANK].astype(jnp.float32)
    kv = (kv * inv_rms).astype(jnp.bfloat16) * w
    pe = qkv[:, Q_RANK + KV_RANK :]
    cos, sin = cos_sin[:, : ROPE // 2], cos_sin[:, ROPE // 2 :]
    x1, x2 = pe[:, : ROPE // 2], pe[:, ROPE // 2 :]
    pe = jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)

    def fp8(v):
        return jnp.clip(v.astype(jnp.float32), -448.0, 448.0).astype(FP8)

    return pack_tokens(fp8(kv), KV_RANK), pack_tokens(fp8(pe), ROPE)


def _kernel_words(qkv, w, cos_sin, interpret=False):
    return pack_latent.pack_latent(
        qkv,
        _inv_rms(qkv),
        w,
        cos_sin,
        kv_offset=Q_RANK,
        kv_rank=KV_RANK,
        rope_dim=ROPE,
        interpret=interpret,
    )


def _served_jit(fn, *args):
    """`fn` compiled with excess precision off, as torch_tpu compiles."""
    return (
        jax.jit(fn)
        .lower(*args)
        .compile(compiler_options={"xla_allow_excess_precision": False})(*args)
    )


def _differing(a, b):
    return [int(jnp.sum(x != y)) for x, y in zip(a, b)]


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [512, 1024, 2048, 2560, 3072, 3584, 4096])
def test_bitwise_served_graph_glm52(tpu, tokens):
    operands = _operands(tokens, seed=tokens)
    want = _served_jit(_served_words, *operands)
    got = _served_jit(_kernel_words, *operands)
    assert _differing(got, want) == [0, 0]


@pytest.mark.tpu_test
def test_one_ulp_off_is_caught(tpu):
    qkv, w, cos_sin = _operands(1024)
    want = _served_jit(_served_words, qkv, w, cos_sin)
    bits = jax.lax.bitcast_convert_type(w, jnp.uint16) ^ jnp.uint16(1)
    w_ulp = jax.lax.bitcast_convert_type(bits, jnp.bfloat16)
    pe_col = Q_RANK + KV_RANK + 5
    qkv_ulp = qkv.at[:, pe_col].set(
        jax.lax.bitcast_convert_type(
            jax.lax.bitcast_convert_type(qkv[:, pe_col], jnp.uint16) ^ jnp.uint16(1),
            jnp.bfloat16,
        )
    )
    nope, _ = _served_jit(_kernel_words, qkv, w_ulp, cos_sin)
    _, rope = _served_jit(_kernel_words, qkv_ulp, w, cos_sin)
    assert int(jnp.sum(nope != want[0])) > 0
    assert int(jnp.sum(rope != want[1])) > 0


@pytest.mark.parametrize("tokens", [512, 1024, 1536, 2048])
def test_interpret_matches_served_graph(tokens):
    if _on_tpu():
        pytest.skip("interpret mode is a host-only check")
    # On CPU the statistic's rounding depends on the fusion it lands in, so
    # both sides take the one the kernel is handed (on TPU the served graph
    # computes its own, test_bitwise_served_graph_glm52).
    qkv, w, cos_sin = _operands(tokens, seed=tokens)
    inv = _served_jit(_inv_rms, qkv)
    want = _served_jit(_served_words, qkv, w, cos_sin, inv)
    got = _served_jit(
        lambda *a: pack_latent.pack_latent(
            *a, kv_offset=Q_RANK, kv_rank=KV_RANK, rope_dim=ROPE, interpret=True
        ),
        qkv,
        inv,
        w,
        cos_sin,
    )
    assert _differing(got, want) == [0, 0]


def _tail_words(qkv, w, cos_sin, interpret=False):
    """The kernel on the projection's kv columns alone (TPU_PREFILL_NORM_QKVA
    emits them as their own array), the statistic from that array too."""
    kv = qkv[:, Q_RANK:]
    x = kv[:, :KV_RANK].astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS)
    return pack_latent.pack_latent(
        kv,
        inv,
        w,
        cos_sin,
        kv_offset=0,
        kv_rank=KV_RANK,
        rope_dim=ROPE,
        interpret=interpret,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [512, 1024, 2048, 2560, 3072, 3584, 4096])
def test_bitwise_kv_tail_glm52(tpu, tokens):
    operands = _operands(tokens, seed=tokens)
    want = _served_jit(_served_words, *operands)
    got = _served_jit(_tail_words, *operands)
    assert _differing(got, want) == [0, 0]


@pytest.mark.parametrize("tokens", [512, 1024])
def test_interpret_kv_tail_matches_full(tokens):
    if _on_tpu():
        pytest.skip("interpret mode is a host-only check")
    qkv, w, cos_sin = _operands(tokens, seed=tokens)
    full = _served_jit(lambda *a: _kernel_words(*a, interpret=True), qkv, w, cos_sin)
    tail = _served_jit(lambda *a: _tail_words(*a, interpret=True), qkv, w, cos_sin)
    assert _differing(tail, full) == [0, 0]


def test_supports():
    assert pack_latent.supports(4096, KV_RANK + ROPE, 0, KV_RANK, ROPE)
    assert pack_latent.supports(4096, WIDTH, Q_RANK, KV_RANK, ROPE)
    assert not pack_latent.supports(4000, WIDTH, Q_RANK, KV_RANK, ROPE)
    assert not pack_latent.supports(4096, WIDTH, Q_RANK, KV_RANK, 2 * ROPE)
