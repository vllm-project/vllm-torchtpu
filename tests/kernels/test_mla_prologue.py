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
"""TPU test of the fused MLA prologue against the unfused math.

The reference is the PyTorch path's sequence of XLA ops on the same weight
layouts. Only the matmuls' accumulation order differs, so each output may
differ from it by the bf16 rounding of a projection.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from tests.utils.cost_estimates import kernel_cost_estimates
from tests.utils.interpret import v6e_device, v6e_mesh
from vllm_torchtpu.kernels.mla import prologue

HIDDEN, Q_LORA, LATENT, NOPE, ROPE = 3072, 1024, 512, 192, 64
EPS = 1e-6
# The layer's entries in stacks of 21 layers' copies: its q_norm weight in
# the last, partial tile of 16 bf16 rows.
LAYERS, FREQ_AT, Q_NORM_AT, KV_NORM_AT = 21, 5, 18, 3


def _inputs(num_tokens, heads):
    """The prologue's inputs with the layer's RoPE frequencies and norm
    weights inside stacks, and the same inputs with those entries alone."""
    rng = np.random.default_rng(num_tokens + heads)

    def weight(*shape):
        return jnp.asarray(rng.standard_normal(shape) * shape[-1] ** -0.5, jnp.bfloat16)

    common = (
        jnp.asarray(rng.standard_normal((num_tokens, HIDDEN)), jnp.bfloat16),
        jnp.asarray(rng.integers(0, 1 << 17, num_tokens), jnp.int32),
    )
    freqs = 1e4 ** (-np.arange(0, ROPE, 2) / ROPE)
    # The other layers' frequencies, of other bases.
    freqs = freqs[:, None] ** rng.uniform(0.5, 1.5, (1, LAYERS))
    freqs[:, FREQ_AT] = 1e4 ** (-np.arange(0, ROPE, 2) / ROPE)
    freqs = jnp.asarray(freqs, jnp.float32)
    q_norm = jnp.asarray(rng.uniform(0.5, 1.5, (LAYERS, Q_LORA)), jnp.bfloat16)
    kv_norm = jnp.asarray(rng.uniform(0.5, 1.5, (LAYERS, LATENT)), jnp.bfloat16)
    weights = (
        weight(LATENT + ROPE, HIDDEN),
        weight(Q_LORA, HIDDEN),
        weight(heads * (NOPE + ROPE), Q_LORA),
        weight(heads, NOPE, LATENT),
    )
    indices = jnp.asarray([FREQ_AT, Q_NORM_AT, KV_NORM_AT], jnp.int32)
    stacked = (*common, freqs, q_norm, kv_norm, *weights, indices)
    entries = (freqs[:, FREQ_AT], q_norm[Q_NORM_AT], kv_norm[KV_NORM_AT])
    return stacked, (*common, *entries, *weights)


def _rms_norm(x, weight):
    x = x.astype(jnp.float32)
    x = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + EPS)
    return (x * weight.astype(jnp.float32)).astype(jnp.bfloat16)


def _rope(x, positions, inv_freq):
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq[None, :]
    shape = (x.shape[0],) + (1,) * (x.ndim - 2) + inv_freq.shape
    cos = jnp.cos(freqs).astype(jnp.bfloat16).astype(jnp.float32).reshape(shape)
    sin = jnp.sin(freqs).astype(jnp.bfloat16).astype(jnp.float32).reshape(shape)
    x = x.astype(jnp.float32)
    even, odd = x[..., 0::2], x[..., 1::2]
    out = jnp.stack((even * cos - odd * sin, odd * cos + even * sin), -1)
    return out.reshape(x.shape).astype(jnp.bfloat16)


@jax.jit
def _reference(x, positions, inv_freq, q_norm, kv_norm, w_kv_a, w_q_a, w_q_b, w_uk_t):
    def proj(a, w):
        return jnp.dot(a, w.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    q_c = _rms_norm(proj(x, w_q_a), q_norm)
    kv = proj(x, w_kv_a)
    q = proj(q_c, w_q_b).reshape(x.shape[0], w_uk_t.shape[0], NOPE + ROPE)
    ql_nope = jnp.einsum(
        "thn,hnl->thl", q[..., :NOPE], w_uk_t, preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    return (
        q_c,
        ql_nope,
        _rope(q[..., NOPE:], positions, inv_freq),
        _rms_norm(kv[:, :LATENT], kv_norm),
        _rope(kv[:, LATENT:], positions, inv_freq),
    )


def _weight_bytes(heads: int) -> int:
    return 2 * (
        (LATENT + ROPE) * HIDDEN
        + Q_LORA * HIDDEN
        + heads * (NOPE + ROPE) * Q_LORA
        + heads * NOPE * LATENT
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens, heads, block_tokens",
    [
        (16, 8, 512),  # decode, sliding-window layer heads
        (16, 4, 512),  # decode, DSA layer heads
        (600, 4, 512),  # a partial last token block
        (1024, 8, 512),  # two whole 512-token blocks (four where the block halves)
        # Every head on each rank: on a v6e the default block halves to the
        # 128 tokens that fit VMEM next to the 32 heads' weights. A v7x's
        # VMEM can't hold those weights.
        (1024, 32, 512),
    ],
)
def test_mla_prologue_matches_unfused_math(num_tokens, heads, block_tokens):
    args, entries = _inputs(num_tokens, heads)
    if _weight_bytes(heads) > pltpu.get_tpu_info().vmem_capacity_bytes // 4:
        with pytest.raises(NotImplementedError, match="keeps its weights in VMEM"):
            prologue.mla_prologue(*args, eps=EPS, block_tokens=block_tokens)
        return
    got = prologue.mla_prologue(*args, eps=EPS, block_tokens=block_tokens)
    want = _reference(*entries)
    names = ("q_c", "ql_nope", "q_pe", "kv_c", "k_pe")
    for name, a, b in zip(names, got, want, strict=True):
        assert a.shape == b.shape, (name, a.shape, b.shape)
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
        # Two to four bf16 ulps of the largest value: a projection rounded the
        # other way, carried through the norm or RoPE.
        tol = 2.0**-6 * np.abs(b).max()
        np.testing.assert_allclose(a, b, rtol=0, atol=tol, err_msg=name)
        assert np.mean(a == b) > 0.3, f"{name}: too few bit-exact values"


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_tokens, heads", [(16, 8), (600, 4)])
def test_mla_prologue_pads_q_pe_with_zeros(num_tokens, heads):
    args, _ = _inputs(num_tokens, heads)
    plain = prologue.mla_prologue(*args, eps=EPS)
    padded = prologue.mla_prologue(*args, eps=EPS, q_pe_lanes=128)

    q_pe = np.asarray(padded[2], np.float32)
    assert q_pe.shape == (num_tokens, heads, 128)
    np.testing.assert_array_equal(q_pe[..., :ROPE], np.asarray(plain[2], np.float32))
    assert (q_pe[..., ROPE:] == 0).all()
    for a, b in zip(padded[:2] + padded[3:], plain[:2] + plain[3:], strict=True):
        np.testing.assert_array_equal(
            np.asarray(a, np.float32), np.asarray(b, np.float32)
        )


@pytest.mark.tpu_test
def test_mla_prologue_takes_the_stacks_as_they_are():
    """The stacks of RoPE frequencies and norm weights, and the indices,
    reach the Mosaic call as they are: no XLA op slices the layer's entries
    out of them around every call."""
    args, _ = _inputs(16, 4)
    text = prologue.mla_prologue.lower(*args, eps=EPS).as_text()
    (operands,) = re.findall(r"@tpu_custom_call\(([^)]*)\)", text)
    for arg in (2, 3, 4, 9):
        assert f"%arg{arg}" in operands.split(", "), (arg, operands)


def test_mla_prologue_estimates_its_matmuls_and_rotations():
    """Lowered for a v6e on any host."""
    heads = 8
    args, _ = _inputs(16, heads)
    with v6e_device():
        got = kernel_cost_estimates(
            lambda *args: prologue.mla_prologue(*args, eps=EPS), *args, mesh=v6e_mesh()
        )["mla_prologue"]
        tile = pltpu.get_tpu_info().get_sublane_tiling(jnp.bfloat16)
    head_dim = NOPE + ROPE
    projections = HIDDEN * (LATENT + ROPE + Q_LORA) + Q_LORA * heads * head_dim
    # Plus the heads' absorption and a lane swap for k_pe and each head.
    assert got["flops"] == 2 * 16 * (
        projections + heads * NOPE * LATENT + (1 + heads) * ROPE * ROPE
    )
    assert got["transcendentals"] == 16 * (2 * ROPE + 2)
    weights = projections + heads * NOPE * LATENT
    outputs = 16 * (Q_LORA + heads * (LATENT + ROPE) + LATENT + ROPE)
    # bf16 x, weights and outputs; the int32 indices and positions, the f32
    # frequency stack and one tile of each bf16 norm stack (the chip's
    # sublane tiling of rows).
    assert got["bytes_accessed"] == (
        2 * (16 * HIDDEN + weights + outputs)
        + 4 * (3 + 16 + ROPE // 2 * LAYERS)
        + 2 * tile * (Q_LORA + LATENT)
    )


def _block(heads: int, vmem_mib: int, block_tokens: int = 512) -> int | None:
    return prologue.prologue_block(
        hidden=HIDDEN,
        q_lora=Q_LORA,
        heads=heads,
        nope=NOPE,
        latent=LATENT,
        rope_dim=ROPE,
        q_pe_lanes=128,
        weight_bytes=_weight_bytes(heads),
        block_tokens=block_tokens,
        num_tokens=2048,
        vmem_capacity=vmem_mib * 2**20,
    )


def test_mla_prologue_halves_its_block_until_it_fits():
    """Hy4-Flash's 8 heads keep 512-token blocks on a v6e (128 MiB) and
    take 256 on a v7x (64 MiB); 32 heads take 128 on a v6e."""
    assert _block(8, 128) == 512
    assert _block(8, 64) == 256
    assert _block(32, 128) == 128
    # 31.4 MiB of weights and 8 tokens over half of 64 MiB.
    assert _block(32, 64) is None


def test_mla_prologue_rejects_weights_over_a_quarter_of_vmem():
    """36 heads' weights take 34.1 MiB, over a quarter of a v6e's VMEM."""
    args, _ = _inputs(8, 4)
    heads = 36
    shapes = [jax.ShapeDtypeStruct(a.shape, a.dtype) for a in args]
    shapes[7] = jax.ShapeDtypeStruct((heads * (NOPE + ROPE), Q_LORA), jnp.bfloat16)
    shapes[8] = jax.ShapeDtypeStruct((heads, NOPE, LATENT), jnp.bfloat16)
    with (
        v6e_device(),
        pytest.raises(NotImplementedError, match="keeps its weights in VMEM"),
    ):
        jax.eval_shape(lambda *a: prologue.mla_prologue(*a, eps=EPS), *shapes)
