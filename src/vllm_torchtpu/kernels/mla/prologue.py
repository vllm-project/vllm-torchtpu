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
"""The MLA prologue in one TensorCore kernel: hidden states to the absorbed
queries and this step's latents.

    q_c     = rms_norm(x @ W_q_a.T)
    kv      = x @ W_kv_a.T;  kv_c = rms_norm(kv[:, :L]);  k_pe = rope(kv[:, L:])
    q       = q_c @ W_q_b.T, per head [nope | rope]
    ql_nope = q[..., :nope] @ W_UK_T[h];  q_pe = rope(q[..., nope:])

with GPT-J (interleaved pair) RoPE. Every projection is rounded to bf16;
RMSNorm (weight multiply included) and RoPE run in f32 with cos/sin rounded
to bf16, as vLLM's TPU path does.

The weights are whole VMEM operands in vLLM's `[out, in]` layout: in xprof
traces on a v6e, XLA prefetched them while earlier ops (the TP all-reduce)
ran. Later token blocks reuse them. Heads are written two at a time: a pair
of bf16 rows shares one 32-bit sublane, so the kernel packs a pair and
stores whole words.
`q_pe` can come out zero-padded to an attention kernel's lane width (it
costs no HBM traffic: a 64-lane bf16 row takes a 128-lane tile anyway).

The RoPE frequencies and the norm weights come as stacks of every layer's
copies, with the layer's indices (`kernels/layer_stacks.py`).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import estimate, nbytes
from vllm_torchtpu.kernels.layer_stacks import pick_row, row_block_bytes, row_spec

_NT = (((1,), (1,)), ((), ()))  # x [m, k] . w [n, k]


def _dot_nt(x: jax.Array, w: jax.Array) -> jax.Array:
    return lax.dot_general(x, w, _NT, preferred_element_type=jnp.float32)


# A tile's rows of 32-bit values, and its lanes.
_SUBLANES, _LANES = 8, 128


def prologue_block(
    *,
    hidden: int,
    q_lora: int,
    heads: int,
    nope: int,
    latent: int,
    rope_dim: int,
    q_pe_lanes: int,
    weight_bytes: int,
    block_tokens: int,
    num_tokens: int,
    vmem_capacity: int,
) -> int | None:
    """Tokens per grid step of `mla_prologue`: `block_tokens`, halved while
    the weights, the double-buffered token blocks in and out (narrow rows
    take whole 128-lane tiles) and the projections' f32 products don't fit
    its VMEM limit (half of `vmem_capacity`); None if 8 tokens don't."""

    def lanes(width: int) -> int:
        return -(-width // _LANES) * _LANES

    io = (
        _LANES * 4  # the position, an int32 column
        + hidden * 2
        + 2 * (q_lora + heads * (latent + lanes(q_pe_lanes)) + latent + lanes(rope_dim))
    )
    work = 4 * (latent + rope_dim + q_lora + heads * (nope + rope_dim))
    block = min(block_tokens, num_tokens)
    while weight_bytes + block * (2 * io + work) > vmem_capacity // 2:
        if block <= _SUBLANES:
            return None
        block = max(_SUBLANES, block // 2 // _SUBLANES * _SUBLANES)
    return block


def _rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    x = x.astype(jnp.float32)
    x = x * lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x * weight.astype(jnp.float32)).astype(jnp.bfloat16)


def _pack_pair(lo: jax.Array, hi: jax.Array) -> jax.Array:
    """Two bf16 arrays as the u32 words of their row pair (`lo` low)."""
    lo_bits = pltpu.bitcast(lo.astype(jnp.float32), jnp.uint32) >> 16
    hi_bits = pltpu.bitcast(hi.astype(jnp.float32), jnp.uint32)
    return (hi_bits & jnp.uint32(0xFFFF0000)) | lo_bits


def _kernel(
    idx_ref,  # SMEM [3] i32: inv_freq column, q_norm row, kv_norm row
    pos_ref,  # [bt, 1] i32
    x_ref,  # [bt, D] bf16
    inv_freq_ref,  # SMEM [R / 2, layers] f32
    q_norm_ref,  # rows of the [layers, QL] stack
    kv_norm_ref,  # rows of the [layers', L] stack
    w_kv_a,  # [L + R, D]
    w_q_a,  # [QL, D]
    w_q_b,  # [H * (N + R), QL]
    w_uk_t,  # [H, N, L]
    q_c_ref,  # [bt, QL]
    ql_nope_ref,  # [bt, H, L]
    q_pe_ref,  # [bt, H, R or q_pe_lanes]
    kv_c_ref,  # [bt, L]
    k_pe_ref,  # [bt, R]
    *,
    eps: float,
):
    heads, nope, latent = w_uk_t.shape
    rope_dim = k_pe_ref.shape[1]
    head_dim = nope + rope_dim

    # Lane j rotates with inv_freq[j // 2].
    pair_of_lane = lax.broadcasted_iota(jnp.int32, (1, rope_dim), 1) // 2
    inv_freq = jnp.zeros((1, rope_dim), jnp.float32)
    layer_col = idx_ref[0]
    for i in range(rope_dim // 2):
        inv_freq = jnp.where(pair_of_lane == i, inv_freq_ref[i, layer_col], inv_freq)
    freqs = pos_ref[...].astype(jnp.float32) * inv_freq
    cos = jnp.cos(freqs).astype(jnp.bfloat16).astype(jnp.float32)
    sin = jnp.sin(freqs).astype(jnp.bfloat16).astype(jnp.float32)
    lane = lax.broadcasted_iota(jnp.int32, freqs.shape, 1)
    sin = jnp.where(lane % 2 == 0, -sin, sin)
    row = lax.broadcasted_iota(jnp.int32, (rope_dim, rope_dim), 0)
    col = lax.broadcasted_iota(jnp.int32, (rope_dim, rope_dim), 1)
    # v @ swap is v with each lane pair swapped; exact, one product per lane.
    swap = (row == (col ^ 1)).astype(jnp.bfloat16)

    def rope(v):
        swapped = jnp.dot(v, swap, preferred_element_type=jnp.float32)
        return (v.astype(jnp.float32) * cos + swapped * sin).astype(jnp.bfloat16)

    x = x_ref[...]
    kv = _dot_nt(x, w_kv_a[...]).astype(jnp.bfloat16)
    kv_norm = pick_row(kv_norm_ref[...], idx_ref[2])
    kv_c_ref[...] = _rms_norm(kv[:, :latent], kv_norm, eps)
    k_pe_ref[...] = rope(kv[:, latent:])
    q_norm = pick_row(q_norm_ref[...], idx_ref[1])
    q_c = _rms_norm(_dot_nt(x, w_q_a[...]).astype(jnp.bfloat16), q_norm, eps)
    q_c_ref[...] = q_c
    q = _dot_nt(q_c, w_q_b[...]).astype(jnp.bfloat16)
    ql_nope_words = ql_nope_ref.bitcast(jnp.uint32)  # [bt, H / 2, L]
    q_pe_words = q_pe_ref.bitcast(jnp.uint32)  # [bt, H / 2, R]
    for pair in range(heads // 2):
        absorbed, rotated = [], []
        for h in (2 * pair, 2 * pair + 1):
            q_h = q[:, h * head_dim : (h + 1) * head_dim]
            absorbed.append(
                jnp.dot(q_h[:, :nope], w_uk_t[h], preferred_element_type=jnp.float32)
            )
            rotated.append(rope(q_h[:, nope:]))
        ql_nope_words[:, pair, :] = _pack_pair(
            *(a.astype(jnp.bfloat16) for a in absorbed)
        )
        pad = q_pe_words.shape[-1] - rope_dim
        if pad:
            # Whole words, zeros included: no lane keeps what VMEM held.
            zeros = jnp.zeros((q.shape[0], pad), jnp.bfloat16)
            rotated = [jnp.concatenate([r, zeros], axis=1) for r in rotated]
        q_pe_words[:, pair, :] = _pack_pair(*rotated)


@functools.partial(jax.jit, static_argnames=("eps", "block_tokens", "q_pe_lanes"))
def mla_prologue(
    x: jax.Array,
    positions: jax.Array,
    inv_freq: jax.Array,
    q_norm_weight: jax.Array,
    kv_norm_weight: jax.Array,
    w_kv_a: jax.Array,
    w_q_a: jax.Array,
    w_q_b: jax.Array,
    w_uk_t: jax.Array,
    indices: jax.Array,
    *,
    eps: float,
    block_tokens: int = 512,
    q_pe_lanes: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run the MLA prologue on this chip's heads.

    Args:
        x: `[T, D]` bf16 hidden states.
        positions: `[T]` int32.
        inv_freq: `[R / 2, layers]` f32 stack of the layers' RoPE inverse
            frequencies.
        q_norm_weight: `[layers, QL]` stack of q_a_layernorm weights.
        kv_norm_weight: `[layers', L]` stack of kv_a_layernorm weights.
        w_kv_a: `[L + R, D]` bf16 kv_a_proj_with_mqa weight.
        w_q_a: `[QL, D]` bf16 q_a_proj weight.
        w_q_b: `[H * (N + R), QL]` bf16 q_b_proj weight (this chip's heads).
        w_uk_t: `[H, N, L]` bf16 absorbed key up-projection.
        indices: `[3]` int32: this layer's column of `inv_freq` and its rows
            of `q_norm_weight` and `kv_norm_weight`.
        eps: RMSNorm epsilon of both norms.
        block_tokens: tokens per grid step; halved until the blocks fit the
            VMEM limit (`prologue_block`).
        q_pe_lanes: `q_pe`'s last dimension, zeros past `R`; `R` if None.

    Returns:
        `q_c [T, QL]`, `ql_nope [T, H, L]`, `q_pe [T, H, q_pe_lanes]`,
        `kv_c [T, L]`, `k_pe [T, R]`, all bf16.
    """
    num_tokens, hidden = x.shape
    heads, nope, latent = w_uk_t.shape
    q_lora = w_q_a.shape[0]
    rope_dim = w_kv_a.shape[0] - latent
    weights = (w_kv_a, w_q_a, w_q_b, w_uk_t)
    for w in (x,) + weights:
        assert w.dtype == jnp.bfloat16, f"mla_prologue takes bf16, got {w.dtype}"
    assert heads % 2 == 0, f"mla_prologue writes heads in pairs, got {heads}"
    assert rope_dim % 2 == 0 and inv_freq.shape[0] == rope_dim // 2, inv_freq.shape
    assert q_norm_weight.shape[1] == q_lora, q_norm_weight.shape
    assert kv_norm_weight.shape[1] == latent, kv_norm_weight.shape
    assert indices.shape == (3,) and indices.dtype == jnp.int32, indices
    assert w_q_a.shape == (q_lora, hidden) and w_kv_a.shape[1] == hidden
    assert w_q_b.shape == (heads * (nope + rope_dim), q_lora), w_q_b.shape
    q_pe_lanes = rope_dim if q_pe_lanes is None else q_pe_lanes
    assert q_pe_lanes >= rope_dim, (q_pe_lanes, rope_dim)
    vmem_capacity = pltpu.get_tpu_info().vmem_capacity_bytes
    weight_bytes = sum(w.size * w.dtype.itemsize for w in weights)
    if weight_bytes > vmem_capacity // 4:
        raise NotImplementedError(
            f"mla_prologue keeps its weights in VMEM: {weight_bytes / 2**20:.1f} "
            f"MiB of weights exceed a quarter of the chip's "
            f"{vmem_capacity / 2**20:.0f} MiB; shard the heads over more chips"
        )
    block = prologue_block(
        hidden=hidden,
        q_lora=q_lora,
        heads=heads,
        nope=nope,
        latent=latent,
        rope_dim=rope_dim,
        q_pe_lanes=q_pe_lanes,
        weight_bytes=weight_bytes,
        block_tokens=block_tokens,
        num_tokens=num_tokens,
        vmem_capacity=vmem_capacity,
    )
    if block is None:
        raise NotImplementedError(
            f"mla_prologue: no token block from block_tokens {block_tokens} down "
            f"to 8 fits next to {weight_bytes / 2**20:.1f} MiB of weights in half "
            f"the chip's {vmem_capacity / 2**20:.0f} MiB"
        )
    rows = lambda width: pl.BlockSpec((block, width), lambda i, idx: (i, 0))  # noqa: E731
    heads_rows = lambda width: pl.BlockSpec(  # noqa: E731
        (block, heads, width), lambda i, idx: (i, 0, 0)
    )
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    norm_specs = [
        row_spec(q_norm_weight, lambda i, idx: idx[1]),
        row_spec(kv_norm_weight, lambda i, idx: idx[2]),
    ]
    out_shape = [
        jax.ShapeDtypeStruct((num_tokens, q_lora), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, heads, latent), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, heads, q_pe_lanes), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, latent), jnp.bfloat16),
        jax.ShapeDtypeStruct((num_tokens, rope_dim), jnp.bfloat16),
    ]
    positions = positions.reshape(num_tokens, 1).astype(jnp.int32)
    inv_freq = inv_freq.astype(jnp.float32)
    projected = hidden * (latent + rope_dim + q_lora) + q_lora * w_q_b.shape[0]
    # The projections, the heads' absorption and one lane-swap matmul per
    # rotation (`k_pe` and each head); a cos, a sin per rotary lane and two
    # rsqrt per token.
    cost = estimate(
        flops=2 * num_tokens * (projected + heads * nope * latent)
        + 2 * num_tokens * (1 + heads) * rope_dim**2,
        transcendentals=2 * num_tokens * (rope_dim + 1),
        bytes_accessed=nbytes(indices, positions, x, inv_freq, *weights, *out_shape)
        + row_block_bytes(q_norm_weight)
        + row_block_bytes(kv_norm_weight),
    )
    return pl.pallas_call(
        functools.partial(_kernel, eps=eps),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(pl.cdiv(num_tokens, block),),
            in_specs=[rows(1), rows(hidden), smem, *norm_specs] + [vmem] * len(weights),
            out_specs=[
                rows(q_lora),
                heads_rows(latent),
                heads_rows(q_pe_lanes),
                rows(latent),
                rows(rope_dim),
            ],
        ),
        out_shape=out_shape,
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_capacity // 2,
        ),
        name="mla_prologue",
    )(
        indices,
        positions,
        x,
        inv_freq,
        q_norm_weight,
        kv_norm_weight,
        *weights,
    )
