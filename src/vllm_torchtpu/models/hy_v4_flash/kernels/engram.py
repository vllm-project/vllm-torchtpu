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
"""Hy4-Flash Engram's device side in two TensorCore kernels, around the TP
all-reduce of the projection.

`engram_project` turns the table rows a runner hook gathered for this
chip's hash heads into its share of the keys and value:

    rows_h = bf16(rms(rows_h) * lookup_norm[h])          per head
    proj   = bf16(rows @ W + bias)                       [T, (hc + 1) * d]

`W` comes as `[in, out]`, whose minor dimension is the projection's width:
in `[out, in]` it would be this chip's heads (192 lanes on 8 chips). In
xprof traces on a v6e-8, XLA stored such a weight column-major and copied it
into rows before every call.

`engram_update` adds the previous block's output to the residual streams
(optional, as the iHC kernel does) and applies the gated update to each
stream `i` from the all-reduced projection (key `i`, value `hc`):

    key_i = bf16(rms(proj_i) * key_norm[i]),  q_i = bf16(rms(h_i) * query_norm[i])
    dot_i = bf16(bf16(sum(bf16(key_i * q_i))) * d^-0.5)
    gate_i = bf16(sigmoid(sign(dot_i) * bf16(sqrt(max(|dot_i|, 1e-6)))))
    h_i   = bf16(h_i + bf16((gate_i + hc_scale[i]) * gamma * rms(value)) * live)

RMS norms are in f32 with the model's epsilon; the bf16 roundings are the
PyTorch path's. The small weights come as stacks of every Engram layer's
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
from vllm_torchtpu.models.hy_v4_flash.kernels import scoped_vmem_limit

_NN = (((1,), (0,)), ((), ()))  # x [m, k] . w [k, n]
_BLOCK_TOKENS = 64


def _rms(x, eps):
    return x * lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)


def _bf16(x):
    return x.astype(jnp.bfloat16).astype(jnp.float32)


def _entry_spec(stack: jax.Array, slot: int) -> pl.BlockSpec:
    """The layer's `[a, b]` entry of an `[L, a, b]` stack, at index
    `idx[slot]` of the scalar-prefetch indices."""
    return pl.BlockSpec((None, *stack.shape[1:]), lambda i, idx: (idx[slot], 0, 0))


def _project_kernel(
    idx_ref, rows_ref, norm_ref, w_ref, bias_ref, out_ref, *, eps, head_dim
):
    rows = rows_ref[...].astype(jnp.float32)  # [bt, heads * head_dim]
    width = rows.shape[1]
    # Each head's RMS over its own lanes, with full-width masks (a head is not
    # lane-aligned).
    head = lax.broadcasted_iota(jnp.int32, (1, width), 1) // head_dim
    squares = rows * rows
    inv_rms = jnp.zeros_like(rows)
    for h in range(width // head_dim):
        lanes = head == h
        mean = jnp.sum(jnp.where(lanes, squares, 0.0), axis=1, keepdims=True)
        inv_rms = jnp.where(lanes, lax.rsqrt(mean / head_dim + eps), inv_rms)
    normed = rows * inv_rms * pick_row(norm_ref[...], idx_ref[0])
    proj = lax.dot_general(
        normed.astype(jnp.bfloat16), w_ref[...], _NN, preferred_element_type=jnp.float32
    )
    # The bias entry is `[hc + 1, d]`: row i adds to output columns i * d...
    dim = bias_ref.shape[1]
    for i in range(bias_ref.shape[0]):
        bias = bias_ref[i : i + 1, :].astype(jnp.float32)
        cols = slice(i * dim, (i + 1) * dim)
        out_ref[:, cols] = (proj[:, cols] + bias).astype(out_ref.dtype)


@functools.partial(
    jax.jit, static_argnames=("head_dim", "eps", "block_tokens", "interpret")
)
def engram_project(
    rows: jax.Array,
    lookup_norm: jax.Array,
    weight: jax.Array,
    bias: jax.Array,
    indices: jax.Array,
    *,
    head_dim: int,
    eps: float,
    block_tokens: int = _BLOCK_TOKENS,
    interpret: bool = False,
) -> jax.Array:
    """This chip's share of the Engram keys and value.

    Args:
        rows: `[T, heads * head_dim]` bf16 gathered table rows.
        lookup_norm: `[L, heads * head_dim]` stack of the layers' per-head
            RMSNorm weights, each head's `head_dim` values in turn.
        weight: `[heads * head_dim, (hc + 1) * d]` bf16 projection (`[in, out]`).
        bias: `[L, hc + 1, d]` bf16 stack of the layers' biases (zero on all
            but one chip).
        indices: `[2]` int32: this layer's entry in `lookup_norm` and `bias`.
        head_dim: Lanes per head.
        interpret: Run the Pallas interpreter (CPU tests).

    Returns:
        `[T, (hc + 1) * d]` bf16, before the all-reduce over the chips.
    """
    num_tokens, width = rows.shape
    out_width = weight.shape[1]
    assert lookup_norm.shape[1] == width and width % head_dim == 0, lookup_norm.shape
    assert weight.shape == (width, out_width), weight.shape
    assert bias.shape[1] * bias.shape[2] == out_width, bias.shape
    assert bias.shape[2] % 128 == 0, f"bias rows must fill whole vregs: {bias.shape}"
    assert indices.shape == (2,) and indices.dtype == jnp.int32, indices
    block = min(block_tokens, num_tokens)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    out_shape = jax.ShapeDtypeStruct((num_tokens, out_width), rows.dtype)
    # The projection; one rsqrt per token and head; the bias entry once.
    cost = estimate(
        flops=2 * num_tokens * width * out_width,
        transcendentals=num_tokens * (width // head_dim),
        bytes_accessed=nbytes(indices, rows, weight, out_shape)
        + row_block_bytes(lookup_norm)
        + nbytes(bias) // bias.shape[0],
    )
    return pl.pallas_call(
        functools.partial(_project_kernel, eps=eps, head_dim=head_dim),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(pl.cdiv(num_tokens, block),),
            in_specs=[
                pl.BlockSpec((block, width), lambda i, idx: (i, 0)),
                row_spec(lookup_norm, lambda i, idx: idx[0]),
                vmem,
                _entry_spec(bias, 1),
            ],
            out_specs=pl.BlockSpec((block, out_width), lambda i, idx: (i, 0)),
        ),
        out_shape=out_shape,
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=scoped_vmem_limit(interpret=interpret),
        ),
        interpret=interpret,
        name="hy4_flash_engram_project",
    )(indices, rows, lookup_norm, weight, bias)


def _update_kernel(*refs, hc, eps, add, out_norm, out_norm_eps):
    refs = list(refs)
    idx_ref = refs.pop(0)
    h_ref = refs.pop(0)
    out_ref = post_ref = out_w_ref = None
    if add:
        out_ref, post_ref = refs.pop(0), refs.pop(0)
        if out_norm:
            out_w_ref = refs.pop(0)
    proj_ref, live_ref, key_w, query_w, scale_w, gamma_ref, h_out_ref = refs
    dim = gamma_ref.shape[1]
    out = post = None
    if out_ref is not None and post_ref is not None:
        out = out_ref[...].astype(jnp.float32)
        if out_w_ref is not None:
            out_w = pick_row(out_w_ref[...], idx_ref[0])
            out = _bf16(_rms(out, out_norm_eps) * out_w)
        post = post_ref[...]
    value = proj_ref[:, hc * dim : (hc + 1) * dim].astype(jnp.float32)
    signal = pick_row(gamma_ref[...], idx_ref[4]) * _rms(value, eps)
    live = live_ref[...].astype(jnp.float32)
    for i in range(hc):
        cols = pl.ds(i * dim, dim)
        h = h_ref[:, cols].astype(jnp.float32)
        if out is not None and post is not None:
            h = _bf16(post[:, i : i + 1] * out + h)
        key = _bf16(
            _rms(proj_ref[:, cols].astype(jnp.float32), eps)
            * key_w[i : i + 1, :].astype(jnp.float32)
        )
        query = _bf16(_rms(h, eps) * query_w[i : i + 1, :].astype(jnp.float32))
        dot = _bf16(jnp.sum(_bf16(key * query), axis=-1, keepdims=True))
        dot = _bf16(dot * dim**-0.5)
        magnitude = _bf16(jnp.sqrt(jnp.maximum(jnp.abs(dot), 1e-6)))
        gate = _bf16(jax.nn.sigmoid(jnp.sign(dot) * magnitude))
        update = _bf16((gate + scale_w[i : i + 1, :].astype(jnp.float32)) * signal)
        h_out_ref[:, cols] = (h + update * live).astype(h_out_ref.dtype)


@functools.partial(
    jax.jit, static_argnames=("eps", "out_norm_eps", "block_tokens", "interpret")
)
def engram_update(
    hidden: jax.Array,
    out: jax.Array | None,
    post: jax.Array | None,
    out_norm: jax.Array | None,
    proj: jax.Array,
    live: jax.Array,
    key_norm: jax.Array,
    query_norm: jax.Array,
    hc_scale: jax.Array,
    gamma: jax.Array,
    indices: jax.Array,
    *,
    eps: float,
    out_norm_eps: float = 0.0,
    block_tokens: int = _BLOCK_TOKENS,
    interpret: bool = False,
) -> jax.Array:
    """The residual streams after the Engram update.

    Args:
        hidden: `[T, hc * d]` bf16 residual streams.
        out: `[T, d]` previous block output to add first, or None.
        post: `[T, hc]` f32 post gates for `out`.
        out_norm: `[L', d]` stack of RMSNorm weights for `out`, or None to
            add it as is.
        proj: `[T, (hc + 1) * d]` bf16 all-reduced keys and value.
        live: `[T, 1]`, 1 for tokens with Engram buckets, else 0.
        key_norm, query_norm, hc_scale: `[L, hc, d]` bf16 stacks of the
            layers' weights.
        gamma: `[L, d]` bf16 stack of the layers' weights.
        indices: `[5]` int32: this layer's entry in `out_norm` (unused
            without it), `key_norm`, `query_norm`, `hc_scale` and `gamma`.
        eps: The Engram norms' epsilon.
        out_norm_eps: `out_norm`'s epsilon.
        interpret: Run the Pallas interpreter (CPU tests).

    Returns:
        `[T, hc * d]` bf16 streams.
    """
    num_tokens, width = hidden.shape
    _, hc, dim = key_norm.shape
    assert width == hc * dim and proj.shape == (num_tokens, (hc + 1) * dim)
    assert query_norm.shape[1:] == hc_scale.shape[1:] == (hc, dim)
    assert gamma.shape[1] == dim, gamma.shape
    assert indices.shape == (5,) and indices.dtype == jnp.int32, indices
    add = out is not None
    block = min(block_tokens, num_tokens)

    def rows(cols):
        return pl.BlockSpec((block, cols), lambda i, idx: (i, 0))

    args, specs = [hidden], [rows(width)]
    if add:
        assert post is not None
        args += [out, post]
        specs += [rows(dim), rows(hc)]
        if out_norm is not None:
            assert out_norm.shape[1] == dim, out_norm.shape
            args.append(out_norm)
            specs.append(row_spec(out_norm, lambda i, idx: idx[0]))
    args += [proj, live.reshape(num_tokens, 1), key_norm, query_norm, hc_scale, gamma]
    specs += [
        rows((hc + 1) * dim),
        rows(1),
        _entry_spec(key_norm, 1),
        _entry_spec(query_norm, 2),
        _entry_spec(hc_scale, 3),
        row_spec(gamma, lambda i, idx: idx[4]),
    ]
    out_shape = jax.ShapeDtypeStruct(hidden.shape, hidden.dtype)
    # About ten VPU operations per stream value (two RMS norms, the key and
    # query product, the gated add) and two more with `out` added; per token
    # and stream two rsqrt, a sqrt and a sigmoid, and the value's rsqrt.
    flops = (10 + 2 * add) * num_tokens * width
    transcendentals = num_tokens * (4 * hc + 1 + (out_norm is not None))
    tiles = [row_block_bytes(w) for w in (gamma, out_norm) if w is not None]
    entries = [nbytes(w) // w.shape[0] for w in (key_norm, query_norm, hc_scale)]
    cost = estimate(
        flops=flops,
        transcendentals=transcendentals,
        bytes_accessed=nbytes(indices, hidden, out, post, proj, live, out_shape)
        + sum(tiles)
        + sum(entries),
    )
    return pl.pallas_call(
        functools.partial(
            _update_kernel,
            hc=hc,
            eps=eps,
            add=add,
            out_norm=out_norm is not None,
            out_norm_eps=out_norm_eps,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(pl.cdiv(num_tokens, block),),
            in_specs=specs,
            out_specs=rows(width),
        ),
        out_shape=out_shape,
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=scoped_vmem_limit(interpret=interpret),
        ),
        interpret=interpret,
        name="hy4_flash_engram_update",
    )(indices, *args)
