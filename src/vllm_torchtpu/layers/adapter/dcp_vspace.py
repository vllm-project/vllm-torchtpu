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
"""TPU_DCP_MERGE_VSPACE_FUSED: the V-space DCP merge operand of
#1935 trial 6 (TPU_DCP_MERGE_VSPACE), ported onto TPU_DCP_MLA_UV_BEFORE_MERGE.

`vspace_weighted_heads_major` builds the chunked merge's reduce-scatter
operand in V space in one XLA computation: a head-batched matmul of this
rank's latent partial with W_UV for every head of the DCP group, written
heads-major, times the merge weight, `where`-masked and rounded once. The
pre-merge `project_uv_heads` + weighted heads-major operand it replaces run
as separate ops with relayouts in between.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas


from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs

HEAD_BLOCK = 8
LANE_ALIGN = 128
MAX_TOKEN_BLOCK = 256


def _choose_vspace_token_block(tokens: int) -> int:
    """Largest multiple of ``LANE_ALIGN`` up to ``MAX_TOKEN_BLOCK`` that
    divides ``tokens``."""
    upper = min(tokens, MAX_TOKEN_BLOCK)
    for blk in range((upper // LANE_ALIGN) * LANE_ALIGN, 0, -LANE_ALIGN):
        if tokens % blk == 0:
            return blk
    return 0


def can_use_fused_vspace_weighted_hm(
    tokens: int,
    heads: int,
    latent_dim: int,
    v_head_dim: int,
) -> bool:
    """Whether ``o [T, H, C]``, ``w [T, H]``, ``w_uv [H, C, V]`` can run on the
    heads-major Pallas kernel without padding."""
    if (
        tokens < LANE_ALIGN
        or tokens % LANE_ALIGN != 0
        or heads < HEAD_BLOCK
        or heads % HEAD_BLOCK != 0
        or latent_dim < LANE_ALIGN
        or latent_dim % LANE_ALIGN != 0
        or v_head_dim < LANE_ALIGN
        or v_head_dim % LANE_ALIGN != 0
    ):
        return False
    return _choose_vspace_token_block(tokens) > 0


def fused_vspace_weighted_hm(
    o: jax.Array,
    w: jax.Array,
    w_uv: jax.Array,
    w_uv_scale: jax.Array | None = None,
    *,
    row_start: int = 0,
    out_dtype=jnp.bfloat16,
    fast_mode: int = 0,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """Pallas ``[H, T, V]`` heads-major ``where(w > 0, (o_h @ W_UV_h) * w, 0)``.

    Tiles ``(block_h=8, block_t<=256)`` with ``W_UV`` pinned across token blocks
    and writes heads-major ``[H, T, V]`` directly with no output transpose.

    ``o`` may hold more rows than ``w``: the kernel reads rows
    ``[row_start, row_start + T)`` of it in place, ``T = w.shape[0]`` (a
    sliced operand would be a copy of the slice).

    ``fast_mode`` (bit-identical):
      * 0: baseline (stage all ``HEAD_BLOCK`` outputs then stack).
      * 1: write ``out_ref[sub]`` directly per head and use a scalar zero
        operand in ``jnp.where`` (eliminates the ``outs`` VREG stack/spill).
      * 2: like 1, plus sub-tile ``o_ref`` transpose and matmul in 128-token
        slices when ``block_t > 128`` to cut ``o_htc`` and accumulator VREG
        pressure in half.
    """
    out_dtype = jnp.dtype(out_dtype)
    _, heads, latent_dim = o.shape
    tokens = w.shape[0]
    v_head_dim = w_uv.shape[-1]
    block_t = _choose_vspace_token_block(tokens)
    if not can_use_fused_vspace_weighted_hm(
        tokens, heads, latent_dim, v_head_dim
    ) or not (row_start >= 0 and row_start + tokens <= o.shape[0]):
        raise ValueError(
            f"Unsupported fused_vspace_weighted_hm shape: o={o.shape}, "
            f"w={w.shape}, row_start={row_start}, w_uv={w_uv.shape}"
        )
    hb = HEAD_BLOCK
    use_f6 = fast_mode == 0 and tokens >= 512 and tokens % 512 == 0 and heads % 16 == 0
    if use_f6:
        hb = 16
        block_t = 512
        t_sub = 256
        tag = "_f6"
    else:
        t_sub = 128 if (fast_mode == 2 and block_t > 128 and block_t % 128 == 0) else block_t
        tag = f"_f{fast_mode}" if fast_mode in (1, 2) else ""
    if row_start % block_t:
        raise ValueError(f"row_start {row_start} is not a multiple of {block_t}")
    row_block = row_start // block_t
    o_bf16 = o if o.dtype == jnp.bfloat16 else o.astype(jnp.bfloat16)
    w_hm = jnp.swapaxes(w.astype(jnp.float32), 0, 1)
    try:
        vmem_limit = (
            None
            if interpret
            else pltpu.get_tpu_info().vmem_capacity_bytes * 3 // 4
        )
    except ValueError:
        vmem_limit = None
    grid = (heads // hb, tokens // block_t)

    if w_uv_scale is not None:
        scale_hv = w_uv_scale.astype(jnp.float32).reshape(heads, v_head_dim)

        def _scaled_kernel(o_ref, whm_ref, wuv_ref, s_ref, out_ref):
            w_hb_t = whm_ref[...]
            sc_hv = s_ref[...]
            if use_f6 or fast_mode in (1, 2):
                for t0 in range(0, block_t, t_sub):
                    o_htc = (
                        jnp.swapaxes(o_ref[...], 0, 1)
                        if t_sub == block_t
                        else jnp.swapaxes(o_ref[pl.ds(t0, t_sub)], 0, 1)
                    )
                    for sub in range(hb):
                        ws = (
                            w_hb_t[sub][:, None]
                            if t_sub == block_t
                            else w_hb_t[sub, t0 : t0 + t_sub][:, None]
                        )
                        acc = (
                            jnp.dot(
                                o_htc[sub],
                                wuv_ref[sub],
                                preferred_element_type=jnp.float32,
                            )
                            * sc_hv[sub : sub + 1]
                        )
                        res = jnp.where(ws > 0, acc * ws, 0.0).astype(out_dtype)
                        if t_sub == block_t:
                            out_ref[sub] = res
                        else:
                            out_ref[sub, pl.ds(t0, t_sub), :] = res
                return
            o_htc = jnp.swapaxes(o_ref[...], 0, 1)
            outs = []
            for sub in range(hb):
                ws = w_hb_t[sub][:, None]
                acc = (
                    jnp.dot(
                        o_htc[sub],
                        wuv_ref[sub],
                        preferred_element_type=jnp.float32,
                    )
                    * sc_hv[sub : sub + 1]
                )
                outs.append(
                    jnp.where(ws > 0, acc * ws, jnp.zeros_like(acc)).astype(
                        out_dtype
                    )
                )
            out_ref[...] = jnp.stack(outs, axis=0)

        return pl.pallas_call(
            _scaled_kernel,
            out_shape=jax.ShapeDtypeStruct(
                (heads, tokens, v_head_dim), out_dtype
            ),
            grid=grid,
            in_specs=[
                pl.BlockSpec(
                    (block_t, hb, latent_dim), lambda h, t: (t + row_block, h, 0)
                ),
                pl.BlockSpec((hb, block_t), lambda h, t: (h, t)),
                pl.BlockSpec(
                    (hb, latent_dim, v_head_dim), lambda h, t: (h, 0, 0)
                ),
                pl.BlockSpec((hb, v_head_dim), lambda h, t: (h, 0)),
            ],
            out_specs=pl.BlockSpec(
                (hb, block_t, v_head_dim), lambda h, t: (h, t, 0)
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
                vmem_limit_bytes=vmem_limit,
            ),
            interpret=interpret,
            name=f"fused_vspace_hm_scaled_t{tokens}_h{heads}_v{v_head_dim}{tag}",
        )(o_bf16, w_hm, w_uv, scale_hv)

    def _unscaled_kernel(o_ref, whm_ref, wuv_ref, out_ref):
        w_hb_t = whm_ref[...]
        if use_f6 or fast_mode in (1, 2):
            for t0 in range(0, block_t, t_sub):
                o_htc = (
                    jnp.swapaxes(o_ref[...], 0, 1)
                    if t_sub == block_t
                    else jnp.swapaxes(o_ref[pl.ds(t0, t_sub)], 0, 1)
                )
                for sub in range(hb):
                    ws = (
                        w_hb_t[sub][:, None]
                        if t_sub == block_t
                        else w_hb_t[sub, t0 : t0 + t_sub][:, None]
                    )
                    acc = jnp.dot(
                        o_htc[sub],
                        wuv_ref[sub],
                        preferred_element_type=jnp.float32,
                    )
                    res = jnp.where(ws > 0, acc * ws, 0.0).astype(out_dtype)
                    if t_sub == block_t:
                        out_ref[sub] = res
                    else:
                        out_ref[sub, pl.ds(t0, t_sub), :] = res
            return
        o_htc = jnp.swapaxes(o_ref[...], 0, 1)
        outs = []
        for sub in range(hb):
            ws = w_hb_t[sub][:, None]
            acc = jnp.dot(
                o_htc[sub],
                wuv_ref[sub],
                preferred_element_type=jnp.float32,
            )
            outs.append(
                jnp.where(ws > 0, acc * ws, jnp.zeros_like(acc)).astype(
                    out_dtype
                )
            )
        out_ref[...] = jnp.stack(outs, axis=0)

    return pl.pallas_call(
        _unscaled_kernel,
        out_shape=jax.ShapeDtypeStruct((heads, tokens, v_head_dim), out_dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec(
                (block_t, hb, latent_dim), lambda h, t: (t + row_block, h, 0)
            ),
            pl.BlockSpec((hb, block_t), lambda h, t: (h, t)),
            pl.BlockSpec(
                (hb, latent_dim, v_head_dim), lambda h, t: (h, 0, 0)
            ),
        ],
        out_specs=pl.BlockSpec(
            (hb, block_t, v_head_dim), lambda h, t: (h, t, 0)
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_limit,
        ),
        interpret=interpret,
        name=f"fused_vspace_hm_t{tokens}_h{heads}_v{v_head_dim}{tag}",
    )(o_bf16, w_hm, w_uv)


@functools.partial(jax.jit, static_argnames=("out_dtype", "row_start"))
def vspace_weighted_heads_major_jax(
    o: jax.Array,
    w: jax.Array,
    w_uv: jax.Array,
    w_uv_scale: jax.Array | None = None,
    out_dtype=jnp.bfloat16,
    row_start: int = 0,
) -> jax.Array:
    """`o` [N, H, C] (this rank's latent partial over every head of the DCP
    group), `w` f32[T, H] (the merge weights of its rows
    `[row_start, row_start + T)`), `w_uv` [H, C, V] (W_UV over the same H
    heads, in the same order), `w_uv_scale` optional [H, 1, V] ->
    `[H, T, V]` = `where(w > 0, (o_h @ W_UV_h) * w, 0)` over those rows,
    heads-major, rounded once to `out_dtype`.

    The projection runs on the MXU with o's dtype operands and f32
    accumulation; the weight multiplies the f32 product, so the only rounding
    before the collective is the final cast. A NaN partial (zero weight)
    only reaches its own (token, head) row of the product, which the where
    zeroes."""
    out_dtype = jnp.dtype(out_dtype)
    _, h, c = o.shape
    t = w.shape[0]
    if w.shape != (t, h) or row_start + t > o.shape[0]:
        raise ValueError(
            f"w {w.shape} must be [T, {h}] for rows {row_start} + T of {o.shape}"
        )
    if w_uv.shape[:2] != (h, c):
        raise ValueError(f"w_uv {w_uv.shape} must be [{h}, {c}, V]")
    if (
        envs.TPU_FUSED_VSPACE_WEIGHTED_HM
        and o.dtype == jnp.bfloat16
        and w_uv.dtype in (jnp.bfloat16, jnp.float8_e4m3fn)
        and out_dtype in (jnp.bfloat16, jnp.float32)
        and can_use_fused_vspace_weighted_hm(t, h, c, w_uv.shape[2])
    ):
        return fused_vspace_weighted_hm(
            o,
            w,
            w_uv,
            w_uv_scale,
            row_start=row_start,
            out_dtype=out_dtype,
            fast_mode=int(envs.TPU_FUSED_VSPACE_FAST),
        )
    o = jax.lax.slice_in_dim(o, row_start, row_start + t)
    v = jax.lax.dot_general(
        o,
        w_uv.astype(o.dtype),
        (((2,), (1,)), ((1,), (0,))),
        preferred_element_type=jnp.float32,
    )  # [H, T, V]
    if w_uv_scale is not None:
        v = v * w_uv_scale.astype(jnp.float32).reshape(h, 1, -1)
    wt = jnp.transpose(w.astype(jnp.float32), (1, 0))[:, :, None]  # [H, T, 1]
    # where, not *: a zero-weight partial may be NaN (NaN * 0 = NaN).
    return jnp.where(wt > 0, v * wt, jnp.zeros_like(v)).astype(out_dtype)


# (out dtype name, scaled W_UV) -> torch op; registered at import, never in a
# trace.
_OPS: dict = {}


def _register(out_name: str, scaled: bool) -> None:
    out_dtype = jnp.dtype(out_name)
    t_dtype = getattr(torch, out_name)

    if scaled:

        def fn(
            o: jax.Array,
            w: jax.Array,
            w_uv: jax.Array,
            scale: jax.Array,
            row_start: int,
        ) -> jax.Array:
            return vspace_weighted_heads_major_jax(
                o, w, w_uv, scale, out_dtype=out_dtype, row_start=row_start
            )

        def fake(o, w, w_uv, scale, row_start):
            t, h = w.shape
            return torch.empty((h, t, w_uv.shape[-1]), dtype=t_dtype, device=o.device)

    else:

        def fn(
            o: jax.Array, w: jax.Array, w_uv: jax.Array, row_start: int
        ) -> jax.Array:
            return vspace_weighted_heads_major_jax(
                o, w, w_uv, None, out_dtype=out_dtype, row_start=row_start
            )

        def fake(o, w, w_uv, row_start):
            t, h = w.shape
            return torch.empty((h, t, w_uv.shape[-1]), dtype=t_dtype, device=o.device)

    name = f"pallas::dcp_vspace_weighted_hm_{out_name}" + ("_scaled" if scaled else "")
    op = pallas.jax_op(name, fn)
    op.register_fake(fake)
    _OPS[(out_name, scaled)] = op


for _name in ("bfloat16", "float32"):
    for _scaled in (False, True):
        _register(_name, _scaled)


def vspace_weighted_heads_major(
    output: torch.Tensor,
    weight: torch.Tensor,
    w_uv: torch.Tensor,
    w_uv_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    row_start: int = 0,
) -> torch.Tensor:
    """[N, H, C], f32[T, H], W_UV [H, C, V] (+ scale) -> [H, T, V] in
    `out_dtype` (bf16 or f32) over rows `[row_start, row_start + T)` of the
    partial: `vspace_weighted_heads_major_jax` as a torch op."""
    name = str(out_dtype).removeprefix("torch.")
    op = _OPS[(name, w_uv_scale is not None)]
    args = [
        output.contiguous(),
        weight.to(torch.float32).contiguous(),
        w_uv.contiguous(),
    ]
    if w_uv_scale is not None:
        args.append(w_uv_scale.contiguous())
    return op(*args, row_start)
