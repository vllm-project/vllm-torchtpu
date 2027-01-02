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
"""Pallas TPU kernels for tokamax routing_moe optimizations.

Contains:
- ``make_sparse_output_reduce_kernel``: sparse ``combine._kernel`` variant
  skipping ``span == 0`` DMAs and ``+0.0``/``-0.0`` picks.
- ``dequant_input_pack_kernel`` / ``dequant_input_pack``: double-buffered
  VREG-resident FP8-to-BF16 dequantization fused with compact ``input_pack``.
"""

import functools
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import hijax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from tokamax._src.ops.experimental.routing_moe.layer import modular as tk_modular

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _sparse_reduce_token(
    input_rows: Any,
    token_weights: Any,
    token: int,
    *,
    cfg: Any,
    unpack_quantized_row: Any,
) -> jax.Array:
    """Reduce only active picks in ``[k_lo, k_lo + span)``, skipping zero weights."""
    input_rows_u32 = input_rows.bitcast(jnp.uint32).reshape(
        cfg.plan.tokens_per_batch, cfg.spec.topk, -1, cfg.lanes
    )
    # `pltpu.bitcast` unpacks `cfg.acc_packing` (2 for bf16) elements per u32
    # word, doubling `cfg.acc_chunks` along axis 0.
    acc_init = jnp.zeros(
        (cfg.acc_chunks * cfg.acc_packing, cfg.lanes), dtype=cfg.plan.acc_dtype
    )
    k_lo = token_weights.k_lo
    span = token_weights.span

    def _add_pick(k: jax.Array, acc_cur: jax.Array) -> jax.Array:
        w_raw = token_weights.weight(k)
        # Skip both +0.0 and -0.0 bf16-packed int32 weights before reading VMEM.
        nz = jnp.bitwise_and(w_raw, jnp.int32(0x7FFF7FFF)) != 0

        def _do_add(a: jax.Array) -> jax.Array:
            row_u32 = input_rows_u32[token, k]
            weight = jnp.broadcast_to(w_raw, (cfg.acc_chunks, cfg.lanes))
            weight = pltpu.bitcast(weight, cfg.plan.acc_dtype)
            if cfg.spec.is_quantized:
                row_u32, scale = unpack_quantized_row(row_u32, cfg=cfg)
                weight = jnp.where(weight != 0, weight * scale, 0)
            input_row = pltpu.bitcast(row_u32, cfg.spec.in_dtype).astype(
                cfg.plan.acc_dtype
            )
            weighted_row = input_row * weight
            weighted_row = jnp.where(weight != 0, weighted_row, 0)
            return a + weighted_row

        return lax.cond(nz, _do_add, lambda a: a, acc_cur)

    return lax.fori_loop(k_lo, k_lo + span, _add_pick, acc_init)


def make_sparse_output_reduce_kernel(tk_or: Any):
    """Build combine ``_kernel`` skipping ``span == 0`` DMAs and zero weights.

    Source provenance:
      Copied and modified from https://github.com/openxla/tokamax
      (``tokamax/_src/ops/experimental/routing_moe/combine/kernel.py``,
      ``_reduce_token`` and ``_kernel``), pinned version
      ``tokamax==0.0.20.dev20261218``.
      Upstream copyright notice:
        Copyright 2026 Google LLC
        Licensed under the Apache License, Version 2.0.
      Local modifications vs upstream Tokamax:
      - ``fetch_token_rows``: guards ``pltpu.make_async_copy(...).start()`` with
        ``@pl.when(span > 0)`` so padded zero-span tokens issue no DMA.
      - Main loop Step 2: guards ``pltpu.make_async_copy(fetched, ...).wait()``
        with ``@pl.when(n_fetched > 0)`` when ``num_rows_fetched_smem`` is 0.
      - ``_sparse_reduce_token`` (replaces ``_reduce_token``): loops over
        ``lax.fori_loop(k_lo, k_lo + span, ...)`` instead of ``0..topk`` and
        skips ``+0.0``/``-0.0`` bf16-packed weights via ``lax.cond`` on
        ``(w_raw & 0x7FFF7FFF) != 0`` before reading VMEM.
    """
    TokenWeights = tk_or.TokenWeights
    layout_util = tk_or.layout_util
    unpack_quantized_row = tk_or._unpack_quantized_row

    def _sparse_kernel(
        topk_weights_hbm: hijax.TransformedRef,
        rows_hbm: hijax.TransformedRef,
        out_hbm: hijax.TransformedRef,
        input_buffer: hijax.TransformedRef,
        out_buffer: hijax.TransformedRef,
        relayout_buffer: hijax.TransformedRef,
        topk_weights_smem: hijax.TransformedRef,
        num_rows_fetched_smem: hijax.TransformedRef,
        input_sems: hijax.TransformedRef,
        out_sems: hijax.TransformedRef,
        topk_weights_sems: hijax.TransformedRef,
        *,
        cfg: Any,
    ) -> None:
        input_buffer = pltpu.annotate(input_buffer, no_hazard_no_deps=True)
        out_buffer = pltpu.annotate(out_buffer, no_hazard_no_deps=True)
        rows = rows_hbm.reshape(
            -1, cfg.spec.topk, cfg.spec.chunks, cfg.in_packing, cfg.lanes
        )
        input_buffer_flat = input_buffer.reshape(
            cfg.plan.num_input_buffers,
            -1,
            cfg.spec.chunks,
            cfg.in_packing,
            cfg.lanes,
        )

        def fetch_topk_weights(
            batch: jax.Array | int, weights_slot: jax.Array | int
        ) -> None:
            pltpu.make_async_copy(
                topk_weights_hbm.at[
                    pl.ds(batch * cfg.topk_weights_size, cfg.topk_weights_size)
                ],
                topk_weights_smem.at[
                    pl.ds(
                        weights_slot * cfg.topk_weights_size,
                        cfg.topk_weights_size,
                    )
                ],
                topk_weights_sems.at[weights_slot],
            ).start()

        def wait_topk_weights(weights_slot: jax.Array | int) -> None:
            copied = topk_weights_smem.at[
                pl.ds(weights_slot * cfg.topk_weights_size, cfg.topk_weights_size)
            ]
            pltpu.make_async_copy(
                copied, copied, topk_weights_sems.at[weights_slot]
            ).wait()

        def token_weights_at(weights_slot: jax.Array | int, token: int) -> Any:
            pos = weights_slot * cfg.topk_weights_size
            pos += token * cfg.topk_weights_record_size
            return TokenWeights(topk_weights_smem, pos)

        def fetch_token_rows(
            batch: jax.Array | int,
            weights_slot: jax.Array | int,
            input_slot: jax.Array | int,
            token: int,
        ) -> jax.Array:
            token_weights = token_weights_at(weights_slot, token)
            k_lo, span = token_weights.k_lo, token_weights.span

            @pl.when(span > 0)
            def _():
                pltpu.make_async_copy(
                    rows.at[
                        batch * cfg.plan.tokens_per_batch + token,
                        pl.ds(k_lo, span),
                    ],
                    input_buffer.at[input_slot, token, pl.ds(k_lo, span)],
                    input_sems.at[input_slot],
                ).start()

            return span

        for b in range(cfg.plan.num_input_buffers):
            fetch_topk_weights(b, b)
        for b in range(cfg.plan.num_input_buffers - 1):
            wait_topk_weights(b)
            num_rows_fetched = 0
            for token in range(cfg.plan.tokens_per_batch):
                num_rows_fetched += fetch_token_rows(b, b, b, token)
            num_rows_fetched_smem[b] = num_rows_fetched

        @pl.loop(0, cfg.num_batches)
        def _(batch: jax.Array) -> None:
            num_input_buffers_u32 = jnp.uint32(cfg.plan.num_input_buffers)
            num_weights_buffers_u32 = jnp.uint32(cfg.num_topk_weights_buffers)
            input_slot = lax.rem(batch.astype(jnp.uint32), num_input_buffers_u32)
            weights_slot = lax.rem(batch.astype(jnp.uint32), num_weights_buffers_u32)
            fetch_batch = batch + cfg.plan.num_input_buffers - 1
            fetch_input_slot = lax.rem(
                fetch_batch.astype(jnp.uint32), num_input_buffers_u32
            )
            fetch_weights_slot = lax.rem(
                fetch_batch.astype(jnp.uint32), num_weights_buffers_u32
            )
            prefetch_batch = batch + cfg.plan.num_input_buffers
            prefetch_weights_slot = lax.rem(
                prefetch_batch.astype(jnp.uint32), num_weights_buffers_u32
            )

            wait_topk_weights(fetch_weights_slot)

            @pl.when(batch + 1 < cfg.num_batches)
            def _():
                fetch_topk_weights(prefetch_batch, prefetch_weights_slot)

            n_fetched = num_rows_fetched_smem[input_slot]

            @pl.when(n_fetched > 0)
            def _():
                fetched = input_buffer_flat.at[input_slot, pl.ds(0, n_fetched)]
                pltpu.make_async_copy(
                    fetched, fetched, input_sems.at[input_slot]
                ).wait()

            out_wait_rows = jnp.where(
                batch >= cfg.plan.num_input_buffers,
                cfg.plan.tokens_per_batch,
                0,
            )
            pltpu.make_async_copy(
                out_buffer.at[input_slot, pl.ds(0, out_wait_rows)],
                out_buffer.at[input_slot, pl.ds(0, out_wait_rows)],
                out_sems.at[input_slot],
            ).wait()

            input_rows = input_buffer.at[input_slot].reshape(
                cfg.plan.tokens_per_batch,
                cfg.spec.topk,
                cfg.spec.chunks,
                cfg.in_packing,
                cfg.lanes,
            )
            out_rows = out_buffer.at[input_slot]
            num_rows_fetched = 0
            relayout_buffer_u32 = relayout_buffer.bitcast(jnp.uint32).reshape(
                cfg.plan.tokens_per_batch, -1, cfg.lanes
            )
            for token in range(cfg.plan.tokens_per_batch):
                acc = _sparse_reduce_token(
                    input_rows,
                    token_weights_at(weights_slot, token),
                    token,
                    cfg=cfg,
                    unpack_quantized_row=unpack_quantized_row,
                )
                num_rows_fetched += fetch_token_rows(
                    fetch_batch, fetch_weights_slot, fetch_input_slot, token
                )
                acc_u32 = pltpu.bitcast(acc, jnp.uint32)
                relayout_buffer_u32[token, : acc_u32.shape[0]] = acc_u32
            num_rows_fetched_smem[fetch_input_slot] = num_rows_fetched

            relayout_vreg = layout_util.load_compact_to_large(
                relayout_buffer, cfg.spec.hidden_size
            )
            out_rows[...] = relayout_vreg.astype(cfg.spec.out_dtype)

            pltpu.make_async_copy(
                out_buffer.at[input_slot],
                out_hbm.at[
                    pl.ds(
                        batch * cfg.plan.tokens_per_batch,
                        cfg.plan.tokens_per_batch,
                    )
                ],
                out_sems.at[input_slot],
            ).start()

        first_undrained = max(0, cfg.num_batches - cfg.plan.num_input_buffers)
        for b in range(first_undrained, cfg.num_batches):
            out_slot = b % cfg.plan.num_input_buffers
            pltpu.make_async_copy(
                out_buffer.at[out_slot],
                out_hbm.at[
                    pl.ds(
                        b * cfg.plan.tokens_per_batch,
                        cfg.plan.tokens_per_batch,
                    )
                ],
                out_sems.at[out_slot],
            ).wait()

    return _sparse_kernel


def dequant_input_pack_kernel(
    in_q_hbm_ref: hijax.TransformedRef,
    in_scale_hbm_ref: hijax.TransformedRef,
    out_hbm_ref: hijax.TransformedRef,
    *,
    q_scratch_ref: hijax.TransformedRef,
    scale_scratch_ref: hijax.TransformedRef,
    out_scratch_ref: hijax.TransformedRef,
    send_sem_ref: hijax.TransformedRef,
    recv_sem_ref: hijax.TransformedRef,
    cfg: Any,
) -> None:
    """Double-buffered FP8->BF16 dequant fused with large->compact relayout."""
    tile_rows = cfg.plan.tile_rows
    num_buffers = cfg.plan.num_buffers
    batch_size = cfg.spec.batch_size
    dim_size = cfg.spec.dim_size
    num_sublanes = cfg.tpu_info.num_sublanes

    def num_dma_rows(tile_idx: jax.Array | int, total_rows: int) -> jax.Array | int:
        if total_rows % tile_rows == 0:
            return tile_rows
        return jnp.minimum(tile_rows, total_rows - tile_idx * tile_rows)

    def copy_in(tile_idx: jax.Array | int, slot: jax.Array | int) -> None:
        start_row = tile_idx * tile_rows
        num_rows = num_dma_rows(tile_idx, max(batch_size, tile_rows))
        num_rows = pl.cdiv(num_rows, num_sublanes) * num_sublanes
        q_src = (
            in_q_hbm_ref.at[pl.ds(start_row, num_rows), pl.ds(0, dim_size)]
            if in_q_hbm_ref.shape[1] != dim_size
            else in_q_hbm_ref.at[pl.ds(start_row, num_rows)]
        )
        pltpu.make_async_copy(
            q_src,
            q_scratch_ref.at[slot, pl.ds(0, num_rows)],
            recv_sem_ref.at[slot],
        ).start()
        pltpu.make_async_copy(
            in_scale_hbm_ref.at[pl.ds(start_row, num_rows)],
            scale_scratch_ref.at[slot, pl.ds(0, num_rows)],
            recv_sem_ref.at[slot],
        ).start()

    def wait_in(tile_idx: jax.Array | int, slot: jax.Array | int) -> None:
        num_rows = num_dma_rows(tile_idx, max(batch_size, tile_rows))
        num_rows = pl.cdiv(num_rows, num_sublanes) * num_sublanes
        q_sl = q_scratch_ref.at[slot, pl.ds(0, num_rows)]
        s_sl = scale_scratch_ref.at[slot, pl.ds(0, num_rows)]
        pltpu.make_async_copy(q_sl, q_sl, recv_sem_ref.at[slot]).wait()
        pltpu.make_async_copy(s_sl, s_sl, recv_sem_ref.at[slot]).wait()

    def copy_out(tile_idx: jax.Array | int, slot: jax.Array | int):
        start_row = tile_idx * tile_rows
        num_rows = num_dma_rows(tile_idx, batch_size)
        return pltpu.make_async_copy(
            out_scratch_ref.at[
                slot,
                pl.ds(0, num_rows),
                : cfg.spec.out_spec.num_physical_chunks,
            ],
            out_hbm_ref.at[pl.ds(start_row, num_rows)],
            send_sem_ref.at[slot],
        )

    for slot in range(cfg.num_active_buffers):
        copy_in(slot, slot)

    @pl.loop(0, cfg.num_tiles)
    @jax.named_scope("step")
    def step(tile_idx: jax.Array) -> None:
        slot = tile_idx % num_buffers

        @pl.when(tile_idx >= num_buffers)
        def _():
            copy_out(tile_idx - num_buffers, slot).wait()

        wait_in(tile_idx, slot)
        s_f32 = scale_scratch_ref.at[slot][...]
        out_vmem = out_scratch_ref.at[slot]
        stride, packing, lanes = out_vmem.shape[1:]
        words = out_vmem.bitcast(jnp.uint32).reshape(-1, lanes)
        blocks = dim_size // (lanes * packing)
        q_buf = q_scratch_ref.at[slot]
        for i in range(blocks):
            base = i * lanes * packing
            # Dequantize one 256-col chunk at a time so f32 temporaries stay
            # VREG-resident instead of spilling tile_rows x dim_size x f32 to VMEM.
            q_lo_raw = q_buf[:, pl.ds(base, lanes)]
            q_hi_raw = q_buf[:, pl.ds(base + lanes, lanes)]
            if q_lo_raw.dtype != jnp.float8_e4m3fn:
                q_lo_raw = pltpu.bitcast(q_lo_raw, jnp.float8_e4m3fn)
                q_hi_raw = pltpu.bitcast(q_hi_raw, jnp.float8_e4m3fn)
            q_lo = q_lo_raw.astype(jnp.float32)
            q_hi = q_hi_raw.astype(jnp.float32)
            v_lo = (q_lo * s_f32).astype(cfg.spec.out_dtype)
            v_hi = (q_hi * s_f32).astype(cfg.spec.out_dtype)
            packed_u32 = pltpu.bitcast(jnp.concat([v_lo, v_hi], axis=-1), jnp.uint32)
            for p in range(packing):
                shifted_u32 = jnp.bitwise_right_shift(packed_u32, p * 16)
                repacked = pltpu.pack_elementwise(
                    jnp.split(shifted_u32, packing, axis=-1),
                    packed_dtype=jnp.uint16,
                )
                words[i + p * stride :: stride * packing] = pltpu.bitcast(
                    repacked, jnp.uint32
                )
        copy_out(tile_idx, slot).start(priority=1)

        next_tile_idx = tile_idx + num_buffers

        @pl.when(next_tile_idx < cfg.num_tiles)
        def _():
            copy_in(next_tile_idx, slot)

    for tile_idx in range(cfg.num_tiles - cfg.num_active_buffers, cfg.num_tiles):
        copy_out(tile_idx, tile_idx % num_buffers).wait()


def dequant_input_pack(
    x_q_u8: jax.Array,
    x_scale_f32: jax.Array,
    out_format: Any = None,
    *,
    plan: Any = None,
    dim_size: int | None = None,
    orig_pack: Any | None = None,
) -> Any:
    """Drop-in replacement for ``tk_modular.pack.input_pack`` reading FP8+scale."""
    # Always delegate metadata/fallback calls through the unwrapped pack module
    # (`orig_pack`), never the active `_DequantPackProxy`, to avoid recursion.
    tk_pack = tk_modular.pack if orig_pack is None else orig_pack
    resolved_format = tk_pack.out_format_lib.ResolvedActivationFormat.create(
        out_format,
        default_dtype=jnp.bfloat16,
        default_quant=tk_pack.out_format_lib.ResolvedSubchannel(
            block_size=tk_pack.out_format_lib.tile_size
        ),
    )
    resolved_dim = (
        x_q_u8.shape[1] if (dim_size is None and x_q_u8.ndim == 2) else dim_size
    )
    if (
        resolved_format.quant is not None
        or resolved_format.dtype != jnp.bfloat16
        or x_q_u8.ndim != 2
    ):
        logger.warning_once(
            "[MoE]: TPU_MOE_DEQUANT_TO_COMPACT=1 falling back to eager "
            "FP8->BF16 dequant + input_pack (resolved_format=%s, shape=%s).",
            resolved_format,
            x_q_u8.shape,
        )
        needs_slice = (
            x_q_u8.ndim == 2
            and resolved_dim is not None
            and x_q_u8.shape[1] != resolved_dim
        )
        x_slice = x_q_u8[:, :resolved_dim] if needs_slice else x_q_u8
        scale = (
            x_scale_f32[:, None]
            if (x_q_u8.ndim == 2 and x_scale_f32.ndim == 1)
            else x_scale_f32
        )
        x_f8 = jax.lax.bitcast_convert_type(x_slice, jnp.float8_e4m3fn)
        x_bf16 = (x_f8.astype(jnp.float32) * scale.astype(jnp.float32)).astype(
            jnp.bfloat16
        )
        return tk_pack.input_pack(x_bf16, out_format, plan=plan)

    assert resolved_dim is not None
    batch_size = x_q_u8.shape[0]
    dim_size = resolved_dim
    pack_spec = tk_pack.spec_lib.InputPackSpec.create(
        batch_size=batch_size,
        dim_size=dim_size,
        in_dtype=jnp.bfloat16,
        out_format=resolved_format,
    )
    tpu_info = tk_pack.extended_tpu_info.get_extended_tpu_info()
    resolved_plan = tk_pack.plan_lib.ResolvedInputPackPlan.create(
        plan, spec=pack_spec, tpu_info=tpu_info
    )
    cfg = tk_pack.config.InputPackConfig.create(
        spec=pack_spec, plan=resolved_plan, tpu_info=tpu_info
    )
    tile_rows = cfg.plan.tile_rows
    num_lanes = tpu_info.num_lanes
    # Keep contiguous int8/float8 input untouched (zero HBM bitcast/slice copy):
    # dequant_input_pack_kernel slices :dim_size inside DMA and bitcasts in VREG.
    x_q_in = (
        x_q_u8
        if x_q_u8.dtype in (jnp.int8, jnp.float8_e4m3fn)
        else jax.lax.bitcast_convert_type(x_q_u8, jnp.int8)
    )
    x_s_2d = jnp.broadcast_to(
        x_scale_f32.reshape(batch_size, 1).astype(jnp.float32),
        (batch_size, num_lanes),
    )
    target_rows = max(
        tile_rows,
        pl.cdiv(batch_size, tpu_info.num_sublanes) * tpu_info.num_sublanes,
    )
    if batch_size < target_rows:
        pad = target_rows - batch_size
        x_q_in = jnp.pad(x_q_in, ((0, pad), (0, 0)))
        x_s_2d = jnp.pad(x_s_2d, ((0, pad), (0, 0)))

    scratch_types = dict(
        q_scratch_ref=pltpu.VMEM(
            (cfg.plan.num_buffers, tile_rows, dim_size), x_q_in.dtype
        ),
        scale_scratch_ref=pltpu.VMEM(
            (cfg.plan.num_buffers, tile_rows, num_lanes), jnp.float32
        ),
        out_scratch_ref=pltpu.VMEM(
            (
                cfg.plan.num_buffers,
                tile_rows,
                tk_pack.plan_lib.vmem_chunks(cfg.spec, tpu_info),
                tk_pack.layout_util.get_packing(cfg.spec.out_dtype),
                num_lanes,
            ),
            cfg.spec.out_dtype,
        ),
        send_sem_ref=pltpu.SemaphoreType.DMA((cfg.plan.num_buffers,)),
        recv_sem_ref=pltpu.SemaphoreType.DMA((cfg.plan.num_buffers,)),
    )
    kernel_fn: Callable[..., Any] = cast(
        Callable[..., Any],
        pl.kernel(
            functools.partial(dequant_input_pack_kernel, cfg=cfg),
            out_type=jax.ShapeDtypeStruct(
                cfg.spec.out_spec.physical_compact_shape, cfg.spec.out_dtype
            ),
            mesh=pltpu.TensorCoreMesh(axis_name="core", num_cores=1),
            scratch_types=scratch_types,
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=cfg.plan.vmem_limit_bytes,
                disable_bounds_checks=True,
            ),
            name=f"dequant_{cfg.kernel_name}",
        ),
    )
    logger.info_once(
        "[MoE]: TPU_MOE_DEQUANT_TO_COMPACT=1 fused FP8 dequant into tokamax input_pack."
    )
    out = kernel_fn(x_q_in, x_s_2d)
    return tk_modular.arg.ActivationWrapper(
        data=out, scale=None, spec=cfg.spec.out_spec
    )
