# SPDX-License-Identifier: Apache-2.0
"""Torch ops for the fused DeepSeek-V4.1 attention-preprocessing kernels.

``pallas.jax_op`` requires every parameter and the return of a bridged
function to be an annotated array, so each kernel mode gets its own explicit
signature (no ``*args``, keyword parameters or ``Any`` return); epsilon and
the compression ratio are bound per op.
"""

import dataclasses
import functools
import inspect
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax.sharding import PartitionSpec as P
from torch_tpu._internal import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.attention_preprocessing import (
    compress_rope as compress_kernel,
)
from vllm_torchtpu.kernels.attention_preprocessing import qa_rope as qa_kernel
from vllm_torchtpu.kernels.attention_preprocessing import qb_rope as qb_kernel
from vllm_torchtpu.kernels.attention_preprocessing import rope_gather
from vllm_torchtpu.kernels.deepseek_v4 import rope as rope_kernel
from vllm_torchtpu.kernels.experimental import decode_preparation
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import get_pallas_op_mesh

_HEAD_DIM = 512
_ops: dict[str, Any] = {}


@torch.compiler.assume_constant_result
def compressor_layout_admitted(
    region: str, expected: tuple[int, ...] | None = None, **geometry: int
) -> bool:
    """Check static cache geometry once, outside the captured tensor graph.

    Only cache layout scalars enter this boundary, never token dimensions or
    tensors. ``expected`` holds the fields of the layout the layer's kernels
    were built for (`DEFAULT_COMPRESSOR_LAYOUT` if None). Fusion policy is
    frozen by admit; fallback diagnostics must execute here at trace time
    because Dynamo cannot capture logger.warning.
    """
    kernel = (
        decode_preparation.DEFAULT_COMPRESSOR_LAYOUT
        if expected is None
        else decode_preparation.CompressorLayout(*expected)
    )
    layout = dataclasses.replace(kernel, **geometry)
    return decode_preparation.admit(
        region,
        decode_preparation.compressor_layout_problem(layout, kernel),
        backend=False,
    )


def _get(name, build, donate=()):
    """``pallas::dsv41_<name>``, registered from ``build() -> (fn, fake)`` once."""
    op = _ops.get(name)
    if op is None:
        function, fake = build()
        op = pallas.jax_op(
            f"pallas::dsv41_{name}",
            function,
            mesh=get_pallas_op_mesh(),
            donate_argnums=donate,
            input_partition_specs=cast(
                Any, (P(),) * len(inspect.signature(function).parameters)
            ),
        )
        op.register_fake(fake)
        _ops[name] = op
    return op


def _tag(eps: float) -> str:
    return float(eps).hex().replace(".", "_").replace("+", "p").replace("-", "m")


def _after(x: jax.Array, dep: jax.Array) -> jax.Array:
    return jax.lax.optimization_barrier((x, dep))[0]


def _rope_from_rows(x: jax.Array, rows: jax.Array) -> jax.Array:
    return rope_kernel.rope_from_rows(x, rows)


def rope_from_rows() -> Any:
    """``(x, rows) -> x`` RoPE'd from the step's gathered ``[cos | sin]`` rows
    (``rope_rows``), so the kernel issues no per-token row DMAs."""
    return _get(
        "rope_from_rows", lambda: (_rope_from_rows, lambda x, rows: torch.empty_like(x))
    )


def after() -> Any:
    """``(x, dep) -> x``, released only once ``dep`` exists: ``dep``'s
    producer runs before ``x``'s consumers, which XLA may otherwise reorder."""
    return _get("after", lambda: (_after, lambda x, dep: torch.empty_like(x)))


def rope_rows() -> Any:
    """``(cos_sin_cache, positions) -> [T, rotary_dim]`` FP32 rows, clamped."""
    blocked = envs.TPU_DEEPSEEK_V41_BLOCKED_ROPE_GATHER
    return _get(
        "rope_rows_blocked" if blocked else "rope_rows",
        lambda: (
            rope_gather.gather_rows_blocked if blocked else rope_gather.gather_rows,
            lambda cache, pos: cache.new_empty((pos.shape[0], cache.shape[1])),
        ),
    )


def rope_paired_rows() -> Any:
    """``(pairs, positions) -> [T, rotary_dim]`` rows of a two-row-packed table,
    fetched on the TensorCore (by DMA for large batches, see
    `rope_gather.gather_paired_rows_by_size`)."""
    dma = envs.TPU_DEEPSEEK_V41_DMA_ROPE_GATHER
    return _get(
        "rope_paired_rows_dma" if dma else "rope_paired_rows",
        lambda: (
            rope_gather.gather_paired_rows_by_size
            if dma
            else rope_gather.gather_paired_rows,
            lambda pairs, pos: pairs.new_empty((pos.shape[0], pairs.shape[1] // 2)),
        ),
    )


def rope_paired_rows_sc() -> Any:
    """``(pairs, positions) -> [T, rotary_dim]`` rows of a two-row-packed table,
    fetched on SparseCore (async offload) where the chip has one."""
    return _get(
        "rope_paired_rows_sc",
        lambda: (
            rope_gather.gather_paired_rows_sc,
            lambda pairs, pos: pairs.new_empty((pos.shape[0], pairs.shape[1] // 2)),
        ),
    )


def _qa(x, weight, scale, gamma_qr, gamma_kv, rows, *, eps, emit_qr, kv_words):
    if not x.shape[0]:  # empty dummy batches
        return (
            jnp.zeros((0, gamma_qr.shape[0]), jnp.bfloat16),
            jnp.zeros((0, gamma_kv.shape[0]), jnp.int32 if kv_words else jnp.bfloat16),
        )
    return qa_kernel.fused_qa_kv_norm_rope(
        x,
        weight,
        scale,
        gamma_qr,
        gamma_kv,
        rows,
        eps=eps,
        emit_qr=emit_qr,
        kv_words=kv_words,
    )


def _qa_bridge(emit_qr: bool, eps: float, kv_words: bool):
    run = functools.partial(_qa, eps=eps, emit_qr=emit_qr, kv_words=kv_words)
    if emit_qr:

        def qa_kv_norm_rope(
            x: jax.Array,
            weight: jax.Array,
            weight_scale: jax.Array,
            gamma_qr: jax.Array,
            gamma_kv: jax.Array,
            rope_rows: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return run(x, weight, weight_scale, gamma_qr, gamma_kv, rope_rows)

        return qa_kv_norm_rope

    def kv_norm_rope(
        x: jax.Array,
        weight: jax.Array,
        weight_scale: jax.Array,
        gamma_qr: jax.Array,
        gamma_kv: jax.Array,
        rope_rows: jax.Array,
    ) -> jax.Array:
        return run(x, weight, weight_scale, gamma_qr, gamma_kv, rope_rows)[1]

    return kv_norm_rope


def _qa_fake(emit_qr, kv_words):
    def fake(x, weight, weight_scale, gamma_qr, gamma_kv, rope_rows):
        kv = x.new_empty(
            (x.shape[0], gamma_kv.shape[0]),
            dtype=torch.int32 if kv_words else x.dtype,
        )
        return (x.new_empty((x.shape[0], gamma_qr.shape[0])), kv) if emit_qr else kv

    return fake


def qa_rope(emit_qr: bool, eps: float, kv_words: bool = False) -> Any:
    """``(x, w, scale, gamma_qr, gamma_kv, rope_rows) -> (qr, kv)`` or ``kv``.

    KV leaves rotated; ``emit_qr=False`` projects only the KV columns.
    ``kv_words`` returns KV as INT32 words of its BF16 bits, the form the
    planned SWA publisher reads without widening it again.
    """
    return _get(
        f"qa_kv_norm_rope{'' if emit_qr else '_kv'}{'_words' if kv_words else ''}"
        f"_e{_tag(eps)}",
        lambda: (_qa_bridge(emit_qr, eps, kv_words), _qa_fake(emit_qr, kv_words)),
    )


def _qb(
    qr: jax.Array,
    weight: jax.Array,
    weight_scale: jax.Array,
    weight_head: jax.Array,
    rope_rows: jax.Array,
) -> jax.Array:
    if not qr.shape[0]:
        return jnp.zeros((0, weight.shape[1] // _HEAD_DIM, _HEAD_DIM), jnp.bfloat16)
    return qb_kernel.fused_qb_rope(
        qr,
        weight,
        weight_scale,
        rope_rows,
        exact_rows=envs.TPU_DEEPSEEK_V41_QB_ROPE_EXACT_ROWS,
        head=weight_head,
    )


def _qb_fake(qr, weight, weight_scale, weight_head, rope_rows):
    return qr.new_empty((qr.shape[0], weight.shape[1] // _HEAD_DIM, _HEAD_DIM))


def qb_rope() -> Any:
    """``(qr, w, scale, w_head, rope_rows) -> q [T, heads, 512]`` with RoPE
    applied; ``w_head`` is ``qb_rope_head(w)``."""
    return _get("qb_rope", lambda: (_qb, _qb_fake))


def _qb_pairs(
    qr: jax.Array,
    weight: jax.Array,
    weight_scale: jax.Array,
    weight_head: jax.Array,
    rope_rows: jax.Array,
    rank: jax.Array,
    *,
    pairs: tuple[tuple[int, int], ...],
) -> jax.Array:
    # One EP rank's ``_qb``; in decode-sized steps the work is split with the
    # chip-mate ``pairs`` names for ``rank``. Every rank runs the same token
    # bucket under DP+EP lockstep, so both cores of a pair take the same
    # branch.
    # ``weight_head`` is this core's half's head (``qb_rope_pair_head``),
    # which the single-core kernel cannot read.
    weight_scale = weight_scale.reshape(-1)
    if qb_kernel.is_pair_supported(qr, weight, _HEAD_DIM):
        return qb_kernel.fused_qb_rope_pair(
            qr,
            weight,
            weight_scale,
            rope_rows,
            rank.reshape(-1),
            head_dim=_HEAD_DIM,
            head=weight_head,
            chip_pairs=pairs,
        )
    if not qr.shape[0]:
        return jnp.zeros((0, weight.shape[1] // _HEAD_DIM, _HEAD_DIM), jnp.bfloat16)
    return qb_kernel.fused_qb_rope(
        qr,
        weight,
        weight_scale,
        rope_rows,
        exact_rows=envs.TPU_DEEPSEEK_V41_QB_ROPE_EXACT_ROWS,
    )


# One op for every layer and token bucket; never evicted, or a rebuilt op
# would re-register the same op name while serving.
@functools.cache
def build_qb_rope_pairs() -> Any:
    """Torch op ``(qr, w, scale [1, n], w_head, rope_rows, rank [1, 1]) -> q``
    (``w_head`` is ``qb_rope_pair_head(w, half)``):
    ``qb_rope``, with each chip's two ranks splitting the work in decode steps
    (TPU_DEEPSEEK_V41_QB_CHIP_SPLIT). ``rank`` is the rank's EP mesh index.
    Every EP rank calls it in the same order. Build it outside a trace: it
    builds the EP mesh."""
    from ..common.engram_columns import ep_mesh_and_chip_groups
    from .csa2_adapter import chip_pair_table

    mesh, _ = ep_mesh_and_chip_groups()
    pairs = chip_pair_table()
    axis = mesh.axis_names[0]
    rows = P(axis, None)
    specs = (rows,) * 6
    out_spec = P(axis, None, None)

    # jax_op reads the annotations.
    def qb_rope_pairs(
        qr: jax.Array,
        weight: jax.Array,
        weight_scale: jax.Array,
        weight_head: jax.Array,
        rope_rows: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            functools.partial(_qb_pairs, pairs=pairs),
            mesh=mesh,
            in_specs=specs,
            out_specs=out_spec,
            check_vma=False,
        )(qr, weight, weight_scale, weight_head, rope_rows, rank)

    op = pallas.jax_op(
        "pallas::dsv41_qb_rope_pairs",
        qb_rope_pairs,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=out_spec,
    )
    op.register_fake(
        lambda qr, weight, weight_scale, weight_head, rope_rows, rank: _qb_fake(
            qr, weight, weight_scale, weight_head, rope_rows
        )
    )
    return op


def qb_rope_pair_head(weight: torch.Tensor, half: int) -> torch.Tensor:
    """``build_qb_rope_pairs``'s ``w_head`` for the core of ``half``: a copy,
    made at load."""
    rank, width = weight.shape
    first, last = qb_kernel.pair_head_columns(rank, width // _HEAD_DIM, half, _HEAD_DIM)
    return weight[:, first:last].contiguous()


def qb_rope_head(weight: torch.Tensor) -> torch.Tensor:
    """The ``head`` columns ``qb_rope`` reads from VMEM: a copy, made at load."""
    rank, width = weight.shape
    columns = qb_kernel.head_columns(rank, width // _HEAD_DIM, _HEAD_DIM)
    return weight[:, :columns].contiguous()


def _compress(ratio, eps, x, weight, gamma, rows, has_prev, valid, *state_and_ring):
    if not x.shape[0]:
        state = state_and_ring[0] if state_and_ring else None
        return (
            jnp.zeros((0, 512), jnp.bfloat16),
            jnp.zeros((0, 128), jnp.int32),
            jnp.zeros((0, 1), jnp.float32),
            state,
        )
    return compress_kernel.fused_compress_rope(
        x, weight, gamma, rows, has_prev, valid, *state_and_ring, ratio=ratio, eps=eps
    )


def _compress_bridge(ratio: int, banks: int, eps: float):
    run = functools.partial(_compress, ratio, eps)
    if ratio == 1:

        def compress_rope_ratio1(
            x: jax.Array,
            weight: jax.Array,
            gamma: jax.Array,
            rope_rows: jax.Array,
            has_prev: jax.Array,
            valid: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            latent, words, scales, _ = run(x, weight, gamma, rope_rows, has_prev, valid)
            return latent, words, scales

        return compress_rope_ratio1
    if banks == 1:

        def compress_rope_ratio2(
            x: jax.Array,
            weight: jax.Array,
            gamma: jax.Array,
            rope_rows: jax.Array,
            has_prev: jax.Array,
            valid: jax.Array,
            state: jax.Array,
            ring_write: jax.Array,
            ring_read: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return run(
                x,
                weight,
                gamma,
                rope_rows,
                has_prev,
                valid,
                state,
                ring_write,
                ring_read,
            )

        return compress_rope_ratio2

    def compress_rope_ratio2_banked(
        x: jax.Array,
        weight: jax.Array,
        gamma: jax.Array,
        rope_rows: jax.Array,
        has_prev: jax.Array,
        valid: jax.Array,
        state_low: jax.Array,
        state_high: jax.Array,
        ring_write: jax.Array,
        ring_read: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        latent, words, scales, state = run(
            x,
            weight,
            gamma,
            rope_rows,
            has_prev,
            valid,
            (state_low, state_high),
            ring_write,
            ring_read,
        )
        assert isinstance(state, tuple)
        low, high = state
        return latent, words, scales, low, high

    return compress_rope_ratio2_banked


def _compress_fake(banks):
    def fake(x, weight, gamma, rope_rows, has_prev, valid, *state_and_ring):
        latent = x.new_empty((x.shape[0], 512), dtype=torch.bfloat16)
        words = x.new_empty((x.shape[0], 128), dtype=torch.int32)
        scales = x.new_empty((x.shape[0], 1), dtype=torch.float32)
        states = tuple(torch.empty_like(s) for s in state_and_ring[:banks])
        return latent, words, scales, *states

    return fake


def compress_rope(ratio: int, banks: int, eps: float) -> Any:
    """``(x, w, gamma, rope_rows, has_prev, valid[, *state, write, read])``.

    Returns ``(latent, CSA2 words, scales, *updated state banks)``; ratio 2
    updates its ``banks`` compressor state pools in place (donated).
    """
    if (ratio, banks) not in ((1, 0), (2, 1), (2, 2)):
        raise ValueError("Use ratio 1 without state, or ratio 2 with one/two banks")
    return _get(
        f"compress_rope_r{ratio}_b{banks}_e{_tag(eps)}",
        lambda: (_compress_bridge(ratio, banks, eps), _compress_fake(banks)),
        donate=tuple(range(6, 6 + banks)),
    )


def _state_records(low: jax.Array, high: jax.Array) -> int:
    return (low.shape[0] + high.shape[0]) // compress_kernel._RECORD_ROWS


def _admit_compressor(region, buckets, x, weight, inputs, *page_tables) -> bool:
    """One gate for both bridges; token dispatch stays inside JAX."""
    tokens = inputs[3].shape[0]
    problem = decode_preparation.compressor_inputs_problem(*inputs, *page_tables)
    if problem is None and x.shape[0] != tokens:
        problem = f"x has {x.shape[0]} rows for {tokens} positions"
    if problem is None and weight.shape != (x.shape[1], 2 * _HEAD_DIM):
        problem = f"weight {list(weight.shape)} is not [hidden, {2 * _HEAD_DIM}]"
    if problem is None and tokens in buckets:
        # The precomputed ring tables cover one whole, unpadded token tile.
        tile = compress_kernel.select_config(tokens, x.shape[1], 2).token_block
        if tile != tokens or tokens % compress_kernel._ROW_ALIGN:
            problem = f"compressor tile {tile} does not cover {tokens} tokens"
    return decode_preparation.admit(region, problem, tokens=tokens, buckets=buckets)


def compress_rope_packed(
    eps: float,
    layout: decode_preparation.CompressorLayout = (
        decode_preparation.DEFAULT_COMPRESSOR_LAYOUT
    ),
) -> Any:
    """Registered decode metadata + ratio-2 compressor, with two donated banks."""
    from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import (
        get_tpu_version,
    )

    # Buckets were measured on v7 only.
    if jax.default_backend() != "tpu" or get_tpu_version() != 7:
        return None

    def build():
        def run(
            table: jax.Array,
            starts: jax.Array,
            kv_starts: jax.Array,
            positions: jax.Array,
            minimum: jax.Array,
            x: jax.Array,
            weight: jax.Array,
            gamma: jax.Array,
            rows: jax.Array,
            low: jax.Array,
            high: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            inputs = (table, starts, kv_starts, positions, minimum)
            if not _admit_compressor(
                "compressor_state",
                decode_preparation.COMPRESSOR_STATE_TOKENS,
                x,
                weight,
                inputs,
            ):
                return _compress_native_metadata(
                    *inputs, x, weight, gamma, rows, low, high, eps, layout
                )
            prev, valid, wp, wo, rp, ro = decode_preparation.compressor_state_packed(
                *inputs, total_records=_state_records(low, high), layout=layout
            )
            latent, words, scales, state = compress_kernel.fused_compress_rope(
                x,
                weight,
                gamma,
                rows,
                prev,
                valid,
                (low, high),
                eps=eps,
                ring_tables=(wp, wo, rp, ro),
            )
            assert isinstance(state, tuple)
            return latent, words, scales, *state, valid[:, 0] != 0

        def fake(
            table,
            starts,
            kv_starts,
            positions,
            minimum,
            x,
            weight,
            gamma,
            rows,
            low,
            high,
        ):
            return (
                x.new_empty((x.shape[0], 512), dtype=torch.bfloat16),
                x.new_empty((x.shape[0], 128), dtype=torch.int32),
                x.new_empty((x.shape[0], 1), dtype=torch.float32),
                torch.empty_like(low),
                torch.empty_like(high),
                x.new_empty((x.shape[0],), dtype=torch.bool),
            )

        return run, fake

    return _get(
        f"compress_rope_packed_{layout.tag}_e{_tag(eps)}", build, donate=(9, 10)
    )


def compress_rope_addresses(
    eps: float,
    layout: decode_preparation.CompressorLayout = (
        decode_preparation.DEFAULT_COMPRESSOR_LAYOUT
    ),
) -> Any:
    """Registered decode state/main/index addresses and ratio-2 compressor.

    Main records are physical rows of the main KV cache; index slots are
    logical index-cache slots. Both paths return the same contract.
    """
    from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import (
        get_tpu_version,
    )

    # Buckets were measured on v7 only.
    if jax.default_backend() != "tpu" or get_tpu_version() != 7:
        return None

    def build():
        def run(
            table: jax.Array,
            starts: jax.Array,
            kv_starts: jax.Array,
            positions: jax.Array,
            minimum: jax.Array,
            x: jax.Array,
            weight: jax.Array,
            gamma: jax.Array,
            rows: jax.Array,
            low: jax.Array,
            high: jax.Array,
            main: jax.Array,
            index: jax.Array,
        ) -> tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ]:
            inputs = (table, starts, kv_starts, positions, minimum)
            if not _admit_compressor(
                "compressor_addresses",
                decode_preparation.COMPRESSOR_ADDRESS_TOKENS,
                x,
                weight,
                inputs,
                main,
                index,
            ):
                result = _compress_native_metadata(
                    *inputs, x, weight, gamma, rows, low, high, eps, layout
                )
                return (
                    *result,
                    *_native_main_index(
                        kv_starts, positions, main, index, result[-1], layout
                    ),
                )
            prev, valid, wp, wo, rp, ro, main_records, index_slots = (
                decode_preparation.compressor_addresses_packed(
                    *inputs,
                    main,
                    index,
                    total_records=_state_records(low, high),
                    layout=layout,
                )
            )
            latent, words, scales, state = compress_kernel.fused_compress_rope(
                x,
                weight,
                gamma,
                rows,
                prev,
                valid,
                (low, high),
                eps=eps,
                ring_tables=(wp, wo, rp, ro),
            )
            assert isinstance(state, tuple)
            return (
                latent,
                words,
                scales,
                *state,
                valid[:, 0] != 0,
                main_records,
                index_slots,
            )

        def fake(
            table,
            starts,
            kv_starts,
            positions,
            minimum,
            x,
            weight,
            gamma,
            rows,
            low,
            high,
            main,
            index,
        ):
            return (
                x.new_empty((x.shape[0], 512), dtype=torch.bfloat16),
                x.new_empty((x.shape[0], 128), dtype=torch.int32),
                x.new_empty((x.shape[0], 1), dtype=torch.float32),
                torch.empty_like(low),
                torch.empty_like(high),
                x.new_empty((x.shape[0],), dtype=torch.bool),
                x.new_empty((x.shape[0],), dtype=torch.int32),
                x.new_empty((x.shape[0],), dtype=torch.int32),
            )

        return run, fake

    return _get(
        f"compress_rope_addresses_{layout.tag}_e{_tag(eps)}", build, donate=(9, 10)
    )


def _native_main_index(kv_starts, positions, main, index, valid, layout):
    """XLA form of the fused address outputs, for any token count."""
    token = jnp.arange(positions.size, dtype=jnp.int32)
    request = jnp.minimum(
        jnp.sum(token[:, None] >= kv_starts[None, 1:], axis=1), main.shape[0] - 1
    )
    live = token < kv_starts[-1]
    logical = positions // 2

    def page(table, capacity):
        column = jnp.minimum(logical // capacity, table.shape[1] - 1)
        return table[request, column], logical % capacity

    block, slot = page(main, layout.main_capacity)
    main_rows = layout.main_offset + block * layout.main_stride + slot
    records = jnp.where(live & (block >= 0) & valid, main_rows, -1)
    block, slot = page(index, layout.index_capacity)
    return records, jnp.where(live, block * layout.index_capacity + slot, -1)


def _compress_native_metadata(
    table,
    starts,
    kv_starts,
    positions,
    minimum,
    x,
    weight,
    gamma,
    rows,
    low,
    high,
    eps,
    layout,
):
    """Keep arbitrary token counts behind the dynamic Torch bridge signature."""
    prev, valid, write, read = decode_preparation._compressor_state_addresses(
        table, starts, kv_starts, positions, minimum, layout
    )
    latent, words, scales, state = _compress(
        2,
        eps,
        x,
        weight,
        gamma,
        rows,
        prev[:, None],
        valid[:, None],
        (low, high),
        write,
        read,
    )
    assert isinstance(state, tuple)
    return latent, words, scales, *state, valid != 0
