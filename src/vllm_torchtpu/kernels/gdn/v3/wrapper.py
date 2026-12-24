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

import dataclasses
import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.gdn.v3 import (
    compute_conv1d,
    compute_gdn,
    compute_kda,
    config,
    memory_ref,
    metadata,
    tiling,
    vmem_ldst,
)
from vllm_torchtpu.kernels.megablox import gmm_v2
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _load_raw_rows(
    block_ref: jax.Ref,  # [rows, block width] raw row block (RowBlockInBufferedRef)
    stage_ref: jax.Ref,  # [rows + chunk, 1, width] float32 scratch
    metadata_ref: memory_ref.MetadataRef,
    p_id: jax.Array,
    cfg: config.GDNConfig,
) -> jax.Array:
    """Casts a raw row block's first `width` columns to float32 and gathers
    each sequence's rows.

    Returns [seq_tile_size, chunk_size, 1, width] float32, what the prepared
    [tokens, 1, width] input's slot would hold (the same exact cast). Rows past
    a sequence's real size hold neighbouring rows; the kernel masks them.
    """
    rows = block_ref.shape[0]
    width = stage_ref.shape[-1]
    for col in range(0, width, cfg.num_lanes):
        stage_ref[pl.ds(0, rows), 0, col : col + cfg.num_lanes] = block_ref[
            :, col : col + cfg.num_lanes
        ].astype(jnp.float32)
    return _gather_seq_rows(stage_ref, rows, metadata_ref, p_id, cfg)


def _load_raw_z(
    block_ref: jax.Ref,  # [rows, raw_width] raw row block
    stage_ref: jax.Ref,  # [rows + chunk, num_v_heads, v_head_dim] float32
    metadata_ref: memory_ref.MetadataRef,
    p_id: jax.Array,
    cfg: config.GDNConfig,
) -> jax.Array:
    """Returns z, columns [dim_size, dim_size + v_dim_size) of the raw rows, as
    [seq_tile_size, chunk_size, num_v_heads, v_head_dim] float32: the layout
    of the kernel's output, one value head per sublane."""
    rows = block_ref.shape[0]
    for head in range(cfg.num_v_heads):
        col = cfg.dim_size + head * cfg.v_head_dim
        stage_ref[pl.ds(0, rows), head, :] = block_ref[
            :, col : col + cfg.v_head_dim
        ].astype(jnp.float32)
    return _gather_seq_rows(stage_ref, rows, metadata_ref, p_id, cfg)


def _gather_seq_rows(
    stage_ref: jax.Ref,  # [rows + chunk, ...] rows of the tile's raw block
    rows: int,
    metadata_ref: memory_ref.MetadataRef,
    p_id: jax.Array,
    cfg: config.GDNConfig,
) -> jax.Array:
    """Stacks each of the tile's sequences' chunk_size rows from the stage."""
    start = memory_ref.raw_block_start(
        metadata_ref, p_id, rows, cfg.raw_align, cfg.batch_size
    )
    parts = []
    for idx in range(cfg.seq_tile_size):
        offset = jnp.clip(metadata_ref.p_id_to_r_base[p_id, idx] - start, 0, rows)
        parts.append(stage_ref[pl.ds(offset, cfg.chunk_size)])
    return jnp.stack(parts, axis=0)


def _store_rows(
    out_acc_ref: jax.Ref,  # [batch + chunk, 1, num_v_heads * v_head_dim] float32
    out: jax.Array,  # [seq, chunk, num_v_heads, v_head_dim]
    metadata_ref: memory_ref.MetadataRef,
    p_id: jax.Array,
    cfg: config.GDNConfig,
):
    """Writes each of the tile's sequences' real rows into the accumulator, one
    value head per lane tile; rows past a sequence's size keep their value."""
    row = jax.lax.broadcasted_iota(jnp.int32, (cfg.chunk_size, 1, 1), 0)
    for idx in range(cfg.seq_tile_size):
        r_base = metadata_ref.p_id_to_r_base[p_id, idx]
        r_size = metadata_ref.p_id_to_r_size[p_id, idx]
        rows = jnp.concatenate(
            [out[idx, :, head : head + 1, :] for head in range(cfg.num_v_heads)],
            axis=-1,
        )
        window = out_acc_ref.at[pl.ds(r_base, cfg.chunk_size)]
        window[...] = jnp.where(row < r_size, rows, window[...])


def inner_kernel(
    # Inputs.
    qkv_slot_ref: jax.Ref,  # [seq, chunk, 1, dim_size]
    b_slot_ref: jax.Ref,  # [seq, chunk, 1, num_v_heads]
    a_slot_ref: jax.Ref,  # [seq, chunk, 1, num_v_heads]
    conv_state_in_slot_ref: jax.Ref,  # [seq, 1, prev_kernel_size, 1, dim_size]
    recurrent_in_slot_ref: jax.Ref,  # [seq, 1, num_v_heads, kq_head, v_head]
    # Outputs.
    out_slot_ref: jax.Ref,  # [seq, chunk, num_v_heads, v_head]
    conv_state_out_slot_ref: jax.Ref,  # [seq, window, prev_kernel_size, 1, dim]
    recurrent_out_slot_ref: jax.Ref,  # [seq, window, num_v_heads, kq, v]
    # Scratches.
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    carry_conv_scratch_ref: jax.Ref | None,
    carry_recurrent_scratch_ref: jax.Ref | None,
    raw_scratch_ref: dict[str, jax.Ref] | None = None,
    *,
    cfg: config.GDNConfig,
    p_id: jax.Array | None = None,
    out_acc_ref: jax.Ref | None = None,
):
    """Orchestrates computation of Conv1D and GDN for a single tile.

    This kernel acts as a facade adhering to strict separation of concerns. It
    operates VMEM reference without knowledge on DMA logic. Furthermore, the
    kernel invokes vmem_ldst to pre-processes data needed for compute and
    invokes compute_conv1d and compute_gdn for actual compute.

    Args:
        qkv_slot_ref: qkv VMEM ref that stores data loaded from HBM.
        b_slot_ref: b VMEM ref that stores data loaded from HBM.
        a_slot_ref: a VMEM ref that stores data loaded from HBM.
        conv_state_in_slot_ref: Convolution state VMEM ref loaded from HBM.
        recurrent_in_slot_ref: Recurrent state VMEM ref loaded from HBM.
        out_slot_ref: Output VMEM ref that will be used for VMEM to HBM write.
        conv_state_out_slot_ref: Convolution state VMEM ref written to HBM.
        recurrent_out_slot_ref: Recurrent state VMEM ref written to HBM.
        metadata_ref: Metadata reference containing grid and sequence mappings.
        weights_ref: Weight references for Conv1D and GDN in VMEM.
        carry_conv_scratch_ref: Optional VMEM scratch reference for inter-tile
            convolution carry.
        carry_recurrent_scratch_ref: Optional VMEM scratch reference for inter-tile
            recurrent state carry.
        raw_scratch_ref: VMEM scratches staging raw inputs (`cfg.raw`).
        cfg: GDN configuration object.
        p_id: Optional explicit tile index. Communication-fused outer kernels
            pass their global compute-tile index because their surrounding
            pipeline owns the Pallas program id.
    """

    if p_id is None:
        p_id = pl.program_id(0)

    # Prepare states.
    real_sizes, prev_conv, prev_recurrent = vmem_ldst.load_and_select_states(
        metadata_ref=metadata_ref,
        p_id=p_id,
        conv_state_in_slot_ref=conv_state_in_slot_ref,
        recurrent_in_slot_ref=recurrent_in_slot_ref,
        carry_conv_scratch_ref=carry_conv_scratch_ref,
        carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
        cfg=cfg,
    )

    # Step 1: Conv1D.
    # NOTE: Conv1D requires performing sliding window where inputs are slided
    # across rows. If typical 2D layout was used, multiple rows are stored in a
    # single register which necessitate costly shuffling for every sliding.
    # Therefore, it is extremely important to leverage compact layout that
    # ensures 1 register only stores data from 1 row.
    raw_block_ref = qkv_slot_ref
    if cfg.raw:
        assert raw_scratch_ref is not None
        qkv_in_compact = _load_raw_rows(
            qkv_slot_ref, raw_scratch_ref["qkv_stage"], metadata_ref, p_id, cfg
        )
        # The activation loaders stage the conv output through a float32
        # compact slot, which the raw block is not.
        qkv_slot_ref = raw_scratch_ref["qkv_act"]
        ba = _load_raw_rows(
            b_slot_ref, raw_scratch_ref["ba_stage"], metadata_ref, p_id, cfg
        )
        raw_scratch_ref["b_act"][...] = ba
        # a sits num_v_heads lanes up; lanes past num_v_heads of b and a are
        # ignored by the compute.
        raw_scratch_ref["a_act"][...] = pltpu.roll(
            ba, cfg.num_lanes - cfg.num_v_heads, ba.ndim - 1
        )
        b_slot_ref = raw_scratch_ref["b_act"]
        a_slot_ref = raw_scratch_ref["a_act"]
    else:
        qkv_in_compact = qkv_slot_ref[...].astype(jnp.float32)
    qkv_in_compact = jnp.concat([prev_conv, qkv_in_compact], axis=1)

    # Prepare conv1d weights.
    conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
    conv_bias = None
    if weights_ref.conv.bias is not None:
        conv_bias = weights_ref.conv.bias[...].astype(jnp.float32)

    qkv_out_compact, new_conv_state = compute_conv1d.causal_conv1d(
        real_sizes=real_sizes,
        lhs=qkv_in_compact,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        cfg=cfg,
    )

    conv_state_out_slot_ref[...] = new_conv_state.astype(conv_state_out_slot_ref.dtype)
    if carry_conv_scratch_ref is not None:
        # The next tile resumes from the state after this tile's last token,
        # which is the final checkpoint.
        carry_conv_scratch_ref[...] = new_conv_state[:, -1]

    # Apply activation function.
    qkv_out_compact = jax.nn.silu(qkv_out_compact)

    # Step 2: GDN.

    # Prepare gdn weights.
    if cfg.is_kda:
        # KDA reshapes these per (head, channel) rather than padding out to
        # a lane multiple over heads.
        a_log = weights_ref.gdn.a_log[...]
        dt_bias = weights_ref.gdn.dt_bias[...]
    else:
        padding_size = cfg.aligned_num_v_heads - cfg.num_v_heads
        a_log = jnp.pad(weights_ref.gdn.a_log[...], ((0, padding_size)))
        dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], ((0, padding_size)))

    # NOTE: Ideally, we want to move this branching logic into gdn.py. However,
    # load_activation_as_compact and load_activation_as_large leverages vmem ldst.
    # Passing refs into gdn.py breaks strict separation of concerns.
    if cfg.use_recurrent:
        recurrent_fn = (
            compute_kda.recurrent_kda if cfg.is_kda else compute_gdn.recurrent_gdn
        )
        q_compact, k_compact, v_compact, b_compact, a_compact = (
            vmem_ldst.load_activation_as_compact(
                qkv_vreg=qkv_out_compact,
                qkv_vmem_ref=qkv_slot_ref,
                b_vmem_ref=b_slot_ref,
                a_vmem_ref=a_slot_ref,
                cfgs=cfg,
            )
        )

        out, new_recurrent_state = recurrent_fn(
            q_compact=q_compact,
            k_compact=k_compact,
            v_compact=v_compact,
            b_compact=b_compact,
            a_compact=a_compact,
            state_prev=prev_recurrent,
            a_log=a_log,
            dt_bias=dt_bias,
            cfg=cfg,
            real_sizes=real_sizes,
        )

    else:
        chunked_fn = compute_kda.chunked_kda if cfg.is_kda else compute_gdn.chunked_gdn
        q_large, k_large, v_large, b_large, a_large = (
            vmem_ldst.load_activation_as_large(
                qkv_vreg=qkv_out_compact,
                qkv_vmem_ref=qkv_slot_ref,
                b_vmem_ref=b_slot_ref,
                a_vmem_ref=a_slot_ref,
                cfgs=cfg,
            )
        )

        out, new_recurrent_state = chunked_fn(
            q_large=q_large,
            k_large=k_large,
            v_large=v_large,
            b_large=b_large,
            a_large=a_large,
            state_prev=prev_recurrent,
            a_log=a_log,
            dt_bias=dt_bias,
            cfg=cfg,
            real_sizes=real_sizes,
        )

    if cfg.gated_norm:
        assert raw_scratch_ref is not None and weights_ref.gdn.norm is not None
        z = _load_raw_z(
            raw_block_ref, raw_scratch_ref["z_stage"], metadata_ref, p_id, cfg
        )
        # The norm reads the output as the unfused op does, rounded to its
        # dtype.
        out = compute_gdn.gated_rms_norm_silu(
            out.astype(cfg.dtypes.act_out).astype(jnp.float32),
            z,
            weights_ref.gdn.norm[...].astype(jnp.float32),
            cfg.norm_eps,
        )

    # Store output and recurrent to vmem.
    if cfg.row_output:
        assert out_acc_ref is not None
        _store_rows(out_acc_ref, out, metadata_ref, p_id, cfg)
    else:
        out_slot_ref[...] = out.astype(out_slot_ref.dtype)
    # Round to the state dtype, then pack into the uint32 window.
    recurrent_out_slot_ref[...] = pltpu.bitcast(
        new_recurrent_state.astype(cfg.dtypes.recurrent_state), jnp.uint32
    )

    if carry_recurrent_scratch_ref is not None:
        carry_recurrent_scratch_ref[...] = new_recurrent_state[:, -1]


def outer_kernel(
    # Inputs.
    metadata_ref: memory_ref.MetadataRef | jax.Ref,
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    a_ref: jax.Array,
    states_ref: jax.Array | tuple[jax.Array, jax.Array],
    _: jax.Array,
    weights_ref: memory_ref.WeightRefs,
    # Outputs.
    out_ref: jax.Array,
    states_out_ref: jax.Array | tuple[jax.Array, jax.Array],
    # Scratches.
    carry_conv_scratch_ref: jax.Array | None,
    carry_recurrent_scratch_ref: jax.Array | None,
    raw_scratch_ref: dict[str, jax.Array] | None = None,
    *,
    cfg: config.GDNConfig,
    unpack_metadata: Callable[[jax.Ref], Any] | None = None,
    out_acc_ref: jax.Ref | None = None,
):
    """Setup memory allocations and emit pipeline for running inner_kernel.

    With `unpack_metadata`, `metadata_ref` is the packed SMEM operand
    (memory_ref.pack_metadata) and this rebuilds the MetadataRef from it.
    """
    if unpack_metadata is not None:
        metadata_ref = unpack_metadata(metadata_ref)
    if cfg.is_shared:
        # One pool row holds both regions; they are told apart by their
        # granule offset, which `create_allocs` derives from this ref.
        assert not isinstance(states_ref, tuple)
        assert not isinstance(states_out_ref, tuple)
        conv_state_ref = recurrent_state_ref = states_ref
        conv_state_out_ref = recurrent_state_out_ref = states_out_ref
    else:
        assert len(states_ref) == 2
        assert len(states_out_ref) == 2
        conv_state_ref, recurrent_state_ref = states_ref
        conv_state_out_ref, recurrent_state_out_ref = states_out_ref

    (
        qkv_alloc,
        b_alloc,
        a_alloc,
        conv_in_alloc,
        recurrent_in_alloc,
        out_alloc,
        conv_out_alloc,
        recurrent_out_alloc,
    ) = memory_ref.create_allocs(
        metadata_ref=metadata_ref,
        qkv_ref=qkv_ref,
        b_ref=b_ref,
        a_ref=a_ref,
        out_ref=out_ref,
        conv_state_ref=conv_state_ref,
        recurrent_state_ref=recurrent_state_ref,
        cfg=cfg,
    )
    num_tiles = metadata_ref.num_tiles[...]
    scratches = (
        metadata_ref,
        weights_ref,
        carry_conv_scratch_ref,
        carry_recurrent_scratch_ref,
        raw_scratch_ref,
    )
    state_allocs = (conv_in_alloc, recurrent_in_alloc)
    out_allocs = (out_alloc, conv_out_alloc, recurrent_out_alloc)
    state_out_args = (conv_state_out_ref, recurrent_state_out_ref)
    if not cfg.row_output:
        body = functools.partial(inner_kernel, cfg=cfg)
    else:
        # The rows go to out_acc_ref; the pipeline moves only the states.
        assert out_acc_ref is not None
        out_allocs = out_allocs[1:]

        def body(qkv, b, a, conv_in, rec_in, conv_out, rec_out, *scratch):
            inner_kernel(
                qkv,
                b,
                a,
                conv_in,
                rec_in,
                None,
                conv_out,
                rec_out,
                *scratch,
                cfg=cfg,
                out_acc_ref=out_acc_ref,
            )

    pipeline_func = pltpu.emit_pipeline(
        body=body,
        grid=(num_tiles,),
        in_specs=(
            qkv_alloc.spec,
            b_alloc.spec,
            a_alloc.spec,
            *(alloc.spec for alloc in state_allocs),
        ),
        out_specs=tuple(alloc.spec for alloc in out_allocs),
    )

    @pl.with_scoped(
        allocations=(
            qkv_alloc,
            b_alloc,
            a_alloc,
            *state_allocs,
            *out_allocs,
        ),
    )
    def _run(allocations):
        pipeline_func(
            qkv_ref,
            b_ref,
            a_ref,
            conv_state_ref,
            recurrent_state_ref,
            *(() if cfg.row_output else (out_ref,)),
            *state_out_args,
            scratches=scratches,
            allocations=allocations,
        )

    _run()


# The out_proj weight moves in this many column chunks, so the epilogue starts
# on the first chunk while the later ones land, and the output leaves in as
# many, each while the next one is computed.
_OUT_PROJ_CHUNKS = 4
# VMEM the epilogue may add (FP8 weight + staged output) beside the segments,
# whose static tiles are sized to half the VMEM limit (fused_conv1d_gdn's
# spec_tile_budget; dynamic tiling fills the whole limit, so neither
# projection is fused under TPU_ENABLE_GDN_DYNAMIC_TILING). With the
# prologue's (_IN_PROJ_MAX_VMEM_BYTES) at most 24 MiB, inside the other half
# of the limit on TPU7x: 25.6 MiB without verify windows (51.2 MiB limit),
# 28.8 MiB with them. A [512, 8192] weight at 128 rows needs 6 MiB.
_OUT_PROJ_MAX_VMEM_BYTES = 8 * 1024 * 1024


def _gmm_keeps_k_in_one_tile(num_rows: int, k: int, n: int) -> bool:
    """Whether gmm_v2, called as quantized_matmul calls it on a `[num_rows, k]`
    bf16 lhs and a `[k, n]` FP8 weight with 512-row scale blocks, keeps all of
    k in one tile: the kernel's projections sum k's blocks in one bf16
    accumulator, which equals gmm_v2 only then."""
    sds = jax.ShapeDtypeStruct
    num_blocks = max(k // gmm_v2.LHS_QUANT_BLOCK_SIZE, 1)
    vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.9)
    cfgs = gmm_v2.make_gmm_configs(
        sds((num_rows, k), jnp.bfloat16),
        sds((1, k, n), jnp.float8_e4m3fn),
        sds((1, num_blocks, 1, n), jnp.float32),
        None,
        sds((1,), jnp.int32),
        sds((1,), jnp.int32),
        tile_info=gmm_v2.calculate_tiling,
        vmem_limit_bytes=vmem_limit_bytes,
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=True,
    )
    return cfgs.tiles.tile_k >= k


def out_proj_epilogue_supported(num_rows: int, k: int, out_size: int) -> bool:
    """Whether the single launch can apply a `[k, out_size]` FP8 out_proj
    (`fused_conv1d_gdn`'s `out_proj_weight`) to `num_rows` rows as gmm_v2
    would: one lhs quant block over the contraction, kept in one gmm_v2 tile
    (`_gmm_keeps_k_in_one_tile`), whole chunks of MXU column blocks, an fp8
    MXU (without one gmm_v2 does not quantize the rows), and room in VMEM."""
    tpu_info = pltpu.get_tpu_info()
    vmem_bytes = k * out_size + num_rows * out_size * jnp.dtype(jnp.bfloat16).itemsize
    return (
        k <= gmm_v2.LHS_QUANT_BLOCK_SIZE
        and out_size % (_OUT_PROJ_CHUNKS * tpu_info.mxu_column_size) == 0
        and tpu_info.fp8_ops_per_second > 0
        and vmem_bytes <= _OUT_PROJ_MAX_VMEM_BYTES
        and not envs.TPU_ENABLE_GDN_DYNAMIC_TILING
        and _gmm_keeps_k_in_one_tile(num_rows, k, out_size)
    )


# VMEM the prologue may add (FP8 weight, the input and its e4m3 copy, the
# projected rows, the weight's and the rows' scales); see
# _OUT_PROJ_MAX_VMEM_BYTES. A [8192, 1408] weight at 128 rows needs 15.1 MiB.
_IN_PROJ_MAX_VMEM_BYTES = 16 * 1024 * 1024


def in_proj_prologue_supported(
    num_rows: int, k: int, width: int, dtype: jax.typing.DTypeLike
) -> bool:
    """Whether the single launch can compute a `[num_rows, k] @ [k, width]`
    FP8 projection of a `dtype` input (`fused_conv1d_gdn`'s `in_proj_weight`)
    as gmm_v2 would: bf16 input, lhs quant blocks of 512, lane-aligned
    columns, an fp8 MXU, room in VMEM, and gmm_v2 keeping k in one tile
    (`_gmm_keeps_k_in_one_tile`)."""
    if jnp.dtype(dtype) != jnp.bfloat16:
        return False
    tpu_info = pltpu.get_tpu_info()
    bf16 = jnp.dtype(jnp.bfloat16).itemsize
    num_blocks = k // gmm_v2.LHS_QUANT_BLOCK_SIZE
    vmem_bytes = (
        k * width  # FP8 weight
        + num_rows * k * (bf16 + 1)  # input and its e4m3 copy
        + num_rows * width * bf16  # projected rows
        + num_blocks * tpu_info.num_sublanes * width * 4  # [blocks, 1, width] f32
        + num_rows * tpu_info.num_lanes * bf16  # row scales, one lane tile wide
    )
    return (
        k % gmm_v2.LHS_QUANT_BLOCK_SIZE == 0
        and width % tpu_info.num_lanes == 0
        and tpu_info.fp8_ops_per_second > 0
        and vmem_bytes <= _IN_PROJ_MAX_VMEM_BYTES
        and not envs.TPU_ENABLE_GDN_DYNAMIC_TILING
        and _gmm_keeps_k_in_one_tile(num_rows, k, width)
    )


def _in_proj_column_blocks(width: int) -> list[tuple[int, int]]:
    """gmm_v2's MXU column blocks of a one-tile projection: (start, size)."""
    mxu = pltpu.get_tpu_info().mxu_column_size
    return [(start, min(mxu, width - start)) for start in range(0, width, mxu)]


def _in_proj_copies(
    in_ref: memory_ref.InProjRefs,
    lhs_vmem: jax.Ref,
    weight_vmem: jax.Ref,
    scale_vmem: jax.Ref,
    sems: jax.Ref,
) -> tuple[Any, Any, list[Any]]:
    """The input's copy (semaphore 0), the scale's (1) and the weight's, one
    per MXU column block (2...), into VMEM."""
    lhs_copy = pltpu.make_async_copy(in_ref.lhs, lhs_vmem, sems.at[0])
    scale_copy = pltpu.make_async_copy(in_ref.scale.at[0], scale_vmem, sems.at[1])
    weight_copies = [
        pltpu.make_async_copy(
            in_ref.weight.at[:, pl.ds(start, size)],
            weight_vmem.at[:, pl.ds(start, size)],
            sems.at[2 + i],
        )
        for i, (start, size) in enumerate(_in_proj_column_blocks(weight_vmem.shape[1]))
    ]
    return lhs_copy, scale_copy, weight_copies


def _in_proj_prologue(
    lhs_vmem: jax.Ref,  # [num_rows, k] bf16
    lhs_q_vmem: jax.Ref,  # [num_rows, k] float8_e4m3fn scratch
    row_scale_vmem: jax.Ref,  # [num_rows, k // 512] bf16 scratch
    weight_vmem: jax.Ref,  # [k, width] float8_e4m3fn
    scale_vmem: jax.Ref,  # [k // 512, 1, width] float32
    weight_copies: list[Any],
    out_vmem: jax.Ref,  # [num_rows, width] bf16
) -> None:
    """`out_vmem = lhs @ weight` with the arithmetic of gmm_v2's W8A8 path
    when one K tile holds the contraction (as gmm_v2 tiles the GDN in_proj):
    each 512-column lhs block quantized per row to e4m3, then per MXU column
    block, the blocks' f32 products rounded to bf16, scaled by the row and
    column scales and summed in bf16 in K order. Each column block starts
    when its weight lands."""
    num_rows, k = lhs_vmem.shape
    qbs = gmm_v2.LHS_QUANT_BLOCK_SIZE
    acc_dtype = jnp.bfloat16
    q_dtype = jnp.float8_e4m3fn
    for kb in range(k // qbs):
        block = lhs_vmem[:, pl.ds(kb * qbs, qbs)]
        abs_max = jnp.max(jnp.abs(block), axis=1, keepdims=True)
        row_scale = abs_max / float(jnp.finfo(q_dtype).max)
        row_scale_inv = jnp.where(row_scale == 0, 0, 1 / row_scale)
        lhs_q_vmem[:, pl.ds(kb * qbs, qbs)] = (block * row_scale_inv).astype(q_dtype)
        row_scale_vmem[:, pl.ds(kb, 1)] = row_scale.astype(acc_dtype)
    blocks = _in_proj_column_blocks(weight_vmem.shape[1])
    for (start, size), weight_copy in zip(blocks, weight_copies, strict=True):
        weight_copy.wait()
        cols = pl.ds(start, size)
        acc = jnp.zeros((num_rows, size), acc_dtype)
        for kb in range(k // qbs):
            ks = pl.ds(kb * qbs, qbs)
            block = jnp.matmul(
                lhs_q_vmem[:, ks],
                weight_vmem[ks, cols],
                preferred_element_type=jnp.float32,
            ).astype(acc_dtype)
            block *= row_scale_vmem[:, pl.ds(kb, 1)]
            block *= scale_vmem[kb, :, cols].astype(acc_dtype)
            acc += block
        out_vmem[:, cols] = acc.astype(out_vmem.dtype)


def _out_proj_copies(
    proj_ref: memory_ref.OutProjRefs,
    weight_vmem: jax.Ref,
    scale_vmem: jax.Ref,
    sems: jax.Ref,
) -> tuple[list[Any], Any]:
    """The weight's column-chunk copies (semaphores 0..chunks-1) and the
    scale's (semaphore `chunks`) into VMEM. Started at the low DMA priority
    (`start(priority=1)`), so they do not delay the segments' state copies."""
    width = weight_vmem.shape[1] // _OUT_PROJ_CHUNKS
    weight_copies = [
        pltpu.make_async_copy(
            proj_ref.weight.at[:, pl.ds(c * width, width)],
            weight_vmem.at[:, pl.ds(c * width, width)],
            sems.at[c],
        )
        for c in range(_OUT_PROJ_CHUNKS)
    ]
    scale_copy = pltpu.make_async_copy(
        proj_ref.scale, scale_vmem, sems.at[_OUT_PROJ_CHUNKS]
    )
    return weight_copies, scale_copy


def _out_proj_epilogue(
    rows: jax.Array,  # [num_rows, k] act_out (bf16)
    weight_vmem: jax.Ref,  # [k, n] float8_e4m3fn
    scale_vmem: jax.Ref,  # [1, n] float32
    weight_copies: list[Any],
    stage_ref: jax.Ref,  # [num_rows, n] act_out
    out_ref: jax.Ref,  # [num_rows, n] in HBM
    sems: jax.Ref,
) -> None:
    """`out_ref = rows @ weight` with the arithmetic of gmm_v2's W8A8 path for
    one quant block over the whole contraction (`out_proj_epilogue_supported`):
    rows quantized per row to e4m3, the fp8 product taken in f32 and
    rounded to a bf16 accumulator, then scaled by the row and column scales,
    one MXU column block at a time. So the output equals gmm_v2's bit for bit.
    """
    num_rows, k = rows.shape
    n = out_ref.shape[1]
    assert weight_vmem.shape == (k, n), (rows.shape, weight_vmem.shape)
    mxu = pltpu.get_tpu_info().mxu_column_size
    acc_dtype = jnp.bfloat16
    q_dtype = jnp.float8_e4m3fn
    abs_max = jnp.max(jnp.abs(rows), axis=1, keepdims=True)
    row_scale = abs_max / float(jnp.finfo(q_dtype).max)
    row_scale_inv = jnp.where(row_scale == 0, 0, 1 / row_scale)
    rows_q = (rows * row_scale_inv).astype(q_dtype)
    width = n // _OUT_PROJ_CHUNKS
    out_copies = []
    for c, weight_copy in enumerate(weight_copies):
        weight_copy.wait()
        for start in range(c * width, (c + 1) * width, mxu):
            cols = pl.ds(start, mxu)
            block = jnp.matmul(
                rows_q, weight_vmem[:, cols], preferred_element_type=jnp.float32
            ).astype(acc_dtype)
            block *= row_scale.astype(acc_dtype)
            block *= scale_vmem[:, cols].astype(acc_dtype)
            # gmm_v2 adds each block to a zero accumulator (-0 becomes +0).
            stage_ref[:, cols] = (jnp.zeros((num_rows, mxu), acc_dtype) + block).astype(
                stage_ref.dtype
            )
        out_copy = pltpu.make_async_copy(
            stage_ref.at[:, pl.ds(c * width, width)],
            out_ref.at[:, pl.ds(c * width, width)],
            sems.at[_OUT_PROJ_CHUNKS + 1 + c],
        )
        out_copy.start()
        out_copies.append(out_copy)
    for out_copy in out_copies:
        out_copy.wait()


def _both_segments_kernel(
    packed_metadata_ref: jax.Ref,
    act_refs: tuple[jax.Array, jax.Array, jax.Array],
    states_ref: jax.Array | tuple[jax.Array, jax.Array],
    weights_ref: memory_ref.WeightRefs,
    proj_ref: memory_ref.OutProjRefs | None,
    in_proj_ref: memory_ref.InProjRefs | None,
    out_ref: jax.Array,  # [batch, num_v_heads * v_head_dim] or [batch, out_size]
    states_out_ref: jax.Array | tuple[jax.Array, jax.Array],
    *,
    cfgs: tuple[config.GDNConfig, config.GDNConfig],
    unpack_metadata: Callable[[jax.Ref], Any],
):
    """outer_kernel of the BATCHED segment, then of the PER_SEQ one, on the
    same activations and states, each with its own config, metadata and
    scratch. Both write their rows (row output) into one VMEM accumulator,
    which is written to `out_ref` last, through the output projection when
    `proj_ref` is given (its weight copied in while the segments run). With
    `in_proj_ref` the launch first computes the raw rows the segments read
    (`act_refs` is then unused)."""
    metadata_refs, num_rows_ref = unpack_metadata(packed_metadata_ref)
    rows_shape = (out_ref.shape[0], cfgs[0].num_v_heads * cfgs[0].v_head_dim)
    num_proj = 0 if proj_ref is None else 3
    num_in_proj = 0 if in_proj_ref is None else 7

    def with_acc(out_acc_ref, out_stage_ref, *scratch):
        proj_scratch = scratch[:num_proj]
        in_proj_scratch = scratch[num_proj : num_proj + num_in_proj]
        acts = act_refs
        if in_proj_ref is not None:
            (
                lhs_vmem,
                lhs_q_vmem,
                row_scale_vmem,
                in_w_vmem,
                in_s_vmem,
                raw_vmem,
                in_sems,
            ) = in_proj_scratch
            lhs_copy, in_scale_copy, in_weight_copies = _in_proj_copies(
                in_proj_ref, lhs_vmem, in_w_vmem, in_s_vmem, in_sems
            )
            for copy in (lhs_copy, in_scale_copy, *in_weight_copies):
                copy.start()
        if proj_ref is not None:
            weight_vmem, scale_vmem, sems = proj_scratch
            weight_copies, scale_copy = _out_proj_copies(
                proj_ref, weight_vmem, scale_vmem, sems
            )
            for copy in (*weight_copies, scale_copy):
                copy.start(priority=1)
        if in_proj_ref is not None:
            lhs_copy.wait()
            in_scale_copy.wait()
            _in_proj_prologue(
                lhs_vmem,
                lhs_q_vmem,
                row_scale_vmem,
                in_w_vmem,
                in_s_vmem,
                in_weight_copies,
                raw_vmem,
            )
            acts = (raw_vmem, raw_vmem, raw_vmem)
        for metadata_ref, cfg in zip(metadata_refs, cfgs, strict=True):

            def segment(metadata_ref=metadata_ref, cfg=cfg, **scratch_refs):
                outer_kernel(
                    metadata_ref,
                    *acts,
                    states_ref,
                    None,
                    weights_ref,
                    out_ref,
                    states_out_ref,
                    **scratch_refs,
                    cfg=cfg,
                    out_acc_ref=out_acc_ref,
                )

            pl.run_scoped(segment, **cfg.get_scratch_shape_dict())
        rows = out_acc_ref[: rows_shape[0]].reshape(rows_shape)
        # The segments write rows [0, num_rows); the rest was never written.
        row = jax.lax.broadcasted_iota(jnp.int32, rows_shape, 0)
        rows = jnp.where(row < num_rows_ref[...], rows, 0)
        if proj_ref is None:
            out_stage_ref[...] = rows.astype(out_ref.dtype)
            pltpu.sync_copy(out_stage_ref, out_ref)
        else:
            scale_copy.wait()
            _out_proj_epilogue(
                rows.astype(out_ref.dtype),
                weight_vmem,
                scale_vmem,
                weight_copies,
                out_stage_ref,
                out_ref,
                sems,
            )

    proj_scratch = ()
    if proj_ref is not None:
        proj_scratch = (
            pltpu.VMEM(proj_ref.weight.shape, proj_ref.weight.dtype),
            pltpu.VMEM(proj_ref.scale.shape, proj_ref.scale.dtype),
            pltpu.SemaphoreType.DMA((2 * _OUT_PROJ_CHUNKS + 1,)),
        )
    in_proj_scratch = ()
    if in_proj_ref is not None:
        num_rows, k = in_proj_ref.lhs.shape
        width = in_proj_ref.weight.shape[1]
        in_proj_scratch = (
            pltpu.VMEM((num_rows, k), in_proj_ref.lhs.dtype),
            pltpu.VMEM((num_rows, k), jnp.float8_e4m3fn),
            pltpu.VMEM((num_rows, k // gmm_v2.LHS_QUANT_BLOCK_SIZE), jnp.bfloat16),
            pltpu.VMEM((k, width), in_proj_ref.weight.dtype),
            pltpu.VMEM(in_proj_ref.scale.shape[1:], in_proj_ref.scale.dtype),
            pltpu.VMEM((num_rows, width), in_proj_ref.lhs.dtype),
            pltpu.SemaphoreType.DMA((2 + len(_in_proj_column_blocks(width)),)),
        )
    # Rows past the batch keep every chunk-sized window write in bounds.
    acc_rows = out_ref.shape[0] + max(cfg.chunk_size for cfg in cfgs)
    pl.run_scoped(
        with_acc,
        # One row per sublane tile: chunks start at any row.
        pltpu.VMEM((acc_rows, 1, rows_shape[1]), jnp.float32),
        pltpu.VMEM(out_ref.shape, out_ref.dtype),
        *proj_scratch,
        *in_proj_scratch,
    )


FUSED_CONV1D_GDN_STATIC_ARGNAMES: tuple[str, ...] = (
    "n_kq",
    "n_v",
    "d_k",
    "d_v",
    "kernel_size",
    "num_spec_tokens",
    "decode_tile_size",
    "mixed_tile_size",
    "batched_only",
    "prefill_only",
    "zero_initialize_out",
    "compute_precision",
    "recurrent_dtype",
    "conv_dtype",
    "attention_mode",
    "gate_lower_bound",
    "beta_scale",
    "kernel_act_dtype",
    "kernel_conv_weight_dtype",
    "conv_weight_transposed",
    "raw_ba_column",
    "single_launch",
    "norm_eps",
)


@jax.jit(
    donate_argnames=("states",),
    static_argnames=FUSED_CONV1D_GDN_STATIC_ARGNAMES,
)
def fused_conv1d_gdn(
    qkv: jax.Array,  # [batch_size, n_kq * d_k * 2 + n_v * d_v = dim_size]
    b: jax.Array,  # [batch_size, n_v]
    a: jax.Array,  # [batch_size, n_v]; [batch_size, n_v * d_k] for KDA
    states: jax.Array | tuple[jax.Array, jax.Array],
    conv_weight: jax.Array,  # [kernel_size - 1, dim_size]
    conv_bias: jax.Array | None,  # [dim_size]
    a_log: jax.Array,  # [n_v]
    dt_bias: jax.Array,  # [n_v] for GDN, [n_v, d_k] for KDA
    query_start_loc: jax.Array,  # [num_seqs + 1]
    state_indices: jax.Array,  # [num_seqs]
    distribution: jax.Array,  # [3]
    seq_lens: jax.Array,  # [num_seqs]
    read_offsets: jax.Array | None = None,  # [num_seqs]
    ckpt_indices: jax.Array | None = None,  # [num_seqs, num_spec_tokens + 1]
    prefill_ckpt_offsets: jax.Array | None = None,  # [num_seqs]
    prefill_ckpt_indices: jax.Array | None = None,  # [num_seqs]
    norm_weight: jax.Array | None = None,  # [d_v]
    out_proj_weight: jax.Array | None = None,  # [n_v * d_v, out_size]
    out_proj_scale: jax.Array | None = None,  # [1, 1, 1, out_size]
    in_proj_weight: jax.Array | None = None,  # [k, width]
    in_proj_scale: jax.Array | None = None,  # [1, k // 512, 1, width]
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    gate_lower_bound: float | None = None,
    beta_scale: float = 1.0,
    recurrent_dtype: jnp.dtype | None = None,
    conv_dtype: jnp.dtype | None = None,
    num_spec_tokens: int = 0,
    batched_only: bool = False,
    prefill_only: bool = False,
    zero_initialize_out: bool = True,
    compute_precision: jnp.dtype = jnp.float32.dtype,
    kernel_act_dtype: jnp.dtype = jnp.float32.dtype,
    kernel_conv_weight_dtype: jnp.dtype = jnp.float32.dtype,
    conv_weight_transposed: bool = False,
    raw_ba_column: int | None = None,
    single_launch: bool = False,
    norm_eps: float | None = None,
    # TODO: Calculate tile size based on input dimensions.
    decode_tile_size: int = 4,
    mixed_tile_size: int = 64,
) -> tuple[jax.Array | tuple[jax.Array, jax.Array], jax.Array]:
    """Perform conv1d and gdn in a single fused kernel.

    Args:
        qkv: Mixed query, key, value input tensor of shape [batch_size, dim_size],
            where `dim_size = n_kq * d_k * 2 + n_v * d_v`.
        b: b tensor (for beta) of shape [batch_size, n_v].
        a: a tensor (for g) of shape [batch_size, n_v].
        conv_state: Convolution state cache tensor of shape [num_seqs + 1,
            kernel_size - 1, dim_size] containing the last (kernel_size - 1) tokens
            from the last sequence invocation. The first slot is a null block used for
            padded or invalid tokens. It may contain garbage data if it is a first
            invocation of a sequence. None when `state_source` carries the states.
        recurrent_state: Recurrent state cache tensor of shape [num_seqs + 1, n_v,
            d_k, d_v]. The first slot is a null block used for padded or invalid
            tokens. It may contain garbage data if it is a first invocation of a
            sequence. None when `state_source` carries the states.
        conv_weight: Convolution weight tensor of shape [kernel_size - 1, dim_size].
        conv_bias: Optional convolution bias tensor of shape [dim_size].
        a_log: a_log tensor of shape [n_v].
        dt_bias: dt_bias tensor of shape [n_v]; [n_v, d_k] under KDA, whose
            gate is per-channel. Kept 2D rather than flattened because the
            KDA path reshapes it to broadcast over (head, channel), and
            Mosaic rejects that shape cast from a flat vector
            ("infer-vector-layout: unsupported shape cast").
        query_start_loc: Start locations of sequences of shape [num_seqs + 1].
        state_indices: Indices mapping sequences to state cache slots of shape
            [num_seqs]. With speculative decoding these are the *base* slots
            of per-request groups of `num_spec_tokens + 1` consecutive slots.
        distribution: Tensor of shape [3] int32 — [decode_end, prefill_end,
            mixed_end]. With `num_spec_tokens > 0`, the first segment holds
            speculative verify windows of up to `num_spec_tokens + 1` tokens
            rather than 1-token decodes.
        seq_lens: Sequence lengths for each sequence of shape [num_seqs].
        read_offsets: Optional [num_seqs] int32 — per-sequence state read
            offset (num_accepted - 1 from the last verify step). Windowed
            sequences read their initial state from
            `state_indices[s] + read_offsets[s]` and write one checkpoint
            per window position to `state_indices[s] + t`. Required when
            `num_spec_tokens > 0`.
        prefill_ckpt_offsets: Optional [num_seqs] int32. Query token offset
            of each sequence's internal prefill checkpoint (0 for none). When
            0 < offset < query_len and prefill_ckpt_indices is non-negative,
            the state after the first offset query tokens is also written,
            encoded like the final state, to block prefill_ckpt_indices[s].
            Must be passed together with prefill_ckpt_indices.
        prefill_ckpt_indices: Optional [num_seqs] int32. Destination state
            block of each sequence's prefill checkpoint (-1 for none).
        n_kq: Number of key/query heads.
        n_v: Number of value heads.
        d_k: Key/query dimension.
        d_v: Value dimension.
        kernel_size: Convolution kernel size.
        attention_mode: `GDN` for the per-head scalar gate, `KDA` for the
            per-channel one. Selects which compute path runs.
        gate_lower_bound: KDA only, and must be negative. `None` gives the
            unbounded gate `-exp(A_log) * softplus(g + dt_bias)`
            (Kimi-Linear-48B); a float gives the bounded
            `gate_lower_bound * sigmoid(exp(A_log) * (g + dt_bias))` (every K3
            variant, at -5.0). Different functions of the same weights, so a
            mismatch with the model's KDA config silently changes the decay.
        beta_scale: KDA only. Scales the delta-rule step size,
            `beta = beta_scale * sigmoid(b)`. 1.0 (Kimi) keeps beta in
            [0, 1]; OLMo 3.5 uses 2.0 (allow_neg_eigval).
        num_spec_tokens: Number of speculative draft tokens (0 gives the
            plain 1-token-per-sequence decode path).
        batched_only: Run only the leading decode/verify segment.
        prefill_only: Run only PER_SEQ, leaving decode/verify checkpoints
            untouched. Mutually exclusive with batched_only.
        zero_initialize_out: Whether to zero-initialize the output buffer before
            executing non-batched sequences.
        compute_precision: Computation precision dtype.
        kernel_act_dtype: Dtype qkv, b and a are cast to before the kernel.
        kernel_conv_weight_dtype: Dtype conv_weight and conv_bias are cast to
            before the kernel.
        conv_weight_transposed: conv_weight is already the kernel's
            [kernel_size, 1, dim_size] operand in kernel_conv_weight_dtype
            (prepared once at load time), so no relayout runs per call.
        raw_ba_column: GDN only. When set, `qkv` is the raw projection output
            [batch_size, width] in its own dtype: q, k, v in columns
            [0, dim_size), b and a in the lane tile at this column (b in its
            first n_v lanes, a in the next n_v); `b` and `a` are ignored. The
            kernels DMA row blocks of it and cast in VMEM, so no XLA slice,
            convert or relayout runs. batch_size must be a whole number of
            HBM row tiles.
        single_launch: Run the BATCHED and PER_SEQ segments in one kernel
            instead of two, so a decode or verify step launches no empty
            PER_SEQ kernel. Its tiles gather their rows in VMEM and the
            kernel writes the whole output once, rows past the last
            sequence zeroed (`zero_initialize_out` does not apply).
        norm_weight: [d_v] weight of the gated RMSNorm; with `norm_eps`.
        out_proj_weight: Single launch with `norm_eps` only. The FP8
            output projection `[n_v * d_v, out_size]` (gmm_v2's per-block
            layout with one block over the contraction, `out_proj_scale`
            `[1, 1, 1, out_size]`) applied to the normed rows in the
            kernel's epilogue, its weight copied in while the segments run.
            The output is then `[batch_size, out_size]`, equal bit for bit
            to gmm_v2 on the normed rows.
        out_proj_scale: See `out_proj_weight`.
        in_proj_weight: Single launch with raw inputs only. The FP8 input
            projection `[k, width]` (gmm_v2's per-block layout, `in_proj_scale`
            `[1, k // 512, 1, width]`): `qkv` is then the projection's input
            `[batch_size, k]` and the launch computes the raw projection
            output itself, equal bit for bit to gmm_v2's, while its weight
            streams in.
        in_proj_scale: See `in_proj_weight`.
        norm_eps: Raw inputs only. When set, the output is vLLM's
            RMSNormGated (norm before a silu gate, over each value head) of
            the GDN output, with z read from columns
            [dim_size, dim_size + n_v * d_v) of `qkv`, so no XLA op reads the
            output or z back for the norm.
        decode_tile_size: Tile size along sequence dimension for decode sequences.
            Ignored when TPU_ENABLE_GDN_DYNAMIC_TILING is set.
        mixed_tile_size: Tile size along token/chunk dimension for prefill/mixed
            sequences. Ignored when TPU_ENABLE_GDN_DYNAMIC_TILING is set.

    Returns:
        new_states: The updated state cache, aliased in place, with the same
            structure as `states`.
        out: Fused output tensor.
    """
    # TODO: Support bf16
    if jnp.dtype(kernel_act_dtype) != jnp.float32:
        raise ValueError(
            f"kernel_act_dtype must be float32; got {jnp.dtype(kernel_act_dtype).name}."
        )

    act_out_dtype = qkv.dtype

    is_shared = isinstance(states, jax.Array)
    if is_shared:
        state_packing = 4 // states.dtype.itemsize
        # Ensure compact layout is used.
        assert states.shape[-2] == state_packing
        assert conv_dtype is not None
        assert recurrent_dtype is not None
    else:
        assert len(states) == 2
        recurrent_dtype = states[1].dtype
        conv_dtype = states[0].dtype
    # Conv1D reads the compact layout, which needs fp32. The recurrent state
    # may be bf16: it is upcast once on load and rounded once on store.
    if jnp.dtype(conv_dtype) != jnp.float32 or jnp.dtype(recurrent_dtype) not in (
        jnp.dtype(jnp.float32),
        jnp.dtype(jnp.bfloat16),
    ):
        raise NotImplementedError(
            "GDN v3 needs an fp32 conv state and an fp32 or bf16 recurrent "
            f"state; got conv={conv_dtype} recurrent={recurrent_dtype}."
        )

    raw = raw_ba_column is not None
    in_proj = None
    if in_proj_weight is not None:
        assert single_launch and raw and in_proj_scale is not None
        k, proj_width = in_proj_weight.shape
        assert qkv.shape[1] == k and qkv.dtype == jnp.bfloat16, (qkv.shape, qkv.dtype)
        assert in_proj_weight.dtype == jnp.float8_e4m3fn, in_proj_weight.dtype
        qbs = gmm_v2.LHS_QUANT_BLOCK_SIZE
        assert in_proj_scale.shape == (1, k // qbs, 1, proj_width), in_proj_scale.shape
        assert in_proj_prologue_supported(qkv.shape[0], k, proj_width, qkv.dtype)
        assert in_proj_scale.dtype == jnp.float32, in_proj_scale.dtype
        # The scale keeps gmm_v2's layout: a reshape would relayout it per call.
        in_proj = memory_ref.InProjRefs(
            lhs=qkv, weight=in_proj_weight, scale=in_proj_scale
        )
    # Columns of the raw projection output (computed in the launch with in_proj).
    raw_source_width = qkv.shape[1] if in_proj is None else in_proj.weight.shape[1]
    out_proj = None
    if out_proj_weight is not None:
        assert single_launch and norm_eps is not None
        assert out_proj_scale is not None
        out_size = out_proj_weight.shape[1]
        assert out_proj_weight.shape == (n_v * d_v, out_size), out_proj_weight.shape
        assert out_proj_weight.dtype == jnp.float8_e4m3fn, out_proj_weight.dtype
        assert out_proj_scale.shape == (1, 1, 1, out_size), out_proj_scale.shape
        assert out_proj_epilogue_supported(qkv.shape[0], n_v * d_v, out_size)
        out_proj = memory_ref.OutProjRefs(
            weight=out_proj_weight,
            scale=out_proj_scale.reshape(1, out_size).astype(jnp.float32),
        )
    if norm_eps is not None:
        assert raw and attention_mode == config.AttentionMode.GDN
        assert norm_weight is not None and norm_weight.shape == (d_v,)
        assert d_v % pltpu.get_tpu_info().num_lanes == 0, d_v
        assert 2 * n_kq * d_k + 2 * n_v * d_v <= raw_source_width
    if raw:
        b = a = qkv
    else:
        qkv = qkv.astype(kernel_act_dtype)
        b = b.astype(kernel_act_dtype)
        a = a.astype(kernel_act_dtype)

    # Step 1: Validate inputs.
    is_kda = attention_mode == config.AttentionMode.KDA
    if gate_lower_bound is not None:
        if not is_kda:
            raise ValueError(
                "gate_lower_bound only applies to KDA; got "
                f"attention_mode={attention_mode}."
            )
        # The chunked solve needs every causal exponent g_r - g_t to stay
        # non-positive, which `gate_lower_bound * sigmoid(.)` only satisfies
        # for a negative bound.
        if gate_lower_bound >= 0:
            raise ValueError(
                "gate_lower_bound must be negative (it bounds a log-decay); "
                f"got {gate_lower_bound}. A non-negative bound makes the gate "
                "increase along the chunk, which this kernel does not "
                "support."
            )

    if beta_scale != 1.0 and not is_kda:
        # GDN's delta rule has the same beta; only the KDA path scales it.
        raise NotImplementedError(
            "beta_scale is only implemented for KDA; got "
            f"attention_mode={attention_mode}."
        )
    if beta_scale <= 0:
        raise ValueError(f"beta_scale must be positive; got {beta_scale}.")

    num_seqs = state_indices.size
    batch_size, dim = qkv.shape
    if raw:
        dim = 2 * n_kq * d_k + n_v * d_v
    if conv_weight_transposed:
        assert conv_weight.shape == (kernel_size, 1, dim)
        assert conv_weight.dtype == jnp.dtype(kernel_conv_weight_dtype)
    else:
        assert conv_weight.shape == (dim, 1, kernel_size)
    if conv_bias is not None:
        assert conv_bias.shape == (dim,)
    assert query_start_loc.shape == (num_seqs + 1,)
    assert state_indices.shape == (num_seqs,)
    assert distribution.shape == (3,)
    if num_spec_tokens > 0:
        assert read_offsets is not None, (
            "read_offsets is required when num_spec_tokens > 0"
        )
    if read_offsets is None:
        read_offsets = jnp.zeros_like(state_indices)
    assert read_offsets.shape == (num_seqs,)
    if ckpt_indices is not None:
        # One source block per checkpoint (vLLM's ssm_state_indices scheme):
        # checkpoint t of sequence s lives at block ckpt_indices[s, t], so
        # the pool block only ever has to hold a single state.
        assert ckpt_indices.shape == (num_seqs, num_spec_tokens + 1)
    else:
        # Iniitalize the ckpt_indices to default value.
        spec_offset = jnp.arange(num_spec_tokens + 1).reshape(1, -1)
        ckpt_indices = state_indices.reshape(-1, 1) + spec_offset
    assert (prefill_ckpt_offsets is None) == (prefill_ckpt_indices is None), (
        "prefill_ckpt_offsets and prefill_ckpt_indices go together"
    )
    if prefill_ckpt_offsets is not None:
        assert prefill_ckpt_indices is not None
        assert prefill_ckpt_offsets.shape == (num_seqs,), prefill_ckpt_offsets.shape
        assert prefill_ckpt_indices.shape == (num_seqs,), prefill_ckpt_indices.shape
        prefill_ckpt_offsets = prefill_ckpt_offsets.astype(jnp.int32)
        prefill_ckpt_indices = prefill_ckpt_indices.astype(jnp.int32)

    act_in_dtype = qkv.dtype
    assert a.dtype == b.dtype == qkv.dtype == act_in_dtype

    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    num_sublanes = tpu_info.num_sublanes
    mxu_column_size = int(tpu_info.mxu_column_size)
    # The unified pool addresses its state regions in lane-row granules
    # (`_GranuleStateRef._granule_width`), which a wider value head would
    # straddle.
    if is_shared and d_v != num_lanes:
        raise NotImplementedError(
            f"The unified KV pool requires d_v == {num_lanes}; got d_v={d_v}."
        )
    # A bf16 recurrent state is packed (d_k // 2, 2, d_v) before the uint32
    # bitcast; the full-row granule for d_v > num_lanes is only exercised for
    # fp32 states.
    if not is_shared and jnp.dtype(recurrent_dtype) == jnp.bfloat16 and d_v > num_lanes:
        raise NotImplementedError(
            f"A bf16 recurrent state requires d_v <= {num_lanes}; got d_v={d_v}."
        )
    packing = 4 // act_in_dtype.itemsize
    padded_batch_size = pl.cdiv(batch_size, packing) * packing
    decode_tile_size = min(decode_tile_size, batch_size)
    aligned_num_v_heads = pl.cdiv(n_v, num_lanes) * num_lanes
    window_size = num_spec_tokens + 1
    decode_vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(window_size)

    if envs.TPU_ENABLE_GDN_DYNAMIC_TILING:
        decode_tile_size, mixed_tile_size = tiling.get_tile_sizes(
            batch_size=batch_size,
            num_seqs=num_seqs,
            padded_batch_size=padded_batch_size,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            conv_state_dim_size=dim if is_shared else states[0].shape[-1],
            act_out_dtype=act_out_dtype,
            recurrent_state_dtype=recurrent_dtype,
            num_lanes=num_lanes,
            decode_vmem_limit_bytes=config.GDNConfig.get_tiling_vmem_limit_bytes(
                window_size
            ),
            mixed_vmem_limit_bytes=config.GDNConfig.get_tiling_vmem_limit_bytes(),
            window_size=window_size,
            attention_mode=attention_mode,
            num_sublanes=num_sublanes,
        )
        logger.info_once(
            "%s dynamic tiling: num_seqs=%d batch=%d window=%d -> T=%d C=%d",
            attention_mode.value.upper(),
            num_seqs,
            batch_size,
            window_size,
            decode_tile_size,
            mixed_tile_size,
        )
    else:
        # Round the static clip down to a power of two so a small
        # non-power-of-two token bucket (e.g. TPU_TOKEN_BUCKET_EXTRA or tiny
        # max_num_batched_tokens) stays divisible by triangular_block_size.
        mixed_tile_size = tiling.clip_mixed_tile_size(mixed_tile_size, batch_size)
        # Each sequence holds 1 input state slot plus `window` output
        # checkpoint slots per buffer in VMEM, at every window size. Shrink
        # the tile so the double-buffered windows fit in roughly half the
        # scoped-VMEM budget.
        window = num_spec_tokens + 1
        num_buffers = config.GDNConfig.__dataclass_fields__["num_buffers"].default
        state_positions = 1 + window
        recurrent_bytes_per_seq = (
            state_positions * n_v * d_k * d_v * jnp.dtype(recurrent_dtype).itemsize
        )
        bytes_per_seq = (
            # Recurrent checkpoints — the dominant term.
            recurrent_bytes_per_seq
            # Conv checkpoints (fp32).
            + state_positions * (kernel_size - 1) * dim * 4
            # qkv (fp32), b/a (fp32), out (act_out).
            + window * (dim * 4 + 2 * aligned_num_v_heads * 4 + n_v * d_v * 2)
        )
        spec_tile_budget = (decode_vmem_limit_bytes // 2) // num_buffers
        decode_tile_size = max(
            1, min(decode_tile_size, spec_tile_budget // bytes_per_seq)
        )
        if num_spec_tokens > 0 and is_kda:
            # Static fallback keeps one sequence per KDA verify tile when
            # TPU_ENABLE_GDN_DYNAMIC_TILING is off.
            decode_tile_size = 1

    batch_padding_size = padded_batch_size - batch_size
    num_v_padding_size = aligned_num_v_heads - n_v
    # KDA's gate carries d_k channels per value head, so it pads out to a
    # lane multiple of n_v * d_k rather than of n_v.
    gate_dim = n_v * d_k if is_kda else n_v
    gate_padding_size = (pl.cdiv(gate_dim, num_lanes) * num_lanes) - gate_dim
    raw_align = 8 * (4 // act_in_dtype.itemsize)
    if raw:
        assert not is_kda, "raw inputs are GDN-only"
        assert batch_size % raw_align == 0, (batch_size, raw_align)
        assert dim % num_lanes == 0 and 2 * n_v <= num_lanes
        assert raw_ba_column % num_lanes == 0
        assert raw_ba_column + num_lanes <= raw_source_width
    else:
        qkv = jnp.pad(qkv, ((0, batch_padding_size), (0, 0)))
        b = jnp.pad(b, ((0, batch_padding_size), (0, num_v_padding_size)))
        a = jnp.pad(a, ((0, batch_padding_size), (0, gate_padding_size)))

        qkv = qkv.reshape(padded_batch_size, 1, -1)
        b = b.reshape(padded_batch_size, 1, -1)
        a = a.reshape(padded_batch_size, 1, -1)

    # TODO: Ensure no reshape is needed and convert to assertion.
    conv_state_shape = None
    recurrent_state_shape = None
    if not is_shared:
        conv_state_shape = states[0].shape
        rec_state = states[1]
        if jnp.dtype(recurrent_dtype) == jnp.bfloat16:
            recurrent_state_shape = rec_state.shape
            rec_state = rec_state.reshape(-1, n_v * (d_k // 2), 2, d_v)
        states = (states[0].reshape(-1, kernel_size - 1, 1, dim), rec_state)

    # Step 3: Weights pre-processing (a relayout per call unless the caller
    # prepared the operand at load time).
    if not conv_weight_transposed:
        conv_weight = conv_weight.swapaxes(0, 2).astype(kernel_conv_weight_dtype)
    if conv_bias is not None:
        conv_bias = conv_bias.astype(kernel_conv_weight_dtype)

    # Step 4: Wrap inputs for the kernel.
    conv_weights = memory_ref.ConvWeightsRef(weight=conv_weight, bias=conv_bias)
    gdn_weights = memory_ref.GDNWeightsRef(
        a_log=a_log,
        dt_bias=dt_bias,
        norm=None if norm_eps is None else norm_weight.reshape(1, d_v),
    )
    weights = memory_ref.WeightRefs(conv=conv_weights, gdn=gdn_weights)

    # Step 5: Create specs.
    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    weights_spec = jax.tree.map(lambda _: vmem_spec, weights)

    def make_cfg(mode: config.GDNMode) -> config.GDNConfig:
        if mode == config.GDNMode.PER_SEQ:
            tile_size = mixed_tile_size
            # Prefill / mixed sequences keep a single state checkpoint.
            window_size = 1
        else:
            tile_size = decode_tile_size
            window_size = num_spec_tokens + 1
        raw_rows = 0
        if raw:
            # A tile's tokens span tile_size * window_size rows (both modes); a
            # block starting up to raw_align - 1 rows before them still
            # covers them.
            tile_rows = tile_size * window_size
            raw_rows = min(
                pl.cdiv(tile_rows, raw_align) * raw_align + raw_align,
                padded_batch_size,
            )

        return config.GDNConfig(
            mode=mode,
            batch_size=padded_batch_size,
            kernel_size=kernel_size,
            tile_size=tile_size,
            window_size=window_size,
            dim_size=dim,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            kq_head_dim=d_k,
            v_head_dim=d_v,
            attention_mode=attention_mode,
            gate_lower_bound=gate_lower_bound,
            beta_scale=beta_scale,
            dtypes=config.Dtypes(
                act_in=act_in_dtype,
                act_out=act_out_dtype,
                compute=compute_precision,
                recurrent_state=recurrent_dtype,
                conv_state=conv_dtype,
            ),
            is_shared=is_shared,
            num_lanes=num_lanes,
            mxu_column_size=mxu_column_size,
            raw_rows=raw_rows,
            raw_align=raw_align if raw else 0,
            raw_ba_column=raw_ba_column or 0,
            norm_eps=norm_eps,
        )

    # Step 6: Metadata preprocessing. Will be executed multiple times per-layer
    # but will be CSEed by compiler.
    def make_metadata(cfg: config.GDNConfig) -> memory_ref.MetadataRef:
        if cfg.mode != config.GDNMode.PER_SEQ:
            return metadata.compute_batched_seq_metadata(
                cfg=cfg,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                read_offsets=read_offsets,
                end_seq=distribution[0],
                ckpt_indices=ckpt_indices,
            )
        return metadata.compute_per_seq_metadata(
            cfg=cfg,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            read_offsets=read_offsets,
            start_seq=distribution[0],
            end_seq=distribution[-1],
            ckpt_indices=ckpt_indices,
            prefill_ckpt_offsets=prefill_ckpt_offsets,
            prefill_ckpt_indices=prefill_ckpt_indices,
        )

    def call_both(
        in_states: jax.Array | tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array | tuple[jax.Array, jax.Array]]:
        # Both segments write their rows into one VMEM accumulator, which
        # the launch writes out once (zeros where no sequence is).
        cfgs = tuple(
            dataclasses.replace(make_cfg(mode), row_output=True)
            for mode in (config.GDNMode.BATCHED, config.GDNMode.PER_SEQ)
        )
        metas = tuple(make_metadata(cfg) for cfg in cfgs)
        # Rows from here on belong to no sequence: the output keeps them zero.
        num_rows = query_start_loc[distribution[-1]]
        # One SMEM operand: the launch copies each one in with its own DMA.
        packed_meta, unpack = memory_ref.pack_metadata((metas, num_rows))
        acts = (qkv, b, a)
        state_spec = jax.tree.map(lambda _: hbm_spec, in_states)
        state_pos = 1 + len(acts)
        num_states = len(jax.tree.leaves(in_states))
        aliases = {state_pos + i: 1 + i for i in range(num_states)}
        out_width = n_v * d_v if out_proj is None else out_proj.weight.shape[1]
        out_shape = jax.ShapeDtypeStruct((padded_batch_size, out_width), act_out_dtype)
        return pl.pallas_call(
            functools.partial(_both_segments_kernel, cfgs=cfgs, unpack_metadata=unpack),
            out_shape=(out_shape, in_states),
            in_specs=(
                smem_spec,
                jax.tree.map(lambda _: hbm_spec, acts),
                state_spec,
                weights_spec,
                jax.tree.map(lambda _: hbm_spec, out_proj),
                jax.tree.map(lambda _: hbm_spec, in_proj),
            ),
            out_specs=(hbm_spec, state_spec),
            input_output_aliases=aliases,
            compiler_params=pltpu.CompilerParams(
                disable_bounds_checks=True,
                vmem_limit_bytes=max(
                    config.GDNConfig.get_vmem_limit_bytes(cfg.window_size)
                    for cfg in cfgs
                ),
            ),
            name=f"{cfgs[0].get_kernel_name()}_and_per_seq",
            metadata=cfgs[0].get_metadata(),
        )(packed_meta, acts, in_states, weights, out_proj, in_proj)

    def call_kernel(
        in_states: jax.Array | tuple[jax.Array, jax.Array],
        in_act: jax.Array | None,
        mode: config.GDNMode,
    ) -> tuple[jax.Array, jax.Array | tuple[jax.Array, jax.Array]]:
        cfg = make_cfg(mode)
        packed_meta, unpack = memory_ref.pack_metadata(make_metadata(cfg))
        state_spec = jax.tree.map(lambda _: hbm_spec, in_states)
        scratch_shapes = cfg.get_scratch_shape_dict()

        # Step 7: Handle case where write needs to be done in existing out.
        input_output_aliases = {}
        state_pos = 1 + 3  # the packed metadata, then qkv, b and a
        # This ensures the logic can support both unified and non-unified pool.
        num_states = len(jax.tree.leaves(in_states))
        for i in range(num_states):
            input_output_aliases[state_pos + i] = 1 + i
        act_pos = state_pos + num_states

        in_out_spec = None
        out_shape = cfg.get_out_shape()
        if in_act is None and zero_initialize_out:
            in_act = jnp.zeros_like(out_shape)
        if in_act is not None:
            out_shape = in_act
            in_out_spec = hbm_spec
            input_output_aliases[act_pos] = 0

        vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(cfg.window_size)

        return pl.pallas_call(
            functools.partial(outer_kernel, cfg=cfg, unpack_metadata=unpack),
            out_shape=(out_shape, in_states),
            in_specs=(
                smem_spec,
                hbm_spec,
                hbm_spec,
                hbm_spec,
                state_spec,
                in_out_spec,
                weights_spec,
            ),
            out_specs=(hbm_spec, state_spec),
            scratch_shapes=scratch_shapes,
            input_output_aliases=input_output_aliases,
            compiler_params=pltpu.CompilerParams(
                disable_bounds_checks=True,
                vmem_limit_bytes=vmem_limit_bytes,
            ),
            name=cfg.get_kernel_name(),
            metadata=cfg.get_metadata(),
        )(
            packed_meta,
            qkv,
            b,
            a,
            in_states,
            in_act,
            weights,
        )

    # The first segment holds verify windows of up to `num_spec_tokens + 1`
    # tokens, or plain 1-token decodes without speculative decoding.
    if batched_only and prefill_only:
        raise ValueError("batched_only and prefill_only are mutually exclusive")

    out_act, out_states = None, states
    assert out_proj is None or not (prefill_only or batched_only)
    assert in_proj is None or not (prefill_only or batched_only)
    if single_launch and not (prefill_only or batched_only):
        # The row output writes each value head at a lane-tile offset.
        assert d_v % num_lanes == 0, d_v
        out_act, out_states = call_both(states)
    else:
        if not prefill_only:
            out_act, out_states = call_kernel(states, None, config.GDNMode.BATCHED)
        if not batched_only:
            out_act, out_states = call_kernel(
                out_states, out_act, config.GDNMode.PER_SEQ
            )

    out_act = out_act.reshape(padded_batch_size, -1)[:batch_size]
    # TODO: Ensure no reshape is needed and convert to assertion.
    if conv_state_shape is not None:
        out_states = (out_states[0].reshape(conv_state_shape), out_states[1])
    if recurrent_state_shape is not None:
        out_states = (out_states[0], out_states[1].reshape(recurrent_state_shape))
    return out_states, out_act
