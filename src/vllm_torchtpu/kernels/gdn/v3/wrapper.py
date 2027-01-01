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
    decode,
    memory_ref,
    metadata,
    output_norm,
    tiling,
    vmem_ldst,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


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
    qkv_rows_scratch_ref: jax.Ref | None = None,
    a_rows_scratch_ref: jax.Ref | None = None,
    *,
    cfg: config.GDNConfig,
    p_id: jax.Array | None = None,
    num_row_groups: int | None = None,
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
        qkv_rows_scratch_ref: With `cfg.rows_dtype`, the VMEM scratch qkv's row
            window is laid out into; qkv_slot_ref then holds the window.
        a_rows_scratch_ref: The same for a.
        cfg: GDN configuration object.
        p_id: Optional explicit tile index. Communication-fused outer kernels
            pass their global compute-tile index because their surrounding
            pipeline owns the Pallas program id.
        num_row_groups: With `cfg.rows_dtype`, the row groups of the qkv and a
            sources.
    """

    if p_id is None:
        p_id = pl.program_id(0)

    if cfg.rows_dtype is not None:
        assert qkv_rows_scratch_ref is not None and a_rows_scratch_ref is not None
        assert num_row_groups is not None
        _, offset = memory_ref.row_window(metadata_ref, p_id, num_row_groups, cfg)
        if cfg.rows_in_columns:
            columns_first_row = vmem_ldst.rows_to_columns(
                qkv_slot_ref, qkv_rows_scratch_ref, offset
            )
            vmem_ldst.rows_to_columns(a_slot_ref, a_rows_scratch_ref, offset)
        else:
            qkv_slot_ref = vmem_ldst.rows_to_compact(
                qkv_slot_ref, qkv_rows_scratch_ref, offset, cfg.chunk_size
            )
            a_slot_ref = vmem_ldst.rows_to_compact(
                a_slot_ref, a_rows_scratch_ref, offset, cfg.chunk_size
            )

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

    conv_bias = None
    if weights_ref.conv.bias is not None:
        conv_bias = weights_ref.conv.bias[...].astype(jnp.float32)

    # Step 1: Conv1D.
    if cfg.rows_in_columns:
        # Each head's rows are already a [rows, head_dim] slab (see
        # `GDNConfig.rows_in_columns`).
        qkv_out_columns, new_conv_state = compute_conv1d.causal_conv1d_columns(
            real_size=metadata_ref.p_id_to_r_size[p_id, 0],
            prev_conv_state=prev_conv[0],
            columns_ref=qkv_rows_scratch_ref,
            first_row=columns_first_row,
            conv_weight_ref=weights_ref.conv.weight,
            conv_bias=conv_bias,
            cfg=cfg,
        )
    else:
        # NOTE: Conv1D requires performing sliding window where inputs are
        # slided across rows. If typical 2D layout was used, multiple rows are
        # stored in a single register which necessitate costly shuffling for
        # every sliding. Therefore, it is extremely important to leverage
        # compact layout that ensures 1 register only stores data from 1 row.
        qkv_in_compact = qkv_slot_ref[...].astype(jnp.float32)
        qkv_in_compact = jnp.concat([prev_conv, qkv_in_compact], axis=1)

        conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
        qkv_out_compact, new_conv_state = compute_conv1d.causal_conv1d(
            real_sizes=real_sizes,
            lhs=qkv_in_compact,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            cfg=cfg,
            rows_ref=qkv_slot_ref,
            row_counts=[
                metadata_ref.p_id_to_r_size[p_id, idx]
                for idx in range(cfg.seq_tile_size)
            ],
        )

    conv_state_out_slot_ref[...] = new_conv_state.astype(conv_state_out_slot_ref.dtype)
    if carry_conv_scratch_ref is not None:
        # The next tile resumes from the state after this tile's last token,
        # which is the final checkpoint.
        carry_conv_scratch_ref[...] = new_conv_state[:, -1]

    # Apply activation function.
    if cfg.rows_in_columns:
        qkv_out_columns = [jax.nn.silu(column) for column in qkv_out_columns]
    else:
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
        if cfg.rows_in_columns:
            q_large, k_large, v_large, b_large, a_large = (
                vmem_ldst.load_activation_from_columns(
                    qkv_columns=qkv_out_columns,
                    b_vmem_ref=b_slot_ref,
                    a_columns_ref=a_rows_scratch_ref,
                    first_row=columns_first_row,
                    cfgs=cfg,
                )
            )
        else:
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

    # Store output and recurrent to vmem.
    out_slot_ref[...] = out.astype(out_slot_ref.dtype)
    # Round to the state dtype, then pack into the uint32 window.
    recurrent_out_slot_ref[...] = pltpu.bitcast(
        new_recurrent_state.astype(cfg.dtypes.recurrent_state), jnp.uint32
    )

    if carry_recurrent_scratch_ref is not None:
        carry_recurrent_scratch_ref[...] = new_recurrent_state[:, -1]


def outer_kernel(
    # Inputs.
    metadata_ref: memory_ref.MetadataRef,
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
    qkv_rows_scratch_ref: jax.Array | None = None,
    a_rows_scratch_ref: jax.Array | None = None,
    *,
    cfg: config.GDNConfig,
):
    """Setup memory allocations and emit pipeline for running inner_kernel."""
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
    body = functools.partial(
        inner_kernel,
        cfg=cfg,
        num_row_groups=qkv_ref.shape[0] if cfg.rows_dtype is not None else None,
    )
    scratches = (
        metadata_ref,
        weights_ref,
        carry_conv_scratch_ref,
        carry_recurrent_scratch_ref,
        qkv_rows_scratch_ref,
        a_rows_scratch_ref,
    )
    state_allocs = (conv_in_alloc, recurrent_in_alloc)
    out_allocs = (out_alloc, conv_out_alloc, recurrent_out_alloc)
    state_out_args = (conv_state_out_ref, recurrent_state_out_ref)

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
            out_ref,
            *state_out_args,
            scratches=scratches,
            allocations=allocations,
        )

    _run()


def row_parts(num_tokens: int, num_seqs: int, out_row_parts: int) -> int:
    """The `out_row_parts` `fused_conv1d_gdn` takes for this step's shape, 1
    where it cannot split: decode-shaped programs (no separate PER_SEQ call),
    and steps whose one-token decodes (up to `num_seqs`, written by the ring
    kernel into the first call's buffer) may not fit in the first chunk."""
    if (
        out_row_parts > 1
        and num_tokens > num_seqs
        and num_tokens % out_row_parts == 0
        and num_seqs <= num_tokens // out_row_parts
    ):
        return out_row_parts
    return 1


def _row_part_bounds(
    query_start_loc: jax.Array, num_rows: int, parts: int, chunk: int
) -> list[jax.Array]:
    """Row bounds of `parts` PER_SEQ calls, each ending at or past its equal
    row chunk's end: a bound inside a sequence moves up to that sequence's
    next tile boundary (a multiple of `chunk` rows from its start), so the
    sequence runs in the same tiles as in one call."""
    bounds = [jnp.int32(0)]
    num_seqs = query_start_loc.shape[0] - 1
    for j in range(1, parts):
        row = j * num_rows // parts
        seq = jnp.clip(
            jnp.searchsorted(query_start_loc, row, side="right", method="compare_all")
            - 1,
            0,
            num_seqs - 1,
        )
        start, end = query_start_loc[seq], query_start_loc[seq + 1]
        aligned = jnp.minimum(start + pl.cdiv(row - start, chunk) * chunk, end)
        inside = jnp.logical_and(start < row, row < end)
        bounds.append(jnp.where(inside, aligned, row).astype(jnp.int32))
    bounds.append(jnp.int32(num_rows))
    return bounds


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
    "transposed_recurrent_state",
    "kernel_act_dtype",
    "kernel_conv_weight_dtype",
    "norm_eps",
    "out_row_parts",
)


@jax.jit(
    donate_argnames=("states",),
    static_argnames=FUSED_CONV1D_GDN_STATIC_ARGNAMES,
)
def fused_conv1d_gdn(
    qkv: jax.Array,  # [batch_size, >= n_kq * d_k * 2 + n_v * d_v = dim_size]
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
    output_gate: jax.Array | None = None,  # [batch_size, n_v * d_v]
    norm_weight: jax.Array | None = None,  # [d_v]
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    gate_lower_bound: float | None = None,
    beta_scale: float = 1.0,
    transposed_recurrent_state: bool = False,
    recurrent_dtype: jnp.dtype | None = None,
    conv_dtype: jnp.dtype | None = None,
    num_spec_tokens: int = 0,
    batched_only: bool = False,
    prefill_only: bool = False,
    zero_initialize_out: bool = True,
    compute_precision: jnp.dtype = jnp.float32.dtype,
    kernel_act_dtype: jnp.dtype = jnp.float32.dtype,
    kernel_conv_weight_dtype: jnp.dtype = jnp.float32.dtype,
    # TODO(kyuyeunk): Calculate tile size based on input dimensions.
    decode_tile_size: int = 4,
    mixed_tile_size: int = 64,
    norm_eps: float = 0.0,
    out_row_parts: int = 1,
) -> tuple[jax.Array | tuple[jax.Array, jax.Array], jax.Array | tuple[jax.Array, ...]]:
    """Perform conv1d and gdn in a single fused kernel.

    Args:
        qkv: Mixed query, key, value input tensor of shape [batch_size, dim_size],
            where `dim_size = n_kq * d_k * 2 + n_v * d_v`, or the first
            dim_size columns of a wider tensor (a fused projection's output):
            the KDA PER_SEQ kernel then copies those columns straight out of
            it.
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
            `states` is `(conv_state, recurrent_state)`, the unified pool, or
            a pair of uint32 pool pages `[num_blocks, rows, num_lanes]`
            holding each state from row 0 (dtypes from `conv_dtype` and
            `recurrent_dtype`), which the kernel addresses in place through
            `state_indices`. The uint32 dtype of both is what selects pages.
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
        output_gate: KDA only, with `norm_weight` and `norm_eps`: the raw
            output gate, [batch_size, n_v * d_v]. The output then comes out
            per-head RMS-normed, scaled by `norm_weight` and gated by
            `sigmoid(output_gate)`, with rows past the step's tokens zero.
            The single-token ring kernel applies it in decode-shaped programs;
            other programs run `output_norm.gated_output_norm` after the
            kernels.
        norm_weight: The output norm's weight, [d_v].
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
        transposed_recurrent_state: KDA only. The recurrent state is stored
            as [n_v, d_v, d_k] (`config.GDNConfig.transposed_state`); every
            caller of a given state cache must agree on it.
        num_spec_tokens: Number of speculative draft tokens (0 gives the
            plain 1-token-per-sequence decode path).
        batched_only: Run only the leading decode/verify segment.
        prefill_only: Run only PER_SEQ, leaving decode/verify checkpoints
            untouched. Mutually exclusive with batched_only.
        zero_initialize_out: Whether to zero-initialize the output buffer before
            executing non-batched sequences. Ignored with `output_gate`: the
            norm zeroes rows past the step's tokens and every row before
            them is written, so no caller sees an unwritten row.
        compute_precision: Computation precision dtype.
        kernel_act_dtype: Dtype qkv, b and a are cast to before the kernel.
        kernel_conv_weight_dtype: Dtype conv_weight and conv_bias are cast to
            before the kernel.
        decode_tile_size: Tile size along sequence dimension for decode sequences.
            Ignored when TPU_ENABLE_GDN_DYNAMIC_TILING is set.
        mixed_tile_size: Tile size along token/chunk dimension for prefill/mixed
            sequences. Ignored when TPU_ENABLE_GDN_DYNAMIC_TILING is set.
        norm_eps: The output norm's epsilon.
        out_row_parts: With the output norm, run PER_SEQ and the norm in this
            many calls, call j finishing every row of the j-th of
            `out_row_parts` equal row chunks of the output, which then comes
            back as that many [rows / out_row_parts, n_v, d_v] arrays. A
            consumer that works per row chunk (a row-chunked all-reduce of the
            output projection) can start on chunk j while later chunks are
            computed. A sequence that crosses a chunk boundary is split on its
            own tile grid, so the result is the same as in one call.

    Returns:
        new_states: The updated state cache, aliased in place, with the same
            structure as `states`.
        out: Fused output tensor; with `out_row_parts` > 1, its row chunks.
    """
    # TODO(kyuyeunk): Support bf16
    if jnp.dtype(kernel_act_dtype) != jnp.float32:
        raise ValueError(
            f"kernel_act_dtype must be float32; got {jnp.dtype(kernel_act_dtype).name}."
        )

    act_out_dtype = qkv.dtype

    is_shared = isinstance(states, jax.Array)
    is_paged = not is_shared and all(
        jnp.dtype(state.dtype) == jnp.uint32 for state in states
    )
    if is_shared:
        state_packing = 4 // states.dtype.itemsize
        # Ensure compact layout is used.
        assert states.shape[-2] == state_packing
        assert conv_dtype is not None
        assert recurrent_dtype is not None
    elif is_paged:
        assert len(states) == 2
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

    # The KDA PER_SEQ kernel reads qkv and a as the caller's rows (see
    # `GDNConfig.rows_dtype`).
    qkv_rows, a_rows = qkv, a
    qkv = qkv[:, : 2 * n_kq * d_k + n_v * d_v].astype(kernel_act_dtype)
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
    if transposed_recurrent_state and not is_kda:
        raise NotImplementedError("transposed_recurrent_state is KDA only.")
    if (output_gate is None) != (norm_weight is None):
        raise ValueError("output_gate and norm_weight go together")
    if output_gate is not None and not is_kda:
        raise NotImplementedError("The fused output norm is KDA only.")

    num_seqs = state_indices.size
    batch_size, dim = qkv.shape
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
    # The unified pool addresses its state regions in lane-row granules
    # (`_GranuleStateRef._granule_width`), which a wider value head would
    # straddle.
    if is_shared and d_v != num_lanes:
        raise NotImplementedError(
            f"The unified KV pool requires d_v == {num_lanes}; got d_v={d_v}."
        )
    if is_paged:
        # Pages are addressed in the same lane-row granules as the unified
        # pool, so each state must start at row 0 and fit in one page.
        if d_v != num_lanes:
            raise NotImplementedError(
                f"Paged states require d_v == {num_lanes}; got d_v={d_v}."
            )
        conv_words = (kernel_size - 1) * dim * jnp.dtype(conv_dtype).itemsize // 4
        recurrent_words = n_v * d_k * d_v * jnp.dtype(recurrent_dtype).itemsize // 4
        for page, words in zip(states, (conv_words, recurrent_words)):
            if page.ndim != 3 or page.shape[-1] != num_lanes:
                raise ValueError(f"State pages must be [blocks, rows, {num_lanes}]")
            if page.shape[1] * num_lanes < words:
                raise ValueError(
                    f"A {page.shape[1]}-row page cannot hold a {words}-word state"
                )
    # A bf16 recurrent state is packed (d_k // 2, 2, d_v) before the uint32
    # bitcast; the full-row granule for d_v > num_lanes is only exercised for
    # fp32 states.
    if not is_shared and jnp.dtype(recurrent_dtype) == jnp.bfloat16 and d_v > num_lanes:
        raise NotImplementedError(
            f"A bf16 recurrent state requires d_v <= {num_lanes}; got d_v={d_v}."
        )
    if transposed_recurrent_state and (
        d_k != d_v or jnp.dtype(recurrent_dtype) != jnp.float32
    ):
        raise NotImplementedError(
            "A transposed recurrent state needs d_k == d_v and an fp32 state; "
            f"got d_k={d_k}, d_v={d_v}, {jnp.dtype(recurrent_dtype).name}."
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
            conv_state_dim_size=dim if is_shared or is_paged else states[0].shape[-1],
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
    qkv = jnp.pad(qkv, ((0, batch_padding_size), (0, 0)))
    b = jnp.pad(b, ((0, batch_padding_size), (0, num_v_padding_size)))
    a = jnp.pad(a, ((0, batch_padding_size), (0, gate_padding_size)))
    # The ring kernel reads rows; the pipelined kernels, [rows, 1, cols],
    # except KDA's PER_SEQ one, which reads qkv and a as row groups.
    ring_acts = (qkv, b, a)
    rows_dtype = None
    if (
        is_kda
        and dim % num_lanes == 0
        # Both are grouped by qkv's (8, 128) tile.
        and qkv_rows.dtype == a_rows.dtype
        # Dynamic tiling sizes the tile to VMEM for [rows, 1, cols] windows.
        and not envs.TPU_ENABLE_GDN_DYNAMIC_TILING
    ):
        rows_dtype = qkv_rows.dtype
        rows_per_group = 32 // jnp.dtype(rows_dtype).itemsize
        num_rows = pl.cdiv(padded_batch_size, rows_per_group) * rows_per_group
        qkv_rows = jnp.pad(qkv_rows, ((0, num_rows - batch_size), (0, 0)))
        a_rows = jnp.pad(a_rows, ((0, num_rows - batch_size), (0, gate_padding_size)))
        qkv_rows = qkv_rows.reshape(num_rows // rows_per_group, rows_per_group, -1)
        a_rows = a_rows.reshape(num_rows // rows_per_group, rows_per_group, -1)

    qkv = qkv.reshape(padded_batch_size, 1, -1)
    b = b.reshape(padded_batch_size, 1, -1)
    a = a.reshape(padded_batch_size, 1, -1)

    # TODO(kyuyeunk): Ensure no reshape is needed and convert to assertion.
    conv_state_shape = None
    recurrent_state_shape = None
    if not is_shared and not is_paged:
        conv_state_shape = states[0].shape
        rec_state = states[1]
        if jnp.dtype(recurrent_dtype) == jnp.bfloat16:
            recurrent_state_shape = rec_state.shape
            rec_state = rec_state.reshape(-1, n_v * (d_k // 2), 2, d_v)
        states = (states[0].reshape(-1, kernel_size - 1, 1, dim), rec_state)

    # Step 3: Weights pre-processing.
    # TODO(kyuyeunk): To eliminate runtime cost, move this logic into model
    # loading stage.
    conv_weight = conv_weight.swapaxes(0, 2).astype(kernel_conv_weight_dtype)
    if conv_bias is not None:
        conv_bias = conv_bias.astype(kernel_conv_weight_dtype)

    # Step 4: Wrap inputs for the kernel.
    conv_weights = memory_ref.ConvWeightsRef(weight=conv_weight, bias=conv_bias)
    gdn_weights = memory_ref.GDNWeightsRef(a_log=a_log, dt_bias=dt_bias)
    weights = memory_ref.WeightRefs(conv=conv_weights, gdn=gdn_weights)

    # Step 5: Create specs.
    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    weights_spec = jax.tree.map(lambda _: vmem_spec, weights)

    def make_cfg(mode: config.GDNMode) -> config.GDNConfig:
        solve_chunk_size = None
        mode_rows_dtype = None
        if mode == config.GDNMode.PER_SEQ:
            mode_rows_dtype = rows_dtype
            tile_size = mixed_tile_size
            if (
                is_kda
                and n_v <= config.GDNConfig.HEADS_PER_GROUP
                and mixed_tile_size <= config.GDNConfig.MAX_KDA_FULL_GROUP_CHUNK
                # Dynamic tiling sized mixed_tile_size to VMEM as one solve.
                and not envs.TPU_ENABLE_GDN_DYNAMIC_TILING
            ):
                # Several mixed_tile_size solves per tile (where measured: up
                # to one head group, 64-row solves); the solve chunk, and so
                # the arithmetic, stays mixed_tile_size.
                solve_chunk_size = mixed_tile_size
                tile_size = tiling.clip_mixed_tile_size(
                    mixed_tile_size * config.GDNConfig.KDA_SOLVES_PER_TILE, batch_size
                )
            # Prefill / mixed sequences keep a single state checkpoint.
            window_size = 1
        else:
            tile_size = decode_tile_size
            window_size = num_spec_tokens + 1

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
            transposed_state=transposed_recurrent_state,
            solve_chunk_size=solve_chunk_size,
            rows_dtype=mode_rows_dtype,
        )

    def make_metadata(
        cfg: config.GDNConfig,
        query_start_loc: jax.Array = query_start_loc,
        seq_lens: jax.Array = seq_lens,
    ) -> memory_ref.MetadataRef:
        # Step 6: Metadata preprocessing. Will be executed multiple times per-layer
        # but will be CSEed by compiler.
        if cfg.mode != config.GDNMode.PER_SEQ:
            metadata_obj = metadata.compute_batched_seq_metadata(
                cfg=cfg,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                read_offsets=read_offsets,
                end_seq=distribution[0],
                ckpt_indices=ckpt_indices,
            )
        else:
            metadata_obj = metadata.compute_per_seq_metadata(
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
        return metadata_obj

    def call_kernel(
        in_states: jax.Array | tuple[jax.Array, jax.Array],
        in_act: jax.Array | None,
        mode: config.GDNMode,
        **metadata_args: jax.Array,
    ) -> tuple[jax.Array, jax.Array | tuple[jax.Array, jax.Array]]:
        cfg = make_cfg(mode)
        window_size = cfg.window_size
        metadata_obj = make_metadata(cfg, **metadata_args)

        metadata_spec = jax.tree.map(lambda _: smem_spec, metadata_obj)
        state_spec = jax.tree.map(lambda _: hbm_spec, in_states)
        scratch_shapes = cfg.get_scratch_shape_dict()

        # Step 7: Handle case where write needs to be done in existing out.
        input_output_aliases = {}
        state_pos = len(metadata_obj) + 3
        # This ensures the logic can support both unified and non-unified pool.
        num_states = len(jax.tree.leaves(in_states))
        for i in range(num_states):
            input_output_aliases[state_pos + i] = 1 + i
        act_pos = state_pos + num_states

        in_out_spec = None
        out_shape = cfg.get_out_shape()
        # With the output norm (non-speculative calls) the buffer needs no
        # zero fill: the norm zeroes rows past the step's tokens, every row
        # before them belongs to a sequence of [0, distribution[-1]), and the
        # BATCHED and PER_SEQ copy-outs write exactly each sequence's rows.
        if in_act is None and zero_initialize_out and output_gate is None:
            in_act = jnp.zeros_like(out_shape)
        if in_act is not None:
            out_shape = in_act
            in_out_spec = hbm_spec
            input_output_aliases[act_pos] = 0

        vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(window_size)
        acts = (qkv, b, a)
        if cfg.rows_dtype is not None:
            acts = (qkv_rows, b, a_rows)

        return pl.pallas_call(
            functools.partial(outer_kernel, cfg=cfg),
            out_shape=(out_shape, in_states),
            in_specs=(
                metadata_spec,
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
            metadata_obj,
            *acts,
            in_states,
            in_act,
            weights,
        )

    # The first segment holds verify windows of up to `num_spec_tokens + 1`
    # tokens, or plain 1-token decodes without speculative decoding.
    if batched_only and prefill_only:
        raise ValueError("batched_only and prefill_only are mutually exclusive")

    out_act, out_states = None, states
    batched_cfg = make_cfg(config.GDNMode.BATCHED)
    run_per_seq = not batched_only
    total_tokens = jnp.minimum(query_start_loc[-1], batch_size)
    norm_pending = output_gate is not None
    # One-token decodes come first, one row each, so they lie in the first
    # num_seqs rows: a larger bucket hands the ring kernel only those.
    ring_rows = padded_batch_size
    if batched_cfg.window_size == 1:
        ring_rows = min(ring_rows, pl.cdiv(num_seqs, num_sublanes) * num_sublanes)
    ring_cfg = dataclasses.replace(batched_cfg, batch_size=ring_rows)
    if (
        not prefill_only
        and is_kda
        and batched_cfg.window_size == 1
        and zero_initialize_out
        and decode.fits_in_vmem(ring_cfg)
        # The ring kernel lays qkv out in whole lane columns.
        and dim % num_lanes == 0
    ):
        # One-token decode streams its states through the ring kernel. In a
        # decode-shaped program (no more tokens than request slots) with the
        # output norm, the same kernel also runs the PER_SEQ pipeline and the
        # norm, so a decode-only step launches one kernel; larger buckets keep
        # the separate PER_SEQ call.
        per_seq = None
        if norm_pending and run_per_seq and padded_batch_size <= num_seqs:
            # One diagonal sub-block per chunk keeps the fused kernel's code
            # small; 16-token programs already run PER_SEQ at this chunk.
            per_seq_cfg = make_cfg(config.GDNMode.PER_SEQ)
            # It reads the ring kernel's [rows, 1, cols] VMEM copies.
            per_seq_cfg = dataclasses.replace(
                per_seq_cfg,
                tile_size=min(per_seq_cfg.tile_size, per_seq_cfg.triangular_block_size),
                rows_dtype=None,
            )
            per_seq = decode.PerSeqPhase(
                kernel=functools.partial(outer_kernel, cfg=per_seq_cfg),
                metadata=make_metadata(per_seq_cfg),
                scratch=per_seq_cfg.get_scratch_shape_dict(),
            )
            run_per_seq = False
        norm = None
        if per_seq is not None:
            norm = decode.OutputNorm(
                gate=jnp.pad(output_gate, ((0, batch_padding_size), (0, 0))),
                weight=norm_weight,
                eps=norm_eps,
            )
            norm_pending = False
        meta = decode.pack_metadata(
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            read_offsets=read_offsets,
            ckpt_indices=ckpt_indices,
            end_seq=distribution[0],
        )
        # PER_SEQ writes the prefill rows into the bucket-size buffer. Under
        # the output norm the ring kernel writes its rows straight into it:
        # the norm zeroes the rows past the step's tokens, every other row is
        # written.
        out_rows = None
        if ring_rows < padded_batch_size and norm_pending:
            out_rows = padded_batch_size
        out_act, out_states = decode.batched_decode(
            meta,
            *(x[:ring_rows] for x in ring_acts),
            states,
            weights,
            cfg=ring_cfg,
            per_seq=per_seq,
            norm=norm,
            out_rows=out_rows,
        )
        if out_act.shape[0] < padded_batch_size:
            # Only the unfused ring returns fewer rows: the fused PER_SEQ and
            # norm need a decode-shaped bucket, where ring_rows is the bucket.
            assert per_seq is None
            out_act = jnp.pad(
                out_act, ((0, padded_batch_size - ring_rows), (0, 0), (0, 0))
            )
    elif not prefill_only:
        out_act, out_states = call_kernel(states, None, config.GDNMode.BATCHED)

    def restore_state_shapes(out_states):
        # TODO(kyuyeunk): Ensure no reshape is needed and convert to assertion.
        if conv_state_shape is not None:
            out_states = (out_states[0].reshape(conv_state_shape), out_states[1])
        if recurrent_state_shape is not None:
            out_states = (out_states[0], out_states[1].reshape(recurrent_state_shape))
        return out_states

    if out_row_parts > 1:
        if row_parts(batch_size, num_seqs, out_row_parts) != out_row_parts:
            raise ValueError(
                f"{batch_size} rows of {num_seqs} sequences do not split into "
                f"{out_row_parts} parts (see row_parts)"
            )
        if not (run_per_seq and norm_pending) or padded_batch_size != batch_size:
            raise ValueError("out_row_parts > 1 needs a PER_SEQ call and the norm")
        if prefill_ckpt_offsets is not None:
            raise NotImplementedError(
                "out_row_parts > 1 does not take prefill checkpoints"
            )
        part_rows = batch_size // out_row_parts
        tile_rows = make_cfg(config.GDNMode.PER_SEQ).chunk_size
        if tile_rows > part_rows:
            # A bound moved to a tile edge would pass the next chunk's end.
            raise ValueError(f"{tile_rows}-row tiles exceed {part_rows}-row chunks")
        bounds = _row_part_bounds(query_start_loc, batch_size, out_row_parts, tile_rows)
        parts = []
        below = None
        for j in range(out_row_parts):
            part_starts = jnp.clip(query_start_loc, bounds[j], bounds[j + 1])
            # The rows each sequence has after this part do not count as its.
            part_seq_lens = seq_lens - (query_start_loc[1:] - part_starts[1:])
            # Each call writes a buffer of its own (the first, the ring's), so
            # no call overwrites rows a norm still has to read.
            part_out, out_states = call_kernel(
                out_states,
                out_act if j == 0 else None,
                config.GDNMode.PER_SEQ,
                query_start_loc=part_starts,
                seq_lens=part_seq_lens,
            )
            part_out = part_out.reshape(batch_size, n_v, d_v)
            parts.append(
                output_norm.gated_output_norm(
                    part_out,
                    output_gate,
                    norm_weight,
                    norm_eps,
                    total_tokens,
                    row_window=(j * part_rows, (j + 1) * part_rows),
                    below=below,
                )
            )
            # This chunk's rows past bounds[j + 1] belong to the next call.
            below = (part_out, bounds[j + 1])
        return restore_state_shapes(out_states), tuple(parts)

    if run_per_seq:
        out_act, out_states = call_kernel(out_states, out_act, config.GDNMode.PER_SEQ)

    out_act = out_act.reshape(padded_batch_size, -1)[:batch_size]
    if norm_pending:
        out_act = output_norm.gated_output_norm(
            out_act.reshape(batch_size, n_v, d_v),
            output_gate,
            norm_weight,
            norm_eps,
            total_tokens,
        ).reshape(batch_size, -1)
    return restore_state_shapes(out_states), out_act
