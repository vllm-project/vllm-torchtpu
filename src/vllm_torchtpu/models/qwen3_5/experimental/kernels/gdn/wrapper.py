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
# Copied from src/vllm_torchtpu/kernels/gdn/v3/wrapper.py at main f65982e8d;
# modified for Qwen3.8-2.4T decode (models/qwen3_5/README.md, "Experimental
# kernel copies").
# Changes from the source:
# - Imports point at this copy.
# - fused_conv1d_gdn raises NotImplementedError for AttentionMode.KDA before
#   any work, and the kernel body calls compute_gdn's recurrent and chunked
#   functions only: the copy has no compute_kda.py, since the Qwen3.5 MoE
#   architectures never run KDA (Kimi's KDA layers run kernels/gdn/v3). The
#   other KDA lines stay, so the rest still diffs line for line against
#   kernels/gdn/v3.
# - fused_conv1d_gdn's verify-window options `window_tile`, `packed_tokens`,
#   `single_launch`, `two_slot_ckpts` and `paired_heads`.
# - `kernel_options` and `two_slot_ckpts_fit`, which the shared GDN layer
#   calls on the module its shared feature `gdn_kernel_module` names
#   (`gdn_attention.gdn_kernel_options`,
#   `VllmGatedDeltaNetAttention._check_two_slot_ckpts_fit`).
# - The envs import and the TPU_ENABLE_GDN_DYNAMIC_TILING read carry the
#   experimental-env-read marker; they read the switch kernels/gdn/v3 reads.
# - Own-line pyrefly ignores where jax's stubs are narrower than the runtime,
#   and one where pyrefly cannot tell that out_act is set before the final
#   reshape (main lists the source's errors in its pyrefly baselines).

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs  # experimental-env-read: kernels/gdn/v3 tiling switch
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen3_5.experimental.kernels.gdn import (
    compute_conv1d,
    compute_gdn,
    config,
    memory_ref,
    metadata,
    tiling,
    vmem_ldst,
    window_tile,
)

logger = init_logger(__name__)


def inner_kernel(
    # Inputs.
    qkv_slot_ref: jax.Ref,  # [seq, chunk, 1, dim_size]
    b_slot_ref: jax.Ref,  # [seq, chunk, 1, num_v_heads]
    a_slot_ref: jax.Ref,  # [seq, chunk, 1, num_v_heads]
    conv_state_in_slot_ref: jax.Ref,  # [seq, 1, prev_kernel_size, 1, dim_size]
    recurrent_in_slot_ref: jax.Ref,  # [seq, 1, num_v_heads, kq_head, v_head]
    # (unified pool, compact: [..., kq_head // packing, v_head // lanes, 1, lanes])
    # Outputs.
    out_slot_ref: jax.Ref,  # [seq, chunk, num_v_heads, v_head]
    conv_state_out_slot_ref: jax.Ref,  # [seq, window, prev_kernel_size, 1, dim]
    recurrent_out_slot_ref: jax.Ref,  # [seq, window, num_v_heads, kq, v]
    # (unified pool, compact: [..., kq // packing, v // lanes, 1, lanes])
    # Scratches.
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    carry_conv_scratch_ref: jax.Ref | None,
    carry_recurrent_scratch_ref: jax.Ref | None,
    window_scratch_refs: tuple[jax.Ref, ...] | None = None,
    *,
    cfg: config.GDNConfig,
    p_id: jax.Array | None = None,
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
        window_scratch_refs: VMEM scratches of window_tile (head states, conv
            inputs, conv weights) when it computes this tile
            (`cfg.per_head_windows`). Only these tiles take packed
            activations (`cfg.packed_tokens`).
        cfg: GDN configuration object.
        p_id: Optional explicit tile index. Communication-fused outer kernels
            pass their global compute-tile index because their surrounding
            pipeline owns the Pallas program id.
    """

    if p_id is None:
        p_id = pl.program_id(0)

    if window_scratch_refs is not None:
        window_tile.run(
            qkv_slot_ref,
            b_slot_ref,
            a_slot_ref,
            conv_state_in_slot_ref,
            recurrent_in_slot_ref,
            out_slot_ref,
            conv_state_out_slot_ref,
            recurrent_out_slot_ref,
            metadata_ref,
            weights_ref,
            *window_scratch_refs,
            cfg=cfg,
            p_id=p_id,
        )
        return
    assert not cfg.packed_tokens, "packed activations reach only window_tile"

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
        recurrent_fn = compute_gdn.recurrent_gdn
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
        chunked_fn = compute_gdn.chunked_gdn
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
    new_recurrent_words = pltpu.bitcast(
        new_recurrent_state.astype(cfg.dtypes.recurrent_state), jnp.uint32
    )
    if cfg.is_shared:
        # One row per (seq, window, head, packed k row); free since
        # (d_k // packing) % num_sublanes == 0.
        vmem_ldst.store_compact_rows(
            recurrent_out_slot_ref,
            new_recurrent_words.reshape(-1, cfg.v_head_dim),
        )
    else:
        recurrent_out_slot_ref[...] = new_recurrent_words

    if carry_recurrent_scratch_ref is not None:
        carry_recurrent_scratch_ref[...] = new_recurrent_state[:, -1]


def _packed_body(tokens_slot_ref: jax.Ref, *refs, cfg: config.GDNConfig):
    """inner_kernel of a tile whose qkv, b and a rows arrive as one packed
    tile (`cfg.packed_tokens`)."""
    # Packed tiles carry b and a in the qkv rows; window_tile takes None.
    # pyrefly: ignore[bad-argument-type]
    inner_kernel(tokens_slot_ref, None, None, *refs, cfg=cfg)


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
    window_scratch_refs: tuple[jax.Array, ...] | None = None,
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
    body = functools.partial(inner_kernel, cfg=cfg)
    scratches = (
        metadata_ref,
        weights_ref,
        carry_conv_scratch_ref,
        carry_recurrent_scratch_ref,
        window_scratch_refs,
    )
    if cfg.packed_tokens:
        # b and a ride in the packed qkv tile.
        act_allocs, act_refs = (qkv_alloc,), (qkv_ref,)
        body = functools.partial(_packed_body, cfg=cfg)
    else:
        assert b_alloc is not None and a_alloc is not None
        act_allocs = (qkv_alloc, b_alloc, a_alloc)
        act_refs = (qkv_ref, b_ref, a_ref)
    state_allocs = (conv_in_alloc, recurrent_in_alloc)
    out_allocs = (out_alloc, conv_out_alloc, recurrent_out_alloc)
    state_out_args = (conv_state_out_ref, recurrent_state_out_ref)

    pipeline_func = pltpu.emit_pipeline(
        body=body,
        grid=(num_tiles,),
        in_specs=(
            *(alloc.spec for alloc in act_allocs),
            *(alloc.spec for alloc in state_allocs),
        ),
        out_specs=tuple(alloc.spec for alloc in out_allocs),
    )

    @pl.with_scoped(
        allocations=(
            *act_allocs,
            *state_allocs,
            *out_allocs,
        ),
    )
    def _run(allocations):
        pipeline_func(
            *act_refs,
            conv_state_ref,
            recurrent_state_ref,
            out_ref,
            *state_out_args,
            scratches=scratches,
            allocations=allocations,
        )

    _run()


# Token rows (the padded count the program is compiled for) up to which
# `single_launch` applies: decode and verify programs, which it saves their
# empty per-sequence launch. Prefill programs keep two calls: there the
# single launch next to a SparseCore-offloaded all-gather (one above the
# offload size threshold, which decode programs do not carry) has halted
# the step, while two calls ran clean.
_SINGLE_LAUNCH_MAX_ROWS = 256

# One segment's qkv, b and a operands.
_ActRefs = tuple[jax.Array, jax.Array, jax.Array]


def _both_segments_kernel(
    metadata_refs: tuple[memory_ref.MetadataRef, memory_ref.MetadataRef],
    act_refs: tuple[_ActRefs, _ActRefs],
    states_ref: jax.Array | tuple[jax.Array, jax.Array],
    in_act_ref: jax.Array | None,
    weights_ref: memory_ref.WeightRefs,
    out_ref: jax.Array,
    states_out_ref: jax.Array | tuple[jax.Array, jax.Array],
    *,
    cfgs: tuple[config.GDNConfig, config.GDNConfig],
):
    """outer_kernel of the batched segment, then of the per-sequence one, each
    on its own (qkv, b, a) activations, on the same output and states."""
    for metadata_ref, acts, cfg in zip(metadata_refs, act_refs, cfgs, strict=True):

        def segment(metadata_ref=metadata_ref, acts=acts, cfg=cfg, **scratch_refs):
            qkv_ref, b_ref, a_ref = acts
            outer_kernel(
                metadata_ref,
                qkv_ref,
                b_ref,
                a_ref,
                states_ref,
                # outer_kernel does not read this operand (`_`).
                # pyrefly: ignore[bad-argument-type]
                in_act_ref,
                weights_ref,
                out_ref,
                states_out_ref,
                **scratch_refs,
                cfg=cfg,
            )

        pl.run_scoped(segment, **cfg.get_scratch_shape_dict())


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
    "window_tile",
    "packed_tokens",
    "single_launch",
    "two_slot_ckpts",
    "paired_heads",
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
    ckpt_indices: jax.Array | None = None,  # [num_seqs, num_spec_tokens + 1 or 4]
    prefill_ckpt_offsets: jax.Array | None = None,  # [num_seqs]
    prefill_ckpt_indices: jax.Array | None = None,  # [num_seqs]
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
    # TODO: Calculate tile size based on input dimensions.
    decode_tile_size: int = 4,
    mixed_tile_size: int = 64,
    window_tile: bool = False,
    packed_tokens: bool = False,
    single_launch: bool = False,
    two_slot_ckpts: bool = False,
    paired_heads: bool = False,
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
            `num_spec_tokens > 0`. With `two_slot_ckpts` it holds read codes
            instead.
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
        decode_tile_size: Tile size along sequence dimension for decode sequences.
            Ignored when TPU_ENABLE_GDN_DYNAMIC_TILING is set.
        mixed_tile_size: Tile size along token/chunk dimension for prefill/mixed
            sequences. Ignored when TPU_ENABLE_GDN_DYNAMIC_TILING is set.
        window_tile: Compute the verify windows with window_tile, one window
            position and one value head at a time, where the geometry fits
            (`GDNConfig.per_head_windows`); outputs and state bytes are those
            of inner_kernel.
        packed_tokens: Hand qkv, b and a to the batched segment as one [tokens,
            dim / 128 + 2, 128] array (`GDNConfig.packed_tokens`) where
            window_tile computes its verify windows, instead of one [tokens,
            1, width] array each; the per-sequence segment keeps those.
        single_launch: Run the batched and the per-sequence segments in one
            kernel instead of two, so a decode or verify step does not launch
            an empty per-sequence kernel. Programs of more than
            `_SINGLE_LAUNCH_MAX_ROWS` (256) token rows keep two launches.
        two_slot_ckpts: Speculative decoding on the unified pool with two
            state blocks per sequence instead of one per window position;
            `ckpt_indices` is [num_seqs, 4]: the two blocks, then the block a
            mamba block boundary inside the window completes and the window
            position whose state it needs (memory_ref.two_slot_boundary).
            `read_offsets` packs the start block and the number of tokens to
            recompute (`GDNConfig.two_slot_ckpts`). window_tile computes these
            verify windows whatever `window_tile` says.
        paired_heads: Where window_tile computes the verify windows, multiply
            [k; q] with two value heads of one key head per MXU dot, and
            select no whole states in its window loop
            (`GDNConfig.paired_heads`).

    Returns:
        new_states: The updated state cache, aliased in place, with the same
            structure as `states`.
        out: Fused output tensor.
    """
    if attention_mode == config.AttentionMode.KDA:
        raise NotImplementedError(
            "The Qwen3.8-2.4T GDN kernel copy runs GDN only; KDA layers run "
            "kernels/gdn/v3."
        )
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
    if two_slot_ckpts:
        assert is_shared and num_spec_tokens > 0 and ckpt_indices is not None, (
            "two-slot checkpoints need the unified pool, drafts and ckpt_indices"
        )
    if ckpt_indices is not None:
        # One source block per checkpoint (vLLM's ssm_state_indices scheme):
        # checkpoint t of sequence s lives at block ckpt_indices[s, t], so
        # the pool block only ever has to hold a single state. Two-slot rows
        # are the pair, then a block boundary's block and window position
        # (memory_ref.MetadataRef.s_idx_to_ckpt_indices).
        num_ckpts = 4 if two_slot_ckpts else num_spec_tokens + 1
        assert ckpt_indices.shape == (num_seqs, num_ckpts)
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
    # The unified pool addresses its state regions in lane-row granules and
    # always uses a compact recurrent VMEM window
    # (see `memory_ref.create_allocs`) of uint32 words, whose rows are
    # only reshaped for free when d_k // packing is a sublane multiple.
    if is_shared and (d_v < num_lanes or d_v % num_lanes != 0):
        raise NotImplementedError(
            "The unified KV pool requires d_v to be a positive multiple of "
            f"{num_lanes}; got d_v={d_v}."
        )
    recurrent_packing = 4 // jnp.dtype(recurrent_dtype).itemsize
    if is_shared and d_k % (recurrent_packing * num_sublanes) != 0:
        raise NotImplementedError(
            "Unified-pool recurrent states require d_k divisible by "
            f"{recurrent_packing * num_sublanes} for a {jnp.dtype(recurrent_dtype)} "
            f"state; got d_k={d_k}."
        )
    if is_shared and d_v > num_lanes and num_spec_tokens > 0:
        raise NotImplementedError(
            "Speculative decoding with value heads wider than "
            f"{num_lanes} on the unified pool has no TPU test yet; got "
            f"d_v={d_v}, num_spec_tokens={num_spec_tokens}."
        )
    # A bf16 recurrent state is packed (d_k // 2, 2, d_v) before the uint32
    # bitcast. The pool's compact window is dtype-agnostic, but the dense
    # full-row granule for d_v > num_lanes is only supported for fp32 states.
    if not is_shared and jnp.dtype(recurrent_dtype) == jnp.bfloat16 and d_v > num_lanes:
        raise NotImplementedError(
            f"A dense bf16 recurrent state requires d_v <= {num_lanes}; got d_v={d_v}."
        )
    packing = 4 // act_in_dtype.itemsize
    padded_batch_size = pl.cdiv(batch_size, packing) * packing
    decode_tile_size = min(decode_tile_size, batch_size)
    aligned_num_v_heads = pl.cdiv(n_v, num_lanes) * num_lanes
    window_size = num_spec_tokens + 1
    decode_vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(window_size)

    if envs.TPU_ENABLE_GDN_DYNAMIC_TILING:  # noqa: E501  # experimental-env-read: kernels/gdn/v3 tiling switch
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
            # Two-slot verify windows run window_tile (`make_cfg`).
            window_tile=window_tile or two_slot_ckpts,
            two_slot_ckpts=two_slot_ckpts,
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

    # Step 3: Weights pre-processing.
    # TODO: To eliminate runtime cost, move this logic into model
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

    def make_cfg(mode: config.GDNMode, packed: bool = False) -> config.GDNConfig:
        if mode == config.GDNMode.PER_SEQ:
            tile_size = mixed_tile_size
            # Prefill / mixed sequences keep a single state checkpoint.
            window_size = 1
        else:
            tile_size = decode_tile_size
            window_size = num_spec_tokens + 1

        cfg = config.GDNConfig(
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
            # Only window_tile recomputes a two-slot window's pending tokens.
            window_tile=window_tile or two_slot_ckpts,
            packed_tokens=packed,
            two_slot_ckpts=two_slot_ckpts,
            paired_heads=paired_heads,
        )
        if window_tile and window_size > 1 and not cfg.per_head_windows:
            logger.info_once(
                "window_tile is on, but %s verify windows of n_kq=%d n_v=%d "
                "d_k=%d d_v=%d run inner_kernel: window_tile takes GDN heads of "
                "%d lanes whose qkv rows fill whole vector registers.",
                attention_mode.value.upper(),
                n_kq,
                n_v,
                d_k,
                d_v,
                num_lanes,
            )
        return cfg

    if two_slot_ckpts:
        # Admission refuses other geometries (`config.two_slot_ckpts_fit`),
        # and the pool keeps room for the window's tokens past the conv state
        # (gdn_pool_layout.pooled_gdn_two_slot_conv_bytes).
        two_slot_cfg = make_cfg(config.GDNMode.BATCHED)
        assert two_slot_cfg.per_head_windows and aligned_num_v_heads == num_lanes, (
            "two-slot checkpoints need window_tile support for this geometry"
        )
        assert not isinstance(states, tuple)
        block_rows = math.prod(states.shape[1:]) * states.dtype.itemsize
        block_rows //= 4 * num_lanes
        needed_rows = two_slot_cfg.conv_hbm_offset + two_slot_cfg.two_slot_conv_rows
        if needed_rows > block_rows:
            raise ValueError(
                "Two-slot checkpoints keep each verify window's tokens after the "
                f"conv state: {needed_rows} lane rows per state block, the pool "
                f"block has {block_rows}."
            )

    # Packed activations only where window_tile computes the verify windows.
    packed = (
        packed_tokens
        and aligned_num_v_heads == num_lanes
        and make_cfg(config.GDNMode.BATCHED).per_head_windows
    )
    if packed_tokens and window_size > 1 and not packed:
        if not window_tile:
            window_tile_state = "off"
        elif make_cfg(config.GDNMode.BATCHED).per_head_windows:
            window_tile_state = "on"
        else:
            window_tile_state = "ineligible"
        logger.info_once(
            "packed_tokens is on, but %s verify windows of n_v=%d keep "
            "per-token tiles (window_tile %s): packing takes window_tile's "
            "verify tiles of at most num_lanes=%d value heads, whose b and a "
            "rows fill one lane row each.",
            attention_mode.value.upper(),
            n_v,
            window_tile_state,
            num_lanes,
        )
    # Value heads pair only in window_tile's verify tiles, where
    # `GDNConfig.pair_v_heads` allows it.
    if paired_heads and window_size > 1:
        paired_cfg = make_cfg(config.GDNMode.BATCHED)
        if not (paired_cfg.per_head_windows and paired_cfg.pair_v_heads):
            if paired_cfg.per_head_windows:
                window_tile_state = "on"
            elif window_tile or two_slot_ckpts:
                window_tile_state = "ineligible"
            else:
                window_tile_state = "off"
            logger.info_once(
                "paired_heads is on, but %s verify windows of n_kq=%d n_v=%d "
                "d_v=%d keep one value head per dot (window_tile %s, "
                "mxu_column_size=%d): pairing takes window_tile's verify tiles "
                "with an even number of value heads per key head, two of which "
                "fit one MXU weight's columns.",
                attention_mode.value.upper(),
                n_kq,
                n_v,
                d_v,
                window_tile_state,
                mxu_column_size,
            )
    # Each segment's (qkv, b, a) operands: [tokens, 1, width] arrays, or for
    # packed batched tiles the packed array in all three places.
    acts: _ActRefs = (
        qkv.reshape(padded_batch_size, 1, -1),
        b.reshape(padded_batch_size, 1, -1),
        a.reshape(padded_batch_size, 1, -1),
    )
    batched_acts = acts
    if packed:
        tokens = jnp.concat([qkv, b, a], axis=1).reshape(
            padded_batch_size, -1, num_lanes
        )
        batched_acts = (tokens, tokens, tokens)

    def segment_acts(mode: config.GDNMode) -> _ActRefs:
        return acts if mode == config.GDNMode.PER_SEQ else batched_acts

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
        # The batched and per-sequence segments in one kernel, one after the
        # other, each with the configuration, metadata and scratch of its own
        # call; the per-sequence segment writes into the batched segment's
        # output as its own call does through the aliased `in_act`.
        cfgs = (
            make_cfg(config.GDNMode.BATCHED, packed),
            make_cfg(config.GDNMode.PER_SEQ),
        )
        metas = tuple(make_metadata(cfg) for cfg in cfgs)
        act_pair = tuple(segment_acts(cfg.mode) for cfg in cfgs)
        state_spec = jax.tree.map(lambda _: hbm_spec, in_states)
        state_pos = sum(len(meta) for meta in metas) + 6
        num_states = len(jax.tree.leaves(in_states))
        aliases = {state_pos + i: 1 + i for i in range(num_states)}
        out_shape = cfgs[0].get_out_shape()
        in_act, in_out_spec = None, None
        if zero_initialize_out:
            in_act = out_shape = jnp.zeros_like(out_shape)
            in_out_spec = hbm_spec
            aliases[state_pos + num_states] = 0
        return pl.pallas_call(
            functools.partial(_both_segments_kernel, cfgs=cfgs),
            out_shape=(out_shape, in_states),
            in_specs=(
                jax.tree.map(lambda _: smem_spec, metas),
                jax.tree.map(lambda _: hbm_spec, act_pair),
                state_spec,
                in_out_spec,
                weights_spec,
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
            # jax types metadata values as str; pallas_call serializes the
            # config's int and float values to JSON as well.
            # pyrefly: ignore[bad-argument-type]
            metadata=cfgs[0].get_metadata(),
        )(metas, act_pair, in_states, in_act, weights)

    def call_kernel(
        in_states: jax.Array | tuple[jax.Array, jax.Array],
        in_act: jax.Array | None,
        mode: config.GDNMode,
    ) -> tuple[jax.Array, jax.Array | tuple[jax.Array, jax.Array]]:
        cfg = make_cfg(mode, packed and mode == config.GDNMode.BATCHED)
        qkv, b, a = segment_acts(mode)

        # Step 6: Metadata preprocessing. Will be executed multiple times per-layer
        # but will be CSEed by compiler.
        metadata_obj = make_metadata(cfg)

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
        if in_act is None and zero_initialize_out:
            in_act = jnp.zeros_like(out_shape)
        if in_act is not None:
            out_shape = in_act
            in_out_spec = hbm_spec
            input_output_aliases[act_pos] = 0

        vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(cfg.window_size)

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
            # jax types metadata values as str; pallas_call serializes the
            # config's int and float values to JSON as well.
            # pyrefly: ignore[bad-argument-type]
            metadata=cfg.get_metadata(),
        )(
            metadata_obj,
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
    if (
        single_launch
        and not (prefill_only or batched_only)
        and batch_size <= _SINGLE_LAUNCH_MAX_ROWS
    ):
        out_act, out_states = call_both(states)
    else:
        if not prefill_only:
            out_act, out_states = call_kernel(states, None, config.GDNMode.BATCHED)
        if not batched_only:
            out_act, out_states = call_kernel(
                out_states, out_act, config.GDNMode.PER_SEQ
            )

    # One of the calls above always runs (batched_only and prefill_only are
    # exclusive), which pyrefly cannot tell.
    # pyrefly: ignore[missing-attribute]
    out_act = out_act.reshape(padded_batch_size, -1)[:batch_size]
    # TODO: Ensure no reshape is needed and convert to assertion.
    if conv_state_shape is not None:
        out_states = (out_states[0].reshape(conv_state_shape), out_states[1])
    if recurrent_state_shape is not None:
        out_states = (out_states[0], out_states[1].reshape(recurrent_state_shape))
    return out_states, out_act


# The shared GDN layer runs two-slot checkpoints only on a kernel module that
# defines this (`VllmGatedDeltaNetAttention._check_two_slot_ckpts_fit`).
two_slot_ckpts_fit = config.two_slot_ckpts_fit


def kernel_options(
    vllm_config: Any, *, pooled: bool, num_spec_tokens: int
) -> dict[str, bool]:
    """The keywords of `fused_conv1d_gdn` that the shared GDN layer's ops bake
    in when they are built (`gdn_attention.gdn_kernel_options`): the decode
    paths of `vllm_config`, the config the layer is built under
    (decode_switches), and on the pooled op two-slot checkpoints
    (`gdn_pool_layout.gdn_two_slot_ckpts`). The dense op takes window_tile
    only."""
    from vllm_torchtpu.gdn_pool_layout import gdn_two_slot_ckpts
    from vllm_torchtpu.models.qwen3_5.experimental import decode_switches

    switches = decode_switches.get(vllm_config)
    options = {"window_tile": switches.path("gdn_window_tile")}
    if pooled:
        options.update(
            packed_tokens=switches.path("gdn_packed"),
            single_launch=switches.path("gdn_single_launch"),
            paired_heads=switches.path("gdn_paired_heads"),
            # Two state blocks per request instead of one per window position;
            # see the GDN layer's get_kv_cache_spec and GDNConfig.two_slot_ckpts.
            two_slot_ckpts=gdn_two_slot_ckpts(num_spec_tokens),
        )
    return options
