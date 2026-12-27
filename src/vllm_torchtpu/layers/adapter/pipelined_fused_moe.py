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
"""Pipelined Fused MoE wrapper with collective communication chunking.

This module provides `pipelined_fused_moe_gmm`, which acts as a wrapper around
`fused_moe_gmm` (or a custom MoE kernel) to manage and overlap DP, PCP, or EP
collective communications (AllGather and ReduceScatter) with MoE computation.
"""

import contextlib
import math
from collections.abc import Sequence
from typing import cast

import jax
import torch
from jax import numpy as jnp
from vllm.distributed.parallel_state import get_tp_group

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed.collectives import (
    all_gather_packed,
    quantized_all_gather,
)
from vllm_torchtpu.distributed.hier_reduce_scatter import (
    moe_combine_reduce_scatter,
    splits_moe_combine,
)
from vllm_torchtpu.distributed.moe_device_order import device_order_view
from vllm_torchtpu.distributed.pcp import get_pcp_group
from vllm_torchtpu.distributed.tpu_communicator import moe_collective_group
from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    FP8_LHS_BLOCK_WORDS,
    FP8_LHS_PACKING,
    takes_prequantized_lhs,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_v2 import gathers_extra
from vllm_torchtpu.layers.adapter.fused_moe import (
    fused_moe_gmm,
    prebuild_fused_moe_kernel,
    quantize_rows_for_moe,
)
from vllm_torchtpu.layers.core.fused_moe_gmm import resolve_onehot_permute_threshold
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


# A module global rather than a ContextVar: Dynamo guards on the global's
# value and cannot trace ContextVar.get.
_fixed_chunk_buckets: tuple[int, ...] | None = None


@contextlib.contextmanager
def fixed_moe_collection_chunks(buckets: Sequence[int]):
    """Runs every MoE collection under this context in a fixed chunk count.

    The chunk count is otherwise a function of the token count, and a graph
    traced once over symbolic token counts keeps the branch it was traced
    with. The MTP draft is traced that way, so its collection runs the count
    ``fixed_chunk_count`` derives from the token ``buckets`` the draft is
    padded to: the configured chunk size still bounds the gather at the
    largest bucket.
    """
    global _fixed_chunk_buckets
    previous = _fixed_chunk_buckets
    _fixed_chunk_buckets = tuple(int(bucket) for bucket in buckets)
    try:
        yield
    finally:
        _fixed_chunk_buckets = previous


def fixed_chunk_count(
    buckets: Sequence[int],
    parallel_size: int,
    chunk_size: int,
    min_chunk_rows: int = 1,
) -> int:
    """Chunk count that keeps every gather at or under ``chunk_size``.

    Every bucket must split into equal chunks of at least ``min_chunk_rows``
    rows, so the count is the smallest such common divisor of the buckets
    that is at least what the largest bucket needs. When none is that large,
    the greatest one is used and the largest bucket's gather exceeds
    ``chunk_size``.
    """
    if chunk_size <= 0 or parallel_size <= 1 or not buckets:
        return 1
    needed = -(-max(buckets) * parallel_size // chunk_size)
    common = math.gcd(*buckets)
    # The smallest bucket sets the row floor, not the common divisor: buckets
    # [16, 24] share only 8, yet 8 chunks still leave 2 and 3 rows.
    most = min(common, min(buckets) // min_chunk_rows)
    counts = [c for c in range(1, most + 1) if common % c == 0]
    if not counts:
        return 1
    return next((c for c in counts if c >= needed), counts[-1])


def collection_chunks(
    seq_len: int, parallel_size: int, *, is_sequence_parallel: bool = False
) -> tuple[int, int]:
    """Chunk count and local chunk size for this rank's ``seq_len`` tokens."""
    if _fixed_chunk_buckets is not None and parallel_size > 1:
        buckets: Sequence[int] = _fixed_chunk_buckets
        min_chunk_rows = 1
        if is_sequence_parallel:
            # `_fixed_chunk_buckets` holds unsharded per-DP-rank step buckets B;
            # under sequence-parallel MoE each TP rank owns B // tp_size rows.
            tp_group = get_tp_group()
            tp_size = int(tp_group.world_size) if tp_group is not None else 1
            # `_configure_sequence_parallel_moe` keeps only the compile sizes
            # that split evenly across TP.
            assert all(b % tp_size == 0 for b in buckets), (buckets, tp_size)
            buckets = [b // tp_size for b in buckets]
            # The smallest shard is a couple of rows. A one-row chunk makes
            # the trace specialize the gather's reshape to that bucket, and
            # the draft has one trace for every bucket.
            min_chunk_rows = 2
        num_chunks = fixed_chunk_count(
            buckets,
            parallel_size,
            envs.TPU_MOE_COLLECTION_CHUNK_SIZE,
            min_chunk_rows,
        )
        return num_chunks, seq_len // num_chunks
    return calculate_moe_chunks(
        seq_len, parallel_size, envs.TPU_MOE_COLLECTION_CHUNK_SIZE
    )


def enable_pipelined_collective_and_compute() -> bool:
    """Check whether collective communication and compute pipelining is enabled.

    Returns:
        bool: True if `envs.TPU_MOE_COLLECTION_CHUNK_SIZE > 0`, False otherwise.

    """
    return envs.TPU_MOE_COLLECTION_CHUNK_SIZE > 0


# Alias for alternative naming convention
enable_pipeline_collective_and_compute = enable_pipelined_collective_and_compute


def calculate_moe_chunks(
    seq_len: int, parallel_size: int, chunk_size: int
) -> tuple[int, int]:
    """Calculate the number of chunks and local chunk size for MoE chunk pipelining.

    Uses ceiling division so `chunk_size` acts as a maximum global chunk threshold:
        num_chunks = ceil((seq_len * parallel_size) / chunk_size)
        chunk_size_local = seq_len // num_chunks

    Args:
        seq_len: Number of local tokens on this rank (S).
        parallel_size: World size of the active DP, PCP, or EP collective group.
        chunk_size: Maximum post-gather chunk size threshold in tokens (C).

    Returns:
        tuple[int, int]: (num_chunks N_chunk, chunk_size_local S_chunk).

    Raises:
        ValueError: If local sequence length is not divisible by chunk count.
    """
    if chunk_size <= 0 or parallel_size <= 1 or seq_len <= 0:
        return 1, seq_len

    total_tokens = seq_len * parallel_size
    num_chunks = (total_tokens + chunk_size - 1) // chunk_size
    if seq_len % num_chunks != 0:
        raise ValueError(
            f"Local sequence length ({seq_len}) is not divisible by chunk count "
            f"({num_chunks})."
        )

    chunk_size_local = seq_len // num_chunks
    return num_chunks, chunk_size_local


@torch.compiler.assume_constant_result
def _onehot_permute_threshold() -> int:
    return resolve_onehot_permute_threshold()


def combine_parts(
    seq_len: int,
    collective_group,
    *,
    topk: int,
    hidden_size: int,
    act_dtype: torch.dtype,
    max_parts: int,
) -> int:
    """How many parts of every rank's ``seq_len`` tokens the EP combine and its
    reduce-scatter run in (``TPU_MOE_COMBINE_PARTS``), 1 for one call each.

    The SparseCore combine of one part then runs while the TensorCore
    reduce-scatter of the part before it does. Parts need the SparseCore
    combine and the hierrs_tc reduce-scatter (a TensorCore kernel, so a
    SparseCore op can overlap it) for each part, reducing each row as the
    whole call would. ``max_parts`` is what the caller prebuilt ops for.
    """
    parts = min(envs.TPU_MOE_COMBINE_PARTS, max_parts)
    if parts <= 1 or collective_group is None or not envs.USE_MOE_SPARSE_CORE:
        return 1
    ranks = int(collective_group.world_size)
    if (
        ranks <= 1
        or seq_len % parts
        or seq_len // parts < max(envs.TPU_MOE_COMBINE_PART_MIN_TOKENS, 1)
        or seq_len * ranks * topk <= _onehot_permute_threshold()
        # Experts take the dense path there, whose output is not split.
        or seq_len * ranks <= envs.TPU_MOE_DENSE_EXPERT_THRESHOLD
        or not splits_moe_combine(
            collective_group, seq_len * ranks, parts, hidden_size, act_dtype
        )
    ):
        return 1
    return parts


def prebuild_combine_parts_kernels(
    *, is_sequence_parallel: bool = False, **op_kwargs
) -> None:
    """Prebuilds the fused MoE ops ``pipelined_fused_moe_gmm`` calls with
    combine parts (``combine_parts``), beside ``prebuild_fused_moe_kernel``'s
    own: one per collective group size, which these ops are built for."""
    parts = envs.TPU_MOE_COMBINE_PARTS
    if (
        parts <= 1
        or envs.TPU_MOE_EP_HIER_RS == "off"
        or not envs.USE_MOE_SPARSE_CORE
        or not op_kwargs.get("use_ep")
    ):
        return
    collective_group, _ = _get_moe_collective_group(is_sequence_parallel)
    if collective_group is None or int(collective_group.world_size) <= 1:
        return
    prebuild_fused_moe_kernel(
        **op_kwargs,
        combine_parts=parts,
        combine_groups=int(collective_group.world_size),
    )


def _get_moe_collective_group(is_sequence_parallel: bool = False):
    """Select the collective group whose expert shards the kernel combines."""
    pcp_group = get_pcp_group()
    pcp_size = int(pcp_group.world_size) if pcp_group is not None else 1
    if pcp_size > 1:
        dp_group = moe_collective_group(is_sequence_parallel=False)
        if dp_group is not None:
            raise NotImplementedError(
                "MoE collective chunking does not yet support simultaneous "
                f"PCP ({pcp_size}) and DP ({int(dp_group.world_size)})."
            )
        # Sequence-parallel MoE with PCP is rejected at startup
        # (`_configure_sequence_parallel_moe`).
        return pcp_group, "PCP"
    # The naive dispatch and combine (TpuDeviceCommunicator) use the same rule.
    group = moe_collective_group(is_sequence_parallel)
    return group, "EP" if is_sequence_parallel else "DP"


@torch.compiler.assume_constant_result
def _gmm_takes_fp8_rows(w1_shape: tuple[int, ...], scale_blocks: int) -> bool:
    """`takes_prequantized_lhs` for fp8 weights of this shape whose K axis has
    `scale_blocks` scale blocks (0: no scale)."""
    rhs = jax.ShapeDtypeStruct(w1_shape, jnp.float8_e4m3fn)
    rhs_scale = None
    if scale_blocks:
        rhs_scale = jax.ShapeDtypeStruct((w1_shape[0], scale_blocks), jnp.float32)
    return takes_prequantized_lhs(rhs, rhs_scale)


@torch.compiler.assume_constant_result
def _sc_gathers_fp8_rows(hidden_size: int) -> bool:
    """Whether the SparseCore permute moves packed rows of `hidden_size` values
    and their scales in one gather (`ragged_gather_v2`'s `extra`)."""
    return gathers_extra(hidden_size // FP8_LHS_PACKING, jnp.int32)


def gathers_fp8_rows(w1: torch.Tensor, w1_scale: torch.Tensor | None) -> bool:
    """Whether TPU_MOE_FP8_ALL_GATHER hands this layer's gathered rows to the
    MoE kernel still quantized (`fused_moe_gmm`'s `lhs_scale`) rather than
    dequantized: FP8 weights gmm_v2 pairs with an fp8 lhs, over a hidden size
    that packs (`pack_fp8_lhs`) and that the SparseCore permute moves with the
    rows' scales."""
    return (
        envs.TPU_MOE_FP8_ALL_GATHER
        and w1.dtype == torch.float8_e4m3fn
        and w1.shape[1] % (FP8_LHS_PACKING * FP8_LHS_BLOCK_WORDS) == 0
        and _gmm_takes_fp8_rows(
            tuple(w1.shape), 0 if w1_scale is None else int(w1_scale.shape[1])
        )
        and (not envs.USE_MOE_SPARSE_CORE or _sc_gathers_fp8_rows(int(w1.shape[1])))
    )


@torch.compiler.assume_constant_result
def _log_active_chunk_pipeline(collective_kind: str, parallel_size: int) -> None:
    """Emit trace-time evidence without passing symbolic values to logging."""
    logger.info_once(
        "MoE multi-chunk pipeline branch active: group=%s, world_size=%d, threshold=%d",
        collective_kind,
        parallel_size,
        envs.TPU_MOE_COLLECTION_CHUNK_SIZE,
    )


@torch.compiler.assume_constant_result
def _log_fp4_keeps_bf16_gather(collective_kind: str, parallel_size: int) -> None:
    """Trace-time note that TPU_MOE_FP8_ALL_GATHER is skipped for this layer."""
    logger.info_once(
        "TPU_MOE_FP8_ALL_GATHER=1 is skipped for native fp4 MoE weights (W4A16 "
        "keeps bf16 activations): the %s all-gather over %d ranks stays bf16.",
        collective_kind,
        parallel_size,
    )


def pipelined_fused_moe_gmm(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_start: torch.Tensor | None,
    topk: int,
    activation: str,
    rhs_quant_dtype=None,
    skip_padded_tokens: bool | None = None,
    topk_weights_float32: bool = False,
    row_info: torch.Tensor | None = None,
    return_rows: bool = False,
    is_sequence_parallel: bool = False,
    max_combine_parts: int = 1,
) -> torch.Tensor:
    """Wrapper around fused_moe_gmm to pipeline DP/PCP/EP collectives and compute.

    This function wraps `fused_moe_gmm` by taking control of the active DP, PCP,
    or EP collective communications (AllGather of activations/routing tensors
    and ReduceScatter of outputs) and staging them in chunks to overlap network
    communication with TPU matrix multiplication compute.

    When `enable_pipelined_collective_and_compute()` is True and the collective
    world size is greater than one, the sequence is partitioned into balanced
    chunks and executed via a 3-stage pipelined schedule:
      ag0_start -> ag1_start || moe0(ag0_done) -> rs0_start || moe1(ag1_done)
        -> rs1_start || rs0_done -> rs1_done -> concat

    Args:
        hidden_states: Local input activations [S, H].
        w1: First expert projection weights [E, 2*I, H] or [E, H, 2*I]
            (concatenated gate W1 and up W3 projections with intermediate dimension
            2*I for gated activations like SwiGLU when activation="silu").
        w2: Second expert projection weights [E, H, I] or [E, I, H]
            (down projection W2 from intermediate dimension I back to
            hidden dimension H).
        w1_scale: Optional first projection scale tensor.
        w2_scale: Optional second projection scale tensor.
        w1_bias: Optional first projection bias tensor.
        w2_bias: Optional second projection bias tensor.
        topk_weights: Routing top-k weights [S, topk].
        topk_ids: Routing top-k expert IDs [S, topk].
        experts_start: Optional 0-d tensor of starting expert ID for this shard.
        topk: Number of experts selected per token.
        activation: Gated activation function string (e.g., "silu" for SwiGLU).
        rhs_quant_dtype: Optional RHS quantization data type.
        skip_padded_tokens: Optional flag to skip padded tokens.
        row_info: Optional 1-D bool local padding mask (``True`` = padded) of
            length ``hidden_states.shape[0]``. When provided, gathered once
            across the collective group (encoded as ``int8``) and sliced per
            chunk for ``fused_moe_gmm``.
        return_rows: Not supported here: the rows of each expert are reduced
            after this wrapper's reduce-scatter would already have run.
        is_sequence_parallel: Whether the enclosing MoE layer is token-sharded
            (sequence parallel), in which case collectives run over the EP group.
        max_combine_parts: Most combine parts (``combine_parts``) a
            single-chunk call may run in; a caller passing more than 1 must
            have prebuilt those ops (``prebuild_combine_parts_kernels``).

    Returns:
        torch.Tensor: Reduced local output activations [S, H].
    """
    if return_rows:
        raise NotImplementedError(
            "pipelined_fused_moe_gmm reduce-scatters weighted sums; expert rows "
            "(return_rows=True) need the caller's own collectives"
        )
    if row_info is not None:
        if is_sequence_parallel:
            raise NotImplementedError(
                "pipelined_fused_moe_gmm does not support row_info with "
                "is_sequence_parallel=True."
            )
        if row_info.ndim != 1 or row_info.shape[0] != hidden_states.shape[0]:
            raise ValueError(
                "pipelined_fused_moe_gmm expects a 1-D local row_info mask "
                f"of length {hidden_states.shape[0]}, got shape "
                f"{tuple(row_info.shape)}."
            )
    collective_group, collective_kind = _get_moe_collective_group(
        is_sequence_parallel=is_sequence_parallel
    )
    # Every collective below, gathers and reduce-scatters alike, takes the
    # same block order, which the expert computation does not depend on.
    collective_group = device_order_view(collective_group)

    seq_len = hidden_states.shape[0]
    parallel_size = (
        int(collective_group.world_size) if collective_group is not None else 1
    )
    num_chunks, chunk_size_local = collection_chunks(
        seq_len, parallel_size, is_sequence_parallel=is_sequence_parallel
    )

    # There is no gather to make cheaper on a single rank, so quantizing there
    # would only round the activations for nothing. Native fp4 weights run
    # W4A16: gmm_wrapper keeps their activations in bf16, because FP8
    # activations lose accuracy there, so their gather stays bf16 too.
    fp8_ag_requested = parallel_size > 1 and envs.TPU_MOE_FP8_ALL_GATHER
    skip_fp8_ag_for_fp4 = fp8_ag_requested and w1.dtype == torch.float4_e2m1fn_x2
    quantize_ag = fp8_ag_requested and not skip_fp8_ag_for_fp4
    if skip_fp8_ag_for_fp4:
        _log_fp4_keeps_bf16_gather(collective_kind, parallel_size)
    # The rows reach the kernel in fp8 with their scales (one per row) instead
    # of being dequantized after the gather.
    gather_fp8_rows = (
        quantize_ag
        and gathers_fp8_rows(w1, w1_scale)
        and hidden_states.shape[-1] == w1.shape[1]
    )
    act_dtype = hidden_states.dtype

    def _all_gather_inputs(hs, weights, ids):
        """(rows, row scales or None, weights, ids), all-gathered. The routing
        tensors and the fp8 rows' scales share one collective."""
        assert collective_group is not None
        scales = None
        if gather_fp8_rows:
            rows, scales = quantize_rows_for_moe(hs)
            ag_rows = collective_group.all_gather(rows, dim=0)
        elif quantize_ag:
            ag_rows = quantized_all_gather(hs, collective_group)
        else:
            ag_rows = collective_group.all_gather(hs, dim=0)
        small = {"weights": weights, "ids": ids, "scales": scales}
        # 8-byte elements (int64 ids from a custom routing function) do not
        # fit the packed buffer's words and keep a collective of their own.
        packed = {
            k: t for k, t in small.items() if t is not None and t.element_size() <= 4
        }
        ag = {}
        if packed:
            gathered = all_gather_packed(list(packed.values()), collective_group)
            ag = dict(zip(packed, gathered, strict=True))
        for name, t in small.items():
            if t is not None and name not in ag:
                ag[name] = collective_group.all_gather(t, dim=0)
        return ag_rows, ag.get("scales"), ag.get("weights"), ag.get("ids")

    # Gather per-rank padding masks once (encoded as int8 because TPU
    # collectives may not support bool); single-chunk forwards pass it directly
    # and multi-chunk forwards slice per chunk.
    ag_row_info = (
        collective_group.all_gather(row_info.to(torch.int8), dim=0).ne(0)
        if row_info is not None and collective_group is not None and parallel_size > 1
        else row_info
    )

    if num_chunks == 1 or parallel_size == 1:
        ag_scales = None
        if parallel_size > 1:
            # parallel_size > 1 only when collective_group is set.
            assert collective_group is not None
            ag_hidden_states, ag_scales, ag_topk_weights, ag_topk_ids = (
                _all_gather_inputs(hidden_states, topk_weights, topk_ids)
            )
        else:
            ag_hidden_states = hidden_states
            ag_topk_weights = topk_weights
            ag_topk_ids = topk_ids

        parts = 1
        if parallel_size > 1 and experts_start is not None:
            parts = combine_parts(
                seq_len,
                collective_group,
                topk=topk,
                hidden_size=hidden_states.shape[-1],
                act_dtype=act_dtype,
                max_parts=max_combine_parts,
            )
        out = fused_moe_gmm(
            hidden_states=ag_hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            # Declared Tensor like the parameters; a None input stays None.
            topk_weights=cast(torch.Tensor, ag_topk_weights),
            topk_ids=cast(torch.Tensor, ag_topk_ids),
            experts_start=experts_start,
            topk=topk,
            activation=activation,
            rhs_quant_dtype=rhs_quant_dtype,
            skip_padded_tokens=skip_padded_tokens,
            topk_weights_float32=topk_weights_float32,
            row_info=ag_row_info,
            lhs_scale=ag_scales,
            act_dtype=act_dtype,
            combine_parts=parts,
            combine_groups=parallel_size if parts > 1 else 1,
        )

        if parallel_size > 1:
            assert collective_group is not None
            if parts > 1:
                # Each part holds a slice of every rank's tokens, in order.
                return torch.cat(
                    [moe_combine_reduce_scatter(collective_group, p) for p in out],
                    dim=0,
                )
            return moe_combine_reduce_scatter(collective_group, out)
        return out

    _log_active_chunk_pipeline(collective_kind, parallel_size)
    assert collective_group is not None

    # Slice local inputs into num_chunks chunks along dim 0
    hs_slices = [
        hidden_states[i * chunk_size_local : (i + 1) * chunk_size_local]
        for i in range(num_chunks)
    ]
    weights_slices = (
        [
            topk_weights[i * chunk_size_local : (i + 1) * chunk_size_local]
            for i in range(num_chunks)
        ]
        if topk_weights is not None
        else [None] * num_chunks
    )
    ids_slices = (
        [
            topk_ids[i * chunk_size_local : (i + 1) * chunk_size_local]
            for i in range(num_chunks)
        ]
        if topk_ids is not None
        else [None] * num_chunks
    )

    # Prime pipeline with initial all-gather for chunk 0
    ag_hs_curr, ag_scales_curr, ag_tw_curr, ag_ti_curr = _all_gather_inputs(
        hs_slices[0], weights_slices[0], ids_slices[0]
    )

    ag_row_info_chunks = (
        ag_row_info.reshape(parallel_size, num_chunks, chunk_size_local)
        if ag_row_info is not None
        else None
    )

    rs_outputs = []

    for i in range(num_chunks):
        ag_hs_next = ag_scales_next = ag_tw_next = ag_ti_next = None
        # Issue asynchronous all-gather for next chunk if available
        if i + 1 < num_chunks:
            ag_hs_next, ag_scales_next, ag_tw_next, ag_ti_next = _all_gather_inputs(
                hs_slices[i + 1], weights_slices[i + 1], ids_slices[i + 1]
            )

        chunk_row_info = (
            ag_row_info_chunks[:, i, :].reshape(-1)
            if ag_row_info_chunks is not None
            else None
        )

        # Compute MoE kernel for current gathered chunk
        out_i = fused_moe_gmm(
            hidden_states=ag_hs_curr,
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            topk_weights=cast(torch.Tensor, ag_tw_curr),
            topk_ids=cast(torch.Tensor, ag_ti_curr),
            experts_start=experts_start,
            topk=topk,
            activation=activation,
            rhs_quant_dtype=rhs_quant_dtype,
            skip_padded_tokens=skip_padded_tokens,
            topk_weights_float32=topk_weights_float32,
            row_info=chunk_row_info,
            lhs_scale=ag_scales_curr,
            act_dtype=act_dtype,
        )

        # Reduce-scatter partial output for current chunk. The group's
        # collective overlaps the next chunk's MoE compute; a TensorCore
        # kernel (TPU_MOE_EP_HIER_RS) would not.
        rs_i = collective_group.reduce_scatter(out_i, dim=0)
        rs_outputs.append(rs_i)

        if i + 1 < num_chunks:
            assert ag_hs_next is not None
            ag_hs_curr, ag_tw_curr, ag_ti_curr = ag_hs_next, ag_tw_next, ag_ti_next
            ag_scales_curr = ag_scales_next

    return torch.cat(rs_outputs, dim=0)
