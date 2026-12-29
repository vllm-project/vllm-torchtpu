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
"""DCP (Decode Context Parallelism) attention for MLA: the head gather and
the log-sum-exp merge that bracket the sharded attention call.

The MLA counterpart of `cp_attention.py`.

Every collective runs on tensors already in torch's hands, outside
the exported op.

Each DCP rank stores a shard of the KV cache, so it can only produce a
*partial* attention result.

  1. `all_gather_heads` widens this rank's query head slice to the whole
     group's heads, so every rank's heads are attended against every rank's
     KV shard.
  2. the kernel runs against this rank's shard alone, returning a partial
     output and its log-sum-exp.
  3. `merge_lse_partials_scatter_heads` folds the partials into the exact
     whole-context result and narrows the head axis back to this rank's own.

When DCP spans TP x PCP (the PCP manager), only TP ranks hold distinct heads:
heads are gathered and scattered over TP, partials also summed over PCP, and
the log-sum-exp weights still span the whole DCP group.
"""

from __future__ import annotations

from typing import Any, Literal, overload

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.collectives import all_to_all
from vllm_torchtpu.distributed.dcp import get_dcp_group, get_tp_group_or_none
from vllm_torchtpu.distributed.dcp_comm import cp_lse_ag_out_rs, weight_by_lse
from vllm_torchtpu.distributed.pcp import get_pcp_group


def _get_head_group(spans_pcp: bool) -> Any | None:
    """The group whose ranks hold distinct query head slices: TP when DCP
    spans TP x PCP (the PCP manager), else DCP."""
    # From the caller, not the group sizes: looking a group up can fail an
    # assert, which `torch.compile` cannot trace.
    return get_tp_group_or_none() if spans_pcp else get_dcp_group()


def all_gather_heads(q: torch.Tensor, spans_pcp: bool = False) -> torch.Tensor:
    """Widen a rank's query head slice to the whole DCP group's heads.

    DCP doesn't add a new parallel dimension—it borrows from TP. It
    reallocates dcp ways from heads to sequence positions, reducing
    head sharding from tp to tp // dcp.

    Args:
      q: `[num_tokens, tp_local_num_heads, dim]`, this rank's head slice.
      spans_pcp: DCP spans TP x PCP (the PCP manager); gather over TP.

    Returns:
      `[num_tokens, tp_local_num_heads * dcp_size, dim]`, identical
      on every rank (over TP only when DCP spans TP x PCP). Returned
      unchanged without a DCP group.
    """
    group = _get_head_group(spans_pcp)
    if group is None or int(group.world_size) == 1:
        return q
    return group.all_gather(q.contiguous(), dim=1)


def all_gather_q_nope_pe_heads(
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_lora_rank: int,
    spans_pcp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused all-gather of `(ql_nope, q_pe)` across DCP ranks in a single call
    (over TP only when DCP spans TP x PCP)."""
    group = _get_head_group(spans_pcp)
    if group is None or int(group.world_size) == 1:
        return ql_nope, q_pe
    q_dcp = group.all_gather(torch.cat([ql_nope, q_pe], dim=-1), dim=1)
    return (
        q_dcp[..., :kv_lora_rank].contiguous(),
        q_dcp[..., kv_lora_rank:].contiguous(),
    )


@overload
def merge_lse_partials_scatter_heads(
    output: torch.Tensor,
    lse: torch.Tensor,
    is_backbone: bool = True,
    spans_pcp: bool = False,
    *,
    return_lse: Literal[False] = False,
    dcp_is_rank0: int | torch.Tensor | None = None,
) -> torch.Tensor: ...


@overload
def merge_lse_partials_scatter_heads(
    output: torch.Tensor,
    lse: torch.Tensor,
    is_backbone: bool = True,
    spans_pcp: bool = False,
    *,
    return_lse: Literal[True],
    dcp_is_rank0: int | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


def merge_lse_partials_scatter_heads(
    output: torch.Tensor,
    lse: torch.Tensor,
    is_backbone: bool = True,
    spans_pcp: bool = False,
    *,
    return_lse: bool = False,
    dcp_is_rank0: int | torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Combine this rank's partial attention output with its peers'.

    With per-rank normalized outputs `o_r` and `lse_r = m_r + log(l_r)`, the
    exact whole-context result is `o = sum_r softmax_r(lse) * o_r`. Correctness
    does not depend on the order the ranks are combined in.

    Two collectives:

      1. all-gather the log-sum-exps. They are `[num_tokens, num_heads]` f32 --
         Leaves every rank holding every `lse_r`.
      2. reduce-scatter the weighted outputs

    With TPU_DCP_LSE_MERGE_A2A set, the backbone's steps of at most
    TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS tokens instead take
    `merge_lse_partials_all_to_all`, which gives the same result.

    Args:
      output: `[num_tokens, tp_local_num_heads * dcp_size, kv_lora_rank]`,
        this rank's partial.
      lse: `[num_tokens, tp_local_num_heads * dcp_size]`, the matching log-sum-exps.
        Entries are `-inf` for tokens this rank owns none of the top-k for;
        such a rank was still fed a dummy key (the kernel requires
        `kv_len >= 1`) and its output must not be weighted in.
      is_backbone: True if the caller is the backbone, the only model that is
        traced separately per token bucket. Only then may the merge compare
        the token count to TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS, since that
        comparison is fixed at trace time. Pass False from the MTP drafter,
        which is traced once for every bucket: it always takes the
        reduce-scatter, exactly as with TPU_DCP_LSE_MERGE_A2A unset.
      spans_pcp: DCP spans TP x PCP (the PCP manager): scatter heads over
        TP and sum the partials over PCP.

    Returns:
      `[num_tokens, tp_local_num_heads, kv_lora_rank]` in `output.dtype` --
      this rank's head slice of the whole-context result.
    """
    group = get_dcp_group()
    if group is None or int(group.world_size) == 1:
        return (output, lse) if return_lse else output

    # This `if` runs while tracing, so its answer is baked into the graph.
    # Only the backbone is traced once per bucket group, so only it can pick
    # by size: the all-to-all wins at decode sizes, the reduce-scatter above
    # because it sums in the network. The MTP drafter has one graph for every
    # bucket; comparing its token count would pin that graph to the first
    # size traced. `is_backbone` is checked before the token count, so the
    # drafter never compares it.
    if (
        envs.TPU_DCP_LSE_MERGE_A2A
        and not spans_pcp
        and is_backbone
        and output.shape[0] <= envs.TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS
    ):
        return merge_lse_partials_all_to_all(output, lse, group, return_lse=return_lse)

    rs_dtype = output.dtype if envs.TPU_DCP_RS_OUT_PRECISION and is_backbone else None
    weight_in_out_dtype = bool(envs.TPU_DCP_WEIGHT_IN_OUT_DTYPE and is_backbone)
    if not spans_pcp:
        return cp_lse_ag_out_rs(
            output,
            lse,
            group,
            return_lse=return_lse,
            rs_dtype=rs_dtype,
            weight_in_out_dtype=weight_in_out_dtype,
            dcp_is_rank0=dcp_is_rank0,
        )

    else:
        # dcp = pcp x tp
        weighted, merged_lse = weight_by_lse(
            output,
            lse,
            group,
            out_dtype=rs_dtype if weight_in_out_dtype else None,
        )
        if rs_dtype is not None and not weight_in_out_dtype:
            weighted = weighted.to(rs_dtype)
        tp_group = get_tp_group_or_none()
        if tp_group is not None and int(tp_group.world_size) > 1:
            weighted = tp_group.reduce_scatter(weighted.contiguous(), dim=1)
        pcp_group = get_pcp_group()
        assert pcp_group is not None
        merged = pcp_group.all_reduce(weighted.contiguous()).to(output.dtype)
        if not return_lse:
            return merged
        heads = merged.shape[1]
        start = int(tp_group.rank_in_group) * heads if tp_group is not None else 0
        return merged, merged_lse[:, start : start + heads]


def merge_lse_partials_all_to_all(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any,
    *,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Same result as the reduce-scatter merge, via all-to-all.

    Each rank sends head block `d` of its partial and lse to rank `d`, then
    merges its own heads locally in f32. Faster for small token counts.
    """
    world = int(group.world_size)
    num_tokens, num_heads, vdim = output.shape
    local = num_heads // world
    # Destination-major: [world, T, local, V] and [world, T, local].
    o_send = output.reshape(num_tokens, world, local, vdim).transpose(0, 1)
    l_send = lse.to(torch.float32).reshape(num_tokens, world, local).transpose(0, 1)
    o_recv = all_to_all(o_send, group)
    l_recv = all_to_all(l_send, group)
    merged, merged_lse = _merge_received_with_lse(o_recv, l_recv)
    if return_lse:
        return merged.to(output.dtype), merged_lse
    return merged.to(output.dtype)


def _merge_received_with_lse(
    o_recv: torch.Tensor, l_recv: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`[R, T, h, V]` partials and `[R, T, h]` lse -> `(merged_f32, merged_lse_f32)`."""
    finite = torch.isfinite(l_recv)
    neg_inf = torch.full_like(l_recv, float("-inf"))
    shift = torch.where(finite, l_recv, neg_inf).amax(dim=0)
    valid = torch.isfinite(shift)
    safe_shift = torch.where(valid, shift, torch.zeros_like(shift))
    weights = torch.where(
        finite, torch.exp(l_recv - safe_shift.unsqueeze(0)), torch.zeros_like(l_recv)
    )
    denom = weights.sum(dim=0)
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    weights = weights / safe_denom
    # The compiler lowers multiply-then-sum to a dot that rounds f32 operands to
    # bf16. Splitting the weights into a bf16 part and a residual keeps it exact.
    o_f32 = o_recv.to(torch.float32)
    w_hi = weights.to(torch.bfloat16).to(torch.float32)
    w_lo = weights - w_hi
    merged = (o_f32 * w_hi.unsqueeze(-1)).sum(dim=0) + (o_f32 * w_lo.unsqueeze(-1)).sum(
        dim=0
    )
    merged_lse = torch.where(denom > 0, safe_shift + torch.log(safe_denom), neg_inf[0])
    return merged, merged_lse


def _merge_received(o_recv: torch.Tensor, l_recv: torch.Tensor) -> torch.Tensor:
    """`[R, T, h, V]` partials and `[R, T, h]` lse -> the f32 `[T, h, V]` merge."""
    merged, _ = _merge_received_with_lse(o_recv, l_recv)
    return merged


def merge_attn_lse_pair(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Online-softmax merge of two banks ``(out_a, lse_a)`` and ``(out_b, lse_b)``.

    Computes the exact combined output and log-sum-exp in float32, treating
    non-finite (``-inf``) LSE entries as zero weight (empty bank). Uses the
    same bf16 hi/lo weight split as ``_merge_received`` to preserve precision
    when XLA lowers products. Two empty banks yield a zero output and ``-inf`` LSE.

    Args:
      out_a, out_b: ``[T, H, V]`` normalized attention outputs.
      lse_a, lse_b: ``[T, H]`` float32 log-sum-exp tensors.

    Returns:
      ``(merged_out, merged_lse)`` with ``merged_out`` in ``out_a.dtype`` and
      ``merged_lse`` in ``torch.float32``.
    """
    la = lse_a.to(torch.float32)
    lb = lse_b.to(torch.float32)
    finite_a = torch.isfinite(la)
    finite_b = torch.isfinite(lb)
    neg_inf = torch.full_like(la, float("-inf"))
    safe_la = torch.where(finite_a, la, neg_inf)
    safe_lb = torch.where(finite_b, lb, neg_inf)
    shift = torch.maximum(safe_la, safe_lb)
    valid = torch.isfinite(shift)
    safe_shift = torch.where(valid, shift, torch.zeros_like(shift))

    ea = torch.where(finite_a, torch.exp(safe_la - safe_shift), torch.zeros_like(la))
    eb = torch.where(finite_b, torch.exp(safe_lb - safe_shift), torch.zeros_like(lb))
    denom = ea + eb
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    wa = ea / safe_denom
    wb = eb / safe_denom

    # An empty bank may contain NaNs even when its weight is zero.
    oa_f32 = torch.where(finite_a.unsqueeze(-1), out_a, 0.0).to(torch.float32)
    ob_f32 = torch.where(finite_b.unsqueeze(-1), out_b, 0.0).to(torch.float32)
    wa_hi = wa.to(torch.bfloat16).to(torch.float32)
    wa_lo = wa - wa_hi
    wb_hi = wb.to(torch.bfloat16).to(torch.float32)
    wb_lo = wb - wb_hi
    merged = (
        oa_f32 * wa_hi.unsqueeze(-1)
        + ob_f32 * wb_hi.unsqueeze(-1)
        + oa_f32 * wa_lo.unsqueeze(-1)
        + ob_f32 * wb_lo.unsqueeze(-1)
    )
    merged_lse = torch.where(denom > 0, safe_shift + torch.log(safe_denom), neg_inf)
    return merged.to(out_a.dtype), merged_lse


def merge_rank0_window_lse(
    dcp_rank: int | torch.Tensor,
    prefix_out: torch.Tensor,
    prefix_lse: torch.Tensor,
    window_out: torch.Tensor,
    window_lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge the replicated window bank on DCP rank 0 before cross-rank combine.

    When ``dcp_rank`` is a Python ``int``, ranks != 0 skip the merge directly.
    When ``dcp_rank`` is a 0-d boolean device tensor (``is_rank0``), both ranks
    trace an identical graph by masking ``window_lse`` to ``-inf`` on non-zero
    ranks, keeping compiled graphs identical across DCP peers for precompile
    peer replay.
    """
    if isinstance(dcp_rank, torch.Tensor):
        neg_inf = torch.full_like(window_lse, float("-inf"))
        eff_window_lse = torch.where(dcp_rank, window_lse, neg_inf)
        return merge_attn_lse_pair(prefix_out, prefix_lse, window_out, eff_window_lse)
    if dcp_rank != 0:
        return prefix_out, prefix_lse
    return merge_attn_lse_pair(prefix_out, prefix_lse, window_out, window_lse)
