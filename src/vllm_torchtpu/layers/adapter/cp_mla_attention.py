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

from typing import Any

import torch
from torch.tpu import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.collectives import all_to_all
from vllm_torchtpu.distributed.dcp import get_dcp_group, get_tp_group_or_none
from vllm_torchtpu.distributed.dcp_comm import cp_lse_ag_out_rs, weight_by_lse
from vllm_torchtpu.distributed.pcp import get_pcp_group
from vllm_torchtpu.kernels.lse_rescale import lse_rescale_quantize
from vllm_torchtpu.layers.core.quantization import quantize_tensor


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


def project_uv_heads(
    partial: torch.Tensor,
    w_uv: torch.Tensor,
    w_uv_scale: torch.Tensor | None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Project `[T, N, kv_lora_rank]` partial by `W_UV[n]` into `[T, N, v_head_dim]`."""
    if out_dtype != torch.float32 and w_uv_scale is None:
        out = torch.bmm(partial.transpose(0, 1), w_uv.to(partial.dtype))
        return out.transpose(0, 1).to(out_dtype)
    out = torch.bmm(partial.transpose(0, 1).to(torch.float32), w_uv.to(torch.float32))
    if w_uv_scale is not None:
        out = out * w_uv_scale.to(torch.float32)
    return out.transpose(0, 1).to(out_dtype)


def merge_lse_partials_scatter_heads(
    output: torch.Tensor,
    lse: torch.Tensor,
    is_backbone: bool = True,
    spans_pcp: bool = False,
    wire_dtype: torch.dtype | None = None,
    use_head_major_rescale: bool = False,
) -> torch.Tensor:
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
      output: `[num_tokens, tp_local_num_heads * dcp_size, kv_lora_rank]`
        (or `v_head_dim` when already projected by `W_UV`), this rank's
        partial.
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
      wire_dtype: dtype a projected partial crosses the wire in when narrowed.
      use_head_major_rescale: opt in to the TPU Pallas head-major rescale
        kernel inside `cp_lse_ag_out_rs`.

    Returns:
      `[num_tokens, tp_local_num_heads, kv_lora_rank]` (or `v_head_dim` when
      projected by `W_UV`) in `output.dtype` -- this rank's head slice of the
      whole-context result.
    """
    group = get_dcp_group()
    if group is None or int(group.world_size) == 1:
        return output

    # This `if` runs while tracing, so its answer is baked into the graph.
    # Only the backbone is traced once per bucket group, so only it can pick
    # by size: the all-to-all wins at decode sizes, the reduce-scatter above
    # because it sums in the network. The MTP drafter has one graph for every
    # bucket; comparing its token count would pin that graph to the first
    # size traced. `is_backbone` is checked before the token count, so the
    # drafter never compares it.
    narrow = envs.TPU_DCP_RS_OUT_PRECISION and is_backbone
    if (
        envs.TPU_DCP_LSE_MERGE_A2A
        and not spans_pcp
        and is_backbone
        and output.shape[0] <= envs.TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS
    ):
        return merge_lse_partials_all_to_all(
            output, lse, group, send_dtype=wire_dtype if narrow else None
        )

    rs_dtype = (wire_dtype or output.dtype) if narrow else None
    if not spans_pcp:
        return cp_lse_ag_out_rs(
            output,
            lse,
            group,
            rs_dtype=rs_dtype,
            use_head_major_rescale=use_head_major_rescale,
        )

    # dcp = pcp x tp
    weighted, _ = weight_by_lse(output, lse, group)
    if rs_dtype is not None:
        weighted = weighted.to(rs_dtype)
    tp_group = get_tp_group_or_none()
    if tp_group is not None and int(tp_group.world_size) > 1:
        weighted = tp_group.reduce_scatter(weighted.contiguous(), dim=1)
    pcp_group = get_pcp_group()
    assert pcp_group is not None
    return pcp_group.all_reduce(weighted.contiguous()).to(output.dtype)


def _fake_lse_rescale_quantize(
    output: torch.Tensor,
    lse: torch.Tensor,
    merged_lse: torch.Tensor,
    start: int,
    out_dtype: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads, _, dim = output.shape
    rows = lse.shape[0]
    return (
        output.new_empty((rows, heads * dim), dtype=getattr(torch, out_dtype)),
        output.new_empty((rows, 1), dtype=torch.float32),
    )


_lse_rescale_quantize = pallas.jax_op(
    "pallas::lse_rescale_quantize", lse_rescale_quantize
)
_lse_rescale_quantize.register_fake(_fake_lse_rescale_quantize)


def weight_lse_partials(
    output: torch.Tensor, lse: torch.Tensor, quant_dtype: torch.dtype, chunk: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Weight `[T, H, V]` partial by its LSE share and quantize per token."""
    group = get_dcp_group()
    assert group is not None
    lse = lse.to(torch.float32)
    lses = group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
    pieces = zip(lse.split(chunk), torch.logsumexp(lses, dim=0).split(chunk))
    if output.device.type == "tpu":
        head_major = output.transpose(0, 1)
        dtype = str(quant_dtype).removeprefix("torch.")
        return [
            _lse_rescale_quantize(head_major, own, merged, c * chunk, dtype)
            for c, (own, merged) in enumerate(pieces)
        ]
    out = []
    for x, (own, merged) in zip(output.split(chunk), pieces):
        weight = torch.exp(own - merged).unsqueeze(-1)
        weighted = torch.where(weight > 0, x.to(torch.float32) * weight, 0.0)
        out.append(quantize_tensor(weighted.flatten(1), quant_dtype))
    return out


def merge_lse_partials_all_to_all(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any,
    send_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Same result as the reduce-scatter merge, via all-to-all.

    Each rank sends head block `d` of its partial and lse to rank `d`, then
    merges its own heads locally in f32. Faster for small token counts.
    `send_dtype` is the dtype the partial crosses in; None keeps its own.
    """
    world = int(group.world_size)
    num_tokens, num_heads, vdim = output.shape
    local = num_heads // world
    # Destination-major: [world, T, local, V] and [world, T, local].
    o_send = output.reshape(num_tokens, world, local, vdim).transpose(0, 1)
    if send_dtype is not None:
        o_send = o_send.to(send_dtype)
    l_send = lse.to(torch.float32).reshape(num_tokens, world, local).transpose(0, 1)
    o_recv = all_to_all(o_send, group)
    l_recv = all_to_all(l_send, group)
    return _merge_received(o_recv, l_recv).to(output.dtype)


def _merge_received(o_recv: torch.Tensor, l_recv: torch.Tensor) -> torch.Tensor:
    """`[R, T, h, V]` partials and `[R, T, h]` lse -> the f32 `[T, h, V]` merge."""
    finite = torch.isfinite(l_recv)
    shift = torch.where(finite, l_recv, torch.full_like(l_recv, float("-inf"))).amax(
        dim=0
    )
    shift = torch.where(torch.isfinite(shift), shift, torch.zeros_like(shift))
    weights = torch.where(
        finite, torch.exp(l_recv - shift.unsqueeze(0)), torch.zeros_like(l_recv)
    )
    denom = weights.sum(dim=0)
    weights = weights / torch.where(denom > 0, denom, torch.ones_like(denom))
    # The compiler lowers multiply-then-sum to a dot that rounds f32 operands to
    # bf16. Splitting the weights into a bf16 part and a residual keeps it exact.
    o_f32 = o_recv.to(torch.float32)
    w_hi = weights.to(torch.bfloat16).to(torch.float32)
    w_lo = weights - w_hi
    return (o_f32 * w_hi.unsqueeze(-1)).sum(dim=0) + (o_f32 * w_lo.unsqueeze(-1)).sum(
        dim=0
    )
