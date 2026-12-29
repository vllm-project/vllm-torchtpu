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
"""DCP merge of partial attention results (GQA and MLA)."""

from __future__ import annotations

from typing import Any, Literal, overload

import torch


def weight_by_lse(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's `softmax_r(lse) * o_r` term of the merge over `group`.

    Args:
      output: [T, H * group, D], this rank's partial.
      lse: [T, H * group], its log-sum-exps.
      out_dtype: optional dtype for the weighted partial. When matching
        ``output.dtype``, the LSE math and zero-weight guard stay in f32 while
        the ``[T, H * group, D]`` multiply avoids materializing an f32 copy.

    Returns:
      The weighted partial [T, H * group, D] and the merged LSE [T, H * group].
      Summing the weighted partials over `group` gives the merge.
    """
    # TODO: Evaluate if we need LSE and reduce to be fp32.
    lse = lse.to(torch.float32)
    lses = group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
    merged_lse = torch.logsumexp(lses, dim=0)

    # where, not *: a zero-weight partial may be NaN (NaN * 0 = NaN).
    weight = torch.exp(lse - merged_lse).unsqueeze(-1)
    if out_dtype is not None and out_dtype == output.dtype:
        w = weight.to(output.dtype)
        weighted = torch.where(
            weight > 0,
            output * w,
            torch.zeros((), dtype=output.dtype, device=output.device),
        )
    else:
        weighted = output.to(torch.float32) * weight
        weighted = torch.where(weight > 0, weighted, torch.zeros_like(weighted))
        if out_dtype is not None:
            weighted = weighted.to(out_dtype)
    return weighted, merged_lse


@overload
def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: Literal[False] = False,
    rs_dtype: torch.dtype | None = None,
    weight_in_out_dtype: bool = False,
    dcp_is_rank0: int | torch.Tensor | None = None,
) -> torch.Tensor: ...


@overload
def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: Literal[True],
    rs_dtype: torch.dtype | None = None,
    weight_in_out_dtype: bool = False,
    dcp_is_rank0: int | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: bool = False,
    rs_dtype: torch.dtype | None = None,
    weight_in_out_dtype: bool = False,
    dcp_is_rank0: int | torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Mirror vllm.v1.attention.ops.dcp.cp_lse_ag_out_rs.

    Args:
      output: [T, H * group, D]
      lse: [T, H * group]
      return_lse: also return the merged LSE.
      rs_dtype: dtype the weighted terms cross the reduce-scatter in; None
        keeps f32.
      weight_in_out_dtype: if True and ``rs_dtype`` is set, pass ``out_dtype``
        to ``weight_by_lse`` to avoid an intermediate f32 ``[T, H*group, D]``
        buffer.
      dcp_is_rank0: optional 0-d bool device tensor (for DCP=2 peer-replay
        graph identity) used to select this rank's local LSE head slice.

    Returns:
      merged_output [T, H, D] in output.dtype, plus merged_lse [T, H] in f32
      if return_lse. Computed in f32.

    Note: we do not implement Helix-style `dcp_a2a_lse_reduce` merge (one
      a2a of output + LSE, then a local combine), as we observe no benefit
      over AG-RS on TPU topologies.
    """
    if group is None or int(group.world_size) == 1:
        return (output, lse) if return_lse else output

    if weight_in_out_dtype and rs_dtype is not None:
        weighted, merged_lse = weight_by_lse(output, lse, group, out_dtype=rs_dtype)
    else:
        weighted, merged_lse = weight_by_lse(output, lse, group)
        if rs_dtype is not None:
            weighted = weighted.to(rs_dtype)
    merged = group.reduce_scatter(weighted.contiguous(), dim=1).to(output.dtype)
    if not return_lse:
        return merged

    heads = merged.shape[1]
    if isinstance(dcp_is_rank0, torch.Tensor) and int(group.world_size) == 2:
        local_lse = torch.where(
            dcp_is_rank0, merged_lse[:, :heads], merged_lse[:, heads:]
        )
        return merged, local_lse
    start = int(group.rank_in_group) * heads
    return merged, merged_lse[:, start : start + heads]
