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
from torch.tpu import pallas

from vllm_torchtpu.kernels.lse_rescale import lse_rescale_head_major


def _fake_lse_rescale_head_major(
    output: torch.Tensor,
    lse: torch.Tensor,
    merged_lse: torch.Tensor,
    out_dtype: str,
) -> torch.Tensor:
    tokens, heads, dim = output.shape
    return output.new_empty((heads, tokens, dim), dtype=getattr(torch, out_dtype))


_lse_rescale_head_major = pallas.jax_op(
    "pallas::lse_rescale_head_major", lse_rescale_head_major
)
_lse_rescale_head_major.register_fake(_fake_lse_rescale_head_major)


def weight_by_lse(
    output: torch.Tensor, lse: torch.Tensor, group: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's `softmax_r(lse) * o_r` term of the merge over `group`.

    Args:
      output: [T, H * group, D], this rank's partial.
      lse: [T, H * group], its log-sum-exps.

    Returns:
      The weighted partial [T, H * group, D] and the merged LSE [T, H * group],
      both f32. Summing the weighted partials over `group` gives the merge.
    """
    # TODO: Evaluate if we need LSE and reduce to be fp32.
    lse = lse.to(torch.float32)
    lses = group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
    merged_lse = torch.logsumexp(lses, dim=0)

    # where, not *: a zero-weight partial may be NaN (NaN * 0 = NaN).
    weight = torch.exp(lse - merged_lse).unsqueeze(-1)
    weighted = output.to(torch.float32) * weight
    weighted = torch.where(weight > 0, weighted, torch.zeros_like(weighted))
    return weighted, merged_lse


@overload
def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: Literal[False] = False,
    rs_dtype: torch.dtype | None = None,
    use_head_major_rescale: bool = False,
) -> torch.Tensor: ...


@overload
def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: Literal[True],
    rs_dtype: torch.dtype | None = None,
    use_head_major_rescale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]: ...


def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: bool = False,
    rs_dtype: torch.dtype | None = None,
    use_head_major_rescale: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Mirror vllm.v1.attention.ops.dcp.cp_lse_ag_out_rs.

    Args:
      output: [T, H * group, D]
      lse: [T, H * group]
      return_lse: also return the merged LSE.
      rs_dtype: dtype the weighted terms cross the reduce-scatter in; None
        keeps f32.
      use_head_major_rescale: opt in to the TPU Pallas head-major rescale
        kernel when `output` is on TPU with `H >= 8` and `D % 128 == 0`.

    Returns:
      merged_output [T, H, D] in output.dtype, plus merged_lse [T, H] in f32
      if return_lse. Computed in f32.

    Note: we do not implement Helix-style `dcp_a2a_lse_reduce` merge (one
      a2a of output + LSE, then a local combine), as we observe no benefit
      over AG-RS on TPU topologies.
    """
    if group is None or int(group.world_size) == 1:
        return (output, lse) if return_lse else output

    if (
        use_head_major_rescale
        and output.device.type == "tpu"
        and output.shape[1] >= 8
        and output.shape[2] % 128 == 0
    ):
        lse_f32 = lse.to(torch.float32)
        lses = group.all_gather(lse_f32.unsqueeze(0).contiguous(), dim=0)
        merged_lse = torch.logsumexp(lses, dim=0)
        wire_dtype = str(rs_dtype or torch.float32).removeprefix("torch.")
        weighted = _lse_rescale_head_major(output, lse_f32, merged_lse, wire_dtype)
        merged = (
            group.reduce_scatter(weighted, dim=0)
            .transpose(0, 1)
            .contiguous()
            .to(output.dtype)
        )
    else:
        weighted, merged_lse = weight_by_lse(output, lse, group)
        if rs_dtype is not None:
            weighted = weighted.to(rs_dtype)
        merged = group.reduce_scatter(weighted.contiguous(), dim=1).to(output.dtype)
    if not return_lse:
        return merged

    heads = merged.shape[1]
    start = int(group.rank_in_group) * heads
    return merged, merged_lse[:, start : start + heads]


@overload
def cp_lse_ag_out_scale(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def cp_lse_ag_out_scale(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


def cp_lse_ag_out_scale(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Rescale partial attention outputs by global merged LSE without reduce-scatter."""
    if group is None or int(group.world_size) == 1:
        return (output, lse) if return_lse else output

    weighted, merged_lse = weight_by_lse(output, lse, group)
    scaled = weighted.to(output.dtype)
    return (scaled, merged_lse) if return_lse else scaled
