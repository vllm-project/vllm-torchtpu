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

from vllm_torchtpu.compilation import shape_variants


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
      out_dtype: optional dtype for the weighted partial. When it matches
        ``output.dtype``, the LSE math and zero-weight guard stay in f32 while
        the [T, H * group, D] multiply avoids materializing an f32 copy.

    Returns:
      The weighted partial [T, H * group, D] (in ``out_dtype`` or f32) and the
      merged LSE [T, H * group] in f32. Summing the weighted partials over
      ``group`` gives the merge.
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
    rank_tensor: torch.Tensor | None = None,
) -> torch.Tensor: ...


@overload
def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: Literal[True],
    rs_dtype: torch.dtype | None = None,
    weight_in_out_dtype: bool = False,
    rank_tensor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


def cp_lse_ag_out_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    return_lse: bool = False,
    rs_dtype: torch.dtype | None = None,
    weight_in_out_dtype: bool = False,
    rank_tensor: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Mirror vllm.v1.attention.ops.dcp.cp_lse_ag_out_rs.

    Args:
      output: [T, H * group, D]
      lse: [T, H * group]
      return_lse: also return the merged LSE.
      rs_dtype: dtype the weighted terms cross the reduce-scatter in; None
        keeps f32.
      weight_in_out_dtype: if True and ``rs_dtype`` is set, pass ``out_dtype``
        to ``weight_by_lse`` so multiplying in ``output.dtype`` avoids
        materializing an intermediate f32 ``[T, H * group, D]`` tensor; if False
        (default), multiply in f32 before casting to ``rs_dtype``.

    Returns:
      merged_output [T, H, D] in output.dtype, plus merged_lse [T, H] in f32
      if return_lse. LSE reduction stays in f32; weighting runs in f32 unless
      both ``weight_in_out_dtype`` is True and ``rs_dtype`` is set, and the
      reduce-scatter runs in ``rs_dtype`` (or f32 when ``rs_dtype`` is None).

    Note: For GQA decode buckets up to 512 tokens, ``cp_lse_packed_a2a``
      provides an opt-in single-exchange packed ``all_to_all`` + local combine
      via ``pallas.jax_op``, falling back here for larger buckets or when
      disabled.
    """
    if group is None or int(group.world_size) == 1:
        return (output, lse) if return_lse else output

    if weight_in_out_dtype:
        weighted, merged_lse = weight_by_lse(output, lse, group, out_dtype=rs_dtype)
    else:
        weighted, merged_lse = weight_by_lse(output, lse, group)
        if rs_dtype is not None:
            weighted = weighted.to(rs_dtype)
    merged = group.reduce_scatter(weighted.contiguous(), dim=1).to(output.dtype)
    if not return_lse:
        return merged

    heads = merged.shape[1]
    n = int(group.world_size)
    if rank_tensor is not None:
        lse3 = merged_lse.reshape(merged_lse.shape[0], n, heads)
        r = rank_tensor.reshape(1, 1)
        local_lse = lse3[:, 0]
        for k in range(1, n):
            local_lse = torch.where(r == k, lse3[:, k], local_lse)
        return merged, local_lse
    start = int(group.rank_in_group) * heads
    return merged, merged_lse[:, start : start + heads]


# Token-count cutoff compared against the padded `compile_sizes` bucket
# (`output.shape[0]`). GQA uses a 512-token cutoff for single-exchange packed
# jax.lax.all_to_all `pallas.jax_op` over `head_dim`, separate from Sparse
# MLA's `TPU_DCP_LSE_MERGE_A2A` (64-token two-exchange `all_to_all` over
# `kv_lora_rank` in `cp_mla_attention.py`).
_PACKED_A2A_MAX_TOKENS = 512
_PACKED_A2A_OP_CACHE: dict[tuple[Any, ...], Any] = {}


def _packed_a2a_merge_local(output: Any, lse: Any, *, dcp_axis: str) -> tuple[Any, Any]:
    """Local body inside ``shard_map`` for single-exchange packed DCP merge.

    Packs ``output`` and ``lse`` along the 2D row axis in head-major
    ``(local, T)`` order as ``[world, o_rows + lse_rows, vdim]``, keeping
    ``vdim`` intact and padding ``o_rows`` and ``lse_rows`` to multiples of 8
    rows, so XLA avoids flat 1D ``T * h * D`` relayouts and per-rank
    squeeze/broadcast fusions during unpack and LSE-weighted merge.
    """
    import jax
    import jax.numpy as jnp

    world = jax.lax.axis_size(dcp_axis)
    num_tokens, num_heads, vdim = output.shape
    assert num_heads % world == 0, (
        f"num_heads ({num_heads}) must be divisible by dcp world ({world})"
    )
    local = num_heads // world
    rows = local * num_tokens
    if lse.dtype == output.dtype:
        lse_words = 1
        l_send = (
            lse.reshape(num_tokens, world, local)
            .transpose(1, 2, 0)
            .reshape(world, rows)
        )
    elif lse.dtype == jnp.float32 and output.dtype == jnp.bfloat16:
        lse_words = 2
        l_pack = jax.lax.bitcast_convert_type(lse, jnp.bfloat16)
        l_send = (
            l_pack.reshape(num_tokens, world, local, 2)
            .transpose(1, 2, 0, 3)
            .reshape(world, rows * 2)
        )
    else:
        raise ValueError(
            f"Unsupported dtypes for packed A2A merge: out={output.dtype}, "
            f"lse={lse.dtype}"
        )

    o_rows = (rows + 7) // 8 * 8
    o_pad = o_rows - rows
    o_arr = (
        output.reshape(num_tokens, world, local, vdim)
        .transpose(1, 2, 0, 3)
        .reshape(world, rows, vdim)
    )
    if o_pad:
        o_arr = jnp.pad(o_arr, ((0, 0), (0, o_pad), (0, 0)))

    l_elems = rows * lse_words
    lse_rows = (l_elems + vdim - 1) // vdim
    lse_rows = (lse_rows + 7) // 8 * 8
    l_pad = lse_rows * vdim - l_elems
    if l_pad:
        l_send = jnp.pad(l_send, ((0, 0), (0, l_pad)))
    l_rows = l_send.reshape(world, lse_rows, vdim)

    packed = jnp.concatenate([o_arr, l_rows], axis=1)
    recv = jax.lax.all_to_all(
        packed, axis_name=dcp_axis, split_axis=0, concat_axis=0, tiled=False
    )

    o_recv = recv[:, :rows, :]
    l_raw = recv[:, o_rows:, :].reshape(world, lse_rows * vdim)
    if l_pad:
        l_raw = l_raw[:, :l_elems]
    if lse_words == 2:
        l_f32 = jax.lax.bitcast_convert_type(l_raw.reshape(world, rows, 2), jnp.float32)
    else:
        l_f32 = l_raw.astype(jnp.float32)

    # Numerically safe logsumexp + explicit pairwise f32 adds in rank order so
    # XLA cannot lower multiply-then-sum into a bf16 dot.
    finite = jnp.isfinite(l_f32)
    safe_l = jnp.where(finite, l_f32, -jnp.inf)
    max_l = jnp.max(safe_l, axis=0)
    max_finite = jnp.isfinite(max_l)
    shift = jnp.where(max_finite, max_l, 0.0)
    exp_l = jnp.where(finite, jnp.exp(safe_l - shift[None, :]), 0.0)
    sum_exp = exp_l[0]
    for r in range(1, world):
        sum_exp = sum_exp + exp_l[r]
    denom = jnp.where(sum_exp > 0, sum_exp, 1.0)
    merged_lse = jnp.where(max_finite, shift + jnp.log(denom), max_l)

    weights = exp_l / denom[None, :]
    w = weights[:, :, None]
    o_f32 = jnp.where(w > 0, o_recv, jnp.zeros((), dtype=o_recv.dtype)).astype(
        jnp.float32
    )
    terms = o_f32 * w
    acc = terms[0]
    for r in range(1, world):
        acc = acc + terms[r]
    return (
        acc.astype(output.dtype).reshape(local, num_tokens, vdim).transpose(1, 0, 2),
        merged_lse.reshape(local, num_tokens).transpose(1, 0),
    )


def _build_packed_a2a_op(
    mesh: Any,
    dcp_size: int,
    lane_axis: str,
    dcp_axis: str,
    ranks: tuple[int, ...] = (),
) -> Any:
    """Build and cache the pallas.jax_op wrapping jax.lax.all_to_all merge."""
    key = (dcp_size, lane_axis, dcp_axis, ranks, id(mesh))
    cached = _PACKED_A2A_OP_CACHE.get(key)
    if cached is not None:
        return cached

    import jax
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    out_pspec = P((lane_axis, dcp_axis), None, None)
    lse_pspec = P((lane_axis, dcp_axis), None)

    def _op_fn(output, lse):
        return jax.shard_map(
            lambda out, lse_t: _packed_a2a_merge_local(out, lse_t, dcp_axis=dcp_axis),
            mesh=mesh,
            in_specs=(out_pspec, lse_pspec),
            out_specs=(out_pspec, lse_pspec),
            check_vma=False,
        )(output, lse)

    # Set live annotations instead of stringified ones so pallas.jax_op's
    # inspect.signature(..., eval_str=True) resolves jax.Array without a
    # module-level jax import.
    _op_fn.__annotations__ = {
        "output": jax.Array,
        "lse": jax.Array,
        "return": tuple[jax.Array, jax.Array],
    }

    same_cp_count = sum(1 for k in _PACKED_A2A_OP_CACHE if k[0] == dcp_size)
    suffix = f"_{same_cp_count}" if same_cp_count else ""
    op = pallas.jax_op(
        f"pallas::dcp_packed_a2a_merge_cp{dcp_size}{suffix}",
        _op_fn,
        mesh=mesh,
        input_partition_specs=(out_pspec, lse_pspec),
        output_partition_specs=(out_pspec, lse_pspec),
    )

    def _fake(output: torch.Tensor, lse: torch.Tensor):
        local = output.shape[1] // dcp_size
        return (
            torch.empty(
                (output.shape[0], local, output.shape[2]),
                dtype=output.dtype,
                device=output.device,
            ),
            torch.empty((lse.shape[0], local), dtype=torch.float32, device=lse.device),
        )

    op.register_fake(_fake)
    _PACKED_A2A_OP_CACHE[key] = op
    return op


def prebuild_packed_a2a_op(group: Any | None) -> Any | None:
    """Prebuild the DCP packed A2A jax_op outside any compiled forward."""
    if group is None or int(group.world_size) <= 1:
        return None
    from vllm_torchtpu.distributed.dcp import (
        DCP_AXIS_NAME,
        DCP_LANE_AXIS_NAME,
        get_or_create_dcp_mesh,
    )

    mesh = get_or_create_dcp_mesh()
    ranks = tuple(int(r) for r in group.ranks)
    return _build_packed_a2a_op(
        mesh, int(group.world_size), DCP_LANE_AXIS_NAME, DCP_AXIS_NAME, ranks
    )


def cp_lse_packed_a2a(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    *,
    prebuilt_op: Any | None = None,
    max_tokens: int = _PACKED_A2A_MAX_TOKENS,
    rs_dtype: torch.dtype | None = None,
    weight_in_out_dtype: bool = False,
    rank_tensor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-exchange packed all_to_all GQA DCP merge via a prebuilt jax_op.

    Requires ``prebuilt_op`` from ``prebuild_packed_a2a_op(group)`` so forward
    tracing never performs mesh discovery, global cache mutation, or
    ``pallas.jax_op`` registration. Uses
    ``shape_variants.can_branch_on_token_count()`` before comparing
    ``output.shape[0] <= max_tokens`` so auxiliary compiles outside backbone
    warmup emit no token-count guards, while backbone warmup splits traces at
    ``max_tokens`` and falls back cleanly to ``cp_lse_ag_out_rs`` (forwarding
    ``rs_dtype``, ``weight_in_out_dtype``, and ``rank_tensor``) on larger
    buckets, missing ``prebuilt_op``, or unsupported dtypes.
    """
    if group is None or int(group.world_size) == 1:
        return output, lse
    assert output.ndim == 3 and lse.shape == output.shape[:2], (
        f"Expected output [T, H, D] and lse [T, H], got {tuple(output.shape)} "
        f"and {tuple(lse.shape)}"
    )
    supported_dtypes = lse.dtype == output.dtype or (
        lse.dtype == torch.float32 and output.dtype == torch.bfloat16
    )
    if (
        prebuilt_op is None
        or not (
            shape_variants.can_branch_on_token_count() and output.shape[0] <= max_tokens
        )
        or not supported_dtypes
    ):
        return cp_lse_ag_out_rs(
            output,
            lse,
            group,
            return_lse=True,
            rs_dtype=rs_dtype,
            weight_in_out_dtype=weight_in_out_dtype,
            rank_tensor=rank_tensor,
        )

    return prebuilt_op(output.contiguous(), lse.contiguous())
