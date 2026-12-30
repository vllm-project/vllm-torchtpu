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

import math
from collections.abc import Sequence
from typing import Any, Literal, overload

import torch

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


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


_GRAY_PACKED_A2A_MAX_TOKENS = 256
_GRAY_PACKED_A2A_OP_CACHE: dict[tuple[Any, ...], Any] = {}


def _compute_gray_cycle_order(
    coords: Sequence[tuple[int, ...] | None],
) -> tuple[tuple[int, ...] | None, str]:
    """Return a 1-hop Hamiltonian cycle permutation for a 2x4 or 2x2 DCP plane."""
    compute_fn = globals().get("compute_dcp_gray_order")
    if compute_fn is not None:
        return compute_fn(coords)
    n = len(coords)
    if n not in (4, 8):
        return None, f"gray_order requires DCP in (4, 8), got {n}"
    if any(c is None or len(c) != 3 for c in coords):
        return None, "gray_order requires explicit 3D physical coords"
    typed = [(int(c[0]), int(c[1]), int(c[2])) for c in coords if c is not None]
    axes_vals = [sorted({c[d] for c in typed}) for d in range(3)]
    for d, vals in enumerate(axes_vals):
        if vals != list(range(vals[0], vals[0] + len(vals))):
            return None, f"non-contiguous axis {d}: {vals}"
    extents = (len(axes_vals[0]), len(axes_vals[1]), len(axes_vals[2]))
    if sorted(extents) not in ([1, 2, 4], [1, 2, 2]) or math.prod(extents) != n:
        return None, f"unsupported extents {extents} for n={n}"
    norm = [
        (c[0] - axes_vals[0][0], c[1] - axes_vals[1][0], c[2] - axes_vals[2][0])
        for c in typed
    ]
    if len(set(norm)) != n:
        return None, "duplicate coords"
    rank_at = {c: i for i, c in enumerate(norm)}
    ax1 = extents.index(1)
    other = [d for d in range(3) if d != ax1]
    if extents[other[0]] <= extents[other[1]]:
        ax_short, ax_long = other[0], other[1]
    else:
        ax_short, ax_long = other[1], other[0]
    snake = [(0, ll) for ll in range(extents[ax_long])] + [
        (1, ll) for ll in range(extents[ax_long] - 1, -1, -1)
    ]
    order: list[int] = []
    for s_val, l_val in snake:
        key = [0, 0, 0]
        key[ax_short] = s_val
        key[ax_long] = l_val
        order.append(rank_at[(key[0], key[1], key[2])])
    dists = [
        sum(abs(norm[order[i]][d] - norm[order[(i + 1) % n]][d]) for d in range(3))
        for i in range(n)
    ]
    if any(dist != 1 for dist in dists):
        return None, f"non-unit cyclic Manhattan distances {dists}"
    return tuple(order), f"gray(ext={extents},dists={dists})"


def _resolve_gray_lane_order(group: Any | None) -> tuple[int, ...] | None:
    """Resolve a uniform Gray-ring permutation across DCP lanes from coords."""
    if group is None or int(group.world_size) not in (4, 8):
        return None
    dcp_size = int(group.world_size)
    from vllm_torchtpu.distributed.dcp import get_or_create_dcp_mesh

    mesh = get_or_create_dcp_mesh()
    raw_devices = list(mesh.devices.flat)
    if len(raw_devices) % dcp_size != 0:
        logger.warning(
            "TPU_DCP_GRAY_PACKED_A2A skipped: len(raw_devices)=%d not "
            "divisible by dcp_size=%d.",
            len(raw_devices),
            dcp_size,
        )
        return None
    coords: list[tuple[int, int, int]] = []
    for idx, dev in enumerate(raw_devices):
        c = getattr(dev, "coords", None)
        if c is None or len(c) != 3:
            raise RuntimeError(
                "TPU_DCP_GRAY_PACKED_A2A requires 3D device.coords on every DCP "
                f"mesh device; device index {idx} has coords={c!r}."
            )
        coords.append((int(c[0]), int(c[1]), int(c[2])))

    lane_size = len(raw_devices) // dcp_size
    lane_orders: list[tuple[int, ...]] = []
    coords_src = ""
    for lane in range(lane_size):
        sub_coords = coords[lane * dcp_size : (lane + 1) * dcp_size]
        order, reason = _compute_gray_cycle_order(sub_coords)
        if order is None:
            logger.warning(
                "TPU_DCP_GRAY_PACKED_A2A skipped: lane=%d failed (%s, coords=%s).",
                lane,
                reason,
                sub_coords,
            )
            return None
        lane_orders.append(order)
        coords_src = reason
    if len(set(lane_orders)) != 1:
        logger.warning(
            "TPU_DCP_GRAY_PACKED_A2A skipped: non-uniform lane_orders across "
            "lanes (coords_src=%s, unique=%d).",
            coords_src,
            len(set(lane_orders)),
        )
        return None
    return lane_orders[0]


def _gray_packed_a2a_ppermute(
    packed: Any, dcp_axis: str, gray_order: tuple[int, ...]
) -> Any:
    """Bidirectional 1-hop Gray-ring all_to_all on rank-ordered ``dcp_axis``."""
    import jax
    import jax.numpy as jnp

    world = len(gray_order)
    inv_gray = [0] * world
    for g_pos, rank in enumerate(gray_order):
        inv_gray[rank] = g_pos
    inv_gray_arr = jnp.asarray(inv_gray, dtype=jnp.int32)
    my_r = jax.lax.axis_index(dcp_axis)
    my_g = inv_gray_arr[my_r]

    n_fwd = world // 2
    n_bwd = (world - 1) // 2
    fwd_perm = [(gray_order[k], gray_order[(k + 1) % world]) for k in range(world)]
    bwd_perm = [(gray_order[(k + 1) % world], gray_order[k]) for k in range(world)]

    recv_slots: list[Any] = [None] * world
    recv_slots[0] = packed[my_g]

    if n_fwd > 0:
        fwd_buf = jnp.stack(
            [packed[(my_g + j + 1) % world] for j in range(n_fwd)], axis=0
        )
        for s in range(1, n_fwd + 1):
            fwd_buf = jax.lax.ppermute(fwd_buf, dcp_axis, fwd_perm)
            recv_slots[s] = fwd_buf[0]
            if s < n_fwd:
                fwd_buf = fwd_buf[1:]

    if n_bwd > 0:
        bwd_buf = jnp.stack(
            [packed[(my_g - j - 1) % world] for j in range(n_bwd)], axis=0
        )
        for s in range(1, n_bwd + 1):
            bwd_buf = jax.lax.ppermute(bwd_buf, dcp_axis, bwd_perm)
            recv_slots[world - s] = bwd_buf[0]
            if s < n_bwd:
                bwd_buf = bwd_buf[1:]

    recv_rel = jnp.stack(recv_slots, axis=0)
    src_delta = (my_g - inv_gray_arr) % world
    return recv_rel[src_delta]


def _gray_packed_a2a_merge_local(
    output: Any,
    lse: Any,
    *,
    dcp_axis: str,
    gray_order: tuple[int, ...] | None = None,
) -> tuple[Any, Any]:
    """Local body inside ``shard_map`` for single-mesh Gray packed merge."""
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
        raise TypeError(
            f"Unsupported lse/output dtype pair for packed A2A: "
            f"{lse.dtype} / {output.dtype}"
        )

    o_send = (
        output.reshape(num_tokens, world, local, vdim)
        .transpose(1, 2, 0, 3)
        .reshape(world, rows, vdim)
    )
    o_pad = (-rows) % 8
    o_rows = rows + o_pad
    o_arr = jnp.pad(o_send, ((0, 0), (0, o_pad), (0, 0))) if o_pad else o_send
    l_elems = rows * lse_words
    lse_rows = ((l_elems + vdim - 1) // vdim + 7) // 8 * 8
    l_pad = lse_rows * vdim - l_elems
    l_flat = jnp.pad(l_send, ((0, 0), (0, l_pad))) if l_pad else l_send
    l_rows = l_flat.reshape(world, lse_rows, vdim)

    packed = jnp.concatenate([o_arr, l_rows], axis=1)
    if gray_order is not None:
        recv = _gray_packed_a2a_ppermute(packed, dcp_axis, gray_order)
    else:
        recv = jax.lax.all_to_all(
            packed,
            axis_name=dcp_axis,
            split_axis=0,
            concat_axis=0,
            tiled=False,
        )

    o_recv = recv[:, :rows, :]
    l_raw = recv[:, o_rows:, :].reshape(world, lse_rows * vdim)[:, :l_elems]
    if lse_words == 2:
        l_f32 = jax.lax.bitcast_convert_type(l_raw.reshape(world, rows, 2), jnp.float32)
    else:
        l_f32 = l_raw.astype(jnp.float32)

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


def _build_gray_packed_a2a_op(
    mesh: Any,
    dcp_size: int,
    lane_axis: str,
    dcp_axis: str,
    ranks: tuple[int, ...],
    gray_order: tuple[int, ...],
) -> Any:
    """Build and cache the pallas.jax_op wrapping single-mesh Gray packed A2A."""
    key = (dcp_size, lane_axis, dcp_axis, ranks, id(mesh), gray_order)
    cached = _GRAY_PACKED_A2A_OP_CACHE.get(key)
    if cached is not None:
        return cached

    import jax
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    out_pspec = P((lane_axis, dcp_axis), None, None)
    lse_pspec = P((lane_axis, dcp_axis), None)

    def _op_fn(output, lse):
        return jax.shard_map(
            lambda out, lse_t: _gray_packed_a2a_merge_local(
                out, lse_t, dcp_axis=dcp_axis, gray_order=gray_order
            ),
            mesh=mesh,
            in_specs=(out_pspec, lse_pspec),
            out_specs=(out_pspec, lse_pspec),
            check_vma=False,
        )(output, lse)

    _op_fn.__annotations__ = {
        "output": jax.Array,
        "lse": jax.Array,
        "return": tuple[jax.Array, jax.Array],
    }

    same_cp_count = sum(1 for k in _GRAY_PACKED_A2A_OP_CACHE if k[0] == dcp_size)
    suffix = f"_{same_cp_count}" if same_cp_count else ""
    op = pallas.jax_op(
        f"pallas::dcp_packed_a2a_merge_cp{dcp_size}_gray{suffix}",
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
    _GRAY_PACKED_A2A_OP_CACHE[key] = op
    return op


def prebuild_gray_packed_a2a_op(group: Any | None) -> Any | None:
    """Prebuild single-mesh Gray packed A2A op on the rank-ordered DCP mesh.

    Avoids creating a second ``JAX Mesh`` by issuing bidirectional 1-hop
    ``lax.ppermute`` along ``gray_order`` directly on the existing
    rank-ordered ``dcp`` axis.
    """
    gray_order = _resolve_gray_lane_order(group)
    if gray_order is None:
        return None
    assert group is not None
    from vllm_torchtpu.distributed.dcp import (
        DCP_AXIS_NAME,
        DCP_LANE_AXIS_NAME,
        get_or_create_dcp_mesh,
    )

    mesh = get_or_create_dcp_mesh()
    ranks = tuple(int(r) for r in getattr(group, "ranks", ()))
    logger.info(
        "TPU_DCP_GRAY_PACKED_A2A armed (single-mesh ppermute): dcp_size=%d, "
        "gray_order=%s.",
        int(group.world_size),
        gray_order,
    )
    return _build_gray_packed_a2a_op(
        mesh,
        int(group.world_size),
        DCP_LANE_AXIS_NAME,
        DCP_AXIS_NAME,
        ranks,
        gray_order=gray_order,
    )


def cp_lse_gray_packed_a2a(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any | None,
    *,
    prebuilt_op: Any | None = None,
    max_tokens: int = _GRAY_PACKED_A2A_MAX_TOKENS,
    rs_dtype: torch.dtype | None = None,
    weight_in_out_dtype: bool = False,
    fallback_group: Any | None = None,
    rank_tensor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-mesh Gray packed A2A DCP merge via a prebuilt jax_op."""
    if group is None or int(group.world_size) == 1:
        return output, lse
    assert output.ndim == 3 and lse.shape == output.shape[:2], (
        f"Expected output [T, H, D] and lse [T, H], got {tuple(output.shape)} "
        f"and {tuple(lse.shape)}"
    )
    fb_group = fallback_group if fallback_group is not None else group
    if prebuilt_op is None or not (
        shape_variants.can_branch_on_token_count() and output.shape[0] <= max_tokens
    ):
        return cp_lse_ag_out_rs(
            output,
            lse,
            fb_group,
            return_lse=True,
            rs_dtype=rs_dtype,
            weight_in_out_dtype=weight_in_out_dtype,
            rank_tensor=rank_tensor,
        )
    if not (
        lse.dtype == output.dtype
        or (lse.dtype == torch.float32 and output.dtype == torch.bfloat16)
    ):
        return cp_lse_ag_out_rs(
            output,
            lse,
            fb_group,
            return_lse=True,
            rs_dtype=rs_dtype,
            weight_in_out_dtype=weight_in_out_dtype,
            rank_tensor=rank_tensor,
        )
    return prebuilt_op(output.contiguous(), lse.contiguous())
