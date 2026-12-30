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
"""

from __future__ import annotations

import inspect
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.dcp import get_dcp_group
from vllm_torchtpu.distributed.dcp_comm import cp_lse_ag_out_rs
from vllm_torchtpu.kernels.lse_rescale import (
    lse_rescale_quantize,
    quantize_head_major_pieces,
)
from vllm_torchtpu.kernels.mla.project_uv import (
    can_use_fused_project_uv,
    can_use_fused_project_uv_vmem,
    fused_project_uv,
    fused_project_uv_vmem,
)
from vllm_torchtpu.layers.core.quantization import quantize_tensor
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

if envs.TPU_DCP_MERGE_VSPACE_FUSED:
    # Registers the fused V-space operand ops at import, never in a trace.
    from vllm_torchtpu.layers.adapter import dcp_vspace  # noqa: F401


def all_gather_heads(q: torch.Tensor) -> torch.Tensor:
    """Widen a rank's query head slice to the whole DCP group's heads.

    DCP doesn't add a new parallel dimension—it borrows from TP. It
    reallocates dcp ways from heads to sequence positions, reducing
    head sharding from tp to tp // dcp.

    Args:
      q: `[num_tokens, tp_local_num_heads, dim]`, this rank's head slice.

    Returns:
      `[num_tokens, tp_local_num_heads * dcp_size, dim]`, identical
      on every rank. Returned unchanged without a DCP group.
    """
    group = get_dcp_group()
    if group is None or int(group.world_size) == 1:
        return q
    return group.all_gather(q.contiguous(), dim=1)


def all_gather_q_nope_pe_heads(
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_lora_rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused all-gather of `(ql_nope, q_pe)` across DCP ranks in a single call."""
    group = get_dcp_group()
    if group is None or int(group.world_size) == 1:
        return ql_nope, q_pe
    q_dcp = group.all_gather(torch.cat([ql_nope, q_pe], dim=-1), dim=1)
    return (
        q_dcp[..., :kv_lora_rank].contiguous(),
        q_dcp[..., kv_lora_rank:].contiguous(),
    )


_PROJECT_UV_OPS: dict[tuple[torch.dtype, bool, bool], Any] = {}


def _register_project_uv_op(out_name: str, scaled: bool, vmem: bool) -> None:
    j_dtype = jnp.dtype(out_name)
    t_dtype = getattr(torch, out_name)
    kernel = fused_project_uv_vmem if vmem else fused_project_uv

    if scaled:

        def fn(partial: jax.Array, w_uv: jax.Array, w_uv_scale: jax.Array) -> jax.Array:
            return kernel(partial, w_uv, w_uv_scale, out_dtype=j_dtype)

        def fake(
            partial: torch.Tensor, w_uv: torch.Tensor, w_uv_scale: torch.Tensor
        ) -> torch.Tensor:
            del w_uv_scale
            t, h, _ = partial.shape
            return torch.empty(
                (t, h, w_uv.shape[2]), dtype=t_dtype, device=partial.device
            )

    else:

        def fn(partial: jax.Array, w_uv: jax.Array) -> jax.Array:
            return kernel(partial, w_uv, None, out_dtype=j_dtype)

        def fake(partial: torch.Tensor, w_uv: torch.Tensor) -> torch.Tensor:
            t, h, _ = partial.shape
            return torch.empty(
                (t, h, w_uv.shape[2]), dtype=t_dtype, device=partial.device
            )

    op_name = (
        f"pallas::mla_project_uv_{out_name}"
        + ("_scaled" if scaled else "")
        + ("_vmem" if vmem else "")
    )
    op = pallas.jax_op(op_name, fn)
    op.register_fake(fake)
    _PROJECT_UV_OPS[(t_dtype, scaled, vmem)] = op


for _uv_out_name in ("bfloat16", "float32"):
    for _uv_scaled in (False, True):
        for _uv_vmem in (False, True):
            _register_project_uv_op(_uv_out_name, _uv_scaled, _uv_vmem)


def project_uv_heads(
    partial: torch.Tensor,
    w_uv: torch.Tensor,
    w_uv_scale: torch.Tensor | None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """`[T, N, kv_lora_rank]` partial -> `[T, N, v_head_dim]` in `out_dtype`,
    head n by W_UV[n].

    W_UV is linear and the merge weights are per (token, head), so projecting
    each partial before the merge gives the same result as projecting after.
    """
    if (
        envs.TPU_FUSED_PROJECT_UV
        and partial.device.type == "tpu"
        and partial.ndim == 3
        and w_uv.ndim == 3
        and partial.dtype == torch.bfloat16
        and w_uv.dtype in (torch.float8_e4m3fn, torch.bfloat16)
        and out_dtype in (torch.bfloat16, torch.float32)
        and can_use_fused_project_uv(
            partial.shape[0],
            partial.shape[1],
            partial.shape[2],
            w_uv.shape[2],
        )
    ):
        # Decode buckets keep the partial and the projection in VMEM.
        vmem = envs.TPU_FUSED_PROJECT_UV_VMEM and can_use_fused_project_uv_vmem(
            partial.shape[0],
            partial.shape[1],
            partial.shape[2],
            w_uv.shape[2],
            out_dtype.itemsize,
            w_uv.dtype.itemsize,
        )
        op = _PROJECT_UV_OPS[(out_dtype, w_uv_scale is not None, vmem)]
        p_c = partial if partial.is_contiguous() else partial.contiguous()
        w_c = w_uv if w_uv.is_contiguous() else w_uv.contiguous()
        if w_uv_scale is None:
            return op(p_c, w_c)
        s_c = w_uv_scale if w_uv_scale.is_contiguous() else w_uv_scale.contiguous()
        return op(p_c, w_c, s_c)

    if out_dtype != torch.float32 and w_uv_scale is None:
        # One MXU pass that writes the narrow dtype directly.
        out = torch.bmm(partial.transpose(0, 1), w_uv.to(partial.dtype))
        return out.transpose(0, 1).to(out_dtype)
    # f32 operands make bmm return f32 (out_dtype is ignored on TPU). bf16/fp8
    # convert exactly, so XLA still runs one bf16 MXU pass.
    out = torch.bmm(partial.transpose(0, 1).to(torch.float32), w_uv.to(torch.float32))
    if w_uv_scale is not None:
        out = out * w_uv_scale.to(torch.float32)
    return out.transpose(0, 1).to(out_dtype)


def merge_lse_partials_scatter_heads(
    output: torch.Tensor,
    lse: torch.Tensor,
    is_backbone: bool = True,
    wire_dtype: torch.dtype | None = None,
    query_start_loc: torch.Tensor | None = None,
    w_uv: torch.Tensor | None = None,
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
    `merge_lse_partials_all_to_all`, which gives the same result. With
    TPU_DCP_MERGE_CHUNKED=n, the backbone's steps of at least
    TPU_DCP_MERGE_CHUNKED_MIN_TOKENS tokens run the reduce-scatter merge as n
    token chunks (`_merge_chunked`), which gives the same per-row result.

    Args:
      output: `[num_tokens, tp_local_num_heads * dcp_size, kv_lora_rank]`,
        this rank's partial.
      lse: `[num_tokens, tp_local_num_heads * dcp_size]`, the matching log-sum-exps.
        Entries are `-inf` for tokens this rank owns none of the top-k for;
        such a rank was still fed a dummy key (the kernel requires
        `kv_len >= 1`) and its output must not be weighted in.
      is_backbone: True if the caller is the backbone, the only model that is
        traced separately per token bucket. Only then may the merge compare
        the token count to TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS (or
        TPU_DCP_MERGE_CHUNKED_MIN_TOKENS), since that comparison is fixed at
        trace time. Pass False from the MTP drafter,
        which is traced once for every bucket: it always takes the
        reduce-scatter, exactly as with TPU_DCP_LSE_MERGE_A2A unset.
      query_start_loc: the step's `[num_reqs + 1]` query starts, padded with
        the real token count (so its last entry is that count). With
        TPU_DCP_LSE_MERGE_A2A_REAL_ROWS the packed all-to-all sends only the
        real tokens' rows; None keeps every padded row.
      w_uv: the group's W_UV `[heads, kv_lora_rank, v_head_dim]`, on steps
        where `online_uv_combine_applies`: `output` is then the latent
        partial and the online combine projects it per head before the
        exchange, returning `[num_tokens, tp_local_num_heads, v_head_dim]`.

    Returns:
      `[num_tokens, tp_local_num_heads, kv_lora_rank]` in `output.dtype` --
      this rank's head slice of the whole-context result.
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
    # A W_UV-projected f32 partial still crosses in the attention dtype.
    narrow = envs.TPU_DCP_RS_OUT_PRECISION and is_backbone
    combine_dtype = (wire_dtype or output.dtype) if narrow else output.dtype
    if w_uv is not None:
        if not online_uv_combine_applies(
            output.shape[0],
            is_backbone,
            num_heads=output.shape[1],
            partial_dtype=output.dtype,
            w_uv=w_uv,
            w_uv_scale=None,
            wire_dtype=wire_dtype,
        ):
            raise ValueError("w_uv is taken only where online_uv_combine_applies")
        return _retain_rank(
            merge_lse_partials_online_combine(
                output, lse, group, query_start_loc=query_start_loc, w_uv=w_uv
            )
        )
    if online_lse_combine_applies(
        output.shape[0],
        is_backbone,
        num_heads=output.shape[1],
        vdim=output.shape[2],
        combine_dtype=combine_dtype,
    ):
        part_bf16 = (
            output if output.dtype == torch.bfloat16 else output.to(torch.bfloat16)
        )
        merged = _retain_rank(
            merge_lse_partials_online_combine(
                part_bf16, lse, group, query_start_loc=query_start_loc
            )
        )
        return merged.to(output.dtype)

    if (
        envs.TPU_DCP_LSE_MERGE_A2A
        and is_backbone
        and output.shape[0] <= envs.TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS
    ):
        return _retain_rank(
            merge_lse_partials_all_to_all(
                output,
                lse,
                group,
                send_dtype=wire_dtype if narrow else None,
                query_start_loc=query_start_loc,
            )
        )

    # The drafter cannot compare the token count in torch, but JAX exports
    # each of its buckets at a concrete shape: one op picks the exchange
    # there (TPU_MTP_DCP_MERGE_SIZED).
    if (
        envs.TPU_MTP_DCP_MERGE_SIZED
        and not is_backbone
        and output.element_size() == 2
        and int(group.world_size) in _SIZED_MERGE_OPS
    ):
        return _SIZED_MERGE_OPS[int(group.world_size)](output, lse)

    rs_dtype = (wire_dtype or output.dtype) if narrow else None
    # Same trace-time rule as above: only the backbone may split by size.
    chunks = _merge_chunks(output.shape[0]) if is_backbone else 1
    if chunks > 1:
        return _retain_rank(
            _merge_chunked(output, lse, group, chunks, rs_dtype=rs_dtype)
        )
    return _retain_rank(cp_lse_ag_out_rs(output, lse, group, rs_dtype=rs_dtype))


def vspace_fused_applies(
    num_tokens: int,
    is_backbone: bool,
    *,
    num_heads: int | None = None,
    vdim: int = 128,
    combine_dtype: torch.dtype | None = None,
) -> bool:
    """TPU_DCP_MERGE_VSPACE_FUSED: whether this step's merge is
    the chunked reduce-scatter merge with the heads-major weighted operand,
    so the operand can be built in V space by `dcp_vspace` (#1935 trial 6's
    TPU_DCP_MERGE_VSPACE). Fixed at trace time; every comparison here is one
    `merge_lse_partials_scatter_heads` already makes for the same bucket. The
    MTP drafter never takes it."""
    if not envs.TPU_DCP_MERGE_VSPACE_FUSED or not is_backbone:
        return False
    if envs.TPU_DCP_MERGE_RS_BF16 == 2:
        return False
    group = get_dcp_group()
    if group is None or int(group.world_size) == 1:
        return False
    eff_dtype = (
        combine_dtype
        if combine_dtype is not None
        else (
            torch.bfloat16
            if (envs.TPU_DCP_RS_OUT_PRECISION and is_backbone)
            else torch.float32
        )
    )
    if online_lse_combine_applies(
        num_tokens,
        is_backbone,
        num_heads=num_heads,
        vdim=vdim,
        combine_dtype=eff_dtype,
    ):
        return False
    if (
        envs.TPU_DCP_LSE_MERGE_A2A
        and num_tokens <= envs.TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS
    ):
        return False
    return _merge_chunks(num_tokens) > 1


# The attention layer's attribute naming o_proj's fp8 dtype where o_proj takes
# the V-space merge pre-quantized (TPU_DCP_MERGE_VSPACE_PREQUANT; set by
# mla_attention_op.arm_oproj_prequant).
OPROJ_PREQUANT_DTYPE_ATTR = "_tpu_oproj_prequant_dtype"


class QuantizedMerge(NamedTuple):
    """The V-space merge handed to o_proj already quantized per token
    (`merge_lse_partials_scatter_heads_vspace` with `quant_dtype`): `q`
    `[T, H / world * V]` and its f32 `scale` `[T, 1]`, as o_proj's own
    activation quant would compute them from the merged `[T, H / world, V]`."""

    q: torch.Tensor
    scale: torch.Tensor


class QuantizedMergeChunks(NamedTuple):
    """`QuantizedMerge` split by token chunk (TPU_PREFILL_OPROJ_AR_CHUNKS):
    each part quantizes only its own merge pieces' rows, so o_proj and its
    all-reduce can start on a part while the later pieces still merge."""

    parts: tuple[QuantizedMerge, ...]


def merge_lse_partials_scatter_heads_vspace(
    output: torch.Tensor,
    lse: torch.Tensor,
    w_uv: torch.Tensor,
    w_uv_scale: torch.Tensor | None,
    wire_dtype: torch.dtype | None = None,
    quant_dtype: torch.dtype | None = None,
    oproj_chunks: int = 1,
) -> torch.Tensor | QuantizedMerge | QuantizedMergeChunks:
    """`merge_lse_partials_scatter_heads` on a bucket `vspace_fused_applies`
    takes, merging in V space: every chunk projects this rank's latent
    partial `[T, H, C]` through W_UV `[H, C, V]` for all `H` heads, weights it
    and reduce-scatters the V-wide result. Returns `[T, H / world, V]`, this
    rank's heads already through W_UV.

    `quant_dtype` (o_proj's fp8 weight dtype; `vspace_prequant_applies`):
    return the merge quantized per token for o_proj instead, built from the
    chunks' head-major reduce-scatter outputs in one pass, so the merge's
    head-major -> token-major copies and o_proj's own amax and convert passes
    over the bf16 result go away. Bit for bit o_proj's own quant.
    `oproj_chunks` > 1: that quant split into token chunks of whole merge
    pieces (`_join_pieces`)."""
    group = get_dcp_group()
    narrow = envs.TPU_DCP_RS_OUT_PRECISION
    rs_dtype = (wire_dtype or output.dtype) if narrow else None
    chunks = _merge_chunks(output.shape[0])
    tokens, heads, latent = output.shape
    if output.dtype == torch.bfloat16 and lse_rs_applies(
        tokens, chunks, heads, latent, w_uv.shape[-1], w_uv.element_size()
    ):
        assert quant_dtype is None, "vspace_prequant_applies excludes the lse RS"
        return _retain_rank(_merge_lse_rs(output, lse, w_uv, w_uv_scale, chunks))
    merged = _merge_chunked(
        output,
        lse,
        group,
        chunks,
        rs_dtype=rs_dtype,
        vspace=(w_uv, w_uv_scale),
        quant_dtype=quant_dtype,
        oproj_chunks=oproj_chunks,
    )
    if isinstance(merged, QuantizedMergeChunks):
        *head, last = merged.parts
        return QuantizedMergeChunks(
            (*head, QuantizedMerge(last.q, _retain_rank(last.scale)))
        )
    if isinstance(merged, QuantizedMerge):
        return QuantizedMerge(merged.q, _retain_rank(merged.scale))
    return _retain_rank(merged)


def vspace_prequant_applies(
    output: torch.Tensor,
    w_uv: torch.Tensor,
    wire_dtype: torch.dtype | None,
    quant_dtype: torch.dtype | None,
) -> bool:
    """Whether `merge_lse_partials_scatter_heads_vspace` can hand this
    bucket to o_proj quantized (TPU_DCP_MERGE_VSPACE_PREQUANT): a chunked
    V-space merge (not the lse reduce-scatter) whose reduce-scatter wire is
    the partial's bf16, so the pieces are the values o_proj would quantize.
    Fixed at trace time on the static bucket size."""
    if quant_dtype is None or not envs.TPU_DCP_MERGE_VSPACE_PREQUANT:
        return False
    tokens, heads, latent = output.shape
    chunks = _merge_chunks(tokens)
    if output.dtype != torch.bfloat16 or lse_rs_applies(
        tokens, chunks, heads, latent, w_uv.shape[-1], w_uv.element_size()
    ):
        return False
    rs_dtype = (wire_dtype or output.dtype) if envs.TPU_DCP_RS_OUT_PRECISION else None
    wire = torch.bfloat16 if envs.TPU_DCP_MERGE_RS_BF16 == 1 else rs_dtype
    group = get_dcp_group()
    return (
        chunks > 1
        and chunks in _PREQUANT_OPS
        and wire == torch.bfloat16
        and group is not None
        and heads % int(group.world_size) == 0
        and (tokens // chunks) % 16 == 0
        and w_uv.shape[-1] % 128 == 0
    )


# The log-sum-exp reduce-scatter ops over the DCP mesh (TPU_DCP_MERGE_LSE_RS),
# keyed by whether W_UV has a scale; built at model build
# (`prebuild_lse_reduce_scatter`), never inside a trace. Empty when the switch
# is off or the mesh is not a 2x2x2 or 2x2x1 slice of 2-core chips.
_LSE_RS_OPS: dict = {}
_LSE_RS_WORLD = 0
# Attention outputs each op takes; a bucket of fewer chunks repeats its last.
_LSE_RS_O_PARTS = 4


def lse_rs_applies(
    num_tokens: int, chunks: int, heads: int, latent: int, vdim: int, w_bytes: int = 1
) -> bool:
    """TPU_DCP_MERGE_LSE_RS: whether this V-space bucket's merge runs as one
    log-sum-exp reduce-scatter call. Fixed at trace time on the static bucket
    size; only the backbone's buckets reach the V-space merge. The kernel
    rounds every partial sum to bf16, as the reduce-scatter of
    TPU_DCP_MERGE_RS_BF16=1 does, so it takes only that merge's place."""
    from vllm_torchtpu.kernels.experimental import lse_reduce_scatter

    cap = envs.TPU_DCP_MERGE_LSE_RS_MAX_TOKENS
    if envs.TPU_DCP_MERGE_RS_BF16 != 1:
        return False
    if not _LSE_RS_OPS or (cap and num_tokens > cap):
        return False
    return (
        heads % _LSE_RS_WORLD == 0
        and chunks <= _LSE_RS_O_PARTS
        and num_tokens % chunks == 0
        and (num_tokens // chunks) % lse_reduce_scatter.CHUNK_TOKENS == 0
        and lse_reduce_scatter.chunks_supports(
            num_tokens, heads, latent, vdim, w_bytes, cores=_LSE_RS_WORLD
        )
    )


def _merge_lse_rs(
    output: torch.Tensor,
    lse: torch.Tensor,
    w_uv: torch.Tensor,
    w_uv_scale: torch.Tensor | None,
    chunks: int,
) -> torch.Tensor:
    """`merge_lse_partials_scatter_heads_vspace` by the log-sum-exp
    reduce-scatter: it projects this rank's partial `[T, H, C]` through W_UV
    for every head, unweighted, and merges the ranks' projections by their
    log-sum-exps on the way. Takes the attention calls' `chunks` outputs as
    separate operands. Returns `[T, H / world, V]` in `output.dtype`."""
    heads, vdim = output.shape[1], w_uv.shape[-1]
    span = output.shape[0] // chunks
    parts = [output[c * span : (c + 1) * span] for c in range(chunks)]
    parts += parts[-1:] * (_LSE_RS_O_PARTS - chunks)
    args = (*parts, w_uv)
    if w_uv_scale is not None:
        scale = w_uv_scale.to(torch.float32).reshape(heads, -1).expand(heads, vdim)
        args += (scale.contiguous(),)
    op = _LSE_RS_OPS[w_uv_scale is not None]
    merged = op(*args, lse.to(torch.float32).contiguous(), _DCP_RANK)
    return merged.transpose(0, 1).to(output.dtype)


def prebuild_lse_reduce_scatter(world: int) -> None:
    """Build (register) the log-sum-exp reduce-scatter ops for a DCP group of
    `world` ranks at model build, not inside a trace (TPU_DCP_MERGE_LSE_RS).
    Collective: every rank reports its chip place. Leaves them unbuilt, with
    the reason logged, when the DCP mesh is not a 2x2x2 or 2x2x1 slice of
    2-core chips with one lane."""
    global _DCP_RANK, _LSE_RS_WORLD
    if _LSE_RS_WORLD:
        return
    _LSE_RS_WORLD = world
    from vllm_torchtpu.distributed.dcp import (
        DCP_LANE_AXIS_NAME,
        dcp_rank_operand,
        get_or_create_dcp_mesh,
    )
    from vllm_torchtpu.kernels.experimental import rotated_collectives
    from vllm_torchtpu.logger import init_logger

    logger = init_logger(__name__)
    mesh = get_or_create_dcp_mesh()
    try:
        places = _dcp_chip_places(mesh)
        rotated_collectives.Layout(places)
        if mesh.shape.get(DCP_LANE_AXIS_NAME, 1) != 1:
            raise ValueError(f"the DCP mesh {dict(mesh.shape)} has more than one lane")
    except (RuntimeError, ValueError) as e:
        logger.warning("TPU_DCP_MERGE_LSE_RS: %s; the lse all-gather merge", e)
        return
    _DCP_RANK = dcp_rank_operand(torch.device("tpu"))
    for scaled in (False, True):
        _LSE_RS_OPS[scaled] = _build_lse_reduce_scatter(world, mesh, places, scaled)
    logger.info(
        "TPU_DCP_MERGE_LSE_RS: the V-space merge reduce-scatters with log-sum-exps "
        "as rotated halving-doubling over %s",
        places,
    )


def _dcp_chip_places(mesh) -> list:
    """(chip coords, core on chip) per DCP rank, checked against the mesh's
    devices in DCP order. Collective over the DCP group."""
    import torch.distributed as dist

    group = get_dcp_group()
    assert group is not None
    device = jax.local_devices()[0]
    mine = dict(
        rank=int(group.rank_in_group),
        id=int(device.id),
        coords=tuple(getattr(device, "coords", None) or ()),
        core=getattr(device, "core_on_chip", None),
    )
    seen: list[Any] = [None] * int(group.world_size)
    dist.all_gather_object(seen, mine, group=group.cpu_group)
    seen = sorted(seen, key=lambda s: s["rank"])
    ids = [int(d.id) for d in mesh.devices.reshape(-1)]
    if [s["id"] for s in seen] != ids:
        raise RuntimeError(
            f"the DCP ranks' devices {seen} are not the DCP mesh's devices {ids}"
        )
    return [(s["coords"], s["core"]) for s in seen]


def _o_parts_signature(rest: tuple[str, ...], annotation) -> inspect.Signature:
    """The fixed signature (o0, ..., o3, *rest) of the op, every parameter
    and the result of type `annotation`: a torch custom op takes no varargs."""
    names = [f"o{a}" for a in range(_LSE_RS_O_PARTS)] + list(rest)
    params = [
        inspect.Parameter(
            n, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=annotation
        )
        for n in names
    ]
    return inspect.Signature(params, return_annotation=annotation)


def _build_lse_reduce_scatter(world: int, mesh, places, scaled: bool):
    import numpy as np
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME
    from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op
    from vllm_torchtpu.kernels.experimental import rotated_collectives
    from vllm_torchtpu.kernels.experimental.lse_reduce_scatter import (
        lse_matmul_reduce_scatter_chunks,
    )

    o_parts = _LSE_RS_O_PARTS
    table = np.asarray(rotated_collectives.peer_table(places, "reduce_scatter"))
    other_ids = {a: 0 for a in mesh.axis_names if a != DCP_AXIS_NAME}
    spec = P(DCP_AXIS_NAME)
    weight_specs = (P(), P()) if scaled else (P(),)
    specs = (spec,) * o_parts + weight_specs + (spec, spec)
    rest = ("w", "scale", "lse", "rank") if scaled else ("w", "lse", "rank")

    def body(*args):
        o, (w, *rest_) = args[:o_parts], args[o_parts:]
        scale, lse, rank = rest_ if scaled else (None, *rest_)
        return lse_matmul_reduce_scatter_chunks(
            o,
            w,
            scale,
            lse,
            rank,
            jnp.asarray(table),
            axis=DCP_AXIS_NAME,
            other_ids=other_ids,
            native_fp8_w=envs.TPU_LSE_RS_NATIVE_FP8_WEIGHT,
        )

    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=spec, check_vma=False
    )

    def fn(*args):
        return sharded(*args)

    def fake(*args):
        o, w, lse = args[0], args[o_parts], args[-2]
        return o.new_empty(
            (o.shape[1] // _LSE_RS_WORLD, lse.shape[0], w.shape[-1]),
            dtype=torch.bfloat16,
        )

    # The op registry types the torch schema from the signature, and a
    # ``*args`` one carries no operand count.
    # pyrefly: ignore[missing-attribute]
    fn.__signature__ = _o_parts_signature(rest, jax.Array)
    # pyrefly: ignore[missing-attribute]
    fake.__signature__ = _o_parts_signature(rest, torch.Tensor)
    variant = "scaled" if scaled else "plain"
    return sharded_jax_op(
        f"pallas::dcp_lse_matmul_reduce_scatter_{world}_{variant}_chunks",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=spec,
        fake=fake,
    )


def _merge_chunks(num_tokens: int) -> int:
    """How many token chunks `TPU_DCP_MERGE_CHUNKED` splits this bucket's
    merge into: 1 (unsplit) unless the bucket reaches
    `TPU_DCP_MERGE_CHUNKED_MIN_TOKENS` and splits into equal chunks whose
    length is a multiple of 8 (the f32 sublane tile).

    TPU_DCP_MERGE_CHUNKED_SMALL=m (>= 2): the buckets that gather their lse
    once (TPU_DCP_MERGE_CHUNKED_LSE_AG, at most
    TPU_DCP_MERGE_CHUNKED_LSE_AG_MAX_TOKENS tokens: c1k, c2k) split into m
    chunks instead. The comparison is the one `_lse_gathered_once` already
    makes for the same bucket, so no new shape guard; JAX (the kernel's merge
    pieces) calls this with the static row count and gets the same answer."""
    chunks = envs.TPU_DCP_MERGE_CHUNKED
    if chunks <= 1 or not (
        num_tokens > envs.bucket_gate_edge(envs.TPU_DCP_MERGE_CHUNKED_MIN_TOKENS)
    ):
        return 1
    small = envs.TPU_DCP_MERGE_CHUNKED_SMALL
    if small >= 2 and _lse_gathered_once(num_tokens):
        chunks = small
    if num_tokens % (8 * chunks):
        return 1
    return chunks


def _merge_chunked(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any,
    chunks: int,
    rs_dtype: torch.dtype | None = None,
    vspace: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    quant_dtype: torch.dtype | None = None,
    oproj_chunks: int = 1,
) -> torch.Tensor | QuantizedMerge | QuantizedMergeChunks:
    """The reduce-scatter merge (`cp_lse_ag_out_rs`) over `chunks`
    independent token chunks. `vspace` (TPU_DCP_MERGE_VSPACE_FUSED):
    `(W_UV, scale)` over every head; the result is `[T, H / world, V]`, or
    with `quant_dtype` its per-token quant in `oproj_chunks` parts
    (`_join_pieces`).

    Every token's merge depends on its own row alone (the lse all-gather,
    logsumexp, weight and reduce-scatter sum all run per token), so splitting
    the token axis changes no per-row arithmetic: each chunk gathers its own
    rows' lse, weights them and reduce-scatters them exactly as the unsplit
    merge does. What changes is the schedule. The f32 reduce-scatter is a
    SparseCore-offloaded async collective while the lse gather and the weight
    multiply are TensorCore work, so chunk `k`'s reduce-scatter can run under
    chunk `k + 1`'s gather and multiply instead of after all of them.
    """
    step = output.shape[0] // chunks
    if _lse_gathered_once(output.shape[0]):
        return _merge_chunked_lse_gathered(
            output,
            lse,
            group,
            chunks,
            rs_dtype,
            vspace=vspace,
            quant_dtype=quant_dtype,
            oproj_chunks=oproj_chunks,
        )
    if envs.TPU_DCP_MERGE_RS_BF16 or envs.TPU_DCP_MERGE_WEIGHTED_HM or vspace:
        # `cp_lse_ag_out_rs` op for op, except the scatter-sum's wire dtype
        # (RS_BF16) and/or the heads-major operand (WEIGHTED_HM).
        lse_f32 = lse.to(torch.float32)
        gather_lse = _gather_lse_row_pairs if _lse_row_pairs(vspace) else _gather_lse
        pieces: list[torch.Tensor] = []
        for c in range(chunks):
            pieces.append(
                _weighted_reduce_scatter(
                    output,
                    lse_f32[c * step : (c + 1) * step],
                    gather_lse(lse_f32[c * step : (c + 1) * step], group),
                    group,
                    rs_dtype,
                    vspace=vspace,
                    piece=(c, chunks),
                    head_major=quant_dtype is not None,
                )
            )
        return _join_pieces(pieces, quant_dtype, oproj_chunks)
    pieces = [
        cp_lse_ag_out_rs(
            output[c * step : (c + 1) * step],
            lse[c * step : (c + 1) * step],
            group,
            rs_dtype=rs_dtype,
        )
        for c in range(chunks)
    ]
    return torch.cat(pieces, dim=0)


def _lse_gathered_once(num_tokens: int) -> bool:
    """Whether `TPU_DCP_MERGE_CHUNKED_LSE_AG` applies to this chunked bucket
    (fixed at trace time; only the backbone chunks)."""
    cap = envs.TPU_DCP_MERGE_CHUNKED_LSE_AG_MAX_TOKENS
    return bool(envs.TPU_DCP_MERGE_CHUNKED_LSE_AG) and (cap <= 0 or num_tokens <= cap)


def _lse_row_pairs(vspace: Any) -> bool:
    """Whether the V-space merge gathers its lse as row pairs
    (TPU_DCP_MERGE_LSE_ROW_PAIRS)."""
    return vspace is not None and bool(envs.TPU_DCP_MERGE_LSE_ROW_PAIRS)


def _gather_lse(lse_f32: torch.Tensor, group: Any) -> torch.Tensor:
    """`[T, H]` f32 -> `[world, T, H]`: every rank's lse rows (the gather
    `cp_lse_ag_out_rs` runs)."""
    return group.all_gather(lse_f32.unsqueeze(0).contiguous(), dim=0)


def _gather_lse_row_pairs(lse_f32: torch.Tensor, group: Any) -> torch.Tensor:
    """`_gather_lse` with rows 2i and 2i + 1 sent side by side as
    `[T / 2, 2H]`, so no lane of a 128-lane tile row is padding; the result
    is the same."""
    torch._check_not_implemented(
        lse_f32.shape[0] % 2 == 0,
        lambda: "TPU_DCP_MERGE_LSE_ROW_PAIRS gathers rows in pairs and needs "
        "an even row count per merge chunk; turn it off for this bucket size",
    )
    heads = lse_f32.shape[1]
    shard = lse_f32.reshape(-1, 2 * heads).contiguous()
    gathered = group.all_gather(shard.unsqueeze(0), dim=0)
    return gathered.reshape(gathered.shape[0], -1, heads)


def _row_block(output: torch.Tensor, piece: tuple[int, int]) -> torch.Tensor:
    """Row block `index` of `count` equal ones of `output`, `piece = (index,
    count)`."""
    index, count = piece
    step = output.shape[0] // count
    return output[index * step : (index + 1) * step]


def _weighted_reduce_scatter(
    output: torch.Tensor,
    lse_f32: torch.Tensor,
    lses: torch.Tensor,
    group: Any,
    rs_dtype: torch.dtype | None = None,
    vspace: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    piece: tuple[int, int] = (0, 1),
    head_major: bool = False,
) -> torch.Tensor:
    """`cp_lse_ag_out_rs` after its lse gather, op for op, on `output`'s row
    block `piece` (`_row_block`): `lses` is `[world, T, H]` for exactly those
    `T` rows. `vspace` (TPU_DCP_MERGE_VSPACE_FUSED): the operand is built in
    V space, reading the rows in place; `head_major` keeps the
    reduce-scatter's `[H / world, T, V]` (`_weighted_reduce_scatter_vspace`)."""
    merged_lse = torch.logsumexp(lses, dim=0)
    if vspace is not None:
        weight = torch.exp(lse_f32 - merged_lse)
        return _weighted_reduce_scatter_vspace(
            output, weight, vspace, group, rs_dtype, piece=piece, head_major=head_major
        )
    assert not head_major, "head_major is the V-space merge's"
    output = _row_block(output, piece)
    # The heads-major operand feeds the f32 or the bf16 (RS_BF16=1)
    # reduce-scatter; RS_BF16=2's all-to-all keeps the tokens-major operand.
    if (
        envs.TPU_DCP_MERGE_WEIGHTED_HM
        and envs.TPU_DCP_MERGE_RS_BF16 != 2
        and output.shape[0] * max(int(envs.TPU_DCP_MERGE_CHUNKED), 1)
        > envs.bucket_gate_edge(envs.TPU_DCP_MERGE_WEIGHTED_HM_MIN_TOKENS)
    ):
        return _weighted_reduce_scatter_heads_major(
            output, lse_f32, merged_lse, group, rs_dtype
        )
    # where, not *: a zero-weight partial may be NaN (NaN * 0 = NaN).
    weight = torch.exp(lse_f32 - merged_lse).unsqueeze(-1)
    weighted = output.to(torch.float32) * weight
    weighted = torch.where(weight > 0, weighted, torch.zeros_like(weighted))
    return _scatter_sum(weighted, group, rs_dtype).to(output.dtype)


def _scatter_sum(
    weighted: torch.Tensor, group: Any, rs_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Sum `[T, H, V]` f32 `weighted` over the ranks and keep this rank's
    head block `[T, H / world, V]`: the merge's reduce-scatter.

    `TPU_DCP_MERGE_RS_BF16` (not bitwise) sends the weighted partial in bf16:
    1 reduce-scatters it in bf16 (the collective accumulates in bf16); 2
    exchanges the same bf16 bytes by all-to-all and sums the received ranks
    locally in f32. Either halves the bytes of the f32 reduce-scatter.
    Unset, the reduce-scatter runs in `rs_dtype` (TPU_DCP_RS_OUT_PRECISION),
    as `cp_lse_ag_out_rs` does; None keeps f32.
    """
    mode = envs.TPU_DCP_MERGE_RS_BF16
    if mode == 1:
        return group.reduce_scatter(weighted.to(torch.bfloat16).contiguous(), dim=1)
    if mode == 2:
        world = int(group.world_size)
        tokens, heads, vdim = weighted.shape
        send = (
            weighted.to(torch.bfloat16)
            .reshape(tokens, world, heads // world, vdim)
            .transpose(0, 1)
        )
        return _all_to_all(send, group).to(torch.float32).sum(dim=0)
    if rs_dtype is not None:
        weighted = weighted.to(rs_dtype)
    return group.reduce_scatter(weighted.contiguous(), dim=1)


def _weighted_reduce_scatter_vspace(
    output: torch.Tensor,
    weight: torch.Tensor,
    vspace: tuple[torch.Tensor, torch.Tensor | None],
    group: Any,
    rs_dtype: torch.dtype | None = None,
    piece: tuple[int, int] = (0, 1),
    head_major: bool = False,
) -> torch.Tensor:
    """`[N, H, C]` partial, f32 `[T, H]` weights of its row block `piece`
    (`_row_block`), `(W_UV [H, C, V], scale)` -> this rank's
    `[T, H / world, V]`: the sum over ranks of
    `where(w > 0, (o_h @ W_UV_h) * w, 0)`, reduce-scattered over heads, with
    the operand built heads-major in one computation (TPU_DCP_MERGE_VSPACE_FUSED).
    The kernel reads the block's rows in place: slicing them here would make
    XLA copy each block out of the partial before the call.
    Wire dtype as `_weighted_reduce_scatter_heads_major`'s. `head_major`
    returns the reduce-scatter's own `[H / world, T, V]` in the wire dtype."""
    w_uv, w_uv_scale = vspace
    wire = torch.bfloat16 if envs.TPU_DCP_MERGE_RS_BF16 == 1 else rs_dtype
    wire = wire or torch.float32
    if output.device.type == "tpu":
        from vllm_torchtpu.layers.adapter.dcp_vspace import vspace_weighted_heads_major

        x = vspace_weighted_heads_major(output, weight, w_uv, w_uv_scale, wire, *piece)
    else:
        output = _row_block(output, piece)
        # The same arithmetic in torch (host tests): o's dtype operands, f32
        # accumulation, the weight on the f32 product, one rounding.
        v = torch.bmm(
            output.transpose(0, 1).to(torch.float32),
            w_uv.to(output.dtype).to(torch.float32),
        )
        if w_uv_scale is not None:
            v = v * w_uv_scale.to(torch.float32).reshape(v.shape[0], 1, -1)
        w = weight.to(torch.float32).transpose(0, 1).unsqueeze(-1)
        x = torch.where(w > 0, v * w, torch.zeros_like(v)).to(wire)
    scattered = group.reduce_scatter(x.contiguous(), dim=0)
    if head_major:
        return scattered
    return scattered.transpose(0, 1).to(output.dtype)


# Two parts lost to one in an attention-tail microbenchmark (+5..+11 us per
# layer at T=4096, j-e263bd5f): the first part's all-reduce has nothing to hide
# under but the second part's o_proj, and the split costs its own passes.
_MIN_OPROJ_PARTS = 4


def _join_pieces(
    pieces: list[torch.Tensor],
    quant_dtype: torch.dtype | None,
    oproj_chunks: int = 1,
) -> torch.Tensor | QuantizedMerge | QuantizedMergeChunks:
    """The chunked merge's result from its chunks' outputs: concatenated, or
    with `quant_dtype` the head-major pieces quantized per token for o_proj
    in one pass (`quantize_head_major_pieces`). `oproj_chunks` > 1 quantizes
    each run of len(pieces) / k consecutive pieces on its own, k =
    gcd(oproj_chunks, len(pieces)), when k >= _MIN_OPROJ_PARTS; the quant is
    per token, so every part is bit for bit its rows of the one-pass quant."""
    if quant_dtype is None:
        return torch.cat(pieces, dim=0)
    dtype = str(quant_dtype).removeprefix("torch.")
    parts = math.gcd(oproj_chunks, len(pieces))
    if parts >= _MIN_OPROJ_PARTS:
        per = len(pieces) // parts
        return QuantizedMergeChunks(
            tuple(
                QuantizedMerge(
                    *_PREQUANT_OPS[per](*pieces[i * per : (i + 1) * per], dtype)
                )
                for i in range(parts)
            )
        )
    q, scale = _PREQUANT_OPS[len(pieces)](*pieces, dtype)
    return QuantizedMerge(q, scale)


def _prequant_signature(pieces: int, annotation) -> inspect.Signature:
    """(p0, ..., p{pieces - 1}, out_dtype): a torch custom op takes no varargs."""
    params = [
        inspect.Parameter(
            f"p{i}", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=annotation
        )
        for i in range(pieces)
    ]
    params.append(
        inspect.Parameter(
            "out_dtype", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=str
        )
    )
    return inspect.Signature(params, return_annotation=tuple[annotation, annotation])


def _register_prequant(pieces: int):
    def fn(*args):
        return tuple(quantize_head_major_pieces(args[:-1], args[-1]))

    def fake(*args):
        parts, out_dtype = args[:-1], args[-1]
        heads, rows, dim = parts[0].shape
        tokens = rows * len(parts)
        return (
            parts[0].new_empty((tokens, heads * dim), dtype=getattr(torch, out_dtype)),
            parts[0].new_empty((tokens, 1), dtype=torch.float32),
        )

    # The op registry types the torch schema from the signature.
    # pyrefly: ignore[missing-attribute]
    fn.__signature__ = _prequant_signature(pieces, jax.Array)
    # pyrefly: ignore[missing-attribute]
    fake.__signature__ = _prequant_signature(pieces, torch.Tensor)
    op = pallas.jax_op(f"pallas::quantize_head_major_pieces_{pieces}", fn)
    op.register_fake(fake)
    return op


# Chunk count -> the per-token quant of the chunked V-space merge for o_proj
# (TPU_DCP_MERGE_VSPACE_PREQUANT); registered at import, never in a trace.
_PREQUANT_OPS = {pieces: _register_prequant(pieces) for pieces in (1, 2, 4, 8)}


def _weighted_reduce_scatter_heads_major(
    output: torch.Tensor,
    lse_f32: torch.Tensor,
    merged_lse: torch.Tensor,
    group: Any,
    rs_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """`_weighted_reduce_scatter`'s weight multiply and reduce-scatter with the
    operand built heads-major (`TPU_DCP_MERGE_WEIGHTED_HM`) by the same
    Pallas kernel `cp_lse_ag_out_rs` uses (`kernels/lse_rescale.py`), so no
    relayout copy -- TensorCore or SparseCore data-format -- sits between the
    weights and the reduce-scatter.

    The wire dtype is `cp_lse_ag_out_rs`'s: `rs_dtype`
    (TPU_DCP_RS_OUT_PRECISION), else f32; `TPU_DCP_MERGE_RS_BF16=1` makes it
    bf16 (each f32 product rounded once, as `_scatter_sum`'s
    `.to(bfloat16)`), the RS_BF16 merge, heads-major.
    """
    wire = torch.bfloat16 if envs.TPU_DCP_MERGE_RS_BF16 == 1 else rs_dtype
    if output.device.type == "tpu":
        from vllm_torchtpu.distributed.dcp_comm import _lse_rescale_head_major

        name = str(wire or torch.float32).removeprefix("torch.")
        x = _lse_rescale_head_major(output, lse_f32, merged_lse, name)
    else:
        w = torch.exp(lse_f32 - merged_lse).transpose(0, 1).unsqueeze(-1)
        x = output.transpose(0, 1).to(torch.float32) * w
        x = torch.where(w > 0, x, torch.zeros_like(x))
        if wire is not None:
            x = x.to(wire)
    return group.reduce_scatter(x.contiguous(), dim=0).transpose(0, 1).to(output.dtype)


def _merge_chunked_lse_gathered(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any,
    chunks: int,
    rs_dtype: torch.dtype | None = None,
    vspace: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    quant_dtype: torch.dtype | None = None,
    oproj_chunks: int = 1,
) -> torch.Tensor | QuantizedMerge | QuantizedMergeChunks:
    """`_merge_chunked` with one lse all-gather for every chunk
    (`TPU_DCP_MERGE_CHUNKED_LSE_AG`).

    The per-chunk gathers are synchronous TensorCore collectives with no data
    edge to the earlier chunks, so the scheduler issues most of them before
    chunk 0's weight multiply and each one's fixed cost delays the first
    SparseCore reduce-scatter, the head of the SC-bound chain. One gather pays
    that cost once. It only moves rows, so each chunk's rows of it are bit for
    bit what the chunk's own gather returned, and the per-row merge arithmetic
    is unchanged.
    """
    step = output.shape[0] // chunks
    lse_f32 = lse.to(torch.float32)
    gather_lse = _gather_lse_row_pairs if _lse_row_pairs(vspace) else _gather_lse
    # No token-count test here: torch traces a compile range per graph, and a
    # comparison it cannot decide over the range specializes the graph
    # (ShapeSpecializationError on the mirror). MIN_TOKENS gates the kernel
    # pieces (JAX, static shapes) only.
    if envs.TPU_DCP_MLA_MERGE_PIECES >= 2:
        # Chunk 0's rows alone, then the rest: chunk 0's reduce-scatter need
        # not wait for every chunk's lse (TPU_DCP_MLA_MERGE_PIECES=2). The
        # same rows, so the same gathered values.
        head = gather_lse(lse_f32[:step], group)
        rest = gather_lse(lse_f32[step:], group)
        rows = [head] + [rest[:, (c - 1) * step : c * step] for c in range(1, chunks)]
    else:
        gathered = gather_lse(lse_f32, group)
        rows = [gathered[:, c * step : (c + 1) * step] for c in range(chunks)]
    pieces: list[torch.Tensor] = []
    for c in range(chunks):
        pieces.append(
            _weighted_reduce_scatter(
                output,
                lse_f32[c * step : (c + 1) * step],
                rows[c],
                group,
                rs_dtype,
                vspace=vspace,
                piece=(c, chunks),
                head_major=quant_dtype is not None,
            )
        )
    return _join_pieces(pieces, quant_dtype, oproj_chunks)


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


# Registered at import: Dynamo cannot trace a lock-guarded registration.
_lse_rescale_quantize = pallas.jax_op(
    "pallas::lse_rescale_quantize", lse_rescale_quantize
)
_lse_rescale_quantize.register_fake(_fake_lse_rescale_quantize)


def weight_lse_partials(
    output: torch.Tensor, lse: torch.Tensor, quant_dtype: torch.dtype, chunk: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """`merge_lse_partials_scatter_heads` without the reduce-scatter: this
    rank's `[T, H, V]` partial for every head, scaled by its share of the
    exact merge and quantized per token for o_proj. Per chunk of `chunk`
    tokens (the last one shorter), `q` `[rows, H * V]` in `quant_dtype` and
    its `scale` `[rows, 1]` f32. The caller sums the ranks
    (TPU_DCP_MLA_OPROJ_ALL_REDUCE: in o_proj's all-reduce)."""
    group = get_dcp_group()
    assert group is not None
    lse = lse.to(torch.float32)
    lses = group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
    pieces = zip(lse.split(chunk), torch.logsumexp(lses, dim=0).split(chunk))
    if output.device.type == "tpu":
        # Head-major, as `project_uv_heads`' batched matmul writes it.
        head_major = output.transpose(0, 1)
        dtype = str(quant_dtype).removeprefix("torch.")
        return [
            _lse_rescale_quantize(head_major, own, merged, c * chunk, dtype)
            for c, (own, merged) in enumerate(pieces)
        ]
    out = []
    for x, (own, merged) in zip(output.split(chunk), pieces):
        # where, not *: a zero-weight partial may be NaN (NaN * 0 = NaN).
        weight = torch.exp(own - merged).unsqueeze(-1)
        weighted = torch.where(weight > 0, x.to(torch.float32) * weight, 0.0)
        out.append(quantize_tensor(weighted.flatten(1), quant_dtype))
    return out


def _all_to_all(x: torch.Tensor, group: Any) -> torch.Tensor:
    """Block `d` of `x`'s leading axis goes to rank `d`; block `r` of the
    result came from rank `r`."""
    from torch.distributed import _functional_collectives as funcol

    out = funcol.all_to_all_single(x.contiguous(), None, None, group.device_group)
    if isinstance(out, funcol.AsyncCollectiveTensor):
        return funcol.wait_tensor(out)
    return out


def merge_lse_partials_all_to_all(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any,
    send_dtype: torch.dtype | None = None,
    query_start_loc: torch.Tensor | None = None,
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
    if envs.TPU_DCP_LSE_MERGE_A2A_PACK and output.element_size() == 2:
        real_tokens = None
        if envs.TPU_DCP_LSE_MERGE_A2A_REAL_ROWS and query_start_loc is not None:
            # Padded with the real count, so the last entry is that count.
            real_tokens = query_start_loc[-1:].to(torch.int32)
        o_recv, l_recv = _all_to_all_packed(o_send, l_send, group, real_tokens)
    else:
        o_recv = _all_to_all(o_send, group)
        l_recv = _all_to_all(l_send, group)
    return _merge_received(o_recv, l_recv).to(output.dtype)


def _all_to_all_packed(
    o_send: torch.Tensor,
    l_send: torch.Tensor,
    group: Any,
    real_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(_all_to_all(o_send), _all_to_all(l_send))` in ONE all-to-all
    (`TPU_DCP_LSE_MERGE_A2A_PACK`).

    `o_send` is `[world, T, local, V]` in a 2-byte dtype and `l_send` the f32
    `[world, T, local]`. The exchange carries int16 words: the partial
    reinterpreted as is, then each destination's `T * local` lse bit patterns
    split into a block of high halves and a block of low halves (integer
    shifts and masks, so no lane interleave), zero padded to whole `V`-wide
    rows after its `T * local` partial rows. The words stay integers until
    they are unpacked: a float concat may be lowered to a select/max that
    canonicalizes the NaN bit patterns half an f32 can take. The exchange moves
    bits, so both halves come back bit for bit what the two separate exchanges
    return; only the f32 lse's own collective (latency-bound at a few KB) is
    gone, for `ceil(2 * T * local / V)` extra rows on the partial's.

    With `real_tokens` (`TPU_DCP_LSE_MERGE_A2A_REAL_ROWS`, an int32 `[1]` count
    of real tokens, the rest of the `T` rows padding), the lse rows lead each
    destination block and a ragged all-to-all sends only them plus the real
    tokens' `real_tokens * local` partial rows: at decode `b1` a 16-row bucket
    holds 4 real rows, so three quarters of the payload stays home. Received
    rows past that are zero. Real rows come back bit for bit; a padding row's
    partial is zero instead of whatever the kernel left there (its lse still
    arrives whole).
    """
    world, tokens, local, vdim = o_send.shape
    rows = tokens * local
    words = rows * 2
    extra = -(-words // vdim)
    o_words = o_send.reshape(world, rows, vdim).view(torch.int16)
    bits = l_send.contiguous().view(torch.int32).reshape(world, rows)
    hi = (bits >> 16).to(torch.int16)
    # The low half as a signed 16-bit value, so the narrowing is exact.
    lo = (((bits & 0xFFFF) ^ 0x8000) - 0x8000).to(torch.int16)
    l_words = torch.nn.functional.pad(
        torch.cat([hi, lo], dim=1), (0, extra * vdim - words)
    )
    if real_tokens is not None:
        send = torch.cat([l_words.reshape(world, extra, vdim), o_words], dim=1)
        recv = _ragged_all_to_all(send, extra + real_tokens * local, group)
        o_recv = recv[:, extra:].reshape(world, tokens, local, vdim)
        o_recv = o_recv.view(o_send.dtype)
        l_recv_words = recv[:, :extra].reshape(world, extra * vdim)
    else:
        send = torch.cat([o_words, l_words.reshape(world, extra, vdim)], dim=1)
        recv = _all_to_all(send, group)
        o_recv = recv[:, :rows].reshape(world, tokens, local, vdim).view(o_send.dtype)
        l_recv_words = recv[:, rows:].reshape(world, extra * vdim)
    hi = l_recv_words[:, :rows].to(torch.int32)
    lo = l_recv_words[:, rows:words].to(torch.int32)
    l_recv = (
        ((hi << 16) | (lo & 0xFFFF)).view(torch.float32).reshape(world, tokens, local)
    )
    return o_recv, l_recv


def send_layout_applies(
    num_tokens: int,
    num_heads: int,
    vdim: int,
    dtype: torch.dtype,
    is_backbone: bool,
) -> bool:
    """Whether this step's DCP merge takes the kernel-written send buffer
    (`TPU_DCP_MLA_SEND_LAYOUT`): exactly where `merge_lse_partials_scatter_heads`
    would take the packed real-rows all-to-all, on a decode bucket the kernel
    owns the lse of, at a geometry it can lay out. Fixed at trace time (the
    backbone only, as for the all-to-all)."""
    from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel

    group = get_dcp_group()
    if group is None or int(group.world_size) == 1:
        return False
    if online_lse_combine_applies(
        num_tokens,
        is_backbone,
        num_heads=num_heads,
        vdim=vdim,
        combine_dtype=dtype,
    ):
        return False
    if not (
        envs.TPU_DCP_MLA_SEND_LAYOUT
        and envs.TPU_DCP_LSE_MERGE_A2A
        and envs.TPU_DCP_LSE_MERGE_A2A_PACK
        and envs.TPU_DCP_LSE_MERGE_A2A_REAL_ROWS
        and envs.TPU_MLA_SPARSE_SPLIT_Q
        and envs.TPU_DCP_MLA_MASK_IN_KERNEL
        and is_backbone
        and dtype == torch.bfloat16
        and num_tokens <= envs.TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS
        and num_tokens <= sparse_kernel.FUSED_PREP_MAX_TOKENS
        and num_tokens > envs.bucket_gate_edge(envs.TPU_DCP_MLA_SEND_LAYOUT_MIN_TOKENS)
    ):
        return False
    # The kernel runs one chunk of `num_tokens` (the capped chunk is larger
    # than any decode bucket); its grid step is this many tokens.
    _, batch = sparse_kernel._chunk_kernel_batch_size(
        num_tokens,
        sparse_kernel.DEFAULT_ATTENTION_KERNEL_BATCH_SIZE,
        envs.TPU_DCP_MLA_SMALL_CHUNK_TOKENS,
        envs.TPU_DCP_MLA_SMALL_CHUNK_BATCH,
    )
    return sparse_kernel.send_layout_supported(
        num_tokens, num_heads, int(group.world_size), vdim, batch
    )


def merge_send_layout(
    send: torch.Tensor, query_start_loc: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """`merge_lse_partials_all_to_all` with pack + real rows, from the send
    buffer the kernel wrote (`TPU_DCP_MLA_SEND_LAYOUT`).

    `send` is this rank's int16 `[world, SEND_PAD_ROWS + T * local, V]`
    (`sparse_mla_kernel.SEND_PAD_ROWS`): per destination, the lse word row at
    `SEND_PAD_ROWS - 1` and the partial rows from `SEND_PAD_ROWS` on. One
    ragged all-to-all moves `[SEND_PAD_ROWS - 1, SEND_PAD_ROWS + real * local)`
    of each block -- the same `extra + real * local` rows, holding the same
    bits, as `_all_to_all_packed`'s -- into the same place of the receiving
    block, so the received partials and lse words are those of the packed
    exchange and the merge below is its merge.

    Returns `[T, local, V]` bf16, this rank's head slice of the result.
    """
    from vllm_torchtpu.kernels.mla.sparse.kernel import SEND_PAD_ROWS

    group = get_dcp_group()
    world, block, vdim = send.shape
    local = (block - SEND_PAD_ROWS) // num_tokens
    rows = num_tokens * local
    extra = 1 if 2 * rows <= vdim else 2
    # Padded with the real count, so the last entry is that count.
    real = query_start_loc[-1:].to(torch.int32)
    if send_small_a2a_applies(num_tokens):
        from vllm_torchtpu.distributed.dcp import dcp_lane_operand

        if send_small_merge_applies(rows, vdim):
            # The same exchange, with the unpack and the merge of the real
            # rows in the kernel's tail: its bf16 rows are the result.
            prebuild_send_small_merge(world)
            merged = _SEND_SMALL_MERGE_OPS[world](
                send.reshape(world * block, vdim).contiguous(),
                real * local,
                _DCP_RANK,
                dcp_lane_operand(),
            )
            return merged.reshape(num_tokens, local, vdim)
        # One Pallas round of remote DMAs + the unpack, one JAX op; partial
        # rows past the real ones zeroed as the ragged exchange leaves them.
        # The merge below is the incumbent's, on the same bits.
        prebuild_send_small(world)
        o_recv, l_recv = _SEND_SMALL_OPS[world](
            send.reshape(world * block, vdim).contiguous(),
            extra + real * local,
            _DCP_RANK,
            dcp_lane_operand(),
        )
        o_recv = o_recv.reshape(world, num_tokens, local, vdim)
        l_recv = l_recv.reshape(world, num_tokens, local)
        return _merge_received(o_recv, l_recv).to(torch.bfloat16)
    group_rows = int(envs.TPU_DCP_MLA_SEND_GROUP_ROWS)
    if group_rows > 0 and send_group_rows_fit(block, group_rows):
        # Row-group ragged exchange + unpack, one JAX op (tiled layout kept);
        # the merge below is the incumbent's, on the same bits.
        prebuild_send_group(world, group_rows)
        o_recv, l_recv = _SEND_GROUP_OPS[(world, group_rows)](
            send.reshape(world * block, vdim).contiguous(),
            extra + real * local,
            _DCP_RANK,
        )
        o_recv = o_recv.reshape(world, num_tokens, local, vdim)
        l_recv = l_recv.reshape(world, num_tokens, local)
        return _merge_received(o_recv, l_recv).to(torch.bfloat16)
    if envs.TPU_DCP_MLA_SEND_LAYOUT_UNPACK:
        # The exchange and the unpack (row slices and bitcasts only: bits
        # move, nothing is computed) as one JAX op; the merge below is the
        # incumbent's, on the same partials and lse.
        unpack_key = world if extra == 1 else (world, extra)
        prebuild_send_unpack(world, extra=extra)
        o_recv, l_recv = _SEND_UNPACK_OPS[unpack_key](
            send.reshape(world * block, vdim).contiguous(),
            extra + real * local,
            _DCP_RANK,
        )
        o_recv = o_recv.reshape(world, num_tokens, local, vdim)
        l_recv = l_recv.reshape(world, num_tokens, local)
        return _merge_received(o_recv, l_recv).to(torch.bfloat16)
    recv = _ragged_all_to_all(
        send, extra + real * local, group, skip=SEND_PAD_ROWS - extra
    )
    o_recv = recv[:, SEND_PAD_ROWS:].reshape(world, num_tokens, local, vdim)
    o_recv = o_recv.view(torch.bfloat16)
    if extra == 1:
        l_recv_words = recv[:, SEND_PAD_ROWS - 1]
        hi = l_recv_words[:, :rows].to(torch.int32)
        lo = l_recv_words[:, rows : 2 * rows].to(torch.int32)
    else:
        hi = recv[:, SEND_PAD_ROWS - 1, :rows].to(torch.int32)
        lo = recv[:, SEND_PAD_ROWS - 2, :rows].to(torch.int32)
    l_recv = (
        ((hi << 16) | (lo & 0xFFFF))
        .view(torch.float32)
        .reshape(world, num_tokens, local)
    )
    return _merge_received(o_recv, l_recv).to(torch.bfloat16)


_RAGGED_A2A_OPS: dict = {}
# This rank's DCP index as an int32 [1] device tensor: the exchange takes it
# as data (XLA's SPMD export refuses `axis_index`'s partition-id).
_DCP_RANK: torch.Tensor | None = None


def _ragged_all_to_all(
    x: torch.Tensor, rows: torch.Tensor, group: Any, skip: int = 0
) -> torch.Tensor:
    """`_all_to_all(x)` for `x` `[world, R, V]`, moving only rows `[skip, skip +
    rows)` (`rows` int32 `[1]`, the same on every rank) of each block into the
    same rows of the receiving block; the rest of each received block is zero.
    One `jax.lax.ragged_all_to_all` over the DCP mesh axis
    (`TPU_DCP_LSE_MERGE_A2A_REAL_ROWS`; `skip` for TPU_DCP_MLA_SEND_LAYOUT)."""
    world, block, vdim = x.shape
    prebuild_ragged_all_to_all(world, skip)
    op = _RAGGED_A2A_OPS[(world, skip)]
    return op(x.reshape(world * block, vdim).contiguous(), rows, _DCP_RANK).reshape(
        world, block, vdim
    )


def _ragged_fake(
    x: torch.Tensor, rows: torch.Tensor, rank: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(x)


def prebuild_ragged_all_to_all(world: int, skip: int = 0) -> None:
    """Build (register) the real-rows exchange op for a DCP group of `world`
    ranks (rows from `skip` on) at model build, not inside a trace."""
    global _DCP_RANK
    if (world, skip) not in _RAGGED_A2A_OPS:
        from vllm_torchtpu.distributed.dcp import dcp_rank_operand

        # The same per-device int32 [1] rank buffer TPU_DCP_RANK_OPERAND hands
        # the DCP attention and indexer ops: one buffer for every consumer.
        _DCP_RANK = dcp_rank_operand(torch.device("tpu"))
        _RAGGED_A2A_OPS[(world, skip)] = _build_ragged_all_to_all(world, skip)


def _retain_rank(out: torch.Tensor) -> torch.Tensor:
    """`out` plus a zero read from the rank buffer, on the merge branch that
    does not run the ragged exchange: the backbone warmup hands a bucket over
    only between traces that lift the same buffers (as
    `small_all_reduce_op.retain`, which lifts without a read). A dead read
    would be eliminated, so the zero rides on `out`."""
    from vllm_torchtpu.compilation import shape_variants

    if _DCP_RANK is None or not shape_variants.in_warmup():
        return out
    value = _DCP_RANK[0].to(out.dtype)
    return out + (value - value)


def _build_ragged_all_to_all(world: int, skip: int = 0):
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh
    from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op

    mesh = get_or_create_dcp_mesh()
    assert mesh.shape[DCP_AXIS_NAME] == world, (mesh.shape, world)
    # Each rank's own block, as the DCP attention op lays out its per-rank
    # partials (`_SPARSE_MLA_DCP_OUTPUT_PARTITION_SPECS`); the exchange runs
    # within each lane's DCP group.
    rank_spec = P(DCP_AXIS_NAME)

    def body(x, rows, rank):
        block = x.shape[0] // world
        me = rank[0].astype(jnp.int32)
        n = jnp.clip(rows[0], 0, block - skip).astype(jnp.int32)
        sizes = jnp.full((world,), n, jnp.int32)
        return jax.lax.ragged_all_to_all(
            x,
            jnp.zeros_like(x),
            jnp.arange(world, dtype=jnp.int32) * block + skip,  # block d -> rank d
            sizes,
            jnp.full((world,), me * block + skip, jnp.int32),  # lands at block `me`
            sizes,  # every rank sends the same count
            axis_name=DCP_AXIS_NAME,
        )

    def fn(x: jax.Array, rows: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(rank_spec, P(), rank_spec),
            out_specs=rank_spec,
            check_vma=False,
        )(x, rows, rank)

    return sharded_jax_op(
        f"pallas::dcp_merge_ragged_all_to_all_{world}"
        + (f"_skip{skip}" if skip else ""),
        fn,
        mesh=mesh,
        input_partition_specs=(rank_spec, P(), rank_spec),
        output_partition_specs=rank_spec,
        fake=_ragged_fake,
    )


# How `merge_received_jax` forms the two weighted sums over ranks; the first
# is the one the fused small all-to-all merge uses. "reduce_f32": f32 products summed by
# a reduce (the HLO torch's merge compiles to; measured within a few elements
# per 1e5 of it, not bitwise); "dot_default" / "dot_bf16": bf16-operand dots
# (far off -- torch's multiply-then-sum is not lowered to a dot here).
MERGE_JAX_VARIANTS = ("reduce_f32", "dot_default", "dot_bf16")


def merge_received_jax(o, lse, variant: str = MERGE_JAX_VARIANTS[0]):
    """`_merge_received` in jnp on `[R, n, V]` bf16 partials and `[R, n]` f32
    lse (rows flattened): the f32 `[n, V]` merge."""
    import jax.numpy as jnp
    from jax import lax

    finite = jnp.isfinite(lse)
    shift = jnp.where(finite, lse, -jnp.inf).max(axis=0)
    shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
    weights = jnp.where(finite, jnp.exp(lse - shift[None]), 0.0)
    denom = weights.sum(axis=0)
    weights = weights / jnp.where(denom > 0, denom, 1.0)
    of = o.astype(jnp.float32)
    of = jnp.where(jnp.isnan(of), 0.0, of)
    w_hi = weights.astype(jnp.bfloat16).astype(jnp.float32)
    w_lo = weights - w_hi
    if variant == "reduce_f32":
        return (of * w_hi[..., None]).sum(axis=0) + (of * w_lo[..., None]).sum(axis=0)
    if variant == "dot_bf16":
        of, w_hi, w_lo = (x.astype(jnp.bfloat16) for x in (of, w_hi, w_lo))
    # Contract ranks, batch rows: [R, n, V] x [R, n] -> [n, V].
    dims = (((0,), (0,)), ((1,), (1,)))

    def dot(a, w):
        return lax.dot_general(
            a,
            w,
            dims,
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )

    return dot(of, w_hi) + dot(of, w_lo)


_SEND_UNPACK_OPS: dict = {}


def prebuild_send_unpack(world: int, extra: int = 1) -> None:
    """Build (register) the send-layout exchange + unpack op
    (`TPU_DCP_MLA_SEND_LAYOUT_UNPACK`) for a DCP group of `world` ranks."""
    global _DCP_RANK
    key = world if extra == 1 else (world, extra)
    if key not in _SEND_UNPACK_OPS:
        from vllm_torchtpu.distributed.dcp import dcp_rank_operand

        _DCP_RANK = dcp_rank_operand(torch.device("tpu"))
        _SEND_UNPACK_OPS[key] = _build_send_unpack(world, extra=extra)


def _send_unpack_fake(x: torch.Tensor, rows: torch.Tensor, rank: torch.Tensor):
    from vllm_torchtpu.kernels.mla.sparse.kernel import SEND_PAD_ROWS

    group = get_dcp_group()
    assert group is not None
    world = int(group.world_size)
    tl = x.shape[0] // world - SEND_PAD_ROWS
    return (
        x.new_empty((world, tl, x.shape[1]), dtype=torch.bfloat16),
        x.new_empty((world, tl), dtype=torch.float32),
    )


def _build_send_unpack(world: int, extra: int = 1):
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh
    from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op
    from vllm_torchtpu.kernels.mla.sparse.kernel import SEND_PAD_ROWS

    mesh = get_or_create_dcp_mesh()
    assert mesh.shape[DCP_AXIS_NAME] == world, (mesh.shape, world)
    rank_spec = P(DCP_AXIS_NAME)
    skip = SEND_PAD_ROWS - extra

    def body(x, rows, rank):
        block = x.shape[0] // world
        vdim = x.shape[1]
        me = rank[0].astype(jnp.int32)
        n = jnp.clip(rows[0], 0, block - skip).astype(jnp.int32)
        sizes = jnp.full((world,), n, jnp.int32)
        recv = jax.lax.ragged_all_to_all(
            x,
            jnp.zeros_like(x),
            jnp.arange(world, dtype=jnp.int32) * block + skip,
            sizes,
            jnp.full((world,), me * block + skip, jnp.int32),
            sizes,
            axis_name=DCP_AXIS_NAME,
        ).reshape(world, block, vdim)
        tl = block - SEND_PAD_ROWS
        o = lax.bitcast_convert_type(recv[:, SEND_PAD_ROWS:], jnp.bfloat16)
        if 2 * tl <= vdim:
            words = recv[:, SEND_PAD_ROWS - 1]
            hi = words[:, :tl].astype(jnp.int32)
            lo = words[:, tl : 2 * tl].astype(jnp.int32)
        else:
            hi = recv[:, SEND_PAD_ROWS - 1, :tl].astype(jnp.int32)
            lo = recv[:, SEND_PAD_ROWS - 2, :tl].astype(jnp.int32)
        lse = lax.bitcast_convert_type((hi << 16) | (lo & 0xFFFF), jnp.float32)
        return o, lse

    def fn(
        x: jax.Array, rows: jax.Array, rank: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(rank_spec, P(), rank_spec),
            out_specs=(rank_spec, rank_spec),
            check_vma=False,
        )(x, rows, rank)

    op_name = (
        f"pallas::dcp_send_layout_unpack_{world}"
        if extra == 1
        else f"pallas::dcp_send_layout_unpack_{world}_e{extra}"
    )
    return sharded_jax_op(
        op_name,
        fn,
        mesh=mesh,
        input_partition_specs=(rank_spec, P(), rank_spec),
        output_partition_specs=(rank_spec, rank_spec),
        fake=_send_unpack_fake,
    )


def send_group_rows_fit(block: int, group_rows: int) -> bool:
    """Whether a send block of `block` rows splits into whole groups of
    `group_rows` rows (static: `block` is the bucket's)."""
    return group_rows in (8, 16) and block % group_rows == 0


_SEND_GROUP_OPS: dict = {}
_SEND_SMALL_OPS: dict = {}
_SEND_SMALL_MERGE_OPS: dict = {}


def send_small_a2a_applies(num_tokens: int) -> bool:
    """Whether `merge_send_layout` exchanges this bucket with the Pallas
    small all-to-all (`TPU_DCP_MLA_SEND_SMALL_A2A`): `T <= cap` on the static
    bucket size, and only where the indexer's small all-gather already lifts
    the lane operand on every bucket (so no bucket lifts a buffer another
    does not)."""
    return bool(
        envs.TPU_DCP_MLA_SEND_SMALL_A2A
        and envs.TPU_DCP_INDEXER_SMALL_AG
        and envs.TPU_SC_TOPK_DCP_MERGE_FLAT
        and envs.TPU_DCP_RANK_OPERAND
        and num_tokens <= envs.TPU_DCP_MLA_SEND_SMALL_A2A_MAX_TOKENS
    )


def send_small_merge_applies(rows: int, vdim: int) -> bool:
    """Whether the small all-to-all of a bucket `send_small_a2a_applies` takes
    also merges it (`TPU_DCP_MLA_SEND_SMALL_A2A_MERGE`): its `rows = T * local`
    partial rows fill whole merge chunks, one lane of the lse word row each,
    with both word halves in one row."""
    from vllm_torchtpu.kernels.experimental.small_collectives.all_to_all import (
        MERGE_CHUNK_ROWS,
    )
    from vllm_torchtpu.kernels.experimental.small_collectives.common import LANES

    return bool(
        envs.TPU_DCP_MLA_SEND_SMALL_A2A_MERGE
        and rows % MERGE_CHUNK_ROWS == 0
        and rows <= LANES
        and 2 * rows <= vdim
    )


def fused_small_a2a_applies(num_tokens: int) -> bool:
    """Whether the decode MLA kernel runs this bucket's small all-to-all
    itself (`TPU_MLA_FUSED_SMALL_A2A`): a bucket the Pallas small all-to-all
    takes (`send_small_a2a_applies`' static conditions) whose attention grid
    is one step -- the decode body's step lever ("step8" / "step16" /
    "step32") on the capped fused-prep row-widths body. The only token-count
    gate is one `T <= cap` on the static bucket size, the cap being the
    smaller of the small all-to-all's cap and the step's tokens (a
    power-of-2 bucket at or below the step is its own step), within the
    small-chunk path; buckets above the step and within the small
    all-to-all's cap keep the small all-to-all after the kernel. The cap is
    the one that applies at this DCP size (`dcp_mla_topk_cap`: the auto
    default caps only at DCP >= 8). With TPU_MLA_FUSED_XCHG_MAX_TOKENS (and
    _MERGE) the cap rises to it, within the small all-to-all's cap: buckets
    above the step run the exchange and the merge over the kernel's grid
    steps."""
    from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel
    from vllm_torchtpu.layers.core.attention_interface import dcp_mla_topk_cap

    if not (
        envs.TPU_MLA_FUSED_SMALL_A2A
        and envs.TPU_DCP_MLA_SEND_SMALL_A2A
        and envs.TPU_DCP_INDEXER_SMALL_AG
        and envs.TPU_SC_TOPK_DCP_MERGE_FLAT
        and envs.TPU_DCP_RANK_OPERAND
    ):
        return False
    group = get_dcp_group()
    dcp_size = 1 if group is None else int(group.world_size)
    value = envs.TPU_MLA_DECODE_BODY_LEVERS
    levers = (
        sparse_kernel.DECODE_BODY_DEFAULT
        if value == "1"
        else tuple(
            v.strip() for v in (value or "").split(",") if v.strip() and v != "0"
        )
    )
    step = sparse_kernel.decode_step_tokens(levers)
    cap = min(envs.TPU_DCP_MLA_SEND_SMALL_A2A_MAX_TOKENS, step)
    if (
        step
        and envs.TPU_MLA_FUSED_XCHG_MAX_TOKENS
        and envs.TPU_MLA_FUSED_SMALL_A2A_MERGE
    ):
        steps_cap = min(
            envs.TPU_MLA_FUSED_XCHG_MAX_TOKENS,
            envs.TPU_DCP_MLA_SEND_SMALL_A2A_MAX_TOKENS,
            sparse_kernel.FUSED_PREP_MAX_TOKENS,
        )
        cap = max(cap, steps_cap)
    return bool(
        cap
        and dcp_mla_topk_cap(dcp_size)
        and envs.TPU_DCP_MLA_FUSED_PREP
        and envs.TPU_MLA_DECODE_ROW_WIDTHS
        and cap <= envs.TPU_DCP_MLA_SMALL_CHUNK_TOKENS
        and num_tokens <= cap
    )


def merge_fused_recv(
    o_recv: torch.Tensor, l_recv: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """`merge_send_layout`'s small all-to-all merge from the partials and lse
    the fused-exchange attention op unpacked (`TPU_MLA_FUSED_SMALL_A2A`):
    `o_recv` bf16 `[world, T * local, V]`, `l_recv` f32 `[world, T * local]`,
    real rows only (the rest zeroed as the small all-to-all's unpack leaves
    them). Returns `[T, local, V]` bf16."""
    world, rows, vdim = o_recv.shape
    local = rows // num_tokens
    o_recv = o_recv.reshape(world, num_tokens, local, vdim)
    l_recv = l_recv.reshape(world, num_tokens, local)
    return _merge_received(o_recv, l_recv).to(torch.bfloat16)


def prebuild_send_small(world: int) -> None:
    """Build (register) the send-layout small all-to-all + unpack op
    (`TPU_DCP_MLA_SEND_SMALL_A2A`) for a DCP group of `world` ranks."""
    global _DCP_RANK
    if world not in _SEND_SMALL_OPS:
        from vllm_torchtpu.distributed.dcp import dcp_rank_operand

        _DCP_RANK = dcp_rank_operand(torch.device("tpu"))
        _SEND_SMALL_OPS[world] = _build_send_small(world)


def _send_small_fake(x, rows, rank, lane):
    return _send_unpack_fake(x, rows, rank)


def send_small_unpack_local(
    x, rows, rank, lane, *, world: int, axis_name: str, lane_axis: str | None
):
    """One rank's `TPU_DCP_MLA_SEND_SMALL_A2A` exchange + unpack inside a
    `shard_map` over the (lane, DCP) mesh: `_build_send_unpack`'s result, bit
    for bit.

    The kernel moves every destination block from the (8,128) tile row that
    holds the lse word row (`SEND_PAD_ROWS - 1`) to the block's end; rows
    before it stay unwritten and are never read. Partial rows past the real
    ones (padding tokens) arrive as the sender left them and are zeroed by
    the unpack, as the row-group exchange does. With
    `TPU_DCP_MLA_SEND_SMALL_A2A_LIVE_ROWS` the copies stop at the tile row
    holding the last real partial row (`rows` from the lse word row), so the
    padding tokens' rows are not sent; the unpack zeroes them either way."""
    from vllm_torchtpu.kernels.experimental.small_collectives.all_to_all import (
        small_all_to_all,
    )
    from vllm_torchtpu.kernels.mla.sparse.kernel import SEND_PAD_ROWS

    block = x.shape[0] // world
    vdim = x.shape[1]
    tl = block - SEND_PAD_ROWS
    extra = 1 if 2 * tl <= vdim else 2
    live = {}
    if envs.TPU_DCP_MLA_SEND_SMALL_A2A_LIVE_ROWS:
        live = dict(live_rows=jnp.reshape(rows, (1,)), live_row0=SEND_PAD_ROWS - extra)
    recv = small_all_to_all(
        x,
        num_cores=world,
        axis=axis_name,
        row0=(SEND_PAD_ROWS - extra) // 8 * 8,
        rank=jnp.reshape(rank, (1,)),
        lane_axis=lane_axis,
        lane=None if lane_axis is None else jnp.reshape(lane, (1,)),
        hbm_operand=envs.TPU_SMALL_COLL_HBM_OPERAND,
        **live,
    ).reshape(world, block, vdim)
    return _mask_unpack(recv, rows, tl)


def _build_send_small(world: int):
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh
    from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op

    mesh = get_or_create_dcp_mesh()
    assert mesh.shape[DCP_AXIS_NAME] == world, (mesh.shape, world)
    rank_spec = P(DCP_AXIS_NAME)
    lane_axes = tuple(a for a in mesh.axis_names if a != DCP_AXIS_NAME)
    assert len(lane_axes) <= 1, mesh.axis_names
    lane_axis = lane_axes[0] if lane_axes else None

    def body(x, rows, rank, lane):
        return send_small_unpack_local(
            x,
            rows,
            rank,
            lane,
            world=world,
            axis_name=DCP_AXIS_NAME,
            lane_axis=lane_axis,
        )

    def fn(
        x: jax.Array, rows: jax.Array, rank: jax.Array, lane: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(rank_spec, P(), rank_spec, rank_spec),
            out_specs=(rank_spec, rank_spec),
            check_vma=False,
        )(x, rows, rank, lane)

    return sharded_jax_op(
        f"pallas::dcp_send_layout_small_a2a_{world}",
        fn,
        mesh=mesh,
        input_partition_specs=(rank_spec, P(), rank_spec, rank_spec),
        output_partition_specs=(rank_spec, rank_spec),
        fake=_send_small_fake,
    )


def prebuild_send_small_merge(world: int) -> None:
    """Build (register) the send-layout small all-to-all + merge op
    (`TPU_DCP_MLA_SEND_SMALL_A2A_MERGE`) for a DCP group of `world` ranks."""
    global _DCP_RANK
    if world not in _SEND_SMALL_MERGE_OPS:
        from vllm_torchtpu.distributed.dcp import dcp_rank_operand

        _DCP_RANK = dcp_rank_operand(torch.device("tpu"))
        _SEND_SMALL_MERGE_OPS[world] = _build_send_small_merge(world)


def _send_small_merge_fake(x, live, rank, lane):
    from vllm_torchtpu.kernels.mla.sparse.kernel import SEND_PAD_ROWS

    group = get_dcp_group()
    assert group is not None
    tl = x.shape[0] // int(group.world_size) - SEND_PAD_ROWS
    return x.new_empty((tl, x.shape[1]), dtype=torch.bfloat16)


def send_small_merge_local(
    x, live, rank, lane, *, world: int, axis_name: str, lane_axis: str | None
):
    """One rank's `TPU_DCP_MLA_SEND_SMALL_A2A_MERGE` exchange + merge inside a
    `shard_map` over the (lane, DCP) mesh: `send_small_unpack_local`'s
    exchange, then the unpack and `_merge_received` of its `live` (int32 [1],
    `real * local`) partial rows in the kernel's tail; rows past them are
    zero, as the incumbent merges the zeroed padding rows. Returns this
    rank's bf16 `[T * local, V]`. With `TPU_DCP_MLA_SEND_SMALL_A2A_LIVE_ROWS`
    the copies stop at the tile row holding the last live partial row; the
    merge reads no row past it."""
    from vllm_torchtpu.kernels.experimental.small_collectives.all_to_all import (
        small_all_to_all,
    )
    from vllm_torchtpu.kernels.mla.sparse.kernel import SEND_PAD_ROWS

    sized = {}
    if envs.TPU_DCP_MLA_SEND_SMALL_A2A_LIVE_ROWS:
        sized = dict(live_rows=jnp.reshape(live, (1,)), live_row0=SEND_PAD_ROWS)
    return small_all_to_all(
        x,
        num_cores=world,
        axis=axis_name,
        row0=(SEND_PAD_ROWS - 1) // 8 * 8,
        rank=jnp.reshape(rank, (1,)),
        lane_axis=lane_axis,
        lane=None if lane_axis is None else jnp.reshape(lane, (1,)),
        hbm_operand=envs.TPU_SMALL_COLL_HBM_OPERAND,
        merge_live=jnp.reshape(live, (1,)),
        merge_row=SEND_PAD_ROWS,
        **sized,
    )


def _build_send_small_merge(world: int):
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh
    from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op

    mesh = get_or_create_dcp_mesh()
    assert mesh.shape[DCP_AXIS_NAME] == world, (mesh.shape, world)
    rank_spec = P(DCP_AXIS_NAME)
    lane_axes = tuple(a for a in mesh.axis_names if a != DCP_AXIS_NAME)
    assert len(lane_axes) <= 1, mesh.axis_names
    lane_axis = lane_axes[0] if lane_axes else None

    def body(x, live, rank, lane):
        return send_small_merge_local(
            x,
            live,
            rank,
            lane,
            world=world,
            axis_name=DCP_AXIS_NAME,
            lane_axis=lane_axis,
        )

    def fn(
        x: jax.Array, live: jax.Array, rank: jax.Array, lane: jax.Array
    ) -> jax.Array:
        return jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(rank_spec, P(), rank_spec, rank_spec),
            out_specs=rank_spec,
            check_vma=False,
        )(x, live, rank, lane)

    return sharded_jax_op(
        f"pallas::dcp_send_layout_small_a2a_merge_{world}",
        fn,
        mesh=mesh,
        input_partition_specs=(rank_spec, P(), rank_spec, rank_spec),
        output_partition_specs=rank_spec,
        fake=_send_small_merge_fake,
    )


def prebuild_send_group(world: int, group_rows: int) -> None:
    """Build (register) the send-layout row-group exchange + unpack op
    (`TPU_DCP_MLA_SEND_GROUP_ROWS`) for a DCP group of `world` ranks."""
    global _DCP_RANK
    if (world, group_rows) not in _SEND_GROUP_OPS:
        from vllm_torchtpu.distributed.dcp import dcp_rank_operand

        _DCP_RANK = dcp_rank_operand(torch.device("tpu"))
        _SEND_GROUP_OPS[(world, group_rows)] = _build_send_group(world, group_rows)


def _mask_unpack(recv, rows, tl: int):
    """`_build_send_unpack`'s unpack of received blocks `[world, block, V]`
    with partial rows at or past `rows - extra` (the real ones) zeroed."""
    from vllm_torchtpu.kernels.mla.sparse.kernel import SEND_PAD_ROWS

    world, _, vdim = recv.shape
    extra = 1 if 2 * tl <= vdim else 2
    live = jnp.clip(rows[0] - extra, 0, tl).astype(jnp.int32)
    row = jax.lax.broadcasted_iota(jnp.int32, (world, tl, vdim), 1)
    part = recv[:, SEND_PAD_ROWS:]
    part = jnp.where(row < live, part, jnp.zeros_like(part))
    o = jax.lax.bitcast_convert_type(part, jnp.bfloat16)
    if extra == 1:
        words = recv[:, SEND_PAD_ROWS - 1]
        hi = words[:, :tl].astype(jnp.int32)
        lo = words[:, tl : 2 * tl].astype(jnp.int32)
    else:
        hi = recv[:, SEND_PAD_ROWS - 1, :tl].astype(jnp.int32)
        lo = recv[:, SEND_PAD_ROWS - 2, :tl].astype(jnp.int32)
    lse = jax.lax.bitcast_convert_type((hi << 16) | (lo & 0xFFFF), jnp.float32)
    return o, lse


def send_group_unpack_local(
    x, rows, rank, *, world: int, group_rows: int, axis_name: str
):
    """One rank's `TPU_DCP_MLA_SEND_GROUP_ROWS` exchange + unpack inside a
    `shard_map` over the DCP axis: `_build_send_unpack`'s result, bit for bit."""
    from vllm_torchtpu.kernels.mla.sparse.kernel import SEND_PAD_ROWS

    g = group_rows
    block = x.shape[0] // world
    vdim = x.shape[1]
    tl = block - SEND_PAD_ROWS
    extra = 1 if 2 * tl <= vdim else 2
    gb = block // g
    first = (SEND_PAD_ROWS - extra) // g
    me = rank[0].astype(jnp.int32)
    end = SEND_PAD_ROWS - extra + jnp.clip(rows[0], 0, block - SEND_PAD_ROWS + extra)
    n = jnp.clip((end + g - 1) // g - first, 0, gb - first).astype(jnp.int32)
    sizes = jnp.full((world,), n, jnp.int32)
    xg = x.reshape(world * gb, g, vdim)
    recv = jax.lax.ragged_all_to_all(
        xg,
        jnp.zeros_like(xg),
        jnp.arange(world, dtype=jnp.int32) * gb + first,  # block d -> rank d
        sizes,
        jnp.full((world,), me * gb + first, jnp.int32),  # lands at block `me`
        sizes,
        axis_name=axis_name,
    ).reshape(world, block, vdim)
    return _mask_unpack(recv, rows, tl)


def _build_send_group(world: int, group_rows: int):
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh
    from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op

    mesh = get_or_create_dcp_mesh()
    assert mesh.shape[DCP_AXIS_NAME] == world, (mesh.shape, world)
    rank_spec = P(DCP_AXIS_NAME)

    def body(x, rows, rank):
        return send_group_unpack_local(
            x, rows, rank, world=world, group_rows=group_rows, axis_name=DCP_AXIS_NAME
        )

    def fn(
        x: jax.Array, rows: jax.Array, rank: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(rank_spec, P(), rank_spec),
            out_specs=(rank_spec, rank_spec),
            check_vma=False,
        )(x, rows, rank)

    return sharded_jax_op(
        f"pallas::dcp_send_layout_group{group_rows}_{world}",
        fn,
        mesh=mesh,
        input_partition_specs=(rank_spec, P(), rank_spec),
        output_partition_specs=(rank_spec, rank_spec),
        fake=_send_unpack_fake,
    )


def _zero_nan(o_f32: torch.Tensor) -> torch.Tensor:
    """Zero NaN entries of the received partials.

    A rank that owns no position of a row ran its kernel on a dummy key and may
    return NaN there; the merge gives it weight 0, but NaN * 0 = NaN. Selecting
    on the partial's own value (not on a weight or lse mask) keeps the select
    inside the merge's existing fusion: the decode HLO gains no op. Finite
    partials are untouched, bit for bit. A NaN partial of nonzero weight (never
    produced by an owning rank) would also be zeroed rather than propagated.
    """
    return torch.where(torch.isnan(o_f32), torch.zeros_like(o_f32), o_f32)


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
    o_f32 = _zero_nan(o_recv.to(torch.float32))
    w_hi = weights.to(torch.bfloat16).to(torch.float32)
    w_lo = weights - w_hi
    return (o_f32 * w_hi.unsqueeze(-1)).sum(dim=0) + (o_f32 * w_lo.unsqueeze(-1)).sum(
        dim=0
    )


# ===================================================================== #
# The MTP drafter's sized merge (TPU_MTP_DCP_MERGE_SIZED).
# ===================================================================== #

# world -> the torch op over the DCP mesh; built at model build
# (`prebuild_sized_merge`), never inside a trace.
_SIZED_MERGE_OPS: dict = {}


def _rs_weighted(o: jax.Array, own_lse: jax.Array, lses: jax.Array) -> jax.Array:
    """`cp_lse_ag_out_rs`'s per-element arithmetic before its sum: `o` `[..., V]`
    a partial, `own_lse` `[...]` its lse, `lses` `[world, ...]` every rank's
    lse for the same rows. f32 `o * exp(own_lse - logsumexp(lses))`, zero where
    the weight is not positive (a zero-weight partial may be NaN)."""
    merged = jax.nn.logsumexp(lses, axis=0)
    weight = jnp.exp(own_lse - merged)[..., None]
    weighted = o.astype(jnp.float32) * weight
    return jnp.where(weight > 0, weighted, jnp.zeros_like(weighted))


def _pack_words(o_send: jax.Array, l_send: jax.Array) -> tuple[jax.Array, int]:
    """`[world, T, local, V]` 2-byte partial and f32 `[world, T, local]` lse ->
    int16 `[world, T*local + extra, V]` (`_all_to_all_packed`'s layout): the
    partial's words, then each destination's lse high halves and low halves,
    zero padded to whole V-wide rows. Integer ops only, so every bit moves."""
    world, tokens, local, vdim = o_send.shape
    rows = tokens * local
    words = rows * 2
    extra = -(-words // vdim)
    o_words = jax.lax.bitcast_convert_type(o_send, jnp.int16).reshape(world, rows, vdim)
    bits = jax.lax.bitcast_convert_type(l_send, jnp.int32).reshape(world, rows)
    hi = (bits >> 16).astype(jnp.int16)
    lo = (((bits & 0xFFFF) ^ 0x8000) - 0x8000).astype(jnp.int16)
    l_words = jnp.pad(
        jnp.concatenate([hi, lo], axis=1), ((0, 0), (0, extra * vdim - words))
    )
    return jnp.concatenate(
        [o_words, l_words.reshape(world, extra, vdim)], axis=1
    ), extra


def _unpack_words(
    recv: jax.Array, tokens: int, local: int, dtype
) -> tuple[jax.Array, jax.Array]:
    """Inverse of `_pack_words` on the received blocks: `[world, T, local, V]`
    partials in `dtype` and the f32 `[world, T, local]` lse, bit for bit."""
    world, _, vdim = recv.shape
    rows = tokens * local
    o_recv = jax.lax.bitcast_convert_type(recv[:, :rows], dtype).reshape(
        world, tokens, local, vdim
    )
    l_words = recv[:, rows:].reshape(world, -1)
    hi = l_words[:, :rows].astype(jnp.int32)
    lo = l_words[:, rows : 2 * rows].astype(jnp.int32)
    l_recv = jax.lax.bitcast_convert_type((hi << 16) | (lo & 0xFFFF), jnp.float32)
    return o_recv, l_recv.reshape(world, tokens, local)


def sized_merge_local(
    o: jax.Array,
    lse: jax.Array,
    *,
    world: int,
    a2a_max_tokens: int,
    axis_name: str,
    small: dict | None = None,
    online_mode: str = "",
    online_max_single_pass_tokens: int = 128,
    online_fast_pairs: bool = False,
) -> jax.Array:
    """One rank's merge inside a `shard_map` over the DCP axis.

    `o` `[T, H, V]` (2-byte dtype) and `lse` `[T, H]` are this rank's partial
    and lse over all `H = world * local` heads; returns this rank's merged head
    block `[T, local, V]` in `o.dtype`. `T` is concrete here, so the exchange is
    chosen per bucket:

    - `online_mode` armed and `16 <= T <= online_max_single_pass_tokens`
      (`T % 16 == 0`, bf16): `dcp_online_lse_combine` Pallas kernel (replaces
      XLA all-to-all / all-gather+reduce-scatter and multi-op small_a2a).
    - `T <= small["max_tokens"]` (when `small` is armed, e.g. `T = 8` or `24`):
      packed Pallas small all-to-all.
    - `T <= a2a_max_tokens`: head block `d` of the partial and lse goes to rank
      `d` in one packed all-to-all; each rank weights the received partials as
      the reduce-scatter merge would (same lse gather values, logsumexp, exp,
      multiply, zero select) and adds them in rank order 0..world-1.
    - otherwise: the reduce-scatter merge, op for op (`cp_lse_ag_out_rs`): lse
      all-gather, weight, f32 reduce-scatter over heads.

    The two differ only in the order the `world` weighted f32 terms are summed.

    With `small` (TPU_MTP_DCP_MERGE_SMALL_A2A: `max_tokens`, `rank`, `lane`,
    `lane_axis`), buckets of `T <= small["max_tokens"]` move the packed words
    with the Pallas small all-to-all: each destination block padded to whole
    8-row tiles, every row moved (row0 = 0), so the received words the unpack
    reads are `lax.all_to_all`'s bit for bit.
    """
    tokens, heads, vdim = o.shape
    local = heads // world
    lse = lse.astype(jnp.float32)
    if (
        online_mode
        and small is not None
        and o.dtype == jnp.bfloat16
        and tokens >= 16
        and tokens % 16 == 0
        and tokens <= online_max_single_pass_tokens
    ):
        from vllm_torchtpu.kernels.experimental.small_collectives.dcp_lse_combine import (  # noqa: E501
            dcp_online_lse_combine,
            online_lse_combine_supported,
        )

        if online_lse_combine_supported(
            tokens,
            heads,
            world,
            vdim,
            mode=online_mode,
            max_single_pass_tokens=online_max_single_pass_tokens,
            fast_pairs=online_fast_pairs,
        ):
            return dcp_online_lse_combine(
                o,
                lse,
                num_cores=world,
                axis=axis_name,
                mode=online_mode,
                rank=jnp.reshape(small["rank"], (1,)),
                lane_axis=small["lane_axis"],
                lane=(
                    None
                    if small["lane_axis"] is None
                    else jnp.reshape(small["lane"], (1,))
                ),
                live_tokens=None,
                out_vmem=(tokens <= envs.TPU_DCP_MLA_OUT_VMEM_MAX_TOKENS),
                max_single_pass_tokens=online_max_single_pass_tokens,
                fast_pairs=online_fast_pairs,
            )
    if tokens > a2a_max_tokens:
        lses = jax.lax.all_gather(lse, axis_name, axis=0)
        weighted = _rs_weighted(o, lse, lses)
        merged = jax.lax.psum_scatter(
            weighted, axis_name, scatter_dimension=1, tiled=True
        )
        return merged.astype(o.dtype)
    o_send = o.reshape(tokens, world, local, vdim).transpose(1, 0, 2, 3)
    l_send = lse.reshape(tokens, world, local).transpose(1, 0, 2)
    send, _ = _pack_words(o_send, l_send)
    if small is not None and tokens <= small["max_tokens"]:
        recv = _small_exchange(send, world=world, axis_name=axis_name, **small)
    else:
        recv = jax.lax.all_to_all(send, axis_name, 0, 0, tiled=True)
    o_recv, l_recv = _unpack_words(recv, tokens, local, o.dtype)
    # Rank r's weight reads every rank's lse for this rank's heads, which is
    # exactly l_recv `[world, T, local]`.
    terms = _rs_weighted(o_recv, l_recv, l_recv)
    # An explicit chain of adds (a reduce over the rank axis may be lowered to
    # a default-precision dot that rounds its f32 operands to bf16).
    acc = terms[0]
    for r in range(1, world):
        acc = acc + terms[r]
    return acc.astype(o.dtype)


def _small_exchange(
    send: jax.Array,
    *,
    world: int,
    axis_name: str,
    max_tokens: int,
    rank: jax.Array,
    lane: jax.Array,
    lane_axis: str | None,
) -> jax.Array:
    """`lax.all_to_all(send, axis_name, 0, 0, tiled=True)` of the packed
    `[world, R, V]` words through `small_all_to_all`: blocks padded to
    `ceil(R / 8) * 8` rows, all rows moved, the padding sliced off."""
    from vllm_torchtpu.kernels.experimental.small_collectives.all_to_all import (
        small_all_to_all,
    )

    del max_tokens
    _, rows, vdim = send.shape
    block = -(-rows // 8) * 8
    padded = jnp.pad(send, ((0, 0), (0, block - rows), (0, 0)))
    recv = small_all_to_all(
        padded.reshape(world * block, vdim),
        num_cores=world,
        axis=axis_name,
        row0=0,
        rank=jnp.reshape(rank, (1,)),
        lane_axis=lane_axis,
        lane=None if lane_axis is None else jnp.reshape(lane, (1,)),
        hbm_operand=envs.TPU_SMALL_COLL_HBM_OPERAND,
    ).reshape(world, block, vdim)
    return recv[:, :rows]


def prebuild_sized_merge(world: int) -> None:
    """Register the drafter's sized merge op for a DCP group of `world` ranks
    (TPU_MTP_DCP_MERGE_SIZED). Call at model build, outside any trace."""
    if not envs.TPU_MTP_DCP_MERGE_SIZED or world <= 1 or world in _SIZED_MERGE_OPS:
        return
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh
    from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op

    mesh = get_or_create_dcp_mesh()
    assert mesh.shape[DCP_AXIS_NAME] == world, (mesh.shape, world)
    cap = int(envs.TPU_DCP_LSE_MERGE_A2A_MAX_TOKENS)
    # Each rank's own rows, as the DCP attention op lays out its partials
    # (`_SPARSE_MLA_DCP_OUTPUT_PARTITION_SPECS`).
    spec = P(DCP_AXIS_NAME)

    def fake(output: torch.Tensor, lse: torch.Tensor, *_) -> torch.Tensor:
        tokens, heads, vdim = output.shape
        return output.new_empty((tokens, heads // world, vdim))

    if not (envs.TPU_MTP_DCP_MERGE_SMALL_A2A and envs.TPU_DCP_RANK_OPERAND):

        def body(o, lse):
            return sized_merge_local(
                o, lse, world=world, a2a_max_tokens=cap, axis_name=DCP_AXIS_NAME
            )

        def fn(output: jax.Array, lse: jax.Array) -> jax.Array:
            return jax.shard_map(
                body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
            )(output, lse)

        _SIZED_MERGE_OPS[world] = sharded_jax_op(
            f"pallas::mtp_dcp_merge_sized_{world}",
            fn,
            mesh=mesh,
            input_partition_specs=(spec, spec),
            output_partition_specs=spec,
            fake=fake,
        )
        return

    # TPU_MTP_DCP_MERGE_SMALL_A2A: the op takes this rank's DCP index and lane
    # as data on every bucket (the small all-to-all addresses peers by them);
    # buckets above the small cap ignore them.
    from vllm_torchtpu.distributed.dcp import dcp_lane_operand, dcp_rank_operand
    from vllm_torchtpu.kernels.experimental.small_collectives.dcp_lse_combine import (
        MAX_SINGLE_PASS_TOKENS,
    )

    small_cap = int(envs.TPU_MTP_DCP_MERGE_SMALL_A2A_MAX_TOKENS)
    lane_axes = tuple(a for a in mesh.axis_names if a != DCP_AXIS_NAME)
    assert len(lane_axes) <= 1, mesh.axis_names
    lane_axis = lane_axes[0] if lane_axes else None
    rank_t = dcp_rank_operand(torch.device("tpu"))
    lane_t = dcp_lane_operand(torch.device("tpu"))
    online_mode = ""
    online_max_sp = (
        envs.TPU_DCP_ONLINE_LSE_COMBINE_MAX_SINGLE_PASS_TOKENS or MAX_SINGLE_PASS_TOKENS
    )
    online_fast_pairs = False
    if online_lse_combine_mode_requested():
        online_mode = _resolve_online_combine_mode(mesh, get_dcp_group())
        if online_mode == "pairs":
            online_fast_pairs = bool(envs.TPU_DCP_ONLINE_LSE_COMBINE_FAST_PAIRS)

    def body_small(o, lse, rank, lane):
        small = {
            "max_tokens": small_cap,
            "rank": rank,
            "lane": lane,
            "lane_axis": lane_axis,
        }
        return sized_merge_local(
            o,
            lse,
            world=world,
            a2a_max_tokens=cap,
            axis_name=DCP_AXIS_NAME,
            small=small,
            online_mode=online_mode,
            online_max_single_pass_tokens=online_max_sp,
            online_fast_pairs=online_fast_pairs,
        )

    def fn_small(
        output: jax.Array, lse: jax.Array, rank: jax.Array, lane: jax.Array
    ) -> jax.Array:
        return jax.shard_map(
            body_small,
            mesh=mesh,
            in_specs=(spec, spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )(output, lse, rank, lane)

    op = sharded_jax_op(
        f"pallas::mtp_dcp_merge_sized_small_{world}",
        fn_small,
        mesh=mesh,
        input_partition_specs=(spec, spec, spec, spec),
        output_partition_specs=spec,
        fake=fake,
    )

    def merge(output: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
        return op(output, lse, rank_t, lane_t)

    _SIZED_MERGE_OPS[world] = merge


_ONLINE_COMBINE_OPS: dict[tuple, Any] = {}
_DCP_CHIP_PAIRS_CACHE: dict[tuple, bool] = {}


def online_lse_combine_mode_requested() -> str:
    """Normalized ``TPU_DCP_ONLINE_LSE_COMBINE`` mode, or ``""`` when off."""
    raw = (envs.TPU_DCP_ONLINE_LSE_COMBINE or "").strip().lower()
    if raw in ("", "0"):
        return ""
    if raw in ("1", "auto"):
        return "auto"
    if raw in ("pairs", "flat"):
        return raw
    raise ValueError(
        f"Unsupported TPU_DCP_ONLINE_LSE_COMBINE={envs.TPU_DCP_ONLINE_LSE_COMBINE!r}; "
        "expected '', '0', '1', 'auto', 'pairs', or 'flat'."
    )


def online_lse_combine_applies(
    num_tokens: int,
    is_backbone: bool,
    *,
    num_heads: int | None = None,
    vdim: int = 512,
    combine_dtype: torch.dtype = torch.bfloat16,
) -> bool:
    """Whether backbone ``merge_lse_partials_scatter_heads`` routes ``num_tokens``
    through ``dcp_online_lse_combine`` at trace time.

    ``num_tokens`` is symbolic under the dynamic-shape compile, so it is only
    compared at bucket edges (see ``envs.bucket_gate_edge``) and tested for
    16-row alignment; the geometry check takes no token count. A lower bound
    such as ``T >= 16`` next to another gate's ``T <= 16`` would pin the traced
    token count and fail the compile.
    """
    from vllm_torchtpu.kernels.experimental.small_collectives.dcp_lse_combine import (
        MAX_COMBINE_TOKENS,
        TILE_ROWS,
        online_lse_combine_geometry_supported,
    )

    req = online_lse_combine_mode_requested()
    if not is_backbone or not req or combine_dtype != torch.bfloat16:
        return False
    group = get_dcp_group()
    if group is None:
        return False
    world = int(group.world_size)
    if world <= 1:
        return False
    # Exclude small decode buckets that stay on send_layout / fused small-A2A
    # (including multi-step fused exchange up to TPU_MLA_FUSED_XCHG_MAX_TOKENS).
    min_online_edge = envs.bucket_gate_edge(16)
    if (
        envs.TPU_MLA_FUSED_SMALL_A2A
        and envs.TPU_MLA_FUSED_SMALL_A2A_MERGE
        and min_online_edge < envs.TPU_MLA_FUSED_XCHG_MAX_TOKENS
    ):
        from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel

        xchg_cap = min(
            envs.TPU_MLA_FUSED_XCHG_MAX_TOKENS,
            envs.TPU_DCP_MLA_SEND_SMALL_A2A_MAX_TOKENS,
            sparse_kernel.FUSED_PREP_MAX_TOKENS,
        )
        if xchg_cap > min_online_edge:
            min_online_edge = xchg_cap
    if num_tokens <= min_online_edge:
        return False
    if num_tokens > MAX_COMBINE_TOKENS or num_tokens % TILE_ROWS != 0:
        return False
    heads = int(num_heads) if num_heads is not None else 4 * world
    check_mode = "pairs" if req == "pairs" else "flat"
    return online_lse_combine_geometry_supported(heads, world, vdim, mode=check_mode)


def online_uv_combine_applies(
    num_tokens: int,
    is_backbone: bool,
    *,
    num_heads: int,
    partial_dtype: torch.dtype,
    w_uv: torch.Tensor,
    w_uv_scale: torch.Tensor | None,
    wire_dtype: torch.dtype | None,
) -> bool:
    """Whether a W_UV-before-merge step (TPU_DCP_MLA_UV_BEFORE_MERGE) hands
    the latent partial and W_UV to the online combine, which projects it per
    head before the exchange (`merge_lse_partials_scatter_heads(w_uv=...)`),
    instead of projecting it in a kernel of its own. Exactly where the
    projected bf16 partial would take the online combine: the merge narrowed
    to a bf16 wire, an unscaled W_UV. Fixed at trace time."""
    narrow = envs.TPU_DCP_RS_OUT_PRECISION and is_backbone
    return (
        envs.TPU_DCP_ONLINE_LSE_COMBINE_UV
        and narrow
        # The shapes the combine cannot fuse project first with the fused
        # projection kernel, as `project_uv_heads` would.
        and envs.TPU_FUSED_PROJECT_UV
        and can_use_fused_project_uv(
            num_tokens, num_heads, w_uv.shape[1], w_uv.shape[2]
        )
        and wire_dtype == torch.bfloat16
        and partial_dtype == torch.bfloat16
        # The dtypes `project_uv_heads` and the in-combine projection take.
        and w_uv.dtype in (torch.float8_e4m3fn, torch.bfloat16)
        and w_uv_scale is None
        and online_lse_combine_applies(
            num_tokens,
            is_backbone,
            num_heads=num_heads,
            vdim=w_uv.shape[2],
            combine_dtype=torch.bfloat16,
        )
    )


def _dcp_chip_pairs_ok(mesh: Any, group: Any | None = None) -> bool:
    """Whether adjacent DCP ranks ``(2c, 2c + 1)`` share one physical TPU chip."""
    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME
    from vllm_torchtpu.kernels.experimental.moe_tp_decode.all_reduce import (
        check_chip_pairs,
    )
    from vllm_torchtpu.kernels.experimental.small_collectives.dcp_lse_combine import (
        mesh_has_chip_pairs,
    )

    ranks_key = tuple(int(r) for r in group.ranks) if group is not None else ()
    cache_key = (id(mesh), ranks_key)
    cached = _DCP_CHIP_PAIRS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    ok = mesh_has_chip_pairs(mesh, DCP_AXIS_NAME)
    if (
        not ok
        and group is not None
        and torch.distributed.is_initialized()
        and group.cpu_group is not None
    ):
        local_devs = jax.local_devices()
        local_dev = local_devs[0] if local_devs else None
        coords = (
            tuple(int(c) for c in local_dev.coords)
            if local_dev is not None and local_dev.platform == "tpu"
            else None
        )
        core = (
            int(local_dev.core_on_chip)
            if local_dev is not None and local_dev.platform == "tpu"
            else -1
        )
        entry = (int(group.rank_in_group), coords, core)
        gathered: list[Any] = [None] * int(group.world_size)
        torch.distributed.all_gather_object(gathered, entry, group=group.cpu_group)
        if all(item is not None and item[1] is not None for item in gathered):
            ordered = sorted(gathered, key=lambda item: item[0])
            places = [(c_xyz, c_id) for _, c_xyz, c_id in ordered]
            try:
                check_chip_pairs(places)
                ok = True
            except ValueError:
                ok = False
        if torch.distributed.get_world_size() > int(group.world_size):
            all_lanes: list[Any] = [False] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(all_lanes, ok)
            ok = all(bool(v) for v in all_lanes)

    _DCP_CHIP_PAIRS_CACHE[cache_key] = ok
    return ok


def _resolve_online_combine_mode(mesh: Any, group: Any | None = None) -> str:
    """Resolve ``'auto'`` / ``'pairs'`` / ``'flat'`` against the DCP mesh."""
    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME

    req = online_lse_combine_mode_requested()
    world = int(mesh.shape[DCP_AXIS_NAME])
    pairs_ok = world >= 4 and world % 2 == 0 and _dcp_chip_pairs_ok(mesh, group)
    if req == "auto":
        return "pairs" if pairs_ok else "flat"
    if req == "pairs":
        if not pairs_ok:
            raise ValueError(
                f"TPU_DCP_ONLINE_LSE_COMBINE='pairs' requires even DCP world >= 4 "
                f"with adjacent ranks sharing each TPU chip (world={world}); "
                "use 'auto' or 'flat' on non-paired topologies."
            )
        return "pairs"
    return "flat"


def _ensure_online_lse_combine_op(
    world: int,
    *,
    use_live: bool,
    out_vmem: bool = True,
    group: Any | None = None,
    uv: bool = False,
):
    global _DCP_RANK
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.distributed.dcp import (
        DCP_AXIS_NAME,
        DCP_LANE_AXIS_NAME,
        dcp_rank_operand,
        get_or_create_dcp_mesh,
    )
    from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op
    from vllm_torchtpu.kernels.experimental.small_collectives.dcp_lse_combine import (
        MAX_SINGLE_PASS_TOKENS,
        dcp_online_lse_combine,
        online_lse_combine_supported,
        online_lse_combine_uv_supported,
    )

    if group is None:
        group = get_dcp_group()
    mesh = get_or_create_dcp_mesh()
    assert mesh.shape[DCP_AXIS_NAME] == world, (mesh.shape, world)
    mode = _resolve_online_combine_mode(mesh, group)
    max_single_pass_tokens = (
        envs.TPU_DCP_ONLINE_LSE_COMBINE_MAX_SINGLE_PASS_TOKENS or MAX_SINGLE_PASS_TOKENS
    )
    # The fast_pairs schedule exists only in pairs mode.
    fast_pairs = bool(envs.TPU_DCP_ONLINE_LSE_COMBINE_FAST_PAIRS)
    if mode != "pairs":
        fast_pairs = False

    lane_axes = tuple(a for a in mesh.axis_names if a != DCP_AXIS_NAME)
    assert len(lane_axes) <= 1, mesh.axis_names
    lane_axis = lane_axes[0] if lane_axes else DCP_LANE_AXIS_NAME
    if lane_axis in mesh.axis_names and int(mesh.shape[lane_axis]) > 1:
        raise NotImplementedError(
            "TPU_DCP_ONLINE_LSE_COMBINE takes a DCP mesh of one lane, got "
            f"{dict(mesh.shape)}"
        )

    if _DCP_RANK is None:
        _DCP_RANK = dcp_rank_operand(torch.device("tpu"))

    key = (world, mode, use_live, out_vmem, max_single_pass_tokens, fast_pairs, uv)
    cached = _ONLINE_COMBINE_OPS.get(key)
    if cached is not None:
        return cached

    spec = P(DCP_AXIS_NAME)

    def _run_combine(o, lse_in, rank, lane=None, live=None, w=None):
        if w is not None:
            # uv: `o` is the latent partial and `w` the group's W_UV. The kernel
            # projects it under the exchange where its schedule can (one call,
            # the bf16 pairs fast path), else the projection runs first.
            tokens, heads, latent = o.shape
            if online_lse_combine_uv_supported(
                tokens,
                heads,
                world,
                latent,
                w.shape[2],
                mode=mode,
                max_single_pass_tokens=max_single_pass_tokens,
                fast_pairs=fast_pairs,
                w_itemsize=w.dtype.itemsize,
            ):
                return dcp_online_lse_combine(
                    o,
                    lse_in.astype(jnp.float32),
                    num_cores=world,
                    axis=DCP_AXIS_NAME,
                    mode=mode,
                    rank=jnp.reshape(rank, (1,)),
                    lane_axis=lane_axis if lane_axis in mesh.axis_names else None,
                    lane=None if lane is None else jnp.reshape(lane, (1,)),
                    live_tokens=None if live is None else jnp.reshape(live, (1,)),
                    out_vmem=out_vmem,
                    max_single_pass_tokens=max_single_pass_tokens,
                    fast_pairs=fast_pairs,
                    w_uv=w,
                )
            project = (
                fused_project_uv_vmem
                if envs.TPU_FUSED_PROJECT_UV_VMEM
                and can_use_fused_project_uv_vmem(
                    tokens, heads, latent, w.shape[2], w_itemsize=w.dtype.itemsize
                )
                else fused_project_uv
            )
            o = project(o, w, None, out_dtype=jnp.bfloat16)
        tokens, heads, vdim = o.shape
        lse_f32 = lse_in.astype(jnp.float32)
        if not online_lse_combine_supported(
            tokens,
            heads,
            world,
            vdim,
            mode=mode,
            max_single_pass_tokens=max_single_pass_tokens,
            fast_pairs=fast_pairs,
        ):
            logger.warning_once(
                "dcp_online_lse_combine unsupported at trace shape "
                "(tokens=%d, heads=%d, world=%d, vdim=%d, mode=%s); "
                "falling back to XLA all-gather + reduce-scatter.",
                tokens,
                heads,
                world,
                vdim,
                mode,
            )
            lses = jax.lax.all_gather(lse_f32, DCP_AXIS_NAME, axis=0)
            weighted = _rs_weighted(o, lse_f32, lses)
            merged = jax.lax.psum_scatter(
                weighted, DCP_AXIS_NAME, scatter_dimension=1, tiled=True
            )
            return merged.astype(o.dtype)
        return dcp_online_lse_combine(
            o,
            lse_f32,
            num_cores=world,
            axis=DCP_AXIS_NAME,
            mode=mode,
            rank=jnp.reshape(rank, (1,)),
            lane_axis=lane_axis if lane_axis in mesh.axis_names else None,
            lane=None if lane is None else jnp.reshape(lane, (1,)),
            live_tokens=None if live is None else jnp.reshape(live, (1,)),
            out_vmem=out_vmem,
            max_single_pass_tokens=max_single_pass_tokens,
            fast_pairs=fast_pairs,
        )

    op_tag = (
        f"pallas::dcp_online_lse_combine_{mode}_{world}"
        + ("_fp" if fast_pairs else "")
        + ("_live" if use_live else "")
        + ("_ov" if out_vmem else "")
        + ("_uv" if uv else "")
    )
    if uv and use_live:
        in_specs = (spec, spec, spec, P(), spec)

        def fn(
            o: jax.Array,
            lse_in: jax.Array,
            w_uv: jax.Array,
            live: jax.Array,
            rank: jax.Array,
        ) -> jax.Array:
            return jax.shard_map(
                lambda a, b, w, lv, rk: _run_combine(a, b, rk, live=lv, w=w),
                mesh=mesh,
                in_specs=in_specs,
                out_specs=spec,
                check_vma=False,
            )(o, lse_in, w_uv, live, rank)

        def fake(
            output: torch.Tensor,
            lse: torch.Tensor,
            w_uv: torch.Tensor,
            live: torch.Tensor,
            rank: torch.Tensor,
        ) -> torch.Tensor:
            tokens, heads, _ = output.shape
            return output.new_empty((tokens, heads // world, w_uv.shape[2]))

    elif uv:
        in_specs = (spec, spec, spec, spec)

        def fn(
            o: jax.Array, lse_in: jax.Array, w_uv: jax.Array, rank: jax.Array
        ) -> jax.Array:
            return jax.shard_map(
                lambda a, b, w, rk: _run_combine(a, b, rk, w=w),
                mesh=mesh,
                in_specs=in_specs,
                out_specs=spec,
                check_vma=False,
            )(o, lse_in, w_uv, rank)

        def fake(
            output: torch.Tensor,
            lse: torch.Tensor,
            w_uv: torch.Tensor,
            rank: torch.Tensor,
        ) -> torch.Tensor:
            tokens, heads, _ = output.shape
            return output.new_empty((tokens, heads // world, w_uv.shape[2]))

    elif use_live:
        in_specs = (spec, spec, P(), spec)

        def fn(
            o: jax.Array,
            lse_in: jax.Array,
            live: jax.Array,
            rank: jax.Array,
        ) -> jax.Array:
            return jax.shard_map(
                lambda a, b, lv, rk: _run_combine(a, b, rk, live=lv),
                mesh=mesh,
                in_specs=in_specs,
                out_specs=spec,
                check_vma=False,
            )(o, lse_in, live, rank)

        def fake(output: torch.Tensor, lse: torch.Tensor, *_) -> torch.Tensor:
            tokens, heads, vdim = output.shape
            return output.new_empty((tokens, heads // world, vdim))

    else:
        in_specs = (spec, spec, spec)

        def fn(o: jax.Array, lse_in: jax.Array, rank: jax.Array) -> jax.Array:
            return jax.shard_map(
                lambda a, b, rk: _run_combine(a, b, rk),
                mesh=mesh,
                in_specs=in_specs,
                out_specs=spec,
                check_vma=False,
            )(o, lse_in, rank)

        def fake(output: torch.Tensor, lse: torch.Tensor, *_) -> torch.Tensor:
            tokens, heads, vdim = output.shape
            return output.new_empty((tokens, heads // world, vdim))

    op = sharded_jax_op(
        op_tag,
        fn,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=spec,
        fake=fake,
    )
    _ONLINE_COMBINE_OPS[key] = op
    return op


def prebuild_online_lse_combine(world: int) -> None:
    """Register the online-LSE combine op for a DCP group of ``world`` ranks at
    model build, outside any Dynamo trace."""
    if world <= 1 or not online_lse_combine_mode_requested():
        return
    _ensure_online_lse_combine_op(world, use_live=True)
    if envs.TPU_DCP_MLA_UV_BEFORE_MERGE:
        _ensure_online_lse_combine_op(world, use_live=True, uv=True)


def merge_lse_partials_online_combine(
    output: torch.Tensor,
    lse: torch.Tensor,
    group: Any,
    *,
    query_start_loc: torch.Tensor | None = None,
    w_uv: torch.Tensor | None = None,
) -> torch.Tensor:
    """Merge ``output`` ``[T, H, D]`` bf16 and ``lse`` ``[T, H]`` f32 across
    ``group`` into ``[T, H // world, D]`` bf16 via ``dcp_online_lse_combine``.
    With ``w_uv`` ``[H, D, V]``, ``output`` is the latent partial, projected
    per head before the exchange: ``[T, H // world, V]``."""
    world = int(group.world_size)
    use_live = query_start_loc is not None
    op = _ensure_online_lse_combine_op(
        world, use_live=use_live, group=group, uv=w_uv is not None
    )
    part = output.contiguous()
    lse_f32 = (
        lse if lse.dtype == torch.float32 else lse.to(torch.float32)
    ).contiguous()
    args: list[Any] = [part, lse_f32]
    if w_uv is not None:
        args.append(w_uv.contiguous())
    if use_live:
        assert query_start_loc is not None
        args.append(query_start_loc[-1:].to(torch.int32))
    args.append(_DCP_RANK)
    return op(*args)
