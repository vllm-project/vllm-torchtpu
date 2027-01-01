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
from vllm_torchtpu.distributed.dcp import (
    DCP_AXIS_NAME,
    get_dcp_group,
    get_or_create_dcp_mesh,
    get_tp_group_or_none,
)
from vllm_torchtpu.distributed.dcp_comm import cp_lse_ag_out_rs, weight_by_lse
from vllm_torchtpu.distributed.pcp import get_pcp_group
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Prebuilt DCP JAX ops (keyed outside torch.compile so Mesh / all_gather_object
# never run inside a traced frame).
_DCP_Q_GATHER_OPS: dict[tuple[int, int], Any] = {}
_DCP_A2A_MERGE_OPS: dict[int, Any] = {}


# Maximum token count and VMEM input budget for the VMEM-in / HBM-out Pallas
# ICI DCP=2 Q-gather kernel (covers decode buckets while leaving large prefill
# steps on XLA all_gather).
_DCP_PALLAS_Q_GATHER_MAX_TOKENS = 128
_DCP_PALLAS_Q_GATHER_MAX_VMEM_BYTES = 16 * 1024 * 1024


def _pallas_dcp_q_gather_w2(
    qn: Any,
    qp: Any,
    *,
    axis_name: str,
) -> tuple[Any, Any]:
    """VMEM-in / HBM-out Pallas ICI Q-gather for ``world == 2``.

    Eliminates ``concat([d_nope, d_pe]) -> all_gather -> slice`` padding and
    HBM re-tiling copies while keeping small-M query inputs resident in VMEM
    (avoiding VMEM-to-HBM spills before the kernel). Pushes ``qn`` and ``qp``
    straight from VMEM into each rank's head slice of the two HBM output
    buffers in one barrier + async DMA wave.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    t, h_local, d_nope = qn.shape
    d_pe = qp.shape[-1]

    def _kern(
        qn_vmem,
        qp_vmem,
        on_hbm,
        op_hbm,
        send_sem,
        recv_sem,
        loc_sem,
        bar_sem,
    ):
        me = lax.axis_index(axis_name)
        peer = jnp.int32(1) - me
        my_off = me * h_local
        pl.semaphore_signal(bar_sem, device_id={axis_name: peer})
        pl.semaphore_wait(bar_sem, 1)
        c_loc_n = pltpu.make_async_copy(
            qn_vmem, on_hbm.at[:, pl.ds(my_off, h_local), :], loc_sem
        )
        c_loc_p = pltpu.make_async_copy(
            qp_vmem, op_hbm.at[:, pl.ds(my_off, h_local), :], loc_sem
        )
        c_rem_n = pltpu.make_async_remote_copy(
            qn_vmem,
            on_hbm.at[:, pl.ds(my_off, h_local), :],
            send_sem=send_sem,
            recv_sem=recv_sem,
            device_id={axis_name: peer},
        )
        c_rem_p = pltpu.make_async_remote_copy(
            qp_vmem,
            op_hbm.at[:, pl.ds(my_off, h_local), :],
            send_sem=send_sem,
            recv_sem=recv_sem,
            device_id={axis_name: peer},
        )
        c_loc_n.start()
        c_loc_p.start()
        c_rem_n.start()
        c_rem_p.start()
        c_loc_n.wait()
        c_loc_p.wait()
        c_rem_n.wait()
        c_rem_p.wait()

    vmem_spec = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    return pl.pallas_call(
        _kern,
        out_shape=[
            jax.ShapeDtypeStruct((t, h_local * 2, d_nope), qn.dtype),
            jax.ShapeDtypeStruct((t, h_local * 2, d_pe), qp.dtype),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[vmem_spec, vmem_spec],
            out_specs=[hbm_spec, hbm_spec],
            scratch_shapes=[
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.BARRIER,
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=0,
            allow_collective_id_without_custom_barrier=True,
        ),
        name=f"pallas_dcp_q_gather_w2_t{t}_h{h_local}",
    )(qn, qp)


def prebuild_dcp_mla_ops(kv_lora_rank: int = 512) -> None:
    """Prebuild JAX shard_map ops for DCP Q-gather and all-to-all LSE merge.

    Called once at model post-load time (outside ``torch.compile``) so Dynamo
    never sees a ``jax.sharding.Mesh``. Eliminates PyTorch's dim-0 transpose
    copy + ``.contiguous()`` slices in ``all_gather_q_nope_pe_heads`` and the
    ``o_send.transpose(0, 1)`` copy + double-pass ``w_hi``/``w_lo`` reduction
    in ``merge_lse_partials_all_to_all``.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from torch.tpu.pallas import jax_op

    group = get_dcp_group()
    if group is None or int(group.world_size) <= 1:
        return
    world = int(group.world_size)
    try:
        mesh = get_or_create_dcp_mesh(axis_name=DCP_AXIS_NAME)
    except (RuntimeError, NotImplementedError) as exc:
        logger.warning_once("DCP MLA prebuilt ops skipped: %s", exc)
        return

    q_key = (world, int(kv_lora_rank))
    if q_key not in _DCP_Q_GATHER_OPS:
        sharded_q = P(None, DCP_AXIS_NAME, None)
        rep_q = P()

        def _q_gather_fn(ql_nope, q_pe):
            @jax.shard_map(
                mesh=mesh,
                in_specs=(sharded_q, sharded_q),
                out_specs=(rep_q, rep_q),
                check_vma=False,
            )
            def _local(qn, qp):
                t, h_local, d_nope = qn.shape
                d_pe = qp.shape[-1]
                if (
                    world == 2
                    and t <= _DCP_PALLAS_Q_GATHER_MAX_TOKENS
                    and h_local % 8 == 0
                    and d_nope % 128 == 0
                    and d_pe % 64 == 0
                    and t * h_local * (d_nope + d_pe) * qn.dtype.itemsize
                    <= _DCP_PALLAS_Q_GATHER_MAX_VMEM_BYTES
                ):
                    return _pallas_dcp_q_gather_w2(qn, qp, axis_name=DCP_AXIS_NAME)
                q_cat = jnp.concatenate([qn, qp], axis=-1)
                q_dcp = lax.all_gather(q_cat, DCP_AXIS_NAME, axis=1, tiled=True)
                return q_dcp[..., :kv_lora_rank], q_dcp[..., kv_lora_rank:]

            return _local(ql_nope, q_pe)

        # Concrete annotations (module uses `from __future__ import annotations`
        # and defers `import jax`, so string annotations would fail `eval_str`).
        _q_gather_fn.__annotations__ = {
            "ql_nope": jax.Array,
            "q_pe": jax.Array,
            "return": tuple[jax.Array, jax.Array],
        }

        q_op = jax_op(
            f"pallas::dcp_q_gather_w{world}_r{kv_lora_rank}",
            _q_gather_fn,
            mesh=mesh,
            input_partition_specs=(sharded_q, sharded_q),
            output_partition_specs=(rep_q, rep_q),
        )

        def _fake_q_gather(ql_nope: torch.Tensor, q_pe: torch.Tensor):
            t, h_local, d_nope = ql_nope.shape
            d_pe = q_pe.shape[-1]
            return (
                ql_nope.new_empty((t, h_local * world, d_nope)),
                q_pe.new_empty((t, h_local * world, d_pe)),
            )

        q_op.register_fake(_fake_q_gather)
        _DCP_Q_GATHER_OPS[q_key] = q_op

    if world not in _DCP_A2A_MERGE_OPS:
        sharded_o = P(DCP_AXIS_NAME)

        def _a2a_merge_fn(output, lse):
            @jax.shard_map(
                mesh=mesh,
                in_specs=(sharded_o, sharded_o),
                out_specs=(sharded_o, sharded_o),
                check_vma=False,
            )
            def _local(o, lse_in):
                num_tokens, num_heads, vdim = o.shape
                local = num_heads // world
                o_4d = o.reshape(num_tokens, world, local, vdim)
                l_3d = lse_in.astype(jnp.float32).reshape(num_tokens, world, local)
                # Split along axis=1 directly (zero transpose(0, 1) HBM copy!).
                o_recv = lax.all_to_all(
                    o_4d, DCP_AXIS_NAME, split_axis=1, concat_axis=0, tiled=False
                )
                l_recv = lax.all_to_all(
                    l_3d, DCP_AXIS_NAME, split_axis=1, concat_axis=0, tiled=False
                )
                if world == 2:
                    l0, l1 = l_recv[0], l_recv[1]
                    f0, f1 = jnp.isfinite(l0), jnp.isfinite(l1)
                    neg_inf = jnp.float32(-jnp.inf)
                    s0 = jnp.where(f0, l0, neg_inf)
                    s1 = jnp.where(f1, l1, neg_inf)
                    shift = jnp.maximum(s0, s1)
                    safe_shift = jnp.where(jnp.isfinite(shift), shift, jnp.float32(0.0))
                    e0 = jnp.where(f0, jnp.exp(s0 - safe_shift), jnp.float32(0.0))
                    e1 = jnp.where(f1, jnp.exp(s1 - safe_shift), jnp.float32(0.0))
                    denom = e0 + e1
                    safe_denom = jnp.where(denom > 0, denom, jnp.float32(1.0))
                    w0 = (e0 / safe_denom)[..., None]
                    w1 = (e1 / safe_denom)[..., None]
                    o0 = jnp.where(f0[..., None], o_recv[0], 0.0).astype(jnp.float32)
                    o1 = jnp.where(f1[..., None], o_recv[1], 0.0).astype(jnp.float32)
                    # Direct 2-operand VPU mul+add: exact FP32, never lowers to MXU dot.
                    merged = (o0 * w0 + o1 * w1).astype(o.dtype)
                    merged_lse = jnp.where(
                        denom > 0, safe_shift + jnp.log(safe_denom), neg_inf
                    )
                    return merged, merged_lse

                finite = jnp.isfinite(l_recv)
                neg_inf = jnp.full_like(l_recv, -jnp.inf)
                shift = jnp.max(jnp.where(finite, l_recv, neg_inf), axis=0)
                safe_shift = jnp.where(jnp.isfinite(shift), shift, jnp.float32(0.0))
                weights = jnp.where(
                    finite, jnp.exp(l_recv - safe_shift[None]), jnp.float32(0.0)
                )
                denom = jnp.sum(weights, axis=0)
                safe_denom = jnp.where(denom > 0, denom, jnp.float32(1.0))
                weights = weights / safe_denom
                o_f32 = jnp.where(finite[..., None], o_recv, 0.0).astype(jnp.float32)
                w_hi = weights.astype(jnp.bfloat16).astype(jnp.float32)
                w_lo = weights - w_hi
                merged = (
                    (o_f32 * w_hi[..., None]).sum(axis=0)
                    + (o_f32 * w_lo[..., None]).sum(axis=0)
                ).astype(o.dtype)
                merged_lse = jnp.where(
                    denom > 0, safe_shift + jnp.log(safe_denom), neg_inf[0]
                )
                return merged, merged_lse

            return _local(output, lse)

        _a2a_merge_fn.__annotations__ = {
            "output": jax.Array,
            "lse": jax.Array,
            "return": tuple[jax.Array, jax.Array],
        }

        m_op = jax_op(
            f"pallas::dcp_a2a_merge_w{world}",
            _a2a_merge_fn,
            mesh=mesh,
            input_partition_specs=(sharded_o, sharded_o),
            output_partition_specs=(sharded_o, sharded_o),
        )

        def _fake_a2a_merge(output: torch.Tensor, lse: torch.Tensor):
            t, h_full, vdim = output.shape
            local = h_full // world
            return (
                output.new_empty((t, local, vdim)),
                lse.new_empty((t, local), dtype=torch.float32),
            )

        m_op.register_fake(_fake_a2a_merge)
        _DCP_A2A_MERGE_OPS[world] = m_op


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
    if not spans_pcp and ql_nope.device.type == "tpu":
        q_op = _DCP_Q_GATHER_OPS.get((int(group.world_size), int(kv_lora_rank)))
        if q_op is not None:
            return q_op(ql_nope, q_pe)
    q_dcp = group.all_gather(torch.cat([ql_nope, q_pe], dim=-1), dim=1)
    return (
        q_dcp[..., :kv_lora_rank],
        q_dcp[..., kv_lora_rank:],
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
    if output.device.type == "tpu":
        m_op = _DCP_A2A_MERGE_OPS.get(world)
        if m_op is not None:
            merged, merged_lse = m_op(output, lse)
            return (merged, merged_lse) if return_lse else merged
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
    if o_recv.shape[0] == 2:
        # For R=2, direct 2-operand mul+add stays in FP32 on VPU (never lowers
        # to MXU dot), eliminating the bf16 hi/lo weight split and second pass.
        l0, l1 = l_recv[0], l_recv[1]
        f0, f1 = torch.isfinite(l0), torch.isfinite(l1)
        neg_inf = torch.full_like(l0, float("-inf"))
        s0 = torch.where(f0, l0, neg_inf)
        s1 = torch.where(f1, l1, neg_inf)
        shift = torch.maximum(s0, s1)
        safe_shift = torch.where(torch.isfinite(shift), shift, torch.zeros_like(shift))
        e0 = torch.where(f0, torch.exp(s0 - safe_shift), torch.zeros_like(l0))
        e1 = torch.where(f1, torch.exp(s1 - safe_shift), torch.zeros_like(l1))
        denom = e0 + e1
        safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
        w0 = (e0 / safe_denom).unsqueeze(-1)
        w1 = (e1 / safe_denom).unsqueeze(-1)
        o0 = torch.where(f0.unsqueeze(-1), o_recv[0], 0.0).to(torch.float32)
        o1 = torch.where(f1.unsqueeze(-1), o_recv[1], 0.0).to(torch.float32)
        merged = o0 * w0 + o1 * w1
        merged_lse = torch.where(denom > 0, safe_shift + torch.log(safe_denom), neg_inf)
        return merged, merged_lse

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
    # An empty rank (l_recv == -inf) may hold NaNs; NaN * 0.0 = NaN.
    o_f32 = torch.where(finite.unsqueeze(-1), o_recv, 0.0).to(torch.float32)
    w_hi = weights.to(torch.bfloat16).to(torch.float32)
    w_lo = weights - w_hi
    merged = (o_f32 * w_hi.unsqueeze(-1)).sum(dim=0) + (o_f32 * w_lo.unsqueeze(-1)).sum(
        dim=0
    )
    merged_lse = torch.where(denom > 0, safe_shift + torch.log(safe_denom), neg_inf[0])
    return merged, merged_lse


def merge_attn_lse_pair(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Online-softmax merge of two banks ``(out_a, lse_a)`` and ``(out_b, lse_b)``.

    Computes the exact combined output and log-sum-exp in float32, treating
    non-finite (``-inf``) LSE entries as zero weight (empty bank). Uses the
    bf16 hi/lo weight split (as in ``_merge_received_with_lse``'s general
    ``R > 2`` branch) to preserve precision when XLA lowers products. Two empty
    banks yield a zero output and ``-inf`` LSE.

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
