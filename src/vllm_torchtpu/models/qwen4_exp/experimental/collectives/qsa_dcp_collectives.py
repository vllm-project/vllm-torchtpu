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
"""VMEM-resident Pallas collectives for QSA main-KV DCP over the 8-core EP mesh.

Replaces two blocking TensorCore HBM ring all-gather families per QSA layer on
decode / verify steps (rows <= ``MAX_ONESHOT_ROWS``) while sharing the module's
single ``build_ep_mesh()`` ``DeviceAssignment``:

1. ``dcp_qgate_gather_global_fn``: 2-chip x 2-core hierarchical VMEM all-gather
   of ``qgate`` ``[rows, cols]`` bf16 -> ``[dcp_size, rows, cols]`` bf16 in
   exact ``dcp_rank`` order (1-hop cross-chip ICI overlapped with Step-1
   intra-chip D2D, followed by Step-2 intra-chip D2D forward; 1-shot fallback
   when ``dcp_size == 2`` or non-paired).
2. ``dcp_lse_gather_proj_share_global_fn``: 1-round VMEM remote-DMA all-gather
   of ``lse`` ``[rows, dcp_size * heads]`` f32 (packed as 128-lane VMEM rows)
   fused directly into ``dcp_merge_proj_share_step(out, lse, lse_all, gate)``
   with zero intermediate HBM collective.

Buckets above ``MAX_ONESHOT_ROWS`` (e.g. 8192-token prefill) take ``lax.all_gather``
with ``axis_index_groups=groups`` inside the same ``shard_map`` program (avoiding
``lax.axis_index`` / HLO ``partitionId`` under XLA SPMD), so TorchDynamo traces
one unconditional op with zero ``ShapeEnv`` guards.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ..kernels.qsa_rpa import dcp_merge_proj_share_step

_MESH = pl.DeviceIdType.MESH
_LANES = 128
N_MEMBERS = 8
MAX_ONESHOT_ROWS = 512

# Distinct barrier semaphore ids unused elsewhere in the repository
# (0 = fused_moe_decode / oneshot_all_gather, 3..5 = DSv4 / route_plan,
# 7 = tp8_hier_all_reduce).
LSE_COLLECTIVE_ID = 8
QGATE_COLLECTIVE_ID = 9


def check_dcp_groups(
    groups, dcp_size: int | None = None
) -> tuple[tuple[int, ...], ...]:
    """Validate disjoint ``dcp_size``-member EP-mesh index cliques covering 0..7."""
    groups = tuple(tuple(int(m) for m in g) for g in groups)
    if not groups:
        raise ValueError("groups must be non-empty")
    size = len(groups[0]) if dcp_size is None else int(dcp_size)
    if size not in (2, 4) or any(len(g) != size for g in groups):
        raise ValueError(f"DCP groups must each have size 2 or 4, got {groups}")
    flat = [m for g in groups for m in g]
    if len(flat) != N_MEMBERS or sorted(flat) != list(range(N_MEMBERS)):
        raise ValueError(f"DCP groups must partition 0..{N_MEMBERS - 1}: {groups}")
    return groups


def member_group_table(groups) -> tuple[tuple[int, ...], ...]:
    """``table[me]`` = the ``(m_0, ..., m_{size-1})`` clique owning ``me``."""
    groups = check_dcp_groups(groups)
    by_member: dict[int, tuple[int, ...]] = {}
    for grp in groups:
        for m in grp:
            by_member[m] = grp
    return tuple(by_member[i] for i in range(N_MEMBERS))


def chip_pairs_from_groups(
    groups, device_ids
) -> tuple[tuple[tuple[int, int], tuple[int, int]], ...] | None:
    """For ``dcp_size == 4``, return ``((s_a0, s_a1), (s_b0, s_b1))`` slot pairs
    per group when every group spans two 2-core TPU chips, else ``None``."""
    groups = check_dcp_groups(groups)
    if len(groups[0]) != 4 or len(device_ids) != N_MEMBERS:
        return None
    pairs = []
    for grp in groups:
        chips: dict[int, dict[int, int]] = {}
        for slot, mesh_idx in enumerate(grp):
            dev_id = int(device_ids[mesh_idx])
            chips.setdefault(dev_id // 2, {})[dev_id % 2] = slot
        if len(chips) != 2 or any(sorted(v) != [0, 1] for v in chips.values()):
            return None
        c0, c1 = sorted(chips)
        pairs.append(((chips[c0][0], chips[c0][1]), (chips[c1][0], chips[c1][1])))
    return tuple(pairs)


def dcp_groups_from_ep_tp(
    ep_ranks: tuple[int, ...],
    tp_ranks: tuple[int, ...],
    ep_order: tuple[int, ...],
    device_ids: tuple[int, ...],
    dcp_size: int,
) -> tuple[
    tuple[tuple[int, ...], ...],
    tuple[tuple[tuple[int, int], tuple[int, int]], ...] | None,
]:
    """Map ``main_kv_dcp_group(dcp_size)`` TP-rank runs onto EP-mesh indices."""
    if len(ep_ranks) != N_MEMBERS or len(tp_ranks) != N_MEMBERS:
        raise ValueError(
            f"Expected {N_MEMBERS} EP and TP ranks, got {ep_ranks} vs {tp_ranks}"
        )
    if sorted(ep_ranks) != sorted(tp_ranks):
        raise ValueError(f"EP ranks {ep_ranks} != TP ranks {tp_ranks}")
    mesh_of_rank = {int(ep_ranks[e]): idx for idx, e in enumerate(ep_order)}
    groups = check_dcp_groups(
        tuple(
            tuple(mesh_of_rank[int(r)] for r in tp_ranks[g : g + dcp_size])
            for g in range(0, N_MEMBERS, dcp_size)
        ),
        dcp_size=dcp_size,
    )
    return groups, chip_pairs_from_groups(groups, device_ids)


def _interpret_kw(interpret) -> dict:
    if isinstance(interpret, pltpu.InterpretParams):
        return {"interpret": interpret}
    if interpret:
        return {"interpret": pltpu.InterpretParams()}
    return {}


def dcp_oneshot_gather_128(
    x_2d: jax.Array,
    *,
    axis: str,
    groups,
    collective_id: int = LSE_COLLECTIVE_ID,
    interpret=False,
    name: str = "qsa_dcp_oneshot_gather",
) -> jax.Array:
    """1-round VMEM remote-DMA all-gather of ``[rows, cols]`` (``cols % 128 == 0``)
    across each disjoint clique in ``groups`` -> ``[size, rows, cols]``."""
    groups = check_dcp_groups(groups)
    size = len(groups[0])
    rows, cols = x_2d.shape
    if rows <= 0 or cols <= 0 or cols % _LANES:
        raise ValueError(
            f"dcp_oneshot_gather_128 requires cols % 128 == 0: {x_2d.shape}"
        )

    def kernel(x_ref, o_ref, send_sems, recv_sems):
        me = lax.axis_index(axis)
        barrier = pltpu.get_barrier_semaphore()
        for grp in groups:
            for s in range(size):

                @pl.when(me == grp[s])
                def _(grp=grp, s=s):
                    for p in range(size):
                        if p != s:
                            pl.semaphore_signal(
                                barrier,
                                1,
                                device_id={axis: grp[p]},
                                device_id_type=_MESH,
                            )
                    pl.semaphore_wait(barrier, size - 1)
                    sends = []
                    for p in range(size):
                        if p != s:
                            cp = pltpu.make_async_remote_copy(
                                x_ref,
                                o_ref.at[s],
                                send_sems.at[p],
                                recv_sems.at[s],
                                device_id={axis: grp[p]},
                                device_id_type=_MESH,
                            )
                            cp.start()
                            sends.append(cp)
                    o_ref[s] = x_ref[...]
                    for p in range(size):
                        if p != s:
                            pltpu.make_async_remote_copy(
                                x_ref,
                                o_ref.at[p],
                                send_sems.at[s],
                                recv_sems.at[p],
                                device_id={axis: grp[p]},
                                device_id_type=_MESH,
                            ).wait_recv()
                    for cp in sends:
                        cp.wait_send()

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((size, rows, cols), x_2d.dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.SemaphoreType.DMA((size,)),
            pltpu.SemaphoreType.DMA((size,)),
        ],
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        name=name,
        **_interpret_kw(interpret),
    )(x_2d)


def dcp_hier_qgate_gather(
    x_2d: jax.Array,
    *,
    axis: str,
    groups,
    chip_pairs,
    collective_id: int = QGATE_COLLECTIVE_ID,
    interpret=False,
) -> jax.Array:
    """2-chip x 2-core hierarchical VMEM all-gather of ``[rows, cols]`` bf16 ->
    ``[4, rows, cols]`` bf16. Halves cross-chip ICI traffic by overlapping
    Step-1 intra-chip D2D with 1-hop same-core ICI and forwarding the arriving
    ICI shard over intra-chip D2D."""
    groups = check_dcp_groups(groups, dcp_size=4)
    rows, cols = x_2d.shape
    if rows <= 0 or rows % 8 or cols <= 0 or cols % _LANES:
        raise ValueError(
            "dcp_hier_qgate_gather requires rows % 8 == 0 and cols % 128 == 0: "
            f"{x_2d.shape}"
        )

    def kernel(x_ref, o_ref, s1_s, s1_r, ici_s, ici_r, s2_s, s2_r):
        me = lax.axis_index(axis)
        barrier = pltpu.get_barrier_semaphore()
        for g_idx, grp in enumerate(groups):
            cpair = chip_pairs[g_idx]
            for c_idx in range(2):
                for k_idx in range(2):
                    my_slot = cpair[c_idx][k_idx]
                    mate_slot = cpair[c_idx][1 - k_idx]
                    ici_slot = cpair[1 - c_idx][k_idx]
                    other_slot = cpair[1 - c_idx][1 - k_idx]

                    @pl.when(me == grp[my_slot])
                    def _(
                        grp=grp,
                        my_slot=my_slot,
                        mate_slot=mate_slot,
                        ici_slot=ici_slot,
                        other_slot=other_slot,
                    ):
                        for p in range(4):
                            if p != my_slot:
                                pl.semaphore_signal(
                                    barrier,
                                    1,
                                    device_id={axis: grp[p]},
                                    device_id_type=_MESH,
                                )
                        pl.semaphore_wait(barrier, 3)
                        d2d_1 = pltpu.make_async_remote_copy(
                            x_ref,
                            o_ref.at[my_slot],
                            s1_s.at[0],
                            s1_r.at[0],
                            device_id={axis: grp[mate_slot]},
                            device_id_type=_MESH,
                        )
                        d2d_1.start()
                        ici_1 = pltpu.make_async_remote_copy(
                            x_ref,
                            o_ref.at[my_slot],
                            ici_s.at[0],
                            ici_r.at[0],
                            device_id={axis: grp[ici_slot]},
                            device_id_type=_MESH,
                        )
                        ici_1.start()
                        o_ref[my_slot] = x_ref[...]

                        pltpu.make_async_remote_copy(
                            x_ref,
                            o_ref.at[ici_slot],
                            ici_s.at[0],
                            ici_r.at[0],
                            device_id={axis: grp[ici_slot]},
                            device_id_type=_MESH,
                        ).wait_recv()
                        d2d_2 = pltpu.make_async_remote_copy(
                            o_ref.at[ici_slot],
                            o_ref.at[ici_slot],
                            s2_s.at[0],
                            s2_r.at[0],
                            device_id={axis: grp[mate_slot]},
                            device_id_type=_MESH,
                        )
                        d2d_2.start()

                        pltpu.make_async_remote_copy(
                            x_ref,
                            o_ref.at[mate_slot],
                            s1_s.at[0],
                            s1_r.at[0],
                            device_id={axis: grp[mate_slot]},
                            device_id_type=_MESH,
                        ).wait_recv()
                        pltpu.make_async_remote_copy(
                            o_ref.at[other_slot],
                            o_ref.at[other_slot],
                            s2_s.at[0],
                            s2_r.at[0],
                            device_id={axis: grp[mate_slot]},
                            device_id_type=_MESH,
                        ).wait_recv()

                        d2d_1.wait_send()
                        ici_1.wait_send()
                        d2d_2.wait_send()

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((4, rows, cols), x_2d.dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
        ],
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        name="qsa_dcp_hier_qgate_gather",
        **_interpret_kw(interpret),
    )(x_2d)


def dcp_qgate_gather_local(
    qgate: jax.Array,
    *,
    axis: str,
    groups,
    chip_pairs=None,
    max_rows: int = MAX_ONESHOT_ROWS,
    collective_id: int = QGATE_COLLECTIVE_ID,
    interpret=False,
) -> jax.Array:
    """Inside ``shard_map``: ``[rows, cols]`` -> ``[size, rows, cols]``."""
    groups = check_dcp_groups(groups)
    size = len(groups[0])
    rows, cols = qgate.shape
    if (
        jnp.dtype(qgate.dtype) == jnp.bfloat16
        and 0 < rows <= max_rows
        and cols > 0
        and cols % _LANES == 0
    ):
        up = -(-rows // 8) * 8
        work = jnp.pad(qgate, ((0, up - rows), (0, 0))) if up != rows else qgate
        if size == 4 and chip_pairs is not None:
            gathered = dcp_hier_qgate_gather(
                work,
                axis=axis,
                groups=groups,
                chip_pairs=chip_pairs,
                collective_id=collective_id,
                interpret=interpret,
            )
        else:
            gathered = dcp_oneshot_gather_128(
                work,
                axis=axis,
                groups=groups,
                collective_id=collective_id,
                interpret=interpret,
                name="qsa_dcp_oneshot_qgate_gather",
            )
        return gathered[:, :rows, :] if up != rows else gathered

    return lax.all_gather(
        qgate, axis, axis=0, tiled=False, axis_index_groups=groups
    )


def dcp_lse_gather_local(
    lse: jax.Array,
    *,
    axis: str,
    groups,
    max_rows: int = MAX_ONESHOT_ROWS,
    collective_id: int = LSE_COLLECTIVE_ID,
    interpret=False,
) -> jax.Array:
    """Inside ``shard_map``: ``[rows, H_all]`` f32 -> ``[size, rows, H_all]``."""
    groups = check_dcp_groups(groups)
    size = len(groups[0])
    rows, heads_all = lse.shape
    numel = rows * heads_all
    if jnp.dtype(lse.dtype) == jnp.float32 and 0 < rows <= max_rows and numel > 0:
        flat = lse.reshape(-1)
        pad = (-numel) % _LANES
        if pad:
            flat = jnp.pad(flat, (0, pad))
        packed = flat.reshape(-1, _LANES)
        gathered_2d = dcp_oneshot_gather_128(
            packed,
            axis=axis,
            groups=groups,
            collective_id=collective_id,
            interpret=interpret,
            name="qsa_dcp_oneshot_lse_gather",
        )
        return gathered_2d.reshape(size, -1)[:, :numel].reshape(
            size, rows, heads_all
        )

    return lax.all_gather(
        lse, axis, axis=0, tiled=False, axis_index_groups=groups
    )


def dcp_lse_gather_proj_share_local(
    out: jax.Array,
    lse: jax.Array,
    gate_all: jax.Array,
    *,
    axis: str,
    groups,
    max_rows: int = MAX_ONESHOT_ROWS,
    collective_id: int = LSE_COLLECTIVE_ID,
    interpret=False,
) -> jax.Array:
    """Inside ``shard_map``: fused VMEM ``lse`` gather + ``dcp_merge_proj_share``."""
    lse_all = dcp_lse_gather_local(
        lse,
        axis=axis,
        groups=groups,
        max_rows=max_rows,
        collective_id=collective_id,
        interpret=interpret,
    )
    return dcp_merge_proj_share_step(out, lse, lse_all, gate_all)


def dcp_qgate_gather_global_fn(
    mesh,
    *,
    axis: str,
    groups,
    chip_pairs=None,
    max_rows: int = MAX_ONESHOT_ROWS,
    collective_id: int = QGATE_COLLECTIVE_ID,
    interpret=False,
):
    """Global ``jax_op`` fn: ``[8 * rows, cols]`` -> ``[8 * size, rows, cols]``."""
    from jax.sharding import PartitionSpec

    spec = PartitionSpec(axis)
    body = functools.partial(
        dcp_qgate_gather_local,
        axis=axis,
        groups=groups,
        chip_pairs=chip_pairs,
        max_rows=max_rows,
        collective_id=collective_id,
        interpret=interpret,
    )

    def fn(qgate: jax.Array) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec,), out_specs=spec, check_vma=False
        )(qgate)

    return fn


def dcp_lse_gather_proj_share_global_fn(
    mesh,
    *,
    axis: str,
    groups,
    max_rows: int = MAX_ONESHOT_ROWS,
    collective_id: int = LSE_COLLECTIVE_ID,
    interpret=False,
):
    """Global ``jax_op`` function for fused ``lse_all`` gather + ``proj`` share."""
    from jax.sharding import PartitionSpec

    spec = PartitionSpec(axis)
    body = functools.partial(
        dcp_lse_gather_proj_share_local,
        axis=axis,
        groups=groups,
        max_rows=max_rows,
        collective_id=collective_id,
        interpret=interpret,
    )

    def fn(out: jax.Array, lse: jax.Array, gate_all: jax.Array) -> jax.Array:
        return jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )(out, lse, gate_all)

    return fn
