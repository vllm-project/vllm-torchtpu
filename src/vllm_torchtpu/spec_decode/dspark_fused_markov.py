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
"""Opt-in Pallas kernels for the DSpark sequential Markov drafting loop.

Both kernels default OFF:

1. ``TPU_DSPARK_FUSED_MARKOV_STEP=1`` or ``TPU_DSPARK_FUSED_MARKOV_V2=1``
   (``pallas::dspark_fused_markov_greedy_step``): a single-pass,
   weight-stationary TensorCore kernel per *greedy* Markov step that streams
   ``w2_t [R, V_shard]`` and the step's logits through double-buffered VMEM
   tiles and returns this rank's ``(max_val, global_idx)`` of
   ``logits_step + scale * (me @ w2_t)`` with PyTorch's BF16 bias rounding and
   lowest-index tie-break. Only the greedy (argmax) draft step is fused; the
   probabilistic / Gumbel step stays in the PyTorch loop in ``dspark.py``.

2. ``TPU_DSPARK_MARKOV_SMALL_AG_8=1`` (``pallas::dspark_markov_small_ag_8_dp*``):
   a 3-hop 8-core VMEM RDMA all-gather ``f32[B, F] -> f32[B, 8, F]`` (in
   logical TP order) for the per-step Markov stats on a 2D (dp, tp=8) EP mesh,
   ``B * F <= 1024``.
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs

_NUM_CORES_8 = 8
_SMALL_AG_CAP_ELEMS = 8 * 128  # 1024 f32 = 4 KiB (1 VREG tile; B <= 204 at F=5)

# Greedy-step tiling constants: weight-stationary single-pass w2_t through
# B <= 128, x16-aligned rows.
_MARKOV_V2_BM_ALIGN = 16
_MARKOV_V2_BM_CHUNK = 128
_MARKOV_V2_NTILE = 512
_MARKOV_V2_NSUB = 256
# Pin MSUB=32 (8.0V bias tile) + single-chunk outer loop so live vregs stay
# <= 28 even at B=80..128.
_MARKOV_V2_MSUB = 32
_MARKOV_V2_MVPU = 16

# Module-level registries populated once outside torch.compile.
_GREEDY_STEP_OPS: dict[float, Any] = {}
_SMALL_AG_8_OP: Any = None
_SMALL_AG_8_RANK: Any = None


def markov_small_ag_8_enabled() -> bool:
    """Whether ``TPU_DSPARK_MARKOV_SMALL_AG_8`` is on (default off)."""
    return bool(envs.TPU_DSPARK_MARKOV_SMALL_AG_8)


def fused_markov_step_enabled() -> bool:
    """Whether the fused greedy Markov step is requested (default off).

    ``TPU_DSPARK_FUSED_MARKOV_V2`` and ``TPU_DSPARK_FUSED_MARKOV_STEP`` both
    enable the same kernel: V2 only fuses the greedy draft step; the
    probabilistic / Gumbel step stays in the PyTorch loop.
    """
    return bool(envs.TPU_DSPARK_FUSED_MARKOV_V2 or envs.TPU_DSPARK_FUSED_MARKOV_STEP)


# =============================================================================
# Single-Pass Weight-Stationary Fused GREEDY Markov Step (V2)
# =============================================================================
def _fused_markov_greedy_step_kernel(
    logits_hbm_ref: Any,  # [b_pad, v_shard] f32 (HBM)
    me_ref: Any,  # [bm, rank_dim] bf16/f32 (VMEM)
    w2_hbm_ref: Any,  # [rank_dim, v_shard] bf16/f32 (HBM)
    start_tok_ref: Any,  # [1] i32 (SMEM)
    out_stats_ref: Any,  # [bm, 128] f32 (VMEM)
    w2_buf: Any,  # [2, rank_dim, n_tile] w2_dtype (VMEM)
    lstep_buf: Any,  # [2, bm, n_tile] f32 (VMEM)
    carry_max_ref: Any,  # [bm, 128] f32 (VMEM)
    carry_idx_ref: Any,  # [bm, 128] i32 (VMEM)
    w2_sem: Any,  # DMA(2,)
    lstep_sem: Any,  # DMA(2,)
    *,
    logit_scale: float,
    bias_bf16_round: bool,
) -> None:
    """Single-pass fused greedy Markov step: ``max(logits_step + me @ w2_t)``."""
    bm = int(me_ref.shape[0])
    v_shard = int(logits_hbm_ref.shape[1])
    n_tile = int(w2_buf.shape[2])
    n_tiles = v_shard // n_tile
    b0 = pl.program_id(0) * bm
    start_tok = start_tok_ref[0]
    m_vpu = min(_MARKOV_V2_MVPU, bm)
    m_sub = _MARKOV_V2_MSUB if (bm % _MARKOV_V2_MSUB == 0) else m_vpu
    n_sub = _MARKOV_V2_NSUB
    scale_f32 = jnp.float32(logit_scale)
    neg_inf = jnp.float32(-1e38)
    lanes_iota = lax.broadcasted_iota(jnp.int32, (m_vpu, 128), 1)

    for m0 in range(0, bm, m_vpu):
        ms = pl.ds(m0, m_vpu)
        carry_max_ref[ms, :] = jnp.full((m_vpu, 128), neg_inf, dtype=jnp.float32)
        carry_idx_ref[ms, :] = jnp.zeros((m_vpu, 128), dtype=jnp.int32)

    def _start_tile(t_idx: Any, slot: int) -> None:
        n_off = t_idx * n_tile
        pltpu.make_async_copy(
            w2_hbm_ref.at[:, pl.ds(n_off, n_tile)],
            w2_buf.at[slot],
            w2_sem.at[slot],
        ).start()
        pltpu.make_async_copy(
            logits_hbm_ref.at[pl.ds(b0, bm), pl.ds(n_off, n_tile)],
            lstep_buf.at[slot],
            lstep_sem.at[slot],
        ).start()

    def _wait_tile(t_idx: Any, slot: int) -> None:
        n_off = t_idx * n_tile
        pltpu.make_async_copy(
            w2_hbm_ref.at[:, pl.ds(n_off, n_tile)],
            w2_buf.at[slot],
            w2_sem.at[slot],
        ).wait()
        pltpu.make_async_copy(
            logits_hbm_ref.at[pl.ds(b0, bm), pl.ds(n_off, n_tile)],
            lstep_buf.at[slot],
            lstep_sem.at[slot],
        ).wait()

    def _process_tile(t_idx: Any, slot: int) -> None:
        n_base = t_idx * n_tile
        for n_off in range(0, n_tile, n_sub):
            w2_sub = w2_buf[slot, :, pl.ds(n_off, n_sub)]
            for m0 in range(0, bm, m_sub):
                me_sub = me_ref[pl.ds(m0, m_sub), :]
                bias_sub = jnp.dot(me_sub, w2_sub, preferred_element_type=jnp.float32)
                if bias_bf16_round:
                    bias_sub = bias_sub.astype(jnp.bfloat16).astype(jnp.float32)
                if logit_scale != 1.0:
                    bias_sub = bias_sub * scale_f32
                for dm in range(0, m_sub, m_vpu):
                    ms_loc = pl.ds(m0 + dm, m_vpu)
                    cur_max = carry_max_ref[ms_loc, :]
                    cur_idx = carry_idx_ref[ms_loc, :]
                    for k128 in range(0, n_sub, 128):
                        col_off = n_off + k128
                        l_blk = lstep_buf[slot, ms_loc, pl.ds(col_off, 128)]
                        tot = l_blk + bias_sub[pl.ds(dm, m_vpu), pl.ds(k128, 128)]
                        g_idx = start_tok + jnp.int32(n_base + col_off) + lanes_iota
                        better = tot > cur_max
                        cur_max = jnp.where(better, tot, cur_max)
                        cur_idx = jnp.where(better, g_idx, cur_idx)
                    carry_max_ref[ms_loc, :] = cur_max
                    carry_idx_ref[ms_loc, :] = cur_idx

    _start_tile(0, 0)
    if n_tiles > 1:
        _start_tile(1, 1)

    def _loop_body(t: Any, _: Any) -> None:
        slot = t & 1
        _wait_tile(t, slot)
        _process_tile(t, slot)
        nxt = t + 2

        @pl.when(nxt < n_tiles)
        def _prefetch() -> None:
            _start_tile(nxt, slot)

    lax.fori_loop(0, n_tiles, _loop_body, None)

    for m0 in range(0, bm, m_vpu):
        ms = pl.ds(m0, m_vpu)
        c_max = carry_max_ref[ms, :]  # (m_vpu, 128)
        c_idx = carry_idx_ref[ms, :]  # (m_vpu, 128)
        row_max = jnp.max(c_max, axis=-1, keepdims=True)
        big_i32 = jnp.int32(0x7FFFFFFF)
        row_idx = jnp.min(
            jnp.where(c_max == row_max, c_idx, big_i32), axis=-1, keepdims=True
        )
        out_row = jnp.where(
            lanes_iota == 0,
            jnp.broadcast_to(row_max, (m_vpu, 128)),
            jnp.where(
                lanes_iota == 1,
                jnp.broadcast_to(row_idx.astype(jnp.float32), (m_vpu, 128)),
                jnp.zeros((m_vpu, 128), dtype=jnp.float32),
            ),
        )
        out_stats_ref[ms, :] = out_row


def fused_markov_greedy_step_v2_jax(
    logits_step: jax.Array,
    me: jax.Array,
    w2_t: jax.Array,
    start_tok: jax.Array,
    *,
    logit_scale: float = 1.0,
    interpret: bool = False,
) -> jax.Array:
    """Single-pass fused greedy Markov step.

    Returns ``f32[B, 2]`` holding this rank's ``(max_val, global_idx)``.
    """
    b_orig = int(logits_step.shape[0])
    rank_dim = int(me.shape[1])
    n_tile = _MARKOV_V2_NTILE
    if b_orig <= _MARKOV_V2_BM_CHUNK:
        b_pad = (
            (b_orig + _MARKOV_V2_BM_ALIGN - 1) // _MARKOV_V2_BM_ALIGN
        ) * _MARKOV_V2_BM_ALIGN
        bm = b_pad
    else:
        bm = _MARKOV_V2_BM_CHUNK
        b_pad = ((b_orig + bm - 1) // bm) * bm
    pad_b = b_pad - b_orig
    l_in = (
        jnp.pad(logits_step.astype(jnp.float32), ((0, pad_b), (0, 0)))
        if pad_b
        else logits_step.astype(jnp.float32)
    )
    me_in = jnp.pad(me, ((0, pad_b), (0, 0))) if pad_b else me
    bias_bf16_round = w2_t.dtype == jnp.bfloat16

    out_stats_128 = pl.pallas_call(
        functools.partial(
            _fused_markov_greedy_step_kernel,
            logit_scale=float(logit_scale),
            bias_bf16_round=bias_bf16_round,
        ),
        grid=(b_pad // bm,),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY),  # logits_step
            pl.BlockSpec((bm, rank_dim), lambda i: (i, 0)),  # me
            pl.BlockSpec(memory_space=pl.ANY),  # w2_t
            pl.BlockSpec(memory_space=pltpu.SMEM),  # start_tok
        ],
        out_specs=pl.BlockSpec((bm, 128), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((b_pad, 128), jnp.float32),
        scratch_shapes=[
            pltpu.VMEM((2, rank_dim, n_tile), w2_t.dtype),
            pltpu.VMEM((2, bm, n_tile), jnp.float32),
            pltpu.VMEM((bm, 128), jnp.float32),
            pltpu.VMEM((bm, 128), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=24 * 1024 * 1024,
        ),
        interpret=interpret,
        name=f"dspark_fused_markov_greedy_v2_bm{bm}",
    )(l_in, me_in, w2_t, start_tok.astype(jnp.int32).reshape(1))
    return out_stats_128[:b_orig, :2]


def register_fused_markov_greedy_step_op(logit_scale: float = 1.0) -> bool:
    """Register ``pallas::dspark_fused_markov_greedy_step`` outside compile."""
    scale_f = float(logit_scale)
    if scale_f in _GREEDY_STEP_OPS:
        return True
    import torch
    from torch_tpu._internal import pallas

    def _entry(
        logits_step: jax.Array,
        me: jax.Array,
        w2_t: jax.Array,
        start_tok: jax.Array,
    ) -> jax.Array:
        return fused_markov_greedy_step_v2_jax(
            logits_step, me, w2_t, start_tok, logit_scale=scale_f
        )

    def _fake(
        logits_step: torch.Tensor,
        me: torch.Tensor,
        w2_t: torch.Tensor,
        start_tok: torch.Tensor,
    ) -> torch.Tensor:
        del me, w2_t, start_tok
        return logits_step.new_empty((logits_step.shape[0], 2), dtype=torch.float32)

    suffix = "" if scale_f == 1.0 else f"_s{abs(hash(scale_f)) % 100000}"
    op = pallas.jax_op(f"pallas::dspark_fused_markov_greedy_step{suffix}", _entry)
    op.register_fake(_fake)
    _GREEDY_STEP_OPS[scale_f] = op
    return True


def can_use_fused_markov_greedy_step(
    logits_step: Any,
    me: Any,
    w2_t: Any,
    logit_scale: float = 1.0,
) -> bool:
    scale_f = float(logit_scale)
    return (
        scale_f in _GREEDY_STEP_OPS
        and logits_step.device.type == "tpu"
        and logits_step.ndim == 2
        and me.ndim == 2
        and w2_t.ndim == 2
        and logits_step.shape[0] > 0
        and logits_step.shape[1] >= _MARKOV_V2_NTILE
        and logits_step.shape[1] % _MARKOV_V2_NTILE == 0
        and me.shape[1] >= 128
        and me.shape[1] % 128 == 0
        and me.dtype == w2_t.dtype
        and w2_t.shape[0] == me.shape[1]
        and w2_t.shape[1] == logits_step.shape[1]
    )


def run_fused_markov_greedy_step(
    logits_step: Any,
    me: Any,
    w2_t: Any,
    start_tok: Any,
    *,
    logit_scale: float = 1.0,
) -> Any:
    op = _GREEDY_STEP_OPS[float(logit_scale)]
    return op(logits_step.contiguous(), me.contiguous(), w2_t, start_tok)


# =============================================================================
# Tiny 3-Hop 8-Core (4-Chip Intra-Host 2x2x1) VMEM RDMA All-Gather on 2D (dp, tp)
# =============================================================================
def _markov_small_ag_8_kernel(
    x_ref: Any,  # (1, 8, 128) f32 VMEM
    rank_ref: Any,  # (1,) i32 SMEM -> global EP mesh index 0..31
    out_ref: Any,  # (8, 8, 128) f32 VMEM
    send_sem: Any,  # DMA(3,)
    recv_sem: Any,  # DMA(3,)
    *,
    axis_name: str,
) -> None:
    ep_me = rank_ref[0]
    host_base = ep_me & jnp.int32(~7)
    me = ep_me & jnp.int32(7)
    partner = host_base + (me ^ jnp.int32(1))
    nb0 = host_base + (me ^ jnp.int32(2))
    nb1 = host_base + (me ^ jnp.int32(4))
    mesh_id_type = pl.DeviceIdType.MESH

    out_ref[me, :, :] = x_ref[0, :, :]

    bsem = pltpu.get_barrier_semaphore()
    for p in (partner, nb0, nb1):
        pl.semaphore_signal(
            bsem, 1, device_id={axis_name: p}, device_id_type=mesh_id_type
        )
    pl.semaphore_wait(bsem, 3)

    # Stage 0 (intra-chip, 4 KiB): swap bit 0 <-> bit 1.
    s0 = pltpu.make_async_remote_copy(
        src_ref=out_ref.at[pl.ds(me, 1)],
        dst_ref=out_ref.at[pl.ds(me, 1)],
        send_sem=send_sem.at[0],
        recv_sem=recv_sem.at[0],
        device_id={axis_name: partner},
        device_id_type=mesh_id_type,
    )
    s0.start()
    s0.wait_send()
    s0.wait_recv()

    # Stage 1 (X-axis, 8 KiB): own chip [me & ~1 : +2].
    b1 = me & jnp.int32(~1)
    s1 = pltpu.make_async_remote_copy(
        src_ref=out_ref.at[pl.ds(b1, 2)],
        dst_ref=out_ref.at[pl.ds(b1, 2)],
        send_sem=send_sem.at[1],
        recv_sem=recv_sem.at[1],
        device_id={axis_name: nb0},
        device_id_type=mesh_id_type,
    )
    s1.start()
    s1.wait_send()
    s1.wait_recv()

    # Stage 2 (Y-axis, 16 KiB): X-pair [me & ~3 : +4].
    b2 = me & jnp.int32(~3)
    s2 = pltpu.make_async_remote_copy(
        src_ref=out_ref.at[pl.ds(b2, 4)],
        dst_ref=out_ref.at[pl.ds(b2, 4)],
        send_sem=send_sem.at[2],
        recv_sem=recv_sem.at[2],
        device_id={axis_name: nb1},
        device_id_type=mesh_id_type,
    )
    s2.start()
    s2.wait_send()
    s2.wait_recv()


def markov_small_ag_8_local(
    local_stats: jax.Array,
    rank: jax.Array,
    *,
    axis_name: str,
    gather_idx: tuple[int, ...],
    interpret: Any = False,
) -> jax.Array:
    """3-hop 8-core VMEM all-gather ``f32[B, F] -> f32[B, 8, F]`` (logical TP order)."""
    b, f = int(local_stats.shape[0]), int(local_stats.shape[1])
    flat_n = b * f
    if flat_n > _SMALL_AG_CAP_ELEMS:
        raise ValueError(
            f"dspark_markov_small_ag_8 requires B*F <= {_SMALL_AG_CAP_ELEMS}, "
            f"got {b}*{f}={flat_n}"
        )
    flat = local_stats.astype(jnp.float32).reshape(flat_n)
    pad_n = _SMALL_AG_CAP_ELEMS - flat_n
    padded = (jnp.pad(flat, (0, pad_n)) if pad_n else flat).reshape(1, 8, 128)

    raw = pl.pallas_call(
        functools.partial(_markov_small_ag_8_kernel, axis_name=axis_name),
        out_shape=jax.ShapeDtypeStruct((_NUM_CORES_8, 8, 128), jnp.float32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        scratch_shapes=[
            pltpu.SemaphoreType.DMA((3,)),
            pltpu.SemaphoreType.DMA((3,)),
        ],
        compiler_params=pltpu.CompilerParams(collective_id=7),
        interpret=interpret,
        name="dspark_markov_small_ag_8",
    )(padded, rank.astype(jnp.int32).reshape(1))

    ordered = raw[jnp.asarray(gather_idx, dtype=jnp.int32)]
    unpacked = ordered.reshape(_NUM_CORES_8, _SMALL_AG_CAP_ELEMS)[:, :flat_n].reshape(
        _NUM_CORES_8, b, f
    )
    return jnp.transpose(unpacked, (1, 0, 2))


def prebuild_markov_small_ag_8(device: Any) -> bool:
    """Pre-register ``pallas::dspark_markov_small_ag_8`` on a 2D (dp, tp=8) mesh.

    Call once on every rank, outside ``torch.compile``: every rank computes a
    refusal reason and the reasons are exchanged over the world CPU group, so
    the op is armed on all ranks or on none (the kernel is a collective over
    the whole EP mesh). The decision is logged on every rank.
    """
    global _SMALL_AG_8_OP, _SMALL_AG_8_RANK
    if not markov_small_ag_8_enabled():
        return False
    if _SMALL_AG_8_OP is not None:
        return True
    if getattr(device, "type", None) != "tpu":
        return False

    import torch
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import jax_op
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        build_ep_mesh,
        ep_mesh_index,
        ep_rank_order,
    )
    from vllm_torchtpu.distributed.hier_reduce_scatter import _agreed_reason
    from vllm_torchtpu.logger import init_logger

    log = init_logger(__name__)
    if not torch.distributed.is_initialized():
        return False

    tp = parallel_state.get_tp_group()
    dp = parallel_state.get_dp_group()
    dp_size = int(dp.world_size) if dp is not None else 1
    tp_size = int(tp.world_size)
    rank = int(torch.distributed.get_rank())

    reason: str | None = None
    ep_mesh = None
    my_ep_idx = None
    gather_idx_t: tuple[int, ...] = ()
    # tp_size is uniform across ranks, so either every rank reaches the
    # (collective) build_ep_mesh below or none does.
    if tp_size != _NUM_CORES_8:
        reason = f"TP world_size={tp_size} != {_NUM_CORES_8}"
    else:
        ep_mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        my_ep_idx = ep_mesh_index()
        if ep_mesh is None or order is None or my_ep_idx is None:
            reason = "EP mesh unavailable"
        elif int(ep_mesh.shape[EP_AXIS_NAME]) != dp_size * tp_size:
            reason = (
                f"EP mesh size {int(ep_mesh.shape[EP_AXIS_NAME])} != "
                f"dp*tp={dp_size * tp_size}"
            )
        else:
            # Every DP host slice must share the same intra-host logical TP
            # permutation.
            ref_perm = tuple(int(order[s]) % tp_size for s in range(tp_size))
            if sorted(ref_perm) != list(range(tp_size)):
                reason = f"invalid intra-host TP permutation {ref_perm}"
            elif any(
                tuple(int(order[d * tp_size + s]) % tp_size for s in range(tp_size))
                != ref_perm
                for d in range(1, dp_size)
            ):
                reason = "non-uniform TP order across DP"
            else:
                gather_idx = [0] * tp_size
                for slot, logical_tp in enumerate(ref_perm):
                    gather_idx[logical_tp] = slot
                gather_idx_t = tuple(gather_idx)

    agreed = _agreed_reason(reason)
    if agreed is not None:
        log.info("TPU_DSPARK_MARKOV_SMALL_AG_8 skipped on rank %d: %s", rank, agreed)
        return False
    assert ep_mesh is not None and my_ep_idx is not None

    in_spec = P(EP_AXIS_NAME, None)
    rank_spec = P(EP_AXIS_NAME)
    out_spec = P(EP_AXIS_NAME, None, None)

    def _body(block: jax.Array, rank: jax.Array) -> jax.Array:
        return markov_small_ag_8_local(
            block, rank, axis_name=EP_AXIS_NAME, gather_idx=gather_idx_t
        )

    def _fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            _body,
            mesh=ep_mesh,
            in_specs=(in_spec, rank_spec),
            out_specs=out_spec,
            check_vma=False,
        )(x, rank)

    def _fake(x: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
        del rank
        return x.new_empty((x.shape[0], _NUM_CORES_8, x.shape[1]), dtype=torch.float32)

    op = jax_op(
        f"pallas::dspark_markov_small_ag_8_dp{dp_size}",
        _fn,
        mesh=ep_mesh,
        input_partition_specs=(in_spec, rank_spec),
        output_partition_specs=out_spec,
    )
    op.register_fake(_fake)
    _SMALL_AG_8_OP = op
    _SMALL_AG_8_RANK = torch.tensor([my_ep_idx], dtype=torch.int32, device=device)
    log.info(
        "TPU_DSPARK_MARKOV_SMALL_AG_8 armed on rank %d: dp=%d tp=8 gather_idx=%s "
        "cap=%d elems",
        rank,
        dp_size,
        gather_idx_t,
        _SMALL_AG_CAP_ELEMS,
    )
    return True


def can_use_markov_small_ag_8(local_stats: Any) -> bool:
    return (
        _SMALL_AG_8_OP is not None
        and _SMALL_AG_8_RANK is not None
        and local_stats.device.type == "tpu"
        and local_stats.ndim == 2
        and local_stats.shape[0] > 0
        and local_stats.shape[1] > 0
        and int(local_stats.shape[0]) * int(local_stats.shape[1]) <= _SMALL_AG_CAP_ELEMS
    )


def run_markov_small_ag_8(local_stats: Any) -> Any:
    return _SMALL_AG_8_OP(local_stats.float().contiguous(), _SMALL_AG_8_RANK)
