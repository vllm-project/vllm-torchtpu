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

# Adapted from sglang-jax epic/glm_5_2 at c948bdda9 for the TorchTPU EP mesh.
"""GLM FP8 decode MoE with double-buffered expert weights.

Keep tokens in VMEM and stream pairs of gate/up and down tiles along the
intermediate dimension. Scale FP8 dot products by the activation and weight
scales while overlapping the down-projection DMA with gate/up compute.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

P = jax.sharding.PartitionSpec
cdiv = pl.cdiv


# ---------------------------------------------------------------------------
# Block config
# ---------------------------------------------------------------------------


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FusedMoEBlockConfig:
    bt: int
    bf: int
    btc: int
    bts: int | None = None

    def effective_for(
        self,
        *,
        num_tokens: int,
        ep_size: int,
    ) -> FusedMoEBlockConfig:
        if ep_size <= 0:
            raise ValueError(f"Expected {ep_size=} > 0.")
        if num_tokens % ep_size != 0:
            raise ValueError(f"Expected {num_tokens=} divisible by {ep_size=}.")

        local_num_tokens = num_tokens // ep_size
        bt = min(self.bt, local_num_tokens)
        bt = math.gcd(bt, local_num_tokens)
        max_bts = bt * ep_size
        bts = bt if self.bts is None else min(self.bts, max_bts)
        btc = min(self.btc, bts)
        if bts % btc != 0:
            raise ValueError(f"Expected {bts=} divisible by {btc=}.")
        return FusedMoEBlockConfig(bt=bt, bf=self.bf, btc=btc, bts=bts)

    def tree_flatten(self):
        bts = 0 if self.bts is None else int(self.bts)
        return (), (self.bt, self.bf, self.btc, bts)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del children
        bt, bf, btc, bts = aux_data
        bts = None if bts == 0 else int(bts)
        return cls(bt=bt, bf=bf, btc=btc, bts=bts)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def align_to(x, a):
    return cdiv(x, a) * a


def get_dtype_packing(dtype):
    bits = jnp.dtype(dtype).itemsize * 8
    return 32 // bits


def validate_fused_moe_block_config(
    *,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    dtype: jnp.dtype,
    ep_size: int,
    block_config: FusedMoEBlockConfig,
):
    bc = block_config.effective_for(num_tokens=num_tokens, ep_size=ep_size)
    bt, bf, btc = bc.bt, bc.bf, bc.btc
    bts = bc.bts
    assert bts is not None  # effective_for resolves the tile size.

    local_num_tokens = num_tokens // ep_size
    if local_num_tokens % bt != 0:
        raise ValueError(f"{local_num_tokens=} must be divisible by {bt=}.")
    if intermediate_size % bf != 0:
        raise ValueError(f"{intermediate_size=} must be divisible by {bf=}.")
    if hidden_size % 128 != 0:
        raise ValueError(f"{hidden_size=} must be aligned to 128.")
    if bf % 128 != 0:
        raise ValueError(f"{bf=} must be aligned to 128.")
    if btc % 8 != 0:
        raise ValueError(f"{btc=} must be aligned to 8 (VREG sublane).")
    if bts % btc != 0:
        raise ValueError(f"{bts=} must be divisible by {btc=}.")


def _fused_ep_moe_kernel(
    rank_ref,
    # --- HBM inputs ---
    tokens_hbm,  # (local_num_tokens, t_packing, h_per_t)
    w1_hbm,  # (local_num_experts, hidden_size, intermediate_size)
    w2_hbm,  # (local_num_experts, intermediate_size, hidden_size)
    w3_hbm,  # (local_num_experts, hidden_size, intermediate_size)
    w1_scale_hbm,  # None | (local_num_experts, H // quant_block_k, 1, I)
    w2_scale_hbm,  # None | (local_num_experts, I // quant_block_k, 1, H)
    w3_scale_hbm,  # None | (local_num_experts, H // quant_block_k, 1, I)
    topk_weights_hbm,  # (local_num_tokens, top_k)
    topk_ids_hbm,  # (local_num_tokens, top_k)
    a2a_s_x2_hbm,  # (expert_buffer_count, ...) or (2, expert_buffer_count, ...)
    a2a_s_acc_x2_hbm,  # (expert_buffer_count, ...) or (2, expert_buffer_count, ...)
    a2a_g_hbm,  # (num_experts, bt, t_packing, h_per_t)
    tokens_fp8_hbm,  # None | (local_num_tokens, t_packing, h_per_t) fp8
    shared_partial_hbm,  # None | (2, bt, hidden_size) bf16 TP2 shared partial
    # --- HBM output ---
    output_hbm,  # (local_num_tokens, hidden_size) or (2, bt, hidden_size)
    # --- SMEM scratch ---
    t2e_routing_x2_smem,  # (2, bt, padded_top_k)
    d2e_count_x2_smem,  # (2, num_devices, 1, padded_num_experts)
    expert_offsets_x2_smem,  # (2, 2, padded_num_experts)
    expert_starts_x2_smem,  # (2, 1, padded_num_experts)
    expert_sizes_x2_smem,  # (2, 1, padded_num_experts)
    active_ids_x2_smem,  # (smem_banks, local_num_experts) — compact loop
    n_active_x2_smem,  # (smem_banks, 1) — compact loop
    a2a_s_sends_x2_smem,  # (expert_buffer_count,) or (2, expert_buffer_count)
    # --- VMEM scratch ---
    d2e_count_x2_vmem,  # (2, num_devices, 1, padded_num_experts)
    a2a_g_acc_vmem,  # (2, top_k, acc_bt, t_packing, h_per_t)
    b_topk_weights_x2_vmem,  # (2, bt, padded_top_k)
    b_topk_ids_x2_vmem,  # (2, bt, padded_top_k)
    b_output_x2_vmem,  # (2, bt, hidden_size)
    # Weight double buffers — (2, t_packing, h_per_t, bf) or (2, t_packing, bf, h_per_t)
    b_w1_x2_vmem,  # (2, t_packing, h_per_t, bf)
    b_w3_x2_vmem,  # (2, t_packing, h_per_t, bf)
    b_w2_x2_vmem,  # (2, t_packing, bf, h_per_t)
    # Scale double buffers (None when not quantized)
    b_w1_scale_x2_vmem,  # None | (2, t_packing, h_per_t // qbk, 1, bf) f32
    b_w3_scale_x2_vmem,  # None | (2, t_packing, h_per_t // qbk, 1, bf) f32
    b_w2_scale_x2_vmem,  # None | (2, t_packing, bf // qbk, 1, h_per_t) f32
    # Dequant scratch (single-buf, populated after DMA wait, None when not quantized)
    # Gate/up accumulators (per bts tile)
    b_gate_acc_vmem,  # (bts, bf) f32
    b_up_acc_vmem,  # (bts, bf) f32
    # Token staging per bts tile
    b_x_vmem,  # (bts, t_packing, h_per_t) bf16
    # Output accumulator per bts tile
    b_y_acc_vmem,  # (bts, t_packing, h_per_t) f32
    # Output staging for HBM read-modify-write per bts tile
    b_y_stage_vmem,  # (bts, t_packing, h_per_t) bf16
    # Per-token activation scale (act_quant only)
    b_x_scale_vmem,  # None | (bts, 128) f32
    # --- Semaphores ---
    x_stage_sem,  # DMA(1,) — token staging
    y_store_sem,  # DMA(1,) — output store from y_acc
    local_sems,  # DMA(2, 10) — weight + topk + output + metadata
    send_x2_sems,  # DMA(expert_buffer_count,) or DMA(2, expert_buffer_count)
    recv_x2_sems,  # DMA(expert_buffer_count,) or DMA(2, expert_buffer_count)
    gather_send_x2_sems,  # DMA(expert_buffer_count,)
    a2a_gather_sem,  # One gather receive DMA counter per bank
    a2a_acc_sems,  # DMA(2,), one counter per gather buffer
    md_send_sems,  # (2,) — one DMA semaphore per metadata mailbox bank
    md_recv_sems,  # (2,) — one DMA semaphore per metadata mailbox bank
    barrier_sem,  # BARRIER
    scatter_stage_vmem,  # (1, t_packing, h_per_t) t_dtype — unused scratch
    scatter_stage_sem,  # DMA(1,) — unused scratch
    scatter_local_prefix_x2_smem,  # (1, 1, 1) int32 — unused scratch
    b_shared_peer_vmem,  # None | (bt, hidden_size) bf16 — TP2 peer shared partial
    b_shared_mine_vmem,  # None | (bt, hidden_size) bf16 — TP2 local shared partial
    shared_send_sem,  # None | DMA — TP2 shared partial send sem
    shared_recv_sem,  # None | DMA — TP2 shared partial recv sem
    shared_mine_sem,  # None | DMA — TP2 local shared partial load sem
    tp2_out_send_sem,  # None | DMA — TP2 direct output push send sem
    tp2_out_recv_sem,  # None | DMA — TP2 direct output push recv sem
    *,
    # Static params
    decode_prefetch: bool,
    top_k: int,
    dp_axis_name: str,
    enable_bt_scatter_overlap: bool = True,
    cross_expert_prefetch_mode: str = "full",
    fixed_gather_banks: int | None = 2,
    bt: int,
    bf: int,
    btc: int,
    bts: int,
    quant_block_k: int | None = None,
    routed_output_scale: float = 1.0,
    tp2_gather_output: bool = False,
):
    # ===== Dimension extraction =====
    my_id = rank_ref[0]
    has_tp2_peer = rank_ref.shape[0] >= 3
    tp_peer = rank_ref[1] if has_tp2_peer else my_id
    my_tp_slot = rank_ref[2] if has_tp2_peer else jnp.int32(0)
    peer_tp_slot = jnp.int32(1) - my_tp_slot
    has_shared_partial = shared_partial_hbm is not None
    num_devices = lax.axis_size(dp_axis_name)
    local_num_tokens = tokens_hbm.shape[0]
    local_num_experts, intermediate_size, hidden_size = w2_hbm.shape
    assert local_num_tokens % bt == 0
    num_bt = local_num_tokens // bt
    use_bt_scatter_bank = enable_bt_scatter_overlap and num_bt > 1
    use_gather_bank = num_bt > 1
    use_bt_banking = use_bt_scatter_bank or use_gather_bank
    use_fixed_gather_banks = (
        use_gather_bank
        and fixed_gather_banks is not None
        and fixed_gather_banks < num_bt
    )
    _gather_bank_count = fixed_gather_banks if use_fixed_gather_banks else num_bt
    num_bt_banks = (
        _gather_bank_count if use_gather_bank else (2 if use_bt_scatter_bank else 1)
    )
    # Km (metadata/topk depth) read from the metadata SMEM alloc: Km=K+1 on the
    # fixed path, else == num_bt_banks. Keeps inner/outer bank depths in sync.
    smem_banks = t2e_routing_x2_smem.shape[0] if use_gather_bank else 2
    expert_buffer_count = a2a_s_x2_hbm.shape[1 if use_bt_banking else 0]
    assert expert_buffer_count >= 1
    assert expert_buffer_count <= local_num_experts
    num_experts = a2a_g_hbm.shape[1 if use_gather_bank else 0]
    padded_num_experts = d2e_count_x2_smem.shape[-1]
    routing_smem_top_k = t2e_routing_x2_smem.shape[-1]
    assert padded_num_experts == align_to(num_experts, 128)
    assert routing_smem_top_k == align_to(top_k, 128)

    in_dtype = tokens_hbm.dtype  # bf16
    in_packing = get_dtype_packing(in_dtype)
    h_per_in = hidden_size // in_packing
    out_dtype = tokens_hbm.dtype  # bf16
    out_packing = in_packing
    h_per_out = h_per_in
    t_dtype = jnp.float8_e4m3fn
    t_packing = get_dtype_packing(t_dtype)
    h_per_t = hidden_size // t_packing

    num_bf = cdiv(intermediate_size, bf)

    per_channel = quant_block_k is None
    ffn1_qbk = h_per_t if per_channel else quant_block_k
    ffn2_qbk = bf if per_channel else quant_block_k
    n_sg = h_per_t // ffn1_qbk if ffn1_qbk is not None else 1
    n_sg2 = bf // ffn2_qbk if ffn2_qbk is not None else 1

    # The next expert's first tile must land in slot zero.
    can_cross_expert_prefetch = cross_expert_prefetch_mode == "full" and num_bf % 2 == 0
    # Only the joint gate/up schedule keeps both halves through tail rows.
    retain_weights = decode_prefetch and bt > 16
    can_bt_scatter_overlap = use_bt_scatter_bank

    # ===== Mesh device ID — returns tuple for DeviceIdType.MESH =====
    def get_mesh_device_id(ep_rank):
        return (ep_rank,)

    def a2a_bank_for_bt(bt_id):
        if use_gather_bank:
            return bt_id % num_bt_banks
        return bt_id & jnp.int32(1)

    def bt_bank_id(bt_id):
        if use_gather_bank:
            return bt_id % smem_banks
        return bt_id & jnp.int32(1)

    def a2a_s_ref(a2a_bank_id, e_sem_id, start, size):
        if use_bt_banking:
            return a2a_s_x2_hbm.at[a2a_bank_id, e_sem_id, pl.ds(start, size)]
        return a2a_s_x2_hbm.at[e_sem_id, pl.ds(start, size)]

    def a2a_s_acc_ref(a2a_bank_id, e_sem_id, start, size):
        if use_bt_banking:
            return a2a_s_acc_x2_hbm.at[a2a_bank_id, e_sem_id, pl.ds(start, size)]
        return a2a_s_acc_x2_hbm.at[e_sem_id, pl.ds(start, size)]

    def scatter_send_sem(a2a_bank_id, e_sem_id):
        if use_bt_banking:
            return send_x2_sems.at[a2a_bank_id, e_sem_id]
        return send_x2_sems.at[e_sem_id]

    def scatter_recv_sem(a2a_bank_id, e_sem_id):
        if use_bt_banking:
            return recv_x2_sems.at[a2a_bank_id, e_sem_id]
        return recv_x2_sems.at[e_sem_id]

    def scatter_sends_get(a2a_bank_id, e_sem_id):
        if use_bt_banking:
            return a2a_s_sends_x2_smem[a2a_bank_id, e_sem_id]
        return a2a_s_sends_x2_smem[e_sem_id]

    def scatter_sends_set(a2a_bank_id, e_sem_id, value):
        if use_bt_banking:
            a2a_s_sends_x2_smem[a2a_bank_id, e_sem_id] = value
        else:
            a2a_s_sends_x2_smem[e_sem_id] = value

    def a2a_g_ref(gather_bank_id, e_id, start, size):
        if use_gather_bank:
            return a2a_g_hbm.at[gather_bank_id, e_id, pl.ds(start, size)]
        return a2a_g_hbm.at[e_id, pl.ds(start, size)]

    def gather_send_sem_ref(gather_bank_id, e_sem_id):
        if use_gather_bank:
            return gather_send_x2_sems.at[gather_bank_id, e_sem_id]
        return gather_send_x2_sems.at[e_sem_id]

    def a2a_gather_sem_ref(gather_bank_id):
        if use_gather_bank:
            return a2a_gather_sem.at[gather_bank_id]
        return a2a_gather_sem

    @jax.named_scope("sync_barrier")
    def sync_barrier():
        for i in range(num_devices):
            pl.semaphore_signal(
                barrier_sem,
                device_id=get_mesh_device_id(i),
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(barrier_sem, num_devices)

    # ===== Topk fetch/wait =====
    @jax.named_scope("topk_fetch")
    def start_fetch_topk(*, bt_id, priority=0):
        bt_sem_id = bt_bank_id(bt_id)
        bt_start = bt_id * bt
        pltpu.make_async_copy(
            src_ref=topk_weights_hbm.at[pl.ds(bt_start, bt)],
            dst_ref=b_topk_weights_x2_vmem.at[bt_sem_id, pl.ds(0, bt)],
            sem=local_sems.at[bt_sem_id, 0],
        ).start(priority=priority)
        pltpu.make_async_copy(
            src_ref=topk_ids_hbm.at[pl.ds(bt_start, bt)],
            dst_ref=b_topk_ids_x2_vmem.at[bt_sem_id, pl.ds(0, bt)],
            sem=local_sems.at[bt_sem_id, 0],
        ).start(priority=priority)

    @jax.named_scope("topk_fetch_wait")
    def wait_fetch_topk(*, bt_id):
        bt_sem_id = bt_bank_id(bt_id)
        pltpu.make_async_copy(
            src_ref=b_topk_weights_x2_vmem.at[bt_sem_id],
            dst_ref=b_topk_weights_x2_vmem.at[bt_sem_id],
            sem=local_sems.at[bt_sem_id, 0],
        ).wait()
        pltpu.make_async_copy(
            src_ref=b_topk_ids_x2_vmem.at[bt_sem_id],
            dst_ref=b_topk_ids_x2_vmem.at[bt_sem_id],
            sem=local_sems.at[bt_sem_id, 0],
        ).wait()

    # ===== All-reduce metadata =====
    # Copies routing + metadata into SMEM via VMEM staging (HBM→VMEM→SMEM).
    @jax.named_scope("all_reduce_metadata")
    def all_reduce_metadata(*, bt_id, bt_sem_id, t2e_routing):
        offsets_sem = local_sems.at[bt_sem_id, 8]
        routing_sem = local_sems.at[bt_sem_id, 9]
        # Keep the direct-all-gather mailbox alive for the full kernel. Two
        # banks are sufficient: before a rank can start metadata generation
        # N+2, it must receive generation N+1 from every peer, which means
        # every peer has already finished consuming generation N. The DMA
        # semaphores must use the same bank so an N+1 completion cannot satisfy
        # an N wait while ranks progress at different speeds.
        md_bank_id = bt_id & jnp.int32(1)
        d2e_count_vmem = d2e_count_x2_vmem.at[md_bank_id]
        md_send_sem = md_send_sems.at[md_bank_id]
        md_recv_sem = md_recv_sems.at[md_bank_id]

        def _inkernel_allreduce(
            t2e_routing_vmem,
            offsets_vmem,
            starts_vmem,
            sizes_vmem,
        ):
            offsets_vmem[...] = jnp.zeros_like(offsets_vmem)
            offsets_copy = pltpu.async_copy(
                src_ref=offsets_vmem,
                dst_ref=expert_offsets_x2_smem.at[bt_sem_id],
                sem=offsets_sem,
            )
            t2e_routing_vmem[...] = t2e_routing[:, :routing_smem_top_k]
            t2e_routing_copy = pltpu.async_copy(
                src_ref=t2e_routing_vmem,
                dst_ref=t2e_routing_x2_smem.at[bt_sem_id],
                sem=routing_sem,
            )

            expert_iota = lax.broadcasted_iota(
                jnp.int32,
                (1, 1, padded_num_experts),
                2,
            )
            routing_expanded = jnp.expand_dims(
                t2e_routing[:, :top_k],
                axis=2,
            )
            mask = (routing_expanded == expert_iota).astype(jnp.int32)
            local_sizes = jnp.sum(
                mask,
                axis=(0, 1),
                keepdims=True,
            ).reshape(1, padded_num_experts)

            # Every peer writes its complete histogram row before the reduction,
            # so no receiver-side initialization is needed. Clearing the full
            # bank here is racy: a faster peer may already have written its row.
            d2e_count_vmem[my_id] = local_sizes

            # Metadata all-reduce = 1-round direct all-gather of per-device
            # histogram rows via fori_loop + dynamic device_id. No static unroll
            # (compile-safe at any ep), no per-round sync_barrier (the old log2(N)
            # butterfly's barriers dominated cross-host cost at large ep). Push my
            # row to every peer, drain, then the local sum below reduces. Replaces
            # the former butterfly / ring / static-unroll variants — validated
            # bit-identical and -8~10% faster than butterfly at ep=32.
            def _md_push(step, _):
                peer_id = (my_id + step) % jnp.int32(num_devices)
                pltpu.make_async_remote_copy(
                    src_ref=d2e_count_vmem.at[
                        my_id, pl.ds(0, 1), pl.ds(0, padded_num_experts)
                    ],
                    dst_ref=d2e_count_vmem.at[
                        my_id, pl.ds(0, 1), pl.ds(0, padded_num_experts)
                    ],
                    send_sem=md_send_sem,
                    recv_sem=md_recv_sem,
                    device_id=get_mesh_device_id(peer_id),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()
                return None

            lax.fori_loop(1, num_devices, _md_push, None, unroll=False)

            def _md_drain(step, _):
                recv_slot = (my_id + step) % jnp.int32(num_devices)
                recv_ref = d2e_count_vmem.at[
                    recv_slot, pl.ds(0, 1), pl.ds(0, padded_num_experts)
                ]
                pltpu.make_async_copy(
                    src_ref=recv_ref, dst_ref=recv_ref, sem=md_recv_sem
                ).wait()
                send_ref = d2e_count_vmem.at[
                    my_id, pl.ds(0, 1), pl.ds(0, padded_num_experts)
                ]
                pltpu.make_async_copy(
                    src_ref=send_ref, dst_ref=send_ref, sem=md_send_sem
                ).wait()
                return None

            lax.fori_loop(1, num_devices, _md_drain, None, unroll=False)

            reduced_sizes = jnp.zeros((1, padded_num_experts), dtype=jnp.int32)
            reduced_starts = jnp.zeros((1, padded_num_experts), dtype=jnp.int32)
            for dev_id in range(num_devices):
                dev_sizes = d2e_count_vmem[dev_id]
                reduced_sizes += dev_sizes
                reduced_starts += lax.select(
                    dev_id < my_id,
                    dev_sizes,
                    jnp.zeros_like(dev_sizes),
                )

            starts_vmem[...] = reduced_starts
            sizes_vmem[...] = reduced_sizes

            starts_copy = pltpu.async_copy(
                src_ref=starts_vmem,
                dst_ref=expert_starts_x2_smem.at[bt_sem_id],
                sem=local_sems.at[bt_sem_id, 1],
            )
            sizes_copy = pltpu.async_copy(
                src_ref=sizes_vmem,
                dst_ref=expert_sizes_x2_smem.at[bt_sem_id],
                sem=local_sems.at[bt_sem_id, 2],
            )
            d2e_count_copy = pltpu.async_copy(
                src_ref=d2e_count_vmem,
                dst_ref=d2e_count_x2_smem.at[bt_sem_id],
                sem=local_sems.at[bt_sem_id, 3],
            )

            t2e_routing_copy.wait()
            offsets_copy.wait()
            starts_copy.wait()
            sizes_copy.wait()
            d2e_count_copy.wait()

        pl.run_scoped(
            _inkernel_allreduce,
            pltpu.VMEM(t2e_routing_x2_smem.shape[1:], t2e_routing_x2_smem.dtype),
            pltpu.VMEM(expert_offsets_x2_smem.shape[1:], expert_offsets_x2_smem.dtype),
            pltpu.VMEM(expert_starts_x2_smem.shape[1:], expert_starts_x2_smem.dtype),
            pltpu.VMEM(expert_sizes_x2_smem.shape[1:], expert_sizes_x2_smem.dtype),
        )

    # ===== A2A scatter (batch — all experts at once) =====

    @jax.named_scope("a2a_scatter")
    def init_a2a_scatter_batch(*, a2a_bank_id):
        for slot in range(expert_buffer_count):
            scatter_sends_set(a2a_bank_id, slot, jnp.int32(0))

    @jax.named_scope("a2a_scatter")
    def start_a2a_scatter_batch_range(
        *, bt_sem_id, bt_start, a2a_bank_id, token_start, token_end
    ):
        def _scatter_one_batch(t_id, _, bt_start=bt_start):
            src_t_id = bt_start + t_id
            for k_id in range(top_k):
                e_id = t2e_routing_x2_smem[bt_sem_id, t_id, k_id]
                is_valid = e_id >= 0
                e_id_safe = lax.select(is_valid, e_id, jnp.int32(0))
                e_sem_id_k = e_id_safe % jnp.int32(local_num_experts)
                recv_id = e_id_safe // local_num_experts
                offset = expert_offsets_x2_smem[bt_sem_id, 0, e_id_safe]
                sz = lax.select(is_valid, jnp.int32(1), jnp.int32(0))
                is_local = recv_id == my_id
                local_sz = lax.select(is_local, sz, jnp.int32(0))
                remote_sz = lax.select(is_local, jnp.int32(0), sz)
                expert_offsets_x2_smem[bt_sem_id, 0, e_id_safe] = (
                    offset + local_sz + remote_sz
                )
                start = expert_starts_x2_smem[bt_sem_id, 0, e_id_safe] + offset
                with jax.named_scope("a2a_scatter_remote_sends"):
                    cur_sends = scatter_sends_get(a2a_bank_id, e_sem_id_k)
                    scatter_sends_set(a2a_bank_id, e_sem_id_k, cur_sends + remote_sz)

                with jax.named_scope("a2a_scatter_local_copy"):

                    @pl.when(local_sz != 0)
                    def _local_copy(
                        src_t_id=src_t_id,
                        start=start,
                        local_sz=local_sz,
                        e_sem_id_k=e_sem_id_k,
                    ):
                        scatter_src = tokens_fp8_hbm
                        pltpu.make_async_copy(
                            src_ref=scatter_src.at[pl.ds(src_t_id, local_sz)],
                            dst_ref=a2a_s_ref(a2a_bank_id, e_sem_id_k, start, local_sz),
                            sem=scatter_recv_sem(a2a_bank_id, e_sem_id_k),
                        ).start()

                with jax.named_scope("a2a_scatter_remote_copy"):

                    @pl.when(remote_sz != 0)
                    def _remote_copy(
                        src_t_id=src_t_id,
                        start=start,
                        remote_sz=remote_sz,
                        e_sem_id_k=e_sem_id_k,
                        recv_id=recv_id,
                    ):
                        scatter_src = tokens_fp8_hbm
                        pltpu.make_async_remote_copy(
                            src_ref=scatter_src.at[pl.ds(src_t_id, remote_sz)],
                            dst_ref=a2a_s_ref(
                                a2a_bank_id, e_sem_id_k, start, remote_sz
                            ),
                            send_sem=scatter_send_sem(a2a_bank_id, e_sem_id_k),
                            recv_sem=scatter_recv_sem(a2a_bank_id, e_sem_id_k),
                            device_id=get_mesh_device_id(recv_id),
                            device_id_type=pl.DeviceIdType.MESH,
                        ).start()

            return None

        lax.fori_loop(token_start, token_end, _scatter_one_batch, None, unroll=False)

    def start_a2a_scatter_batch(*, bt_sem_id, bt_start, a2a_bank_id):
        init_a2a_scatter_batch(a2a_bank_id=a2a_bank_id)
        start_a2a_scatter_batch_range(
            bt_sem_id=bt_sem_id,
            bt_start=bt_start,
            a2a_bank_id=a2a_bank_id,
            token_start=jnp.int32(0),
            token_end=jnp.int32(bt),
        )

    # ===== A2A scatter wait =====

    @jax.named_scope("a2a_scatter_send_wait")
    def wait_a2a_scatter_send_batch(*, a2a_bank_id):
        def _wait_one(slot, _):
            scatter_send_sz = scatter_sends_get(a2a_bank_id, slot)

            @pl.when(scatter_send_sz != 0)
            def _():
                ref = a2a_s_ref(a2a_bank_id, slot, 0, scatter_send_sz)
                pltpu.make_async_copy(
                    src_ref=ref,
                    dst_ref=ref,
                    sem=scatter_send_sem(a2a_bank_id, slot),
                ).wait()

            return None

        lax.fori_loop(0, jnp.int32(expert_buffer_count), _wait_one, None, unroll=False)

    @jax.named_scope("a2a_scatter_recv_wait")
    def wait_a2a_scatter_recv(*, bt_sem_id, e_sem_id, local_e_id, a2a_bank_id):
        e_id = my_id * local_num_experts + local_e_id

        sz = expert_sizes_x2_smem[bt_sem_id, 0, e_id]

        @pl.when(sz != 0)
        def _():
            ref = a2a_s_ref(a2a_bank_id, e_sem_id, 0, sz)
            pltpu.make_async_copy(
                src_ref=ref,
                dst_ref=ref,
                sem=scatter_recv_sem(a2a_bank_id, e_sem_id),
            ).wait()

    # ===== A2A gather (static for loop, prefix sum, dst position 0) =====

    @jax.named_scope("a2a_gather")
    def start_a2a_gather(
        *, bt_sem_id, e_sem_id, local_e_id, a2a_bank_id, gather_bank_id
    ):
        my_e_id = my_id * local_num_experts + local_e_id
        start = 0
        for recv_id in range(num_devices):
            sz = d2e_count_x2_smem[bt_sem_id, recv_id, 0, my_e_id]
            is_local = recv_id == my_id
            local_sz = lax.select(is_local, sz, 0)
            remote_sz = lax.select(is_local, 0, sz)

            with jax.named_scope("a2a_gather_local_copy"):

                @pl.when(local_sz != 0)
                def _local_copy(
                    start=start,
                    local_sz=local_sz,
                    my_e_id=my_e_id,
                    e_sem_id=e_sem_id,
                ):
                    pltpu.make_async_copy(
                        src_ref=a2a_s_acc_ref(a2a_bank_id, e_sem_id, start, local_sz),
                        dst_ref=a2a_g_ref(gather_bank_id, my_e_id, 0, local_sz),
                        sem=a2a_gather_sem_ref(gather_bank_id),
                    ).start()

            with jax.named_scope("a2a_gather_remote_copy"):

                @pl.when(remote_sz != 0)
                def _remote_copy(
                    start=start,
                    remote_sz=remote_sz,
                    my_e_id=my_e_id,
                    e_sem_id=e_sem_id,
                    recv_id=recv_id,
                ):
                    pltpu.make_async_remote_copy(
                        src_ref=a2a_s_acc_ref(a2a_bank_id, e_sem_id, start, remote_sz),
                        dst_ref=a2a_g_ref(gather_bank_id, my_e_id, 0, remote_sz),
                        send_sem=gather_send_sem_ref(gather_bank_id, e_sem_id),
                        recv_sem=a2a_gather_sem_ref(gather_bank_id),
                        device_id=get_mesh_device_id(recv_id),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

            start += sz

    def wait_a2a_gather_send(
        *, bt_sem_id, e_sem_id, local_e_id, a2a_bank_id, gather_bank_id
    ):
        if num_devices <= 1:
            return
        my_e_id = my_id * local_num_experts + local_e_id
        sz = expert_sizes_x2_smem[bt_sem_id, 0, my_e_id]
        local_sz = d2e_count_x2_smem[bt_sem_id, my_id, 0, my_e_id]
        remote_sz = sz - local_sz
        is_valid = jnp.logical_and(local_e_id >= 0, local_e_id < local_num_experts)
        remote_sz = lax.select(is_valid, remote_sz, 0)

        @pl.when(remote_sz != 0)
        def _():
            ref = a2a_s_acc_ref(a2a_bank_id, e_sem_id, 0, remote_sz)
            pltpu.make_async_copy(
                src_ref=ref,
                dst_ref=ref,
                sem=gather_send_sem_ref(gather_bank_id, e_sem_id),
            ).wait()

    @jax.named_scope("a2a_gather_recv_wait")
    def wait_a2a_gather_recv_all(*, bt_sem_id, gather_bank_id):
        if decode_prefetch:
            # Local and remote copies share a byte counter. Sum the actual
            # assignments, including partially padded batches, and drain in
            # at most two waits. The refs only specify byte counts for wait.
            def _count_rows(e_id, count):
                return count + d2e_count_x2_smem[bt_sem_id, my_id, 0, e_id]

            rows = lax.fori_loop(0, num_experts, _count_rows, jnp.int32(0), unroll=8)
            whole, tail = rows // bt, rows % bt
            sem = a2a_gather_sem_ref(gather_bank_id)

            @pl.when(whole > 0)
            def _():
                ref = a2a_g_hbm.at[pl.ds(0, whole), :]
                pltpu.make_async_copy(src_ref=ref, dst_ref=ref, sem=sem).wait()

            @pl.when(tail > 0)
            def _():
                ref = a2a_g_ref(gather_bank_id, 0, 0, tail)
                pltpu.make_async_copy(src_ref=ref, dst_ref=ref, sem=sem).wait()

            return

        def _wait_one_gather_recv(e_id):
            sz = d2e_count_x2_smem[bt_sem_id, my_id, 0, e_id]

            @pl.when(sz != 0)
            def _():
                ref = a2a_g_ref(gather_bank_id, e_id, 0, sz)
                pltpu.make_async_copy(
                    src_ref=ref,
                    dst_ref=ref,
                    sem=a2a_gather_sem_ref(gather_bank_id),
                ).wait()

        def _wait_one_expert(e_id, _):
            _wait_one_gather_recv(e_id)
            return None

        lax.fori_loop(0, num_experts, _wait_one_expert, None, unroll=False)

    # ===== Weight DMA =====
    w13_parts, w13_width = b_w1_x2_vmem.shape[1:3]

    @jax.named_scope("w1_load")
    def start_fetch_w1(local_e_id, slot, bf_id, priority=1):
        for p in range(w13_parts):
            pltpu.make_async_copy(
                src_ref=w1_hbm.at[
                    local_e_id,
                    pl.ds(p * w13_width, w13_width),
                    pl.ds(bf_id * bf, bf),
                ],
                dst_ref=b_w1_x2_vmem.at[slot, p],
                sem=local_sems.at[slot, 4],
            ).start(priority=priority)
            pltpu.make_async_copy(
                src_ref=w1_scale_hbm.at[
                    local_e_id,
                    pl.ds(0 if per_channel else p * n_sg, n_sg),
                    pl.ds(0, 1),
                    pl.ds(bf_id * bf, bf),
                ],
                dst_ref=b_w1_scale_x2_vmem.at[slot, p],
                sem=local_sems.at[slot, 4],
            ).start(priority=priority)

    @jax.named_scope("w1_load_wait")
    def wait_fetch_w1(slot):
        pltpu.make_async_copy(
            src_ref=b_w1_x2_vmem.at[slot],
            dst_ref=b_w1_x2_vmem.at[slot],
            sem=local_sems.at[slot, 4],
        ).wait()
        pltpu.make_async_copy(
            src_ref=b_w1_scale_x2_vmem.at[slot],
            dst_ref=b_w1_scale_x2_vmem.at[slot],
            sem=local_sems.at[slot, 4],
        ).wait()

    @jax.named_scope("w3_load")
    def start_fetch_w3(local_e_id, slot, bf_id, priority=1):
        # The Torch checkpoint stores gate and up in one output-channel axis.
        up_ref = w1_hbm if w3_hbm is None else w3_hbm
        up_start = intermediate_size if w3_hbm is None else 0
        for p in range(w13_parts):
            pltpu.make_async_copy(
                src_ref=up_ref.at[
                    local_e_id,
                    pl.ds(p * w13_width, w13_width),
                    pl.ds(up_start + bf_id * bf, bf),
                ],
                dst_ref=b_w3_x2_vmem.at[slot, p],
                sem=local_sems.at[slot, 5],
            ).start(priority=priority)
            w3_scale_ref = (
                w1_scale_hbm if (w3_scale_hbm is None and per_channel) else w3_scale_hbm
            )
            w3_scale_up_start = (
                intermediate_size if (w3_scale_hbm is None and per_channel) else 0
            )
            if w3_scale_ref is not None:
                pltpu.make_async_copy(
                    src_ref=w3_scale_ref.at[
                        local_e_id,
                        pl.ds(0 if per_channel else p * n_sg, n_sg),
                        pl.ds(0, 1),
                        pl.ds(w3_scale_up_start + bf_id * bf, bf),
                    ],
                    dst_ref=b_w3_scale_x2_vmem.at[slot, p],
                    sem=local_sems.at[slot, 5],
                ).start(priority=priority)

    @jax.named_scope("w3_load_wait")
    def wait_fetch_w3(slot):
        pltpu.make_async_copy(
            src_ref=b_w3_x2_vmem.at[slot],
            dst_ref=b_w3_x2_vmem.at[slot],
            sem=local_sems.at[slot, 5],
        ).wait()
        if w3_scale_hbm is not None or (w1_scale_hbm is not None and per_channel):
            pltpu.make_async_copy(
                src_ref=b_w3_scale_x2_vmem.at[slot],
                dst_ref=b_w3_scale_x2_vmem.at[slot],
                sem=local_sems.at[slot, 5],
            ).wait()

    @jax.named_scope("w2_load")
    def start_fetch_w2(local_e_id, slot, bf_id, priority=0):
        for p in range(out_packing):
            pltpu.make_async_copy(
                src_ref=w2_hbm.at[
                    local_e_id,
                    pl.ds(bf_id * bf, bf),
                    pl.ds(p * h_per_out, h_per_out),
                ],
                dst_ref=b_w2_x2_vmem.at[slot, p],
                sem=local_sems.at[slot, 6],
            ).start(priority=priority)
            pltpu.make_async_copy(
                src_ref=w2_scale_hbm.at[
                    local_e_id,
                    pl.ds(0 if per_channel else bf_id * n_sg2, n_sg2),
                    pl.ds(0, 1),
                    pl.ds(p * h_per_out, h_per_out),
                ],
                dst_ref=b_w2_scale_x2_vmem.at[slot, p],
                sem=local_sems.at[slot, 6],
            ).start(priority=priority)

    @jax.named_scope("w2_load_wait")
    def wait_fetch_w2(slot):
        pltpu.make_async_copy(
            src_ref=b_w2_x2_vmem.at[slot],
            dst_ref=b_w2_x2_vmem.at[slot],
            sem=local_sems.at[slot, 6],
        ).wait()
        pltpu.make_async_copy(
            src_ref=b_w2_scale_x2_vmem.at[slot],
            dst_ref=b_w2_scale_x2_vmem.at[slot],
            sem=local_sems.at[slot, 6],
        ).wait()

    def get_prefetch_expert_bf0_target(bt_sem_id, local_e_id, *, enabled=True):
        if not can_cross_expert_prefetch:
            return jnp.bool_(False), jnp.int32(0)

        local_e_valid = local_e_id < local_num_experts
        safe_local_e_id = jnp.minimum(local_e_id, jnp.int32(local_num_experts - 1))
        e_id = my_id * local_num_experts + safe_local_e_id
        has_tokens_to_prefetch = jnp.logical_and(
            jnp.logical_and(enabled, local_e_valid),
            expert_sizes_x2_smem[bt_sem_id, 0, e_id] > 0,
        )
        return has_tokens_to_prefetch, safe_local_e_id

    def start_prefetch_expert_bf0(
        bt_sem_id,
        local_e_id,
        *,
        slot=0,
        priority=1,
        enabled=True,
        include_w2=False,
    ):
        has_tokens_to_prefetch, safe_local_e_id = get_prefetch_expert_bf0_target(
            bt_sem_id,
            local_e_id,
            enabled=enabled,
        )

        @pl.when(has_tokens_to_prefetch)
        def _():
            start_fetch_w1(safe_local_e_id, slot, 0, priority=priority)
            start_fetch_w3(safe_local_e_id, slot, 0, priority=priority)
            if include_w2:
                start_fetch_w2(safe_local_e_id, slot, 0, priority=priority)

        return has_tokens_to_prefetch

    def start_fetch_w13_w2(local_e_id, slot, bf_id, *, include_w2=True):
        start_fetch_w1(local_e_id, slot, bf_id, priority=1)
        start_fetch_w3(local_e_id, slot, bf_id, priority=1)
        if include_w2:
            start_fetch_w2(
                local_e_id,
                slot,
                bf_id,
                priority=1,
            )

    # ===== Expert FFN: Strix-style double-buffer pipeline =====

    @jax.named_scope("expert_ffn")
    def expert_ffn(
        bt_sem_id,
        e_sem_id,
        local_e_id,
        bf0_prefetched,
        a2a_bank_id,
        next_local_e_id=None,
        has_next=None,
    ):
        e_id = my_id * local_num_experts + local_e_id
        dyn_sz = expert_sizes_x2_smem[bt_sem_id, 0, e_id]
        has_tokens = dyn_sz > 0

        def _run_inactive(_):
            return start_prefetch_expert_bf0(
                bt_sem_id,
                local_e_id + jnp.int32(1),
                include_w2=can_cross_expert_prefetch,
            )

        def _run_active(_):
            dyn_sz_i32 = dyn_sz.astype(jnp.int32)
            num_bts_tiles = (dyn_sz_i32 + (bts - 1)) // bts
            num_btc_per_bts = bts // btc

            @jax.named_scope("expert_store_wait")
            def wait_expert_store_slot(stage_slot):
                del stage_slot
                pltpu.make_async_copy(
                    src_ref=b_y_stage_vmem,
                    dst_ref=b_y_stage_vmem,
                    sem=y_store_sem.at[0],
                ).wait()

            # bts loop is OUTER (dynamic), bf loop is INNER (static unroll).
            # Tokens load once per bts tile, reused across all bf tiles.
            # With both bf tiles resident only the first bts tile waits on DMA.
            # The other schedules load weights again on every bts tile.
            def bts_body(bts_id, next_bf0_prefetched):
                tile_start = bts_id * bts

                with jax.named_scope("expert_x_load"):
                    # Load tokens once per bts tile and reuse them across bf tiles.
                    pltpu.make_async_copy(
                        src_ref=a2a_s_ref(a2a_bank_id, e_sem_id, tile_start, bts),
                        dst_ref=b_x_vmem,
                        sem=x_stage_sem.at[0],
                    ).start(priority=1)
                    pltpu.make_async_copy(
                        src_ref=b_x_vmem,
                        dst_ref=b_x_vmem,
                        sem=x_stage_sem.at[0],
                    ).wait()

                # Extract per-token scale embedded in the last fp8 column
                # by prequant, then zero that column so it doesn't pollute
                # the FFN1 dot.
                scale_f32 = b_x_vmem.bitcast(jnp.float32)[
                    pl.ds(0, bts),
                    0,
                    h_per_t - 1,
                ]
                b_x_scale_vmem.at[pl.ds(0, bts), pl.ds(0, 1)][...] = scale_f32[
                    :, jnp.newaxis
                ]
                b_x_vmem.at[
                    pl.ds(0, bts),
                    pl.ds(0, t_packing),
                    h_per_t - 1,
                ][...] = jnp.zeros((bts, t_packing), jnp.float8_e4m3fn)

                wait_weights = not retain_weights or bts_id == 0
                if retain_weights:
                    # BF0 was primed before scatter or by the preceding active
                    # expert. Load BF1 once and reuse both slots for tail rows.
                    @pl.when(bts_id == 0)
                    def _load_second_half():
                        start_fetch_w13_w2(local_e_id, 1, 1)

                elif can_cross_expert_prefetch:
                    use_prefetched_bf0 = jnp.logical_and(
                        bf0_prefetched, bts_id == jnp.int32(0)
                    )

                    @pl.when(jnp.logical_not(use_prefetched_bf0))
                    def _():
                        start_fetch_w13_w2(
                            local_e_id,
                            0,
                            0,
                            include_w2=can_cross_expert_prefetch,
                        )

                else:
                    start_fetch_w13_w2(local_e_id, 0, 0)
                if not retain_weights:
                    start_fetch_w13_w2(local_e_id, 1, 1)

                for bf_id in range(num_bf):
                    slot = bf_id % 2

                    next_bf_id = bf_id + 2

                    if bt <= 16:
                        wait_fetch_w1(slot)

                        def _gate_only_btc(btc_id, ___, *, slot=slot):
                            gate = jnp.zeros((btc, bf), dtype=jnp.float32)
                            with jax.named_scope("ffn1_gate"):
                                for p_id in range(t_packing):

                                    def _ffn1_gate_sg(sg_id, gate_acc, _pid=p_id):
                                        sg_off = sg_id * ffn1_qbk
                                        x_slice = b_x_vmem[
                                            pl.ds(btc_id * btc, btc),
                                            _pid,
                                            pl.ds(sg_off, ffn1_qbk),
                                        ]
                                        w1_tile = b_w1_x2_vmem[
                                            slot,
                                            _pid,
                                            pl.ds(sg_off, ffn1_qbk),
                                            pl.ds(0, bf),
                                        ]
                                        d1 = jnp.dot(
                                            x_slice,
                                            w1_tile,
                                            preferred_element_type=jnp.float32,
                                        )
                                        s1 = b_w1_scale_x2_vmem[
                                            slot, _pid, pl.ds(sg_id, 1), 0, pl.ds(0, bf)
                                        ].reshape(bf)
                                        x_s = b_x_scale_vmem[
                                            pl.ds(btc_id * btc, btc), pl.ds(0, 1)
                                        ]
                                        return gate_acc + d1 * (
                                            x_s * s1[jnp.newaxis, :]
                                        )

                                    gate = lax.fori_loop(
                                        0, n_sg, _ffn1_gate_sg, gate, unroll=n_sg
                                    )
                            b_gate_acc_vmem.at[pl.ds(btc_id * btc, btc), pl.ds(0, bf)][
                                ...
                            ] = gate
                            return None

                        lax.fori_loop(0, num_btc_per_bts, _gate_only_btc, None)

                        wait_fetch_w3(slot)

                        def _up_only_btc(btc_id, ___, *, slot=slot):
                            up = jnp.zeros((btc, bf), dtype=jnp.float32)
                            with jax.named_scope("ffn1_up"):
                                for p_id in range(t_packing):

                                    def _ffn1_up_sg(sg_id, up_acc, _pid=p_id):
                                        sg_off = sg_id * ffn1_qbk
                                        x_slice = b_x_vmem[
                                            pl.ds(btc_id * btc, btc),
                                            _pid,
                                            pl.ds(sg_off, ffn1_qbk),
                                        ]
                                        w3_tile = b_w3_x2_vmem[
                                            slot,
                                            _pid,
                                            pl.ds(sg_off, ffn1_qbk),
                                            pl.ds(0, bf),
                                        ]
                                        d3 = jnp.dot(
                                            x_slice,
                                            w3_tile,
                                            preferred_element_type=jnp.float32,
                                        )
                                        s3 = b_w3_scale_x2_vmem[
                                            slot, _pid, pl.ds(sg_id, 1), 0, pl.ds(0, bf)
                                        ].reshape(bf)
                                        x_s = b_x_scale_vmem[
                                            pl.ds(btc_id * btc, btc), pl.ds(0, 1)
                                        ]
                                        return up_acc + d3 * (x_s * s3[jnp.newaxis, :])

                                    up = lax.fori_loop(
                                        0, n_sg, _ffn1_up_sg, up, unroll=n_sg
                                    )
                            b_up_acc_vmem.at[pl.ds(btc_id * btc, btc), pl.ds(0, bf)][
                                ...
                            ] = up
                            return None

                        lax.fori_loop(0, num_btc_per_bts, _up_only_btc, None)

                    else:

                        @pl.when(wait_weights)
                        def _wait_gate_up(slot=slot):
                            wait_fetch_w1(slot)
                            wait_fetch_w3(slot)

                        def gate_up_btc_direct(btc_id, ___, *, slot=slot):
                            if per_channel:
                                # per-channel scale is whole-K (p_id-invariant), so
                                # fold it OUT of the t_packing loop: accumulate raw
                                # f32 dots across the K-slices, apply per-token ×
                                # per-channel scale ONCE (saves ~3/4 of FFN1's VPU
                                # scale-muls). n_sg==1 here. Math-identical
                                # (Σ d·s == (Σ d)·s); f32 rounding within tol.
                                g_raw = jnp.zeros((btc, bf), dtype=jnp.float32)
                                u_raw = jnp.zeros((btc, bf), dtype=jnp.float32)
                                for p_id in range(t_packing):
                                    x_slice = b_x_vmem[
                                        pl.ds(btc_id * btc, btc),
                                        p_id,
                                        pl.ds(0, ffn1_qbk),
                                    ]
                                    part = 0 if retain_weights else p_id
                                    k_start = p_id * h_per_t if retain_weights else 0
                                    k_slice = pl.ds(k_start, ffn1_qbk)
                                    w1_tile = b_w1_x2_vmem[
                                        slot, part, k_slice, pl.ds(0, bf)
                                    ]
                                    w3_tile = b_w3_x2_vmem[
                                        slot, part, k_slice, pl.ds(0, bf)
                                    ]
                                    g_raw = g_raw + jnp.dot(
                                        x_slice,
                                        w1_tile,
                                        preferred_element_type=jnp.float32,
                                    )
                                    u_raw = u_raw + jnp.dot(
                                        x_slice,
                                        w3_tile,
                                        preferred_element_type=jnp.float32,
                                    )
                                x_s = b_x_scale_vmem[
                                    pl.ds(btc_id * btc, btc), pl.ds(0, 1)
                                ]
                                s1 = b_w1_scale_x2_vmem[
                                    slot, 0, pl.ds(0, 1), 0, pl.ds(0, bf)
                                ].reshape(bf)
                                s3 = b_w3_scale_x2_vmem[
                                    slot, 0, pl.ds(0, 1), 0, pl.ds(0, bf)
                                ].reshape(bf)
                                b_gate_acc_vmem.at[
                                    pl.ds(btc_id * btc, btc), pl.ds(0, bf)
                                ][...] = g_raw * (x_s * s1[jnp.newaxis, :])
                                b_up_acc_vmem.at[
                                    pl.ds(btc_id * btc, btc), pl.ds(0, bf)
                                ][...] = u_raw * (x_s * s3[jnp.newaxis, :])
                                return None
                            gate = jnp.zeros((btc, bf), dtype=jnp.float32)
                            up = jnp.zeros((btc, bf), dtype=jnp.float32)
                            with jax.named_scope("ffn1_gate_up"):
                                for p_id in range(t_packing):

                                    def _ffn1_sg_body(
                                        sg_id, carry, *, p_id=p_id, slot=slot
                                    ):
                                        gate_acc, up_acc = carry
                                        sg_off = sg_id * ffn1_qbk
                                        x_slice = b_x_vmem[
                                            pl.ds(btc_id * btc, btc),
                                            p_id,
                                            pl.ds(sg_off, ffn1_qbk),
                                        ]
                                        w1_tile = b_w1_x2_vmem[
                                            slot,
                                            p_id,
                                            pl.ds(sg_off, ffn1_qbk),
                                            pl.ds(0, bf),
                                        ]
                                        w3_tile = b_w3_x2_vmem[
                                            slot,
                                            p_id,
                                            pl.ds(sg_off, ffn1_qbk),
                                            pl.ds(0, bf),
                                        ]
                                        d1 = jnp.dot(
                                            x_slice,
                                            w1_tile,
                                            preferred_element_type=jnp.float32,
                                        )
                                        s1 = b_w1_scale_x2_vmem[
                                            slot,
                                            p_id,
                                            pl.ds(sg_id, 1),
                                            0,
                                            pl.ds(0, bf),
                                        ].reshape(bf)
                                        x_s = b_x_scale_vmem[
                                            pl.ds(btc_id * btc, btc), pl.ds(0, 1)
                                        ]
                                        gate_acc = gate_acc + d1 * (
                                            x_s * s1[jnp.newaxis, :]
                                        )

                                        d3 = jnp.dot(
                                            x_slice,
                                            w3_tile,
                                            preferred_element_type=jnp.float32,
                                        )
                                        s3 = b_w3_scale_x2_vmem[
                                            slot,
                                            p_id,
                                            pl.ds(sg_id, 1),
                                            0,
                                            pl.ds(0, bf),
                                        ].reshape(bf)
                                        up_acc = up_acc + d3 * (
                                            x_s * s3[jnp.newaxis, :]
                                        )
                                        return gate_acc, up_acc

                                    gate, up = lax.fori_loop(
                                        0,
                                        n_sg,
                                        _ffn1_sg_body,
                                        (gate, up),
                                        unroll=n_sg,
                                    )
                            b_gate_acc_vmem.at[pl.ds(btc_id * btc, btc), pl.ds(0, bf)][
                                ...
                            ] = gate
                            b_up_acc_vmem.at[pl.ds(btc_id * btc, btc), pl.ds(0, bf)][
                                ...
                            ] = up
                            return None

                        lax.fori_loop(0, num_btc_per_bts, gate_up_btc_direct, None)

                    if retain_weights and bf_id == 0:
                        # On the last row tile, W1/W3 can be replaced now.
                        # W2 must stay live through the down projection.
                        @pl.when((bts_id + 1 == num_bts_tiles) & has_next)
                        def _prefetch_gate_up():
                            start_fetch_w13_w2(next_local_e_id, 0, 0, include_w2=False)

                    # In w13 mode, next-expert W2 is intentionally not
                    # cross-prefetched here: its own prologue can start W2
                    # while W1/W3 drive gate/up.
                    @pl.when(wait_weights)
                    def _wait_down(slot=slot):
                        wait_fetch_w2(slot)

                    # For per-channel weights, hoist the activation out of
                    # out_packing, vectorize channel scaling,
                    # and fold w2_scale across bf tiles directly into bf16 staging.
                    def act_down_btc(btc_id, ___, *, bf_id=bf_id, slot=slot):
                        if per_channel:
                            gate = b_gate_acc_vmem[
                                pl.ds(btc_id * btc, btc), pl.ds(0, bf)
                            ]
                            up_val = b_up_acc_vmem[
                                pl.ds(btc_id * btc, btc), pl.ds(0, bf)
                            ]
                            with jax.named_scope("activation"):
                                act = jax.nn.silu(gate) * up_val
                            with jax.named_scope("ffn2_down"):
                                for p_id in range(out_packing):
                                    w2_tile = b_w2_x2_vmem[
                                        slot, p_id, pl.ds(0, bf), pl.ds(0, h_per_out)
                                    ]
                                    d = jnp.dot(
                                        act, w2_tile, preferred_element_type=jnp.float32
                                    )
                                    acc_ref = b_y_acc_vmem.at[
                                        pl.ds(btc_id * btc, btc),
                                        p_id,
                                        pl.ds(0, h_per_out),
                                    ]
                                    if bf_id == num_bf - 1:
                                        s = b_w2_scale_x2_vmem[
                                            slot,
                                            p_id,
                                            0,
                                            0,
                                            pl.ds(0, h_per_out),
                                        ].reshape(1, h_per_out)
                                        stage_ref = b_y_stage_vmem.at[
                                            pl.ds(btc_id * btc, btc),
                                            p_id,
                                            pl.ds(0, h_per_out),
                                        ]
                                        acc_sum = (
                                            d if bf_id == 0 else (acc_ref[...] + d)
                                        )
                                        stage_ref[...] = (acc_sum * s).astype(out_dtype)
                                    elif bf_id == 0:
                                        acc_ref[...] = d
                                    else:
                                        acc_ref[...] = acc_ref[...] + d
                            return None
                        with jax.named_scope("ffn2_down"):
                            for p_id in range(out_packing):

                                def _ffn2_sg_body(
                                    sg_id, partial_acc, *, p_id=p_id, slot=slot
                                ):
                                    sg_off = sg_id * ffn2_qbk
                                    gate_slice = b_gate_acc_vmem[
                                        pl.ds(btc_id * btc, btc),
                                        pl.ds(sg_off, ffn2_qbk),
                                    ]
                                    up_slice = b_up_acc_vmem[
                                        pl.ds(btc_id * btc, btc),
                                        pl.ds(sg_off, ffn2_qbk),
                                    ]
                                    act_slice = jax.nn.silu(gate_slice) * up_slice
                                    w2_tile = b_w2_x2_vmem[
                                        slot,
                                        p_id,
                                        pl.ds(sg_off, ffn2_qbk),
                                        pl.ds(0, h_per_out),
                                    ]
                                    d = jnp.dot(
                                        act_slice,
                                        w2_tile,
                                        preferred_element_type=jnp.float32,
                                    )
                                    s = b_w2_scale_x2_vmem[
                                        slot,
                                        p_id,
                                        pl.ds(sg_id, 1),
                                        0,
                                        pl.ds(0, h_per_out),
                                    ].reshape(1, h_per_out)
                                    return partial_acc + d * s

                                partial = lax.fori_loop(
                                    0,
                                    n_sg2,
                                    _ffn2_sg_body,
                                    jnp.zeros((btc, h_per_out), dtype=jnp.float32),
                                    unroll=n_sg2,
                                )
                                acc_ref = b_y_acc_vmem.at[
                                    pl.ds(btc_id * btc, btc), p_id, pl.ds(0, h_per_out)
                                ]
                                if bf_id == 0:
                                    acc_ref[...] = partial
                                else:
                                    acc_ref[...] = acc_ref[...] + partial
                        return None

                    lax.fori_loop(0, num_btc_per_bts, act_down_btc, None)

                    # Same-expert bf+2 keeps the original full-slot rolling point:
                    # W1/W3/W2 are fetched together after down frees the slot.
                    if next_bf_id < num_bf:
                        start_fetch_w13_w2(local_e_id, slot, next_bf_id)
                    if retain_weights and bf_id == 0:

                        @pl.when((bts_id + 1 == num_bts_tiles) & has_next)
                        def _prefetch_down():
                            start_fetch_w2(next_local_e_id, 0, 0, priority=1)
                    elif can_cross_expert_prefetch and bf_id == num_bf - 2:
                        next_has_prefetch = start_prefetch_expert_bf0(
                            bt_sem_id,
                            (
                                next_local_e_id
                                if next_local_e_id is not None
                                else local_e_id + jnp.int32(1)
                            ),
                            slot=slot,
                            priority=1,
                            enabled=(
                                jnp.logical_and(num_bts_tiles == jnp.int32(1), has_next)
                                if has_next is not None
                                else (num_bts_tiles == jnp.int32(1))
                            ),
                            include_w2=True,
                        )
                        next_bf0_prefetched = jnp.logical_or(
                            next_bf0_prefetched, next_has_prefetch
                        )

                with jax.named_scope("expert_store"):
                    if not per_channel:
                        with jax.named_scope("expert_stage_writeback"):
                            # Final writeback: f32 -> bf16 staging, once per bts tile.
                            def writeback_btc(btc_id, ___):
                                for p_id in range(out_packing):
                                    acc_slice = b_y_acc_vmem[
                                        pl.ds(btc_id * btc, btc),
                                        p_id,
                                        pl.ds(0, h_per_out),
                                    ]
                                    b_y_stage_vmem.at[
                                        pl.ds(btc_id * btc, btc),
                                        p_id,
                                        pl.ds(0, h_per_out),
                                    ][...] = acc_slice.astype(out_dtype)
                                return None

                            lax.fori_loop(0, num_btc_per_bts, writeback_btc, None)

                    with jax.named_scope("expert_store_dma"):
                        pltpu.make_async_copy(
                            src_ref=b_y_stage_vmem,
                            dst_ref=a2a_s_acc_ref(
                                a2a_bank_id, e_sem_id, tile_start, bts
                            ),
                            sem=y_store_sem.at[0],
                        ).start()
                        wait_expert_store_slot(jnp.int32(0))

                return next_bf0_prefetched

            final_next_bf0_prefetched = lax.fori_loop(
                0,
                num_bts_tiles,
                bts_body,
                jnp.bool_(False),
                unroll=False,
            )
            return final_next_bf0_prefetched

        if decode_prefetch:
            # Only nonempty experts from the compact list reach this call.
            return _run_active(None)
        return lax.cond(has_tokens, _run_active, _run_inactive, None)

    # ===== Output accumulation =====

    def acc_and_store_output(*, bt_sem_id, out_buf_id, gather_bank_id):
        acc_bt = a2a_g_acc_vmem.shape[2]
        assert bt % acc_bt == 0
        num_acc_tiles = bt // acc_bt

        @jax.named_scope("acc_load")
        def start_load_acc_bt(*, tile_start, buf_id):
            def _load_one(t_i, _):
                t_id = tile_start + t_i
                token_e0 = t2e_routing_x2_smem[bt_sem_id, t_id, 0]
                is_valid = token_e0 >= 0

                @pl.when(is_valid)
                def _():
                    for k_id in range(top_k):
                        e_id = t2e_routing_x2_smem[bt_sem_id, t_id, k_id]
                        offset = expert_offsets_x2_smem[bt_sem_id, 1, e_id]
                        expert_offsets_x2_smem[bt_sem_id, 1, e_id] = offset + 1
                        pltpu.make_async_copy(
                            src_ref=a2a_g_ref(gather_bank_id, e_id, offset, 1),
                            dst_ref=a2a_g_acc_vmem.at[buf_id, k_id, pl.ds(t_i, 1)],
                            sem=a2a_acc_sems.at[buf_id],
                        ).start()

                @pl.when(jnp.logical_not(is_valid))
                def _():
                    zeros = jnp.zeros(
                        (1, out_packing, h_per_out), dtype=a2a_g_acc_vmem.dtype
                    )
                    for k_id in range(top_k):
                        a2a_g_acc_vmem.at[buf_id, k_id, pl.ds(t_i, 1)][...] = zeros

                return None

            lax.fori_loop(0, acc_bt, _load_one, None, unroll=False)

        @jax.named_scope("acc_load_wait")
        def wait_load_acc_bt(*, buf_id, tile_start):
            def _count_valid(t_i, acc):
                token_e0 = t2e_routing_x2_smem[bt_sem_id, tile_start + t_i, 0]
                return acc + (token_e0 >= 0).astype(jnp.int32)

            num_valid = lax.fori_loop(
                0, acc_bt, _count_valid, jnp.int32(0), unroll=False
            )

            @pl.when(num_valid != 0)
            def _():
                if decode_prefetch:
                    # All top-k copies for this buffer use one DMA semaphore.
                    # Only the byte count matters for wait. Padding issued no DMA.
                    ref = a2a_g_acc_vmem.at[buf_id, :, pl.ds(0, num_valid)]
                    pltpu.make_async_copy(
                        src_ref=ref, dst_ref=ref, sem=a2a_acc_sems.at[buf_id]
                    ).wait()
                    return

                def _wait_one(_, __):
                    ref = a2a_g_acc_vmem.at[buf_id, 0, pl.ds(0, 1)]
                    pltpu.make_async_copy(
                        src_ref=ref, dst_ref=ref, sem=a2a_acc_sems.at[buf_id]
                    ).wait()
                    return None

                lax.fori_loop(
                    0, num_valid * jnp.int32(top_k), _wait_one, None, unroll=False
                )

        def acc_gather_to_output(*, tile_start, out_offset, buf_id):
            output_tile = jnp.zeros((acc_bt, out_packing, h_per_out), dtype=jnp.float32)
            with jax.named_scope("acc_compute"):
                logits_tile = b_topk_weights_x2_vmem[
                    bt_sem_id, pl.ds(tile_start, acc_bt), pl.ds(0, top_k)
                ]
                for k_id in range(top_k):
                    acc_tile = a2a_g_acc_vmem[buf_id, k_id, :acc_bt].astype(jnp.float32)
                    logits = logits_tile[:, k_id].reshape(acc_bt, 1, 1)
                    output_tile += acc_tile * logits

            out_offset = pl.multiple_of(out_offset, 16)

            target = b_output_x2_vmem.at[
                out_buf_id, pl.ds(out_offset, acc_bt), pl.ds(0, hidden_size)
            ]
            with jax.named_scope("acc_store_vmem"):
                routed_bf16 = output_tile.reshape(acc_bt, hidden_size).astype(
                    output_hbm.dtype
                )
                if routed_output_scale != 1.0:
                    routed_bf16 = (
                        routed_bf16.astype(jnp.float32)
                        * jnp.float32(routed_output_scale)
                    ).astype(output_hbm.dtype)
                if has_shared_partial:
                    my_sp = b_shared_mine_vmem[pl.ds(tile_start, acc_bt)].astype(
                        jnp.float32
                    )
                    peer_sp = b_shared_peer_vmem[pl.ds(tile_start, acc_bt)].astype(
                        jnp.float32
                    )
                    shared_sum = (my_sp + peer_sp).astype(output_hbm.dtype)
                    routed_bf16 = (
                        routed_bf16.astype(jnp.float32) + shared_sum.astype(jnp.float32)
                    ).astype(output_hbm.dtype)
                target[...] = routed_bf16

        if has_shared_partial:
            # Peer shared partial was pushed at kernel entry (~160 us earlier);
            # both remote recv and local HBM load have long since completed.
            pltpu.make_async_copy(
                src_ref=b_shared_peer_vmem,
                dst_ref=b_shared_peer_vmem,
                sem=shared_recv_sem,
            ).wait()
            pltpu.make_async_copy(
                src_ref=b_shared_mine_vmem,
                dst_ref=b_shared_mine_vmem,
                sem=shared_mine_sem,
            ).wait()

        # The next buffer starts before this one is waited on. Separate DMA
        # counters prevent its completions from satisfying the current wait.
        start_load_acc_bt(tile_start=0, buf_id=0)

        def run_acc_pipeline(i, _):
            curr_buf = i % 2
            next_buf = (i + 1) % 2
            curr_start = i * acc_bt
            next_start = (i + 1) * acc_bt

            @pl.when(i + 1 < num_acc_tiles)
            def _():
                start_load_acc_bt(tile_start=next_start, buf_id=next_buf)

            wait_load_acc_bt(buf_id=curr_buf, tile_start=curr_start)
            acc_gather_to_output(
                tile_start=curr_start, out_offset=i * acc_bt, buf_id=curr_buf
            )
            return None

        lax.fori_loop(0, num_acc_tiles, run_acc_pipeline, None, unroll=False)

    # ===== Output DMA =====

    @jax.named_scope("output_store")
    def start_send_bo(*, bt_id, priority=0):
        out_buf_id = a2a_bank_for_bt(bt_id)  # b_output + store sem are K-deep
        if tp2_gather_output:
            # Index the untiled batch axis (dim 0 of `(2, bt, hidden_size)`) so
            # downstream `(16, 128)` HBM tiling cannot break `bt=24` alignment.
            dst_slice = output_hbm.at[my_tp_slot]
            pltpu.make_async_copy(
                src_ref=b_output_x2_vmem.at[out_buf_id],
                dst_ref=dst_slice,
                sem=local_sems.at[out_buf_id, 7],
            ).start(priority=priority)
            pltpu.make_async_remote_copy(
                src_ref=b_output_x2_vmem.at[out_buf_id],
                dst_ref=dst_slice,
                send_sem=tp2_out_send_sem,
                recv_sem=tp2_out_recv_sem,
                device_id=get_mesh_device_id(tp_peer),
                device_id_type=pl.DeviceIdType.MESH,
            ).start(priority=priority)
            return
        bt_start = bt_id * bt
        pltpu.make_async_copy(
            src_ref=b_output_x2_vmem.at[out_buf_id],
            dst_ref=output_hbm.at[pl.ds(bt_start, bt)],
            sem=local_sems.at[out_buf_id, 7],
        ).start(priority=priority)

    @jax.named_scope("output_store_wait")
    def wait_store_output(*, bt_id):
        is_valid = jnp.logical_and(bt_id >= 0, bt_id < num_bt)
        out_buf_id = a2a_bank_for_bt(bt_id)  # b_output + store sem are K-deep

        @pl.when(is_valid)
        def _():
            if tp2_gather_output:
                ref = b_output_x2_vmem.at[out_buf_id]
                pltpu.make_async_copy(
                    src_ref=ref,
                    dst_ref=ref,
                    sem=local_sems.at[out_buf_id, 7],
                ).wait()
                pltpu.make_async_copy(
                    src_ref=ref,
                    dst_ref=ref,
                    sem=tp2_out_send_sem,
                ).wait()
                pltpu.make_async_copy(
                    src_ref=ref,
                    dst_ref=ref,
                    sem=tp2_out_recv_sem,
                ).wait()
                return
            bt_start = bt_id * bt
            ref = output_hbm.at[pl.ds(bt_start, bt)]
            pltpu.make_async_copy(
                src_ref=ref,
                dst_ref=ref,
                sem=local_sems.at[out_buf_id, 7],
            ).wait()

    # ===== Per-BT prequant (overlaps quantize VPU/DMA with the per-BT metadata
    # allreduce). Reuses b_y_stage (bf16 input) + b_x (fp8 output) staging.
    pbt_chunk = min(32, bt)
    num_pbt_chunks = bt // pbt_chunk

    @jax.named_scope("prequant")
    def prequant_bt(bt_id):
        bt_start = bt_id * bt
        if len(tokens_hbm.shape) == 2:
            # Single-bt decode avoids the HBM 2-D -> 3-D reshape by staging
            # directly into b_output_x2_vmem[0], unused until acc_and_store_output.
            pltpu.make_async_copy(
                src_ref=tokens_hbm.at[pl.ds(bt_start, bt)],
                dst_ref=b_output_x2_vmem.at[0, pl.ds(0, bt)],
                sem=x_stage_sem.at[0],
            ).start()
            pltpu.make_async_copy(
                src_ref=b_output_x2_vmem.at[0, pl.ds(0, bt)],
                dst_ref=b_output_x2_vmem.at[0, pl.ds(0, bt)],
                sem=x_stage_sem.at[0],
            ).wait()
        else:
            pltpu.make_async_copy(
                src_ref=tokens_hbm.at[pl.ds(bt_start, bt)],
                dst_ref=b_y_stage_vmem.at[pl.ds(0, bt)],
                sem=x_stage_sem.at[0],
            ).start()
            pltpu.make_async_copy(
                src_ref=b_y_stage_vmem.at[pl.ds(0, bt)],
                dst_ref=b_y_stage_vmem.at[pl.ds(0, bt)],
                sem=x_stage_sem.at[0],
            ).wait()
        for c in range(num_pbt_chunks):
            off = c * pbt_chunk
            chunk_f32 = (
                b_output_x2_vmem[0, pl.ds(off, pbt_chunk)].astype(jnp.float32)
                if len(tokens_hbm.shape) == 2
                else b_y_stage_vmem[pl.ds(off, pbt_chunk)]
                .reshape(pbt_chunk, hidden_size)
                .astype(jnp.float32)
            )
            x_amax = jnp.max(jnp.abs(chunk_f32), axis=-1, keepdims=True)
            x_scale = jnp.maximum(x_amax / jnp.float32(448.0), jnp.float32(1e-12))
            q = (chunk_f32 / x_scale).astype(jnp.float8_e4m3fn)
            b_x_vmem[pl.ds(off, pbt_chunk)] = q.reshape(pbt_chunk, t_packing, h_per_t)
            b_x_vmem.bitcast(jnp.float32).at[pl.ds(off, pbt_chunk), 0, h_per_t - 1][
                ...
            ] = x_scale.reshape(pbt_chunk)
        pltpu.make_async_copy(
            src_ref=b_x_vmem.at[pl.ds(0, bt)],
            dst_ref=tokens_fp8_hbm.at[pl.ds(bt_start, bt)],
            sem=y_store_sem.at[0],
        ).start()
        pltpu.make_async_copy(
            src_ref=b_x_vmem.at[pl.ds(0, bt)],
            dst_ref=b_x_vmem.at[pl.ds(0, bt)],
            sem=y_store_sem.at[0],
        ).wait()

    # ===== run_bt =====

    if num_bt >= 1:
        start_fetch_topk(bt_id=jnp.int32(0))
        prequant_bt(jnp.int32(0))

    def run_bt(bt_id, e_sem_id, *, skip_post_gather=False):
        bt_start = bt_id * bt
        bt_sem_id = bt_bank_id(bt_id)
        gather_bank_id = a2a_bank_for_bt(bt_id)
        next_bt_id = bt_id + jnp.int32(1)
        a2a_bank_id = a2a_bank_for_bt(bt_id)
        out_buf_id = a2a_bank_for_bt(
            bt_id
        )  # b_output is K-deep (%K); metadata/topk %Km

        def prepare_bt_metadata(_bt_id, _bt_sem_id):
            wait_fetch_topk(bt_id=_bt_id)
            _t2e_routing = b_topk_ids_x2_vmem[_bt_sem_id]
            all_reduce_metadata(
                bt_id=_bt_id,
                bt_sem_id=_bt_sem_id,
                t2e_routing=_t2e_routing,
            )

        # 1-ahead topk prefetch then prequant for next.
        @pl.when(next_bt_id < num_bt)
        def _():
            start_fetch_topk(bt_id=next_bt_id)
            prequant_bt(next_bt_id)

        current_bt_scatter_prefetched = jnp.logical_and(
            can_bt_scatter_overlap, bt_id > jnp.int32(0)
        )

        if can_bt_scatter_overlap:

            @pl.when(jnp.logical_not(current_bt_scatter_prefetched))
            def _():
                prepare_bt_metadata(bt_id, bt_sem_id)

        else:
            prepare_bt_metadata(bt_id, bt_sem_id)

        if not skip_post_gather:
            wait_store_output(bt_id=bt_id - 2)

        next_bt_sem_id = bt_bank_id(next_bt_id)
        next_bt_start = next_bt_id * bt
        next_a2a_bank_id = a2a_bank_for_bt(next_bt_id)

        def _build_active(le, n):
            e_id_b = my_id * local_num_experts + le
            sz_b = expert_sizes_x2_smem[bt_sem_id, 0, e_id_b]

            @pl.when(sz_b > 0)
            def _():
                active_ids_x2_smem[bt_sem_id, n] = le

            return n + (sz_b > 0).astype(jnp.int32)

        def compact_active_experts():
            n_act = lax.fori_loop(
                0, local_num_experts, _build_active, jnp.int32(0), unroll=False
            )
            n_active_x2_smem[bt_sem_id, 0] = n_act
            return n_act

        init_carry = jnp.bool_(False)
        if decode_prefetch:
            n_act = compact_active_experts()

            @pl.when(n_act > 0)
            def _():
                first = active_ids_x2_smem[bt_sem_id, 0]
                start_fetch_w13_w2(first, 0, 0)

            init_carry = n_act > 0

        # === BATCH SCATTER ===
        if can_bt_scatter_overlap:

            @pl.when(jnp.logical_not(current_bt_scatter_prefetched))
            def _():
                start_a2a_scatter_batch(
                    bt_sem_id=bt_sem_id,
                    bt_start=bt_start,
                    a2a_bank_id=a2a_bank_id,
                )

            @pl.when(next_bt_id < num_bt)
            def _():
                prepare_bt_metadata(next_bt_id, next_bt_sem_id)
                if use_fixed_gather_banks:
                    # Reuse of a2a scatter bank (next%K): drain block (next-K)'s
                    # outbound send before overwriting the payload HBM. Metadata
                    # lives on the separate Km bank (next%Km), covered by Km depth.
                    @pl.when(next_bt_id >= jnp.int32(num_bt_banks))
                    def _():
                        wait_a2a_scatter_send_batch(a2a_bank_id=next_a2a_bank_id)

                start_a2a_scatter_batch(
                    bt_sem_id=next_bt_sem_id,
                    bt_start=next_bt_start,
                    a2a_bank_id=next_a2a_bank_id,
                )

        else:
            start_a2a_scatter_batch(
                bt_sem_id=bt_sem_id,
                bt_start=bt_start,
                a2a_bank_id=a2a_bank_id,
            )

        if not decode_prefetch:
            compact_active_experts()

        n_active = n_active_x2_smem[bt_sem_id, 0]

        def compute_expert_batch_compact(i, carry):
            bf0_w13_prefetched = carry
            local_e_id = active_ids_x2_smem[bt_sem_id, i]
            e_sem_id_local = local_e_id
            has_next = (i + jnp.int32(1)) < n_active
            nxt_idx = lax.select(has_next, i + jnp.int32(1), i)
            next_local_e_id = active_ids_x2_smem[bt_sem_id, nxt_idx]
            wait_a2a_scatter_recv(
                bt_sem_id=bt_sem_id,
                e_sem_id=e_sem_id_local,
                local_e_id=local_e_id,
                a2a_bank_id=a2a_bank_id,
            )
            next_bf0_w13_prefetched = expert_ffn(
                bt_sem_id,
                e_sem_id_local,
                local_e_id,
                bf0_w13_prefetched,
                a2a_bank_id,
                next_local_e_id=next_local_e_id,
                has_next=has_next,
            )
            start_a2a_gather(
                bt_sem_id=bt_sem_id,
                e_sem_id=e_sem_id_local,
                local_e_id=local_e_id,
                a2a_bank_id=a2a_bank_id,
                gather_bank_id=gather_bank_id,
            )
            return next_bf0_w13_prefetched

        lax.fori_loop(
            0, n_active, compute_expert_batch_compact, init_carry, unroll=False
        )

        if not skip_post_gather:
            wait_a2a_scatter_send_batch(a2a_bank_id=a2a_bank_id)

        if not skip_post_gather:
            wait_a2a_gather_recv_all(bt_sem_id=bt_sem_id, gather_bank_id=gather_bank_id)
            acc_and_store_output(
                bt_sem_id=bt_sem_id,
                out_buf_id=out_buf_id,
                gather_bank_id=gather_bank_id,
            )
            sync_barrier()
            start_send_bo(bt_id=bt_id)

            for tail_e_id in range(local_num_experts):
                wait_a2a_gather_send(
                    bt_sem_id=bt_sem_id,
                    e_sem_id=tail_e_id,
                    local_e_id=tail_e_id,
                    a2a_bank_id=a2a_bank_id,
                    gather_bank_id=gather_bank_id,
                )

        return e_sem_id

    # ===== Kernel start =====
    sync_barrier()

    if has_shared_partial:
        # Overlap TP2 shared-expert peer exchange with the entire ~165 us MoE
        # routing + expert FFN body: push peer's slice straight into peer VMEM
        # and prefetch our own slice from HBM.
        pltpu.make_async_remote_copy(
            src_ref=shared_partial_hbm.at[peer_tp_slot],
            dst_ref=b_shared_peer_vmem,
            send_sem=shared_send_sem,
            recv_sem=shared_recv_sem,
            device_id=get_mesh_device_id(tp_peer),
            device_id_type=pl.DeviceIdType.MESH,
        ).start()
        pltpu.make_async_copy(
            src_ref=shared_partial_hbm.at[my_tp_slot],
            dst_ref=b_shared_mine_vmem,
            sem=shared_mine_sem,
        ).start()

    if use_gather_bank and use_fixed_gather_banks:
        # ---- Fixed-K single K-deep software pipeline ----
        # Only K gather banks are live (not num_bt), decoupling gather-overlap
        # SMEM/VMEM/HBM/sems from token count. Each iteration i first drains
        # block i-K (freeing bank i%K), then fires block i into that same bank.
        # All 1-ahead prefetches (topk, scatter) are disabled on this path, so
        # fire(i) never writes bank (i+1)%K => K_min=2. Design + alias/deadlock
        # proof: memory glm52_interleave_bank_decouple_design.
        K = num_bt_banks  # Metadata and TopK have one extra bank.

        def _drain(j):
            bt_sem_id = bt_bank_id(j)  # metadata/topk %Km
            gather_bank_id = a2a_bank_for_bt(j)  # %K
            a2a_bank_id = a2a_bank_for_bt(j)  # %K
            out_buf_id = a2a_bank_for_bt(j)  # b_output %K
            # scatter-send drain moved to fire's reuse-wait (before it re-scatters
            # this a2a bank); re-waiting here would double-consume the send sem.
            wait_a2a_gather_recv_all(bt_sem_id=bt_sem_id, gather_bank_id=gather_bank_id)
            # Free b_output bank (j-K)%K == j%K before acc overwrites it: the
            # prior occupant (block j-K)'s async store DMA must have drained.
            # wait_store_output's internal is_valid no-ops j-K<0.
            wait_store_output(bt_id=j - jnp.int32(K))
            acc_and_store_output(
                bt_sem_id=bt_sem_id,
                out_buf_id=out_buf_id,
                gather_bank_id=gather_bank_id,
            )
            sync_barrier()
            start_send_bo(bt_id=j)
            tail_start = max(local_num_experts - expert_buffer_count, 0)
            for tail_e_id in range(tail_start, local_num_experts):
                wait_a2a_gather_send(
                    bt_sem_id=bt_sem_id,
                    e_sem_id=tail_e_id,
                    local_e_id=tail_e_id,
                    a2a_bank_id=a2a_bank_id,
                    gather_bank_id=gather_bank_id,
                )

        def _pipe_body(i, e_sem_id):
            @pl.when(i >= jnp.int32(K))
            def _():
                _drain(i - jnp.int32(K))

            # Fire block i (i<num_bt); thread e_sem_id carry via lax.cond so the
            # tail iterations (i>=num_bt, drain-only) leave it unchanged.
            e_sem_id = lax.cond(
                i < jnp.int32(num_bt),
                lambda es: run_bt(i, es, skip_post_gather=True),
                lambda es: es,
                e_sem_id,
            )
            return e_sem_id

        lax.fori_loop(0, num_bt + K, _pipe_body, jnp.int32(0), unroll=False)

        # Tail: drain the last K blocks' async work that no later iteration
        # reaches — output stores (never re-waited) AND scatter sends (their a2a
        # bank is never reused, so fire's reuse-wait never drains them). Missing
        # the scatter-send drain leaves its send sem nonzero -> Mosaic core-halt.
        for _t in range(K):
            _tail_bt = jnp.int32(num_bt - K + _t)
            wait_store_output(bt_id=_tail_bt)
            wait_a2a_scatter_send_batch(a2a_bank_id=a2a_bank_for_bt(_tail_bt))
        return

    if use_gather_bank:

        def _run_bt_expert_only(bt_id, e_sem_id):
            return run_bt(bt_id, e_sem_id, skip_post_gather=True)

        lax.fori_loop(0, num_bt, _run_bt_expert_only, jnp.int32(0), unroll=False)

        def _run_bt_post_gather(bt_id, _):
            bt_sem_id = bt_bank_id(bt_id)
            gather_bank_id = bt_id
            a2a_bank_id = a2a_bank_for_bt(bt_id)
            out_buf_id = bt_bank_id(bt_id)

            wait_a2a_scatter_send_batch(a2a_bank_id=a2a_bank_id)
            wait_a2a_gather_recv_all(
                bt_sem_id=bt_sem_id,
                gather_bank_id=gather_bank_id,
            )
            acc_and_store_output(
                bt_sem_id=bt_sem_id,
                out_buf_id=out_buf_id,
                gather_bank_id=gather_bank_id,
            )
            sync_barrier()
            start_send_bo(bt_id=bt_id)

            tail_start = max(local_num_experts - expert_buffer_count, 0)
            for tail_e_id in range(tail_start, local_num_experts):
                wait_a2a_gather_send(
                    bt_sem_id=bt_sem_id,
                    e_sem_id=tail_e_id,
                    local_e_id=tail_e_id,
                    a2a_bank_id=a2a_bank_id,
                    gather_bank_id=gather_bank_id,
                )
            return None

        lax.fori_loop(0, num_bt, _run_bt_post_gather, None, unroll=False)
    else:
        lax.fori_loop(0, num_bt, run_bt, jnp.int32(0), unroll=False)

    if use_gather_bank:
        for _bt_i in range(num_bt):
            wait_store_output(bt_id=jnp.int32(_bt_i))
    else:
        wait_store_output(bt_id=jnp.int32(num_bt - 2))
        wait_store_output(bt_id=jnp.int32(num_bt - 1))

    if has_shared_partial:
        # Drain outbound send semaphore cleanly before kernel exit (transfer
        # completed during expert FFN).
        pltpu.make_async_copy(
            src_ref=b_shared_peer_vmem,
            dst_ref=b_shared_peer_vmem,
            sem=shared_send_sem,
        ).wait()


# ---------------------------------------------------------------------------
# Outer function
# ---------------------------------------------------------------------------


@functools.partial(
    jax.jit,
    static_argnames=[
        "mesh",
        "top_k",
        "enable_bt_scatter_overlap",
        "block_config",
        "dp_axis_name",
        "quant_block_k",
        "cross_expert_prefetch_mode",
        "fixed_gather_banks",
        "routed_output_scale",
        "tp2_gather_output",
    ],
)
def fused_ep_moe_v2(
    mesh: jax.sharding.Mesh,
    tokens: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w3: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    top_k: int,
    *,
    rank,
    enable_bt_scatter_overlap: bool = True,
    quant_block_k: int | None = None,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    w3_scale: jax.Array | None = None,
    block_config: FusedMoEBlockConfig,
    cross_expert_prefetch_mode: str = "full",
    # Number of rotating gather banks (K) for the gather-compute overlap software
    # pipeline. Overlap is always on when num_bt > 1 (no separate enable switch).
    # K < num_bt => K-deep sliding window (payload double-buffered at K=2, metadata
    # Km=K+1), decoupling gather SMEM/VMEM from token count. K >= num_bt => legacy
    # per-block banking. num_bt <= 1 (decode) => no overlap.
    fixed_gather_banks: int | None = 2,
    dp_axis_name: str = "data",
    shared_partial: jax.Array | None = None,
    routed_output_scale: float = 1.0,
    tp2_peer_info: jax.Array | None = None,
    tp2_gather_output: bool = False,
):
    if cross_expert_prefetch_mode not in ("none", "full"):
        raise ValueError(f"Unsupported {cross_expert_prefetch_mode=}")
    if w1_scale is None or w2_scale is None:
        raise ValueError("GLM FP8 decode requires gate/up and down weight scales.")

    ep_size = mesh.shape[dp_axis_name]
    num_devices = ep_size

    if tokens.ndim == 3:
        if tokens.dtype != jnp.bfloat16 or tokens.shape[1] != 2:
            raise ValueError("packed tokens must be BF16 [T,2,H/2]")
        num_tokens, packing, width = tokens.shape
        hidden_size = packing * width
    elif tokens.ndim == 2:
        num_tokens, hidden_size = tokens.shape
    else:
        raise ValueError("tokens must be [T,H] or packed [T,2,H/2]")
    num_experts, intermediate_size, _ = w2.shape
    if w3 is None and w1.shape != (num_experts, hidden_size, 2 * intermediate_size):
        raise ValueError(
            "packed gate/up weight must have shape [experts, hidden, 2 * intermediate]"
        )
    local_num_experts = num_experts // ep_size
    local_num_tokens = num_tokens // ep_size

    block_config = block_config.effective_for(
        num_tokens=num_tokens,
        ep_size=ep_size,
    )
    bt = block_config.bt
    bts = block_config.bts
    assert bts is not None  # effective_for resolves the tile size.
    bf = block_config.bf
    btc = block_config.btc

    # Decode receives aligned rows from TokenReplicaLayout. Quantize one
    # complete block in the token staging buffer before scattering it.
    if bt <= 0 or bt % 8 or bt > bts or bt % min(32, bt):
        raise ValueError(f"Unsupported GLM decode staging shape {bt=}, {bts=}")
    if intermediate_size < 2 * bf:
        raise ValueError("Double buffering requires at least two intermediate tiles.")

    validate_fused_moe_block_config(
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        dtype=tokens.dtype,
        ep_size=ep_size,
        block_config=block_config,
    )

    if quant_block_k is None:
        expected_w1_scale = (
            num_experts,
            1,
            1,
            2 * intermediate_size if w3_scale is None else intermediate_size,
        )
        expected_w2_scale = (num_experts, 1, 1, hidden_size)
        expected_w3_scale = (num_experts, 1, 1, intermediate_size)
        if w1_scale.shape != expected_w1_scale:
            raise ValueError(f"{w1_scale.shape=} != {expected_w1_scale}")
        if w2_scale.shape != expected_w2_scale:
            raise ValueError(f"{w2_scale.shape=} != {expected_w2_scale}")
        if w3_scale is not None and w3_scale.shape != expected_w3_scale:
            raise ValueError(f"{w3_scale.shape=} != {expected_w3_scale}")
    else:
        if quant_block_k % 128 != 0:
            raise ValueError(f"{quant_block_k=} must be aligned to 128.")
        _qbk_t_packing = get_dtype_packing(tokens.dtype)
        _qbk_h_per_t = hidden_size // _qbk_t_packing
        if _qbk_h_per_t % quant_block_k != 0:
            raise ValueError(
                f"h_per_t={_qbk_h_per_t} must be divisible by {quant_block_k=}."
            )
        if bf % quant_block_k != 0:
            raise ValueError(f"{bf=} must be divisible by {quant_block_k=}.")
        expected_w1_scale = (
            num_experts,
            hidden_size // quant_block_k,
            1,
            intermediate_size,
        )
        if w1_scale.shape != expected_w1_scale:
            raise ValueError(f"{w1_scale.shape=} != {expected_w1_scale}")
        expected_w2_scale = (
            num_experts,
            intermediate_size // quant_block_k,
            1,
            hidden_size,
        )
        if w2_scale.shape != expected_w2_scale:
            raise ValueError(f"{w2_scale.shape=} != {expected_w2_scale}")
        expected_w3_scale = (
            num_experts,
            hidden_size // quant_block_k,
            1,
            intermediate_size,
        )
        if w3_scale is not None and w3_scale.shape != expected_w3_scale:
            raise ValueError(f"{w3_scale.shape=} != {expected_w3_scale}")

    padded_num_experts = align_to(num_experts, 128)
    padded_top_k = align_to(top_k, 128)
    # Prequantize BF16 tokens to FP8 and stage the output in BF16.
    in_dtype = tokens.dtype  # bf16, original token dtype
    in_packing = get_dtype_packing(in_dtype)
    h_per_in = hidden_size // in_packing
    out_dtype = tokens.dtype
    out_packing = in_packing
    h_per_out = h_per_in
    t_dtype = jnp.float8_e4m3fn
    t_packing = get_dtype_packing(t_dtype)
    h_per_t = hidden_size // t_packing

    _per_channel = quant_block_k is None
    _ffn1_qbk = h_per_t if _per_channel else quant_block_k
    _ffn2_qbk = bf if _per_channel else quant_block_k
    _n_sg = h_per_t // _ffn1_qbk if _ffn1_qbk is not None else 1
    _n_sg2 = bf // _ffn2_qbk if _ffn2_qbk is not None else 1

    a2a_max_tokens = align_to(bt * num_devices, bts)

    expert_buffer_count = local_num_experts
    num_bt = local_num_tokens // bt
    use_2d_tokens = tokens.ndim == 2 and num_bt == 1
    if tokens.ndim == 2 and not use_2d_tokens:
        tokens = tokens.reshape(-1, in_packing, h_per_in)

    if padded_top_k > top_k:
        if topk_ids.shape[-1] < padded_top_k:
            topk_ids = jnp.pad(
                topk_ids,
                ((0, 0), (0, padded_top_k - topk_ids.shape[-1])),
                mode="constant",
                constant_values=-1,
            )
        if topk_weights.shape[-1] < padded_top_k:
            topk_weights = jnp.pad(
                topk_weights,
                ((0, 0), (0, padded_top_k - topk_weights.shape[-1])),
                mode="constant",
                constant_values=0,
            )

    acc_bt = math.gcd(bt, 16)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    wb_slots = 2
    # A single batch with two FFN tiles can prime BF0 during scatter.
    decode_prefetch = (
        num_bt == 1
        and intermediate_size == 2 * bf
        and cross_expert_prefetch_mode == "full"
        and _per_channel
    )
    # The joint gate/up path uses one whole-K scale. Load each matrix and
    # its scale once, retaining the original K slices for dot accumulation.
    w13_parts = 1 if decode_prefetch and bt > 16 else t_packing
    use_bt_scatter_bank = enable_bt_scatter_overlap and num_bt > 1
    use_gather_bank = num_bt > 1
    use_bt_banking = use_bt_scatter_bank or use_gather_bank
    has_shared_partial = shared_partial is not None
    if (has_shared_partial or tp2_gather_output) and (
        tp2_peer_info is None or num_bt != 1
    ):
        raise ValueError(
            "In-kernel TP2 shared_partial / tp2_gather_output requires "
            f"num_bt == 1 and tp2_peer_info (got num_bt={num_bt})"
        )
    if shared_partial is not None and shared_partial.shape != (
        ep_size * 2 * bt,
        hidden_size,
    ):
        raise ValueError(
            f"shared_partial shape {shared_partial.shape} != "
            f"({ep_size * 2 * bt}, {hidden_size})"
        )
    routed_output_scale = float(routed_output_scale)
    use_fixed_gather_banks = (
        use_gather_bank
        and fixed_gather_banks is not None
        and fixed_gather_banks < num_bt
    )
    if use_fixed_gather_banks:
        assert fixed_gather_banks >= 2, "fixed_gather_banks must be >= 2"
    _gather_bank_count = fixed_gather_banks if use_fixed_gather_banks else num_bt
    num_bt_banks = (
        _gather_bank_count if use_gather_bank else (2 if use_bt_scatter_bank else 1)
    )
    # metadata/topk get one extra bank (Km = K+1) so their 1-ahead generation is
    # not overwritten before drain(j) reads block j's metadata; scatter/gather/
    # output stay at K.
    _md_extra = 1 if use_fixed_gather_banks else 0
    smem_banks = (_gather_bank_count + _md_extra) if use_gather_bank else 2

    scope_name = f"fused-moe-v2-k_{top_k}-bt_{bt}_{bts}_{btc}-bf_{bf}"
    scope_name += "-direct_scaled_dot"
    scope_name += f"-xprefetch_{cross_expert_prefetch_mode}"
    if use_bt_scatter_bank:
        scope_name += "-bt_scatter_overlap"
    if use_gather_bank:
        scope_name += f"-gather_banks_{_gather_bank_count}"
    scope_name += "-act_quant"
    if has_shared_partial:
        scope_name += "-tp2_shared"
    if tp2_gather_output:
        scope_name += "-tp2_out"

    scratch_shapes = (
        # SMEM: routing/metadata
        pltpu.SMEM((smem_banks, bt, padded_top_k), jnp.int32),  # t2e_routing
        pltpu.SMEM(
            (smem_banks, num_devices, 1, padded_num_experts), jnp.int32
        ),  # d2e_count
        pltpu.SMEM((smem_banks, 2, padded_num_experts), jnp.int32),  # expert_offsets
        pltpu.SMEM((smem_banks, 1, padded_num_experts), jnp.int32),  # expert_starts
        pltpu.SMEM((smem_banks, 1, padded_num_experts), jnp.int32),  # expert_sizes
        pltpu.SMEM(
            (smem_banks, local_num_experts), jnp.int32
        ),  # active_ids (compact loop)
        pltpu.SMEM((smem_banks, 1), jnp.int32),  # n_active (compact loop)
        (
            pltpu.SMEM((num_bt_banks, expert_buffer_count), jnp.int32)
            if use_bt_banking
            else pltpu.SMEM((expert_buffer_count,), jnp.int32)
        ),  # a2a_s_sends
        # VMEM: double-buffered metadata all-gather mailbox. Keeping this
        # kernel-scoped makes peer destinations valid without a metadata-entry
        # barrier; alternating banks prevents the next block from clobbering a
        # peer that is still materializing the previous generation.
        pltpu.VMEM((2, num_devices, 1, padded_num_experts), jnp.int32),
        # VMEM: gather accumulation
        pltpu.VMEM((2, top_k, acc_bt, out_packing, h_per_out), out_dtype),  # a2a_g_acc
        # VMEM: topk
        pltpu.VMEM((smem_banks, bt, padded_top_k), jnp.float32),  # topk_weights
        pltpu.VMEM((smem_banks, bt, padded_top_k), jnp.int32),  # topk_ids
        # VMEM: output double buffer
        pltpu.VMEM(
            (num_bt_banks, bt, hidden_size), out_dtype
        ),  # output (K-deep, out_buf_id=%K)
        # VMEM: weight double buffers
        pltpu.VMEM((wb_slots, w13_parts, hidden_size // w13_parts, bf), w1.dtype),  # W1
        pltpu.VMEM(
            (wb_slots, w13_parts, hidden_size // w13_parts, bf),
            w1.dtype if w3 is None else w3.dtype,
        ),  # W3
        pltpu.VMEM((wb_slots, out_packing, bf, h_per_out), w2.dtype),  # W2
        # VMEM: scale double buffers (None when not quantized)
        (pltpu.VMEM((wb_slots, w13_parts, _n_sg, 1, bf), jnp.float32)),  # W1 scale
        (
            None
            if w3_scale is None and not _per_channel
            else pltpu.VMEM((wb_slots, w13_parts, _n_sg, 1, bf), jnp.float32)
        ),  # W3 scale
        (
            pltpu.VMEM((wb_slots, out_packing, _n_sg2, 1, h_per_out), jnp.float32)
        ),  # W2 scale
        # VMEM: gate/up accumulators (per bts tile).
        pltpu.VMEM((bts, bf), jnp.float32),  # gate_acc
        pltpu.VMEM((bts, bf), jnp.float32),  # up_acc
        # VMEM: token staging per bts tile
        pltpu.VMEM((bts, t_packing, h_per_t), t_dtype),  # x
        # VMEM: output accumulator per bts tile (fp32)
        pltpu.VMEM((bts, out_packing, h_per_out), jnp.float32),  # y_acc
        # VMEM: output staging for HBM writeback per bts tile
        pltpu.VMEM((bts, out_packing, h_per_out), out_dtype),  # y_stage
        # VMEM: per-token activation scale
        (pltpu.VMEM((bts, 128), jnp.float32)),  # x_scale
        # Semaphores
        pltpu.SemaphoreType.DMA((1,)),  # x_stage
        pltpu.SemaphoreType.DMA((1,)),  # y_store
        pltpu.SemaphoreType.DMA((smem_banks, 16)),  # local_sems
        (
            pltpu.SemaphoreType.DMA((num_bt_banks, expert_buffer_count))
            if use_bt_banking
            else pltpu.SemaphoreType.DMA((expert_buffer_count,))
        ),  # send
        (
            pltpu.SemaphoreType.DMA((num_bt_banks, expert_buffer_count))
            if use_bt_banking
            else pltpu.SemaphoreType.DMA((expert_buffer_count,))
        ),  # recv
        (
            pltpu.SemaphoreType.DMA((num_bt_banks, expert_buffer_count))
            if use_gather_bank
            else pltpu.SemaphoreType.DMA((expert_buffer_count,))
        ),  # gather_send
        (
            pltpu.SemaphoreType.DMA((num_bt_banks,))
            if use_gather_bank
            else pltpu.SemaphoreType.DMA
        ),  # a2a_gather
        pltpu.SemaphoreType.DMA((2,)),  # a2a_acc, per gather buffer
        pltpu.SemaphoreType.DMA((2,)),  # md_send, banked with metadata mailbox
        pltpu.SemaphoreType.DMA((2,)),  # md_recv, banked with metadata mailbox
        pltpu.SemaphoreType.BARRIER,  # barrier
        pltpu.VMEM(
            (1, t_packing, h_per_t),
            t_dtype,
        ),  # scatter_stage
        pltpu.SemaphoreType.DMA((1,)),  # scatter_stage_sem
        pltpu.SMEM(
            (1, 1, 1),
            jnp.int32,
        ),  # scatter_local_prefix
        pltpu.VMEM((bt, hidden_size), out_dtype) if has_shared_partial else None,
        pltpu.VMEM((bt, hidden_size), out_dtype) if has_shared_partial else None,
        pltpu.SemaphoreType.DMA if has_shared_partial else None,
        pltpu.SemaphoreType.DMA if has_shared_partial else None,
        pltpu.SemaphoreType.DMA if has_shared_partial else None,
        pltpu.SemaphoreType.DMA if tp2_gather_output else None,
        pltpu.SemaphoreType.DMA if tp2_gather_output else None,
    )

    out_shape = (
        jax.ShapeDtypeStruct((2, bt, hidden_size), out_dtype)
        if tp2_gather_output
        else jax.ShapeDtypeStruct((local_num_tokens, hidden_size), out_dtype)
    )
    fused_moe = jax.named_scope(scope_name)(
        pl.pallas_call(
            functools.partial(
                _fused_ep_moe_kernel,
                decode_prefetch=decode_prefetch,
                top_k=top_k,
                dp_axis_name=dp_axis_name,
                enable_bt_scatter_overlap=use_bt_scatter_bank,
                cross_expert_prefetch_mode=cross_expert_prefetch_mode,
                fixed_gather_banks=fixed_gather_banks,
                bt=bt,
                bf=bf,
                btc=btc,
                bts=bts,
                quant_block_k=quant_block_k,
                routed_output_scale=routed_output_scale,
                tp2_gather_output=tp2_gather_output,
            ),
            out_shape=out_shape,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[
                    hbm_spec,  # tokens
                    hbm_spec,  # w1
                    hbm_spec,  # w2
                    None if w3 is None else hbm_spec,  # w3
                    hbm_spec,  # w1_scale
                    hbm_spec,  # w2_scale
                    None if w3_scale is None else hbm_spec,  # w3_scale
                    hbm_spec,  # topk_weights
                    hbm_spec,  # topk_ids
                    hbm_spec,  # a2a_s
                    hbm_spec,  # a2a_s_acc
                    hbm_spec,  # a2a_g
                    hbm_spec,  # tokens_fp8
                    hbm_spec if has_shared_partial else None,  # shared_partial
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                collective_id=0,
                allow_collective_id_without_custom_barrier=True,
                # The dispatch buffers are private to this invocation. Its
                # observable result is the returned activation, which keeps
                # the collective live through TorchTPU SPMD partitioning.
                vmem_limit_bytes=64 * 1024 * 1024,
            ),
            name=scope_name,
        )
    )

    @jax.jit
    @jax.shard_map(
        mesh=mesh,
        in_specs=(
            P(dp_axis_name),  # EP rank (or [rank, tp_peer, my_slot])
            P(dp_axis_name),  # tokens
            P(dp_axis_name),  # w1
            P(dp_axis_name),  # w2
            None if w3 is None else P(dp_axis_name),  # w3
            P(dp_axis_name),  # w1_scale
            P(dp_axis_name),  # w2_scale
            None if w3_scale is None else P(dp_axis_name),  # w3_scale
            P(dp_axis_name),  # topk_weights
            P(dp_axis_name),  # topk_ids
            P(),  # a2a_s
            P(),  # a2a_s_acc
            P(),  # a2a_g
            P(),  # tokens_fp8
            P(dp_axis_name) if has_shared_partial else None,  # shared_partial
        ),
        out_specs=P(dp_axis_name),
        check_vma=False,
    )
    def kernel(
        rank_local,
        tokens,
        w1,
        w2,
        w3,
        w1_scale_arg,
        w2_scale_arg,
        w3_scale_arg,
        topk_weights,
        topk_ids,
        a2a_s_hbm_scratch,
        a2a_s_acc_hbm_scratch,
        a2a_g_hbm_scratch,
        tokens_fp8_hbm_scratch,
        shared_partial_local,
    ):
        out = fused_moe(
            rank_local.reshape(-1),
            pltpu.with_memory_space_constraint(tokens, pltpu.HBM),
            pltpu.with_memory_space_constraint(w1, pltpu.HBM),
            pltpu.with_memory_space_constraint(w2, pltpu.HBM),
            None if w3 is None else pltpu.with_memory_space_constraint(w3, pltpu.HBM),
            pltpu.with_memory_space_constraint(w1_scale_arg, pltpu.HBM),
            pltpu.with_memory_space_constraint(w2_scale_arg, pltpu.HBM),
            (
                None
                if w3_scale_arg is None
                else pltpu.with_memory_space_constraint(w3_scale_arg, pltpu.HBM)
            ),
            pltpu.with_memory_space_constraint(topk_weights, pltpu.HBM),
            pltpu.with_memory_space_constraint(topk_ids, pltpu.HBM),
            pltpu.with_memory_space_constraint(a2a_s_hbm_scratch, pltpu.HBM),
            pltpu.with_memory_space_constraint(a2a_s_acc_hbm_scratch, pltpu.HBM),
            pltpu.with_memory_space_constraint(a2a_g_hbm_scratch, pltpu.HBM),
            pltpu.with_memory_space_constraint(tokens_fp8_hbm_scratch, pltpu.HBM),
            (
                None
                if shared_partial_local is None
                else pltpu.with_memory_space_constraint(
                    shared_partial_local.astype(out_dtype).reshape(2, bt, hidden_size),
                    pltpu.HBM,
                )
            ),
        )
        return out.reshape(2 * bt, hidden_size) if tp2_gather_output else out

    a2a_s_shape = (expert_buffer_count, a2a_max_tokens, t_packing, h_per_t)
    if use_bt_banking:
        a2a_s_shape = (num_bt_banks,) + a2a_s_shape
    a2a_s_hbm_scratch = pl.empty(a2a_s_shape, t_dtype)
    a2a_s_acc_shape = (expert_buffer_count, a2a_max_tokens, out_packing, h_per_out)
    if use_bt_banking:
        a2a_s_acc_shape = (num_bt_banks,) + a2a_s_acc_shape
    a2a_s_acc_hbm_scratch = pl.empty(a2a_s_acc_shape, out_dtype)
    a2a_g_shape = (num_experts, bt, out_packing, h_per_out)
    if use_gather_bank:
        a2a_g_shape = (num_bt_banks,) + a2a_g_shape
    a2a_g_hbm_scratch = pl.empty(a2a_g_shape, out_dtype)
    tokens_fp8_hbm_scratch = pl.empty((local_num_tokens, t_packing, h_per_t), t_dtype)

    rank_arg = rank if tp2_peer_info is None else tp2_peer_info
    return kernel(
        rank_arg,
        tokens,
        w1,
        w2,
        w3,
        w1_scale,
        w2_scale,
        w3_scale,
        topk_weights,
        topk_ids,
        a2a_s_hbm_scratch,
        a2a_s_acc_hbm_scratch,
        a2a_g_hbm_scratch,
        tokens_fp8_hbm_scratch,
        shared_partial,
    )
