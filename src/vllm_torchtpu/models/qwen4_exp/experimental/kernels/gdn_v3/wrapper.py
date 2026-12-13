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
# Provenance: copied from src/vllm_torchtpu/kernels/gdn/v3/wrapper.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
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

import dataclasses
import functools
import math
from typing import cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.experimental import envs
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import (
    compute_conv1d,
    compute_g1,
    compute_gdn,
    compute_kda,
    config,
    g1_select,
    memory_ref,
    metadata,
    tiling,
    vmem_ldst,
    window_tile,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3.input_layout import (
    Conv1DInput,
    QKVColumns,
)

# Served-setup options, set by the model plan through `configure` (defaults:
# the reference env defaults).
_OPTIONS = {
    "TPU_GDN_CHUNK_PAIR": envs.environment_variables["TPU_GDN_CHUNK_PAIR"](),
}


def configure(**options) -> None:
    """Set this module's per-setup options (keys of ``_OPTIONS``)."""
    unknown = set(options) - set(_OPTIONS)
    if unknown:
        raise ValueError(f"unknown options: {sorted(unknown)}")
    _OPTIONS.update(options)


logger = init_logger(__name__)
# Trace-time record of which opt-in raw/zero-out paths were taken (log once each).
_RAW_PATH_LOGGED: set = set()


def _load_raw_rows(
    block_ref: jax.Ref,  # [rows, width] raw row block (RowBlockInBufferedRef)
    stage_ref: jax.Ref,  # [rows + chunk, 1, padded_width] float32 scratch
    metadata_ref: memory_ref.MetadataRef,
    p_id: jax.Array,
    cfg: config.GDNConfig,
    align: int,
) -> jax.Array:
    """Casts a raw row block to FP32 and gathers each sequence's rows.

    Returns [seq_tile_size, chunk_size, 1, padded_width] float32, the value the
    prepared [tokens, 1, padded_width] FP32 input's slot would hold: the
    same cast (exact), and lanes past `width` zero like the wrapper's pad.
    Rows past a sequence's real size hold neighbouring rows instead of
    stale data; the kernel masks them either way.
    """
    rows, width = block_ref.shape
    padded_width = stage_ref.shape[-1]
    num_lanes = pltpu.get_tpu_info().num_lanes
    start = memory_ref.raw_block_start(metadata_ref, p_id, rows, align, cfg.batch_size)
    if width == padded_width:
        for col in range(0, width, num_lanes):
            stage_ref[pl.ds(0, rows), 0, col : col + num_lanes] = block_ref[
                :, col : col + num_lanes
            ].astype(jnp.float32)
    else:
        block = block_ref[...].astype(jnp.float32)
        stage_ref[pl.ds(0, rows), 0, :] = jnp.pad(
            block, ((0, 0), (0, padded_width - width))
        )
    parts = []
    for idx in range(cfg.seq_tile_size):
        offset = jnp.clip(metadata_ref.p_id_to_r_base[p_id, idx] - start, 0, rows)
        parts.append(stage_ref[pl.ds(offset, cfg.chunk_size)])
    return jnp.stack(parts, axis=0)


def _unpack_qkv_2d(
    qkv_slot_ref: jax.Ref,
    act_scratch_ref: jax.Ref,
    metadata_ref: memory_ref.MetadataRef,
    p_id: jax.Array,
    cfg: config.GDNConfig,
) -> jax.Ref:
    """Casts a tile's 2D bf16 qkv rows to f32 compact rows in VMEM.

    `memory_ref.qkv_2d_rows` DMAs whole 16-row tiles, so the tile's first
    row sits `r_base % 16` rows into the window. Each of the 16 possible
    offsets gets a static branch, shifting the rows out of their aligned
    load into `act_scratch_ref` ([seq, aligned_chunk, 1, dim] f32). Rows past
    the tile's real size carry neighbouring tokens or stale VMEM, like the
    f32 window's do; the kernel masks them by `real_sizes`.

    Returns:
        The f32 [seq, chunk, 1, dim] ref the rest of the kernel reads.
    """
    align = config.QKV_2D_ROW_ALIGN
    aligned_chunk = cfg.qkv_2d_aligned_chunk
    for idx in range(cfg.seq_tile_size):
        r_prefix = jax.lax.rem(metadata_ref.p_id_to_r_base[p_id, idx], align)
        for prefix in range(align):

            @pl.when(r_prefix == prefix)
            def _unpack(idx=idx, prefix=prefix):
                load_rows = pl.cdiv(prefix + aligned_chunk, align) * align
                rows = qkv_slot_ref[idx, :load_rows, :]
                act_scratch_ref[idx, :aligned_chunk, 0, :] = rows[
                    prefix : prefix + aligned_chunk, :
                ].astype(jnp.float32)

    if aligned_chunk == cfg.chunk_size:
        return act_scratch_ref
    return act_scratch_ref.at[:, : cfg.chunk_size]


def _log_conv_inputs(qkv_rows, metadata_ref, p_id, idx):
    """q38 GDN-FIX: the conv inputs a LOG-mode tile logs for sequence `idx`.

    Log position j holds window row 1 + j. The act-in DMAs fill only the rows
    t < real_size of a partial window; the other slot rows hold stale VMEM
    (the slot's previous occupant, or uninitialized memory for the first
    tiles). Those rows are stored as zero, so the pool bytes do not depend on
    stale VMEM.
    """
    rows = qkv_rows[idx, 1:]
    real_size = metadata_ref.p_id_to_r_size[p_id, idx]
    return jnp.concatenate(
        [
            jnp.where(1 + t < real_size, rows[t : t + 1], 0.0)
            for t in range(rows.shape[0])
        ],
        axis=0,
    )


def inner_kernel(
    # Inputs.
    qkv_slot_ref: jax.Ref,  # [seq, chunk, 1, dim_size]; 2D bf16: [seq, rows, dim]
    b_slot_ref: jax.Ref,  # [seq, chunk, 1, num_v_heads]
    a_slot_ref: jax.Ref,  # [seq, chunk, 1, num_v_heads]
    conv_state_in_slot_ref: jax.Ref,  # [seq, 1, prev_kernel_size, 1, dim_size]
    recurrent_in_slot_ref: jax.Ref,  # [seq, 1, num_v_heads, kq_head, v_head]
    # Outputs.
    out_slot_ref: jax.Ref,  # [seq, chunk, num_v_heads, v_head]
    conv_state_out_slot_ref: jax.Ref,  # [seq, window, prev_kernel_size, 1, dim]
    recurrent_out_slot_ref: jax.Ref,  # [seq, window, num_v_heads, kq, v]
    # Scratches.
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    carry_conv_scratch_ref: jax.Ref | None,
    carry_recurrent_scratch_ref: jax.Ref | None,
    raw_scratch_ref: dict[str, jax.Ref] | None = None,
    window_scratch_refs: tuple[jax.Ref, ...] | None = None,
    act_scratch_ref: jax.Ref | None = None,
    g1_scratch_refs: dict[str, jax.Ref] | None = None,
    *,
    cfg: config.GDNConfig,
    p_id: jax.Array | None = None,
    log_in_slot_refs: tuple[jax.Ref, jax.Ref] | None = None,
    log_out_slot_refs: tuple[jax.Ref, jax.Ref] | None = None,
):
    """Orchestrates computation of Conv1D and GDN for a single tile.

    This kernel acts as a facade adhering to strict separation of concerns. It
    operates VMEM reference without knowledge on DMA logic. Furthermore, the
    kernel invokes vmem_ldst to pre-processes data needed for compute and
    invokes compute_conv1d and compute_gdn for actual compute.

    Args:
        qkv_slot_ref: qkv VMEM ref that stores data loaded from HBM.
        b_slot_ref: b VMEM ref that stores data loaded from HBM.
        a_slot_ref: a VMEM ref that stores data loaded from HBM.
        conv_state_in_slot_ref: Convolution state VMEM ref loaded from HBM.
        recurrent_in_slot_ref: Recurrent state VMEM ref loaded from HBM.
        out_slot_ref: Output VMEM ref that will be used for VMEM to HBM write.
        conv_state_out_slot_ref: Convolution state VMEM ref written to HBM.
        recurrent_out_slot_ref: Recurrent state VMEM ref written to HBM.
        metadata_ref: Metadata reference containing grid and sequence mappings.
        weights_ref: Weight references for Conv1D and GDN in VMEM.
        carry_conv_scratch_ref: Optional VMEM scratch reference for inter-tile
            convolution carry.
        carry_recurrent_scratch_ref: Optional VMEM scratch reference for inter-tile
            recurrent state carry.
        window_scratch_refs: window_tile's VMEM scratches (head states,
            conv inputs, conv weights) when `cfg.per_head_windows`.
        act_scratch_ref: With `cfg.qkv_2d`, the f32 VMEM scratch the 2D bf16
            qkv rows are cast into; it then stands in for `qkv_slot_ref`.
        g1_scratch_refs: With `cfg.g1_body`, `compute_g1`'s VMEM scratches.
        cfg: GDN configuration object.
        p_id: Optional explicit tile index. Communication-fused outer kernels
            pass their global compute-tile index because their surrounding
            pipeline owns the Pallas program id.
        log_in_slot_refs: LOG mode: the (log, log_conv) VMEM tiles read from
            checkpoint block 0; the loaded states apply their first
            read_offset updates.
        log_out_slot_refs: LOG mode, BATCHED: the (log, log_conv) VMEM tiles
            written back to checkpoint block 0 with window positions 1..K.
    """

    if p_id is None:
        p_id = pl.program_id(0)

    if cfg.g1_body:
        assert log_in_slot_refs is not None and log_out_slot_refs is not None
        assert g1_scratch_refs is not None
        compute_g1.g1_factored_tile(
            cfg=cfg,
            metadata_ref=metadata_ref,
            p_id=p_id,
            qkv_ref=qkv_slot_ref,
            b_ref=b_slot_ref,
            a_ref=a_slot_ref,
            conv_in_ref=conv_state_in_slot_ref,
            rec_in_ref=recurrent_in_slot_ref,
            log_in_refs=log_in_slot_refs,
            out_ref=out_slot_ref,
            conv_out_ref=conv_state_out_slot_ref,
            rec_out_ref=recurrent_out_slot_ref,
            log_out_refs=log_out_slot_refs,
            weights_ref=weights_ref,
            scr=g1_scratch_refs,
        )
        return

    if (
        cfg.chunked_opts is not None
        and cfg.chunked_opts.mxu_conv
        and cfg.qkv_2d
        and cfg.mode == config.GDNMode.PER_SEQ
        and not cfg.use_recurrent
        and cfg.seq_tile_size == 1
        and cfg.window_size == 1
    ):
        assert carry_conv_scratch_ref is not None
        assert carry_recurrent_scratch_ref is not None
        _mxu_conv_inner_kernel(
            qkv_slot_ref=qkv_slot_ref,
            b_slot_ref=b_slot_ref,
            a_slot_ref=a_slot_ref,
            conv_state_in_slot_ref=conv_state_in_slot_ref,
            recurrent_in_slot_ref=recurrent_in_slot_ref,
            out_slot_ref=out_slot_ref,
            conv_state_out_slot_ref=conv_state_out_slot_ref,
            recurrent_out_slot_ref=recurrent_out_slot_ref,
            metadata_ref=metadata_ref,
            weights_ref=weights_ref,
            carry_conv_scratch_ref=carry_conv_scratch_ref,
            carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
            cfg=cfg,
            p_id=p_id,
        )
        return

    if cfg.per_head_windows:
        # Verify-window tile, one position and one value head at a time
        # (VLLM_TPU_GDN_WINDOW_TILE / VLLM_TPU_GDN_V3_WINDOW_VERIFY). Raw
        # inputs are staged to the FP32 tiles inner_kernel would read.
        assert window_scratch_refs is not None
        if cfg.raw_qkv:
            assert raw_scratch_ref is not None
            raw_scratch_ref["qkv_act"][...] = _load_raw_rows(
                qkv_slot_ref,
                raw_scratch_ref["qkv_stage"],
                metadata_ref,
                p_id,
                cfg,
                cfg.raw_qkv_align,
            )
            qkv_slot_ref = raw_scratch_ref["qkv_act"]
        if cfg.raw_ba:
            assert raw_scratch_ref is not None
            for name, raw_ref in (("b", b_slot_ref), ("a", a_slot_ref)):
                raw_scratch_ref[f"{name}_act"][...] = _load_raw_rows(
                    raw_ref,
                    raw_scratch_ref[f"{name}_stage"],
                    metadata_ref,
                    p_id,
                    cfg,
                    cfg.raw_ba_align,
                )
            b_slot_ref = raw_scratch_ref["b_act"]
            a_slot_ref = raw_scratch_ref["a_act"]
        window_tile.run(
            qkv_slot_ref,
            b_slot_ref,
            a_slot_ref,
            conv_state_in_slot_ref,
            recurrent_in_slot_ref,
            out_slot_ref,
            conv_state_out_slot_ref,
            recurrent_out_slot_ref,
            metadata_ref,
            weights_ref,
            *window_scratch_refs,
            cfg=cfg,
            p_id=p_id,
        )
        return

    qkv_work_ref = qkv_slot_ref
    if cfg.qkv_2d:
        # Unpack before the states are selected, so the bf16 load and f32
        # cast temporaries are dead before the selected states become live
        # (4 MiB of VMEM peak for the PER_SEQ b1 c64 kernel at dim 12288 on
        # TPU7x when ordered after, measured on the Qwen3.5 branch).
        assert cfg.mode == config.GDNMode.PER_SEQ and act_scratch_ref is not None
        qkv_work_ref = _unpack_qkv_2d(
            qkv_slot_ref, act_scratch_ref, metadata_ref, p_id, cfg
        )

    # Prepare states.
    log_rows: list[jax.Array] = []
    log_counts: list[jax.Array] = []
    if cfg.uses_factored_window:
        assert log_in_slot_refs is not None
        real_sizes, prev_conv, prev_recurrent, log_rows, log_counts = (
            vmem_ldst.load_states_factored(
                metadata_ref=metadata_ref,
                p_id=p_id,
                conv_state_in_slot_ref=conv_state_in_slot_ref,
                recurrent_in_slot_ref=recurrent_in_slot_ref,
                log_in_slot_refs=log_in_slot_refs,
                cfg=cfg,
            )
        )
    else:
        real_sizes, prev_conv, prev_recurrent = vmem_ldst.load_and_select_states(
            metadata_ref=metadata_ref,
            p_id=p_id,
            conv_state_in_slot_ref=conv_state_in_slot_ref,
            recurrent_in_slot_ref=recurrent_in_slot_ref,
            carry_conv_scratch_ref=carry_conv_scratch_ref,
            carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
            cfg=cfg,
            log_in_slot_refs=log_in_slot_refs,
        )

    # Step 1: Conv1D.
    # NOTE: Conv1D requires performing sliding window where inputs are slided
    # across rows. If typical 2D layout was used, multiple rows are stored in a
    # single register which necessitate costly shuffling for every sliding.
    # Therefore, it is extremely important to leverage compact layout that
    # ensures 1 register only stores data from 1 row.
    if cfg.raw_qkv:
        assert raw_scratch_ref is not None
        qkv_rows = _load_raw_rows(
            qkv_slot_ref,
            raw_scratch_ref["qkv_stage"],
            metadata_ref,
            p_id,
            cfg,
            cfg.raw_qkv_align,
        )
        # FP32 compact scratch the activation loaders stage the conv output
        # through (the raw block is neither FP32 nor compact).
        qkv_work_ref = raw_scratch_ref["qkv_act"]
    else:
        qkv_rows = qkv_work_ref[...].astype(jnp.float32)
    if cfg.raw_ba:
        assert raw_scratch_ref is not None
        for name, raw_ref in (("b", b_slot_ref), ("a", a_slot_ref)):
            act_ref = raw_scratch_ref[f"{name}_act"]
            act_ref[...] = _load_raw_rows(
                raw_ref,
                raw_scratch_ref[f"{name}_stage"],
                metadata_ref,
                p_id,
                cfg,
                cfg.raw_ba_align,
            )
        b_slot_ref = raw_scratch_ref["b_act"]
        a_slot_ref = raw_scratch_ref["a_act"]
    qkv_in_compact = jnp.concat([prev_conv, qkv_rows], axis=1)

    # Prepare conv1d weights.
    conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
    conv_bias = None
    if weights_ref.conv.bias is not None:
        conv_bias = weights_ref.conv.bias[...].astype(jnp.float32)

    qkv_out_compact, new_conv_state = compute_conv1d.causal_conv1d(
        real_sizes=real_sizes,
        lhs=qkv_in_compact,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        cfg=cfg,
    )

    if cfg.state_plan is None:
        conv_state_out_slot_ref[...] = new_conv_state
    else:
        # External source tiles: encode each window position's checkpoint
        # through the region's typed view; copy_out pushes the raw bytes
        # of the valid checkpoints back to the source.
        for idx in range(cfg.seq_tile_size):
            for t in range(cfg.state_out_positions):
                args = (
                    conv_state_out_slot_ref.at[idx, t],
                    cfg.state_plan.conv,
                    new_conv_state[idx, t],
                )
                if carry_conv_scratch_ref is None:
                    vmem_ldst.store_state_region(*args)
                else:
                    # copy_out only DMAs the tile that ends a sequence.
                    pl.when(metadata_ref.p_id_is_last_tile[p_id, idx])(
                        functools.partial(vmem_ldst.store_state_region, *args)
                    )
    if carry_conv_scratch_ref is not None:
        # The next tile resumes from the state after this tile's last token,
        # which is the final checkpoint.
        carry_conv_scratch_ref[...] = new_conv_state[:, -1]

    # Apply activation function.
    qkv_out_compact = jax.nn.silu(qkv_out_compact)

    # Step 2: GDN.

    # Prepare gdn weights.
    if cfg.is_kda:
        # KDA reshapes these per (head, channel) rather than padding out to
        # a lane multiple over heads.
        a_log = weights_ref.gdn.a_log[...]
        dt_bias = weights_ref.gdn.dt_bias[...]
    else:
        padding_size = cfg.aligned_num_v_heads - cfg.num_v_heads
        a_log = jnp.pad(weights_ref.gdn.a_log[...], ((0, padding_size)))
        dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], ((0, padding_size)))

    # NOTE: Ideally, we want to move this branching logic into gdn.py. However,
    # load_activation_as_compact and load_activation_as_large leverages vmem ldst.
    # Passing refs into gdn.py breaks strict separation of concerns.
    if cfg.uses_factored_window:
        assert log_out_slot_refs is not None
        q_large, k_large, v_large, b_large, a_large = (
            vmem_ldst.load_activation_as_large(
                qkv_vreg=qkv_out_compact,
                qkv_vmem_ref=qkv_work_ref,
                b_vmem_ref=b_slot_ref,
                a_vmem_ref=a_slot_ref,
                cfgs=cfg,
            )
        )
        out, new_recurrent_state, log_list = compute_gdn.factored_gdn(
            real_sizes=real_sizes,
            q_large=q_large,
            k_large=k_large,
            v_large=v_large,
            b_large=b_large,
            a_large=a_large,
            base=prev_recurrent,
            log_rows=log_rows,
            log_counts=log_counts,
            a_log=a_log,
            dt_bias=dt_bias,
            cfg=cfg,
        )
        for idx in range(cfg.seq_tile_size):
            vmem_ldst.store_window_log_rows(
                log_out_slot_refs[0].at[idx, 0],
                log_out_slot_refs[1].at[idx, 0],
                log_list[idx],
                _log_conv_inputs(qkv_rows, metadata_ref, p_id, idx),
                cfg,
            )
    elif cfg.use_recurrent:
        recurrent_fn = (
            compute_kda.recurrent_kda if cfg.is_kda else compute_gdn.recurrent_gdn
        )
        q_compact, k_compact, v_compact, b_compact, a_compact = (
            vmem_ldst.load_activation_as_compact(
                qkv_vreg=qkv_out_compact,
                qkv_vmem_ref=qkv_work_ref,
                b_vmem_ref=b_slot_ref,
                a_vmem_ref=a_slot_ref,
                cfgs=cfg,
            )
        )

        out, new_recurrent_state, *window_log = recurrent_fn(
            q_compact=q_compact,
            k_compact=k_compact,
            v_compact=v_compact,
            b_compact=b_compact,
            a_compact=a_compact,
            state_prev=prev_recurrent,
            a_log=a_log,
            dt_bias=dt_bias,
            cfg=cfg,
            real_sizes=real_sizes,
        )
        if cfg.writes_window_log:
            assert log_out_slot_refs is not None and cfg.state_plan is not None
            (gates, keys, updates) = window_log[0]
            for idx in range(cfg.seq_tile_size):
                vmem_ldst.store_window_log(
                    log_out_slot_refs[0].at[idx, 0],
                    log_out_slot_refs[1].at[idx, 0],
                    gates[idx],
                    keys[idx],
                    updates[idx],
                    _log_conv_inputs(qkv_rows, metadata_ref, p_id, idx),
                    cfg,
                )

    else:
        chunked_fn = compute_kda.chunked_kda if cfg.is_kda else compute_gdn.chunked_gdn
        q_large, k_large, v_large, b_large, a_large = (
            vmem_ldst.load_activation_as_large(
                qkv_vreg=qkv_out_compact,
                qkv_vmem_ref=qkv_work_ref,
                b_vmem_ref=b_slot_ref,
                a_vmem_ref=a_slot_ref,
                cfgs=cfg,
            )
        )

        out, new_recurrent_state = chunked_fn(
            q_large=q_large,
            k_large=k_large,
            v_large=v_large,
            b_large=b_large,
            a_large=a_large,
            state_prev=prev_recurrent,
            a_log=a_log,
            dt_bias=dt_bias,
            cfg=cfg,
            real_sizes=real_sizes,
        )

    # Store output and recurrent to vmem.
    out_slot_ref[...] = out.astype(out_slot_ref.dtype)
    if cfg.state_plan is None:
        recurrent_out_slot_ref[...] = new_recurrent_state.astype(
            recurrent_out_slot_ref.dtype
        )
    else:
        for idx in range(cfg.seq_tile_size):
            for t in range(cfg.state_out_positions):
                args = (
                    recurrent_out_slot_ref.at[idx, t],
                    cfg.state_plan.recurrent,
                    new_recurrent_state[idx, t],
                )
                if carry_recurrent_scratch_ref is None:
                    vmem_ldst.store_state_region(*args)
                else:
                    pl.when(metadata_ref.p_id_is_last_tile[p_id, idx])(
                        functools.partial(vmem_ldst.store_state_region, *args)
                    )

    if carry_recurrent_scratch_ref is not None:
        carry_recurrent_scratch_ref[...] = new_recurrent_state[:, -1]


def _mxu_conv_inner_kernel(
    *,
    qkv_slot_ref: jax.Ref,  # [1, aligned_chunk + 16, dim] bf16
    b_slot_ref: jax.Ref,
    a_slot_ref: jax.Ref,
    conv_state_in_slot_ref: jax.Ref,
    recurrent_in_slot_ref: jax.Ref,
    out_slot_ref: jax.Ref,
    conv_state_out_slot_ref: jax.Ref,
    recurrent_out_slot_ref: jax.Ref,
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    carry_conv_scratch_ref: jax.Ref,
    carry_recurrent_scratch_ref: jax.Ref,
    cfg: config.GDNConfig,
    p_id: jax.Array,
) -> None:
    """PER_SEQ chunked tile over 2D bf16 rows whose conv taps come from one
    one-hot MXU product (VLLM_TPU_GDN_PREFILL_MXU_CONV).

    The rows the taps read are the conv state rows (carry or loaded state)
    and the tile's rows, which sit `r_base % 16` rows into their 16-row
    aligned DMA window. A [4 * chunk + 16, 16 + window] one-hot matrix picks,
    for tap k and output row t, input row t + k - prev_kernel_size of
    concat(conv state, chunk), and in its last block the conv state the tile
    leaves; times the bf16 rows it gives those rows exactly in f32. The
    arithmetic after that is the compact path's, op for op: the conv
    accumulates from zero in tap order, then the bias, then SiLU.

    Rows the tile does not own are zeroed before the product, so stale VMEM
    in the window cannot reach the selected rows through a 0 * inf term.
    """
    chunk, kprev, dim = cfg.chunk_size, cfg.prev_kernel_size, cfg.dim_size
    align = config.QKV_2D_ROW_ALIGN
    window_rows = qkv_slot_ref.shape[1]
    head_rows = align  # conv state rows, padded to one bf16 row tile
    ext_rows = head_rows + window_rows

    real_sizes, prev_conv, prev_recurrent = vmem_ldst.load_and_select_states(
        metadata_ref=metadata_ref,
        p_id=p_id,
        conv_state_in_slot_ref=conv_state_in_slot_ref,
        recurrent_in_slot_ref=recurrent_in_slot_ref,
        carry_conv_scratch_ref=carry_conv_scratch_ref,
        carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
        cfg=cfg,
    )
    rs = real_sizes[0]
    r_prefix = jax.lax.rem(metadata_ref.p_id_to_r_base[p_id, 0], align)

    # The conv state rows are bf16 values carried in f32, so the cast is exact.
    prev = jnp.concatenate(
        [prev_conv[0, k] for k in range(kprev)]
        + [jnp.zeros((head_rows - kprev, dim), jnp.float32)],
        axis=0,
    ).astype(jnp.bfloat16)
    row = jax.lax.broadcasted_iota(jnp.int32, (window_rows, 1), 0)
    owned = jnp.logical_and(row >= r_prefix, row < r_prefix + rs)
    window = jnp.where(owned, qkv_slot_ref[0], jnp.zeros((), jnp.bfloat16))
    ext = jnp.concatenate([prev, window], axis=0)

    # Source row in `ext` of input row m of concat(conv state, chunk) shifted
    # by -kprev: m < 0 is conv state row m + kprev, m >= 0 chunk row m.
    def src(m):
        return jnp.where(m >= 0, head_rows + r_prefix + m, m + kprev)

    sel_rows = kprev + 1  # tap blocks
    t = jax.lax.broadcasted_iota(jnp.int32, (sel_rows * chunk + align, 1), 0)
    tap = t // chunk
    m = jnp.where(
        tap < sel_rows,
        t - tap * chunk + tap - kprev,
        rs - kprev + (t - sel_rows * chunk),
    )
    target = src(m)
    col = jax.lax.broadcasted_iota(jnp.int32, (sel_rows * chunk + align, ext_rows), 1)
    onehot = jnp.where(col == target, 1.0, 0.0).astype(jnp.bfloat16)
    taps = jax.lax.dot_general(
        onehot,
        ext,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )

    conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
    conv_bias = None
    if weights_ref.conv.bias is not None:
        conv_bias = weights_ref.conv.bias[...].astype(jnp.float32)
    y = jnp.zeros((chunk, dim), jnp.float32)
    for k in range(cfg.kernel_size):
        y += taps[k * chunk : (k + 1) * chunk] * conv_weight[k]
    if conv_bias is not None:
        y += conv_bias.reshape(1, dim)

    # Conv state: the prev_kernel_size rows ending at the tile's last real
    # token, from the product's last block.
    state3 = taps[sel_rows * chunk : sel_rows * chunk + kprev].reshape(kprev, 1, dim)
    if cfg.state_plan is None:
        conv_state_out_slot_ref[0, 0] = state3
    else:
        pl.when(metadata_ref.p_id_is_last_tile[p_id, 0])(
            functools.partial(
                vmem_ldst.store_state_region,
                conv_state_out_slot_ref.at[0, 0],
                cfg.state_plan.conv,
                state3,
            )
        )
    carry_conv_scratch_ref[0] = state3

    act = jax.nn.silu(y)

    padding_size = cfg.aligned_num_v_heads - cfg.num_v_heads
    a_log = jnp.pad(weights_ref.gdn.a_log[...], ((0, padding_size)))
    dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], ((0, padding_size)))

    dk, dv = cfg.kq_head_dim, cfg.v_head_dim
    k_off = cfg.num_kq_heads * dk
    v_off = 2 * k_off

    def heads(offset, num, width):
        return jnp.stack(
            [act[:, offset + h * width : offset + (h + 1) * width] for h in range(num)],
            axis=0,
        )[None]

    q_large = heads(0, cfg.num_kq_heads, dk)
    k_large = heads(k_off, cfg.num_kq_heads, dk)
    v_large = heads(v_off, cfg.num_v_heads, dv)
    b_large = jnp.expand_dims(vmem_ldst.load_compact_to_large(b_slot_ref), axis=1)
    a_large = jnp.expand_dims(vmem_ldst.load_compact_to_large(a_slot_ref), axis=1)

    out, new_recurrent_state = compute_gdn.chunked_gdn(
        q_large=q_large,
        k_large=k_large,
        v_large=v_large,
        b_large=b_large,
        a_large=a_large,
        state_prev=prev_recurrent,
        a_log=a_log,
        dt_bias=dt_bias,
        cfg=cfg,
        real_sizes=real_sizes,
    )

    out_slot_ref[...] = out.astype(out_slot_ref.dtype)
    if cfg.state_plan is None:
        recurrent_out_slot_ref[...] = new_recurrent_state.astype(
            recurrent_out_slot_ref.dtype
        )
    else:
        pl.when(metadata_ref.p_id_is_last_tile[p_id, 0])(
            functools.partial(
                vmem_ldst.store_state_region,
                recurrent_out_slot_ref.at[0, 0],
                cfg.state_plan.recurrent,
                new_recurrent_state[0, 0],
            )
        )
    carry_recurrent_scratch_ref[...] = new_recurrent_state[:, -1]


def outer_kernel(
    # Inputs.
    metadata_ref: memory_ref.MetadataRef,
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    a_ref: jax.Array | None,
    conv_state_ref: jax.Array,
    recurrent_state_ref: jax.Array,
    _: jax.Array,
    weights_ref: memory_ref.WeightRefs,
    zero_from_ref: jax.Array | None,
    # Outputs.
    out_ref: jax.Array,
    conv_state_out_ref: jax.Array,
    recurrent_state_out_ref: jax.Array,
    # Scratches.
    carry_conv_scratch_ref: jax.Array | None = None,
    carry_recurrent_scratch_ref: jax.Array | None = None,
    raw_scratch_ref: dict[str, jax.Array] | None = None,
    zero_out_scratch_ref: tuple[jax.Array, jax.Array] | None = None,
    window_scratch_refs: tuple[jax.Array, ...] | None = None,
    act_scratch_ref: jax.Array | None = None,
    zero_scratch_ref: jax.Array | None = None,
    zero_sem_ref: jax.Array | None = None,
    g1_scratch_refs: dict[str, jax.Array] | None = None,
    *,
    cfg: config.GDNConfig,
    skip_empty_per_seq: bool = False,
):
    """Setup memory allocations and emit pipeline for running inner_kernel."""

    if cfg.state_plan is not None:
        # Both state regions stream from/to the single external source ref,
        # which rides the conv-state input/output slots.
        recurrent_state_ref = conv_state_ref
        recurrent_state_out_ref = conv_state_out_ref

    (
        qkv_alloc,
        b_alloc,
        a_alloc,
        conv_in_alloc,
        recurrent_in_alloc,
        out_alloc,
        conv_out_alloc,
        recurrent_out_alloc,
    ) = memory_ref.create_allocs(
        metadata_ref=metadata_ref,
        qkv_ref=qkv_ref,
        b_ref=b_ref,
        a_ref=a_ref,
        out_ref=out_ref,
        conv_state_ref=conv_state_ref,
        recurrent_state_ref=recurrent_state_ref,
        cfg=cfg,
    )

    num_tiles = metadata_ref.num_tiles[...]

    # LOG mode: the draft log regions of checkpoint block 0 stream in (every
    # kernel mode) and out (BATCHED) through the same source ref.
    log_in_allocs: tuple[pltpu.BufferedRef, ...] = ()
    log_out_allocs: tuple[pltpu.BufferedRef, ...] = ()
    body = functools.partial(inner_kernel, cfg=cfg)
    if cfg.is_window_log:
        log_in_allocs, log_out_allocs = memory_ref.create_log_allocs(
            metadata_ref,
            conv_state_ref,
            cfg,
            with_outputs=cfg.writes_window_log,
        )
        num_log_in, num_log_out = len(log_in_allocs), len(log_out_allocs)

        def body(qkv, b, a, conv_in, recurrent_in, *refs):
            log_in = refs[:num_log_in]
            out, conv_out, recurrent_out = refs[num_log_in : num_log_in + 3]
            log_out = refs[num_log_in + 3 : num_log_in + 3 + num_log_out]
            scratch_refs = refs[num_log_in + 3 + num_log_out :]
            inner_kernel(
                qkv,
                b,
                a,
                conv_in,
                recurrent_in,
                out,
                conv_out,
                recurrent_out,
                *scratch_refs,
                cfg=cfg,
                log_in_slot_refs=tuple(log_in),
                log_out_slot_refs=tuple(log_out) if log_out else None,
            )

    pipeline_func = pltpu.emit_pipeline(
        body=body,
        grid=(num_tiles,),
        in_specs=(
            qkv_alloc.spec,
            b_alloc.spec,
            a_alloc.spec,
            conv_in_alloc.spec,
            recurrent_in_alloc.spec,
            *(alloc.spec for alloc in log_in_allocs),
        ),
        out_specs=(
            out_alloc.spec,
            conv_out_alloc.spec,
            recurrent_out_alloc.spec,
            *(alloc.spec for alloc in log_out_allocs),
        ),
    )

    scratches = (
        metadata_ref,
        weights_ref,
        carry_conv_scratch_ref,
        carry_recurrent_scratch_ref,
        raw_scratch_ref,
        window_scratch_refs,
        act_scratch_ref,
        g1_scratch_refs,
    )

    @pl.with_scoped(
        allocations=(
            qkv_alloc,
            b_alloc,
            a_alloc,
            conv_in_alloc,
            recurrent_in_alloc,
            *log_in_allocs,
            out_alloc,
            conv_out_alloc,
            recurrent_out_alloc,
            *log_out_allocs,
        ),
    )
    def _run(allocations):
        pipeline_func(
            qkv_ref,
            b_ref,
            b_ref if cfg.ba_packed else a_ref,
            conv_state_ref,
            recurrent_state_ref,
            *(conv_state_ref for _ in log_in_allocs),
            out_ref,
            conv_state_out_ref,
            recurrent_state_out_ref,
            *(conv_state_out_ref for _ in log_out_allocs),
            scratches=scratches,
            allocations=allocations,
        )

    if cfg.kernel_zero_out:
        # Zero the output rows [first, batch_size) that no kernel of this call
        # writes (bucket padding, plus the PER_SEQ rows when PER_SEQ will not
        # run), in ZERO_OUT_ROWS-row DMAs overlapped with the pipeline. They are
        # disjoint from the rows the pipeline writes.
        zero_ref, zero_sem = cast(tuple[jax.Array, jax.Array], zero_out_scratch_ref)
        zero_ref[...] = jnp.zeros(zero_ref.shape, zero_ref.dtype)
        zero_rows = cfg.ZERO_OUT_ROWS
        first = metadata_ref.zero_out_query_start_loc[
            metadata_ref.zero_out_distribution[cfg.zero_out_from]
        ]
        num_copies = (cfg.batch_size - first + zero_rows - 1) // zero_rows

        def zero_copy(i):
            row = first + i * zero_rows
            size = jnp.minimum(zero_rows, cfg.batch_size - row)
            return pltpu.make_async_copy(
                zero_ref.at[pl.ds(0, size)], out_ref.at[pl.ds(row, size)], zero_sem
            )

        @pl.loop(0, num_copies)
        def _(i):
            zero_copy(i).start()

        _run()

        @pl.loop(0, num_copies)
        def _(i):
            zero_copy(i).wait()

        return

    if not cfg.zero_fill_rows:
        if skip_empty_per_seq and cfg.mode == config.GDNMode.PER_SEQ:
            pl.when(num_tiles > 0)(_run)
        else:
            _run()
        return

    # Rows [zero_from, batch_size) belong to no sequence of this call (the
    # PER_SEQ kernel, run next on the same buffer, writes its own rows over
    # them); they get the zeros a zero-filled output buffer would hold. The
    # pipeline's copy-outs only touch rows below zero_from.
    assert zero_from_ref is not None and zero_scratch_ref is not None
    chunk = zero_scratch_ref.shape[0]
    zero_from = zero_from_ref[0]
    num_rows = jnp.maximum(cfg.batch_size - zero_from, 0)
    zero_scratch_ref[...] = jnp.zeros(zero_scratch_ref.shape, zero_scratch_ref.dtype)

    def lean_zero_copy(k):
        rows = jnp.minimum(chunk, num_rows - k * chunk)
        return pltpu.make_async_copy(
            zero_scratch_ref.at[pl.ds(0, rows)],
            out_ref.at[pl.ds(zero_from + k * chunk, rows)],
            zero_sem_ref,
        )

    num_copies = pl.cdiv(num_rows, chunk)
    jax.lax.fori_loop(0, num_copies, lambda k, c: (lean_zero_copy(k).start(), c)[1], 0)
    _run()
    jax.lax.fori_loop(0, num_copies, lambda k, c: (lean_zero_copy(k).wait(), c)[1], 0)


# VLLM_TPU_GDN_V3_SINGLE_LAUNCH covers decode / verify programs only. In a
# prefill program (thousands of rows) the single-launch kernel next to a
# SparseCore-offloaded all-gather halts the step (c32, offload on: TC halt in
# the following adaptive_fused_moe, SC3 tile halt), while the two-call path
# runs clean. Decode steps never carry an all-gather above the 8 MiB offload
# threshold, and they are where the single launch saves its ~0.24 ms.
_SINGLE_LAUNCH_MAX_ROWS = 256


def _both_segments_kernel(
    metadata_refs: tuple[memory_ref.MetadataRef, memory_ref.MetadataRef],
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    a_ref: jax.Array | None,
    source_ref: jax.Array,
    in_act_ref: jax.Array | None,
    weights_ref: memory_ref.WeightRefs,
    zero_from_ref: jax.Array | None,
    out_ref: jax.Array,
    source_out_ref: jax.Array,
    *,
    cfgs: tuple[config.GDNConfig, config.GDNConfig],
    skip_empty_per_seq: bool = False,
):
    """outer_kernel of the pooled BATCHED segment, then of the PER_SEQ one,
    on the same activations, output and state source
    (VLLM_TPU_GDN_V3_SINGLE_LAUNCH / VLLM_TPU_GDN_SKIP_EMPTY_PER_SEQ)."""
    for metadata_ref, cfg in zip(metadata_refs, cfgs, strict=True):

        def segment(metadata_ref=metadata_ref, cfg=cfg, **scratch_refs):
            outer_kernel(
                metadata_ref,
                qkv_ref,
                b_ref,
                a_ref,
                source_ref,
                None,
                in_act_ref,
                weights_ref,
                zero_from_ref if cfg.zero_fill_rows else None,
                out_ref,
                source_out_ref,
                None,
                **scratch_refs,
                cfg=cfg,
            )

        if skip_empty_per_seq and cfg.mode == config.GDNMode.PER_SEQ:
            pl.when(metadata_ref.num_tiles[...] > 0)(
                functools.partial(
                    pl.run_scoped, segment, **cfg.get_scratch_shape_dict()
                )
            )
        else:
            pl.run_scoped(segment, **cfg.get_scratch_shape_dict())


# Pieces of `fused_conv1d_gdn(lean_glue=...)`; True takes all of them.
LEAN_GLUE_PIECES = ("no_ckpt", "zero_fill", "ba_packed")

# VLLM_TPU_DECODE_ROWS_GLUE: unset, "" or "0" off (default); "1" on; anything
# else raises. Not registered in envs.py: tpu_compiler keys it only when it is
# on, so the default leaves every compile key unchanged. The QSA half of the
# same glue (selected-token tail fill as selects) is
# VLLM_TPU_QSA_SELECTED_SELECTS (kernels/qsa_glue_keys.py).
ROWS_GLUE_ENV = "VLLM_TPU_DECODE_ROWS_GLUE"
# Padded row counts traced with the one-concatenate gate operand (log once each).
_GATE_GLUE_TRACED: set[int] = set()


def rows_glue() -> bool:
    return envs.env_strict_bool(ROWS_GLUE_ENV)()


def pack_gate_inputs(
    b: jax.Array,
    a: jax.Array,
    batch_padding_size: int,
    num_v_padding_size: int,
    padded_batch_size: int,
) -> jax.Array:
    """Builds GDN's packed gate operand ``[padded_batch_size, 1, 2 * width]``.

    Each row holds b's lanes then a's, both padded to the lane multiple, and
    rows are padded to ``padded_batch_size``. With VLLM_TPU_DECODE_ROWS_GLUE
    the same rows come from one concatenate of the padded halves; the stack
    form lays out [rows, 2, lanes] and needs a relayout copy per GDN layer at
    large decode steps.
    """
    if rows_glue():
        if padded_batch_size not in _GATE_GLUE_TRACED:
            _GATE_GLUE_TRACED.add(padded_batch_size)
            logger.info(
                "q38 DEC-STEP-3 ROWS_GLUE traced: gdn gate rows %d", padded_batch_size
            )
        pads = ((0, batch_padding_size), (0, num_v_padding_size))
        packed = jnp.concatenate([jnp.pad(b, pads), jnp.pad(a, pads)], axis=1)
        return packed.reshape(padded_batch_size, 1, -1)
    return jnp.pad(
        jnp.stack([b, a], axis=1),
        ((0, batch_padding_size), (0, 0), (0, num_v_padding_size)),
    ).reshape(padded_batch_size, 1, -1)


def bf16_qkv_2d_eligible(
    *,
    enabled: bool,
    shape: tuple[int, ...],
    dtype: jnp.dtype,
    decode_capacity: int,
    mixed_tile_size: int,
    num_lanes: int,
    is_kda: bool = False,
    batched_only: bool = False,
) -> bool:
    """Whether a raw qkv streams into the PER_SEQ kernel as 2D bf16 rows.

    The layout constraints follow the Qwen3.5 branch's bf16_qkv_mode=2: a bf16
    [tokens, dim] input with dim a multiple of 2 * num_lanes, at least one
    16-row tile of tokens and a multiple-of-8 chunk. On top of that, tokens
    must exceed `decode_capacity` (num_seqs * verify window): the BATCHED
    call keeps its f32 rows, cast from that leading slice only, so a bucket
    no larger than it would still cast every row and gains nothing. KDA and
    batched_only calls (no PER_SEQ kernel) keep the f32 path.

    Args:
        enabled: The caller's opt-in (VLLM_TPU_GDN_PREFILL_BF16_QKV_2D).
        shape: Shape of the raw qkv.
        dtype: Dtype of the raw qkv.
        decode_capacity: Most rows the BATCHED segment can address.
        mixed_tile_size: PER_SEQ chunk, already capped at the token count.
        num_lanes: TPU lanes per vreg.
        is_kda: Whether the call runs the KDA gate.
        batched_only: Whether the call skips the PER_SEQ kernel.
    """
    if not enabled or len(shape) != 2 or jnp.dtype(dtype) != jnp.bfloat16:
        return False
    tokens, dim = shape
    return (
        not is_kda
        and not batched_only
        and tokens > decode_capacity
        and tokens >= config.QKV_2D_ROW_ALIGN
        and dim % (2 * num_lanes) == 0
        and mixed_tile_size % 8 == 0
    )


def kernel_metadata(
    cfg: config.GDNConfig,
    *,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    read_offsets: jax.Array,
    distribution: jax.Array,
    ckpt_indices: jax.Array | None,
    per_seq_inputs: tuple[jax.Array, ...] | None = None,
    prefill_ckpt: tuple[jax.Array, jax.Array] | None = None,
    tile_sized: bool = False,
    state_rows: jax.Array | None = None,
    slot_rows: metadata.GdnSlotRows | None = None,
) -> memory_ref.MetadataRef:
    """The scalar-prefetch metadata of one `fused_conv1d_gdn` kernel call.

    `tile_sized`: PER_SEQ per-tile arrays sized by tiles, not tokens
    (`metadata.per_seq_tile_slots`). `state_rows`: see
    `metadata.compute_per_seq_metadata` (PER_SEQ only)."""
    if cfg.mode != config.GDNMode.PER_SEQ:
        return metadata.compute_batched_seq_metadata(
            cfg=cfg,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            read_offsets=read_offsets,
            end_seq=distribution[0],
            ckpt_indices=ckpt_indices,
            slot_rows=slot_rows,
        )
    if per_seq_inputs is not None:
        ps_qsl, ps_seq_lens, ps_state, ps_read, ps_ckpt = per_seq_inputs
        return metadata.compute_per_seq_metadata(
            cfg=cfg,
            seq_lens=ps_seq_lens,
            query_start_loc=ps_qsl,
            state_indices=ps_state,
            read_offsets=ps_read,
            start_seq=distribution[0],
            end_seq=distribution[-1],
            ckpt_indices=ps_ckpt,
            prerolled=True,
            prefill_ckpt=prefill_ckpt,
            tile_sized=tile_sized,
            state_rows=state_rows,
            slot_rows=slot_rows,
        )
    return metadata.compute_per_seq_metadata(
        cfg=cfg,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        read_offsets=read_offsets,
        start_seq=distribution[0],
        end_seq=distribution[-1],
        ckpt_indices=ckpt_indices,
        prefill_ckpt=prefill_ckpt,
        tile_sized=tile_sized,
        state_rows=state_rows,
        slot_rows=slot_rows,
    )


def pack_kernel_metadata(metas: tuple[memory_ref.MetadataRef, ...]) -> jax.Array:
    """Every leaf of `metas`, flattened in order, as one int32 vector.

    All MetadataRef leaves are int32 or bool scalars / arrays, so the round
    trip through `unpack_kernel_metadata` is exact.
    """
    leaves = jax.tree.leaves(metas)
    for leaf in leaves:
        dtype = jnp.result_type(leaf)
        if not (jnp.issubdtype(dtype, jnp.integer) or dtype == jnp.bool_):
            raise TypeError(f"GDN kernel metadata leaf of dtype {dtype}")
    return jnp.concatenate([jnp.ravel(x).astype(jnp.int32) for x in leaves])


def packed_kernel_metadata_size(
    max_tokens: int, max_seqs: int, num_spec_tokens: int
) -> int:
    """Static upper bound on `pack_kernel_metadata`'s length for calls of at
    most `max_tokens` rows and `max_seqs` sequence slots.

    Depends on no traced shape, so the op returning it keeps a static output
    shape under a dynamic token dim. Per segment: `num_tiles`, up to six
    per-tile arrays (at most one entry per token, or per slot), the
    per-sequence arrays incl. the checkpoint ids, and the zero-fill
    `query_start_loc` / `distribution`.
    """
    per_tile = max(max_tokens, max_seqs + 15) + 2
    per_seq = max_seqs * (num_spec_tokens + 4) + (max_seqs + 1) + 3
    return 2 * (1 + 6 * per_tile + per_seq)


def unpack_kernel_metadata(
    packed: jax.Array, abstract: tuple[memory_ref.MetadataRef, ...]
) -> tuple[memory_ref.MetadataRef, ...]:
    """Inverse of `pack_kernel_metadata` for metadata shaped like `abstract`
    (`jax.eval_shape` of the same builders)."""
    leaves, treedef = jax.tree.flatten(abstract)
    sizes = [math.prod(leaf.shape) for leaf in leaves]
    # A static-size vector (packed_size) carries zero padding past the end.
    if packed.ndim != 1 or packed.shape[0] < sum(sizes):
        raise ValueError(f"packed GDN kernel metadata {packed.shape} < ({sum(sizes)},)")
    out, offset = [], 0
    for leaf, size in zip(leaves, sizes, strict=True):
        part = packed[offset : offset + size].reshape(leaf.shape)
        out.append(part.astype(leaf.dtype))
        offset += size
    return jax.tree.unflatten(treedef, out)


@jax.jit(
    donate_argnames=("conv_state", "recurrent_state", "state_source"),
    static_argnames=(
        "n_kq",
        "n_v",
        "d_k",
        "d_v",
        "kernel_size",
        "num_spec_tokens",
        "conv_weight_kmajor",
        "decode_tile_size",
        "mixed_tile_size",
        "batched_only",
        "prefill_only",
        "zero_initialize_out",
        "compute_precision",
        "state_plan",
        "attention_mode",
        "gate_lower_bound",
        "prefill_ckpt_alignment",
        "metadata_only",
        "packed_size",
        "bf16_qkv_2d",
        "factored_window",
        "g1_body",
        "window_tile_mode",
        "lean_glue",
    ),
)
def fused_conv1d_gdn(
    qkv: jax.Array
    | Conv1DInput
    | QKVColumns,  # [batch_size, n_kq * d_k * 2 + n_v * d_v = dim_size]
    b: jax.Array,  # [batch_size, n_v] (or [batch_size, 2 * n_v] when a is None)
    a: jax.Array | None,  # [batch_size, n_v]; [batch_size, n_v * d_k] for KDA
    conv_state: jax.Array | None,  # [num_seqs + 1, kernel_size - 1, dim_size]
    recurrent_state: jax.Array | None,  # [num_seqs + 1, nv, dk, dv]
    conv_weight: jax.Array,  # [kernel_size - 1, dim_size]
    conv_bias: jax.Array | None,  # [dim_size]
    a_log: jax.Array,  # [n_v]
    dt_bias: jax.Array,  # [n_v] for GDN, [n_v, d_k] for KDA
    query_start_loc: jax.Array,  # [num_seqs + 1]
    state_indices: jax.Array,  # [num_seqs]
    distribution: jax.Array,  # [3]
    seq_lens: jax.Array,  # [num_seqs]
    read_offsets: jax.Array | None = None,  # [num_seqs]
    ckpt_indices: jax.Array | None = None,  # [num_seqs, num_spec_tokens + 1]
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    gate_lower_bound: float | None = None,
    state_source: jax.Array | None = None,
    state_plan: config.StateSourcePlan | None = None,
    num_spec_tokens: int = 0,
    conv_weight_kmajor: bool = False,
    batched_only: bool = False,
    prefill_only: bool = False,
    zero_initialize_out: bool = True,
    compute_precision: jnp.dtype = jnp.float32.dtype,
    # TODO(kyuyeunk): Calculate tile size based on input dimensions.
    decode_tile_size: int = 4,
    mixed_tile_size: int = 64,
    per_seq_inputs: tuple[jax.Array, ...] | None = None,
    prefill_ckpt: tuple[jax.Array, ...] | None = None,
    prefill_ckpt_alignment: int = 0,
    packed_metadata: jax.Array | None = None,
    metadata_only: bool = False,
    packed_size: int = 0,
    bf16_qkv_2d: bool | None = None,
    factored_window: bool = False,
    g1_body: bool | None = None,
    window_tile_mode: bool | None = None,
    lean_glue: bool | tuple[str, ...] | None = None,
    pack_kb3_dma: bool | None = None,
    slot_rows: metadata.GdnSlotRows | None = None,
) -> (
    tuple[tuple[jax.Array, jax.Array], jax.Array]
    | tuple[jax.Array, jax.Array]
    | jax.Array
):
    """Perform conv1d and gdn in a single fused kernel.

    Args:
        qkv: Mixed query, key, value input tensor of shape [batch_size, dim_size],
            where `dim_size = n_kq * d_k * 2 + n_v * d_v`, or a prepared
            Conv1DInput with FP32 values and the original output dtype.
        b: b tensor (for beta) of shape [batch_size, n_v].
        a: a tensor (for g) of shape [batch_size, n_v].
        conv_state: Convolution state cache tensor of shape [num_seqs + 1,
            kernel_size - 1, dim_size] containing the last (kernel_size - 1) tokens
            from the last sequence invocation. The first slot is a null block used for
            padded or invalid tokens. It may contain garbage data if it is a first
            invocation of a sequence. None when `state_source` carries the states.
        recurrent_state: Recurrent state cache tensor of shape [num_seqs + 1, n_v,
            d_k, d_v]. The first slot is a null block used for padded or invalid
            tokens. It may contain garbage data if it is a first invocation of a
            sequence. None when `state_source` carries the states.
        conv_weight: Convolution weight tensor of shape [kernel_size - 1, dim_size].
        conv_bias: Optional convolution bias tensor of shape [dim_size].
        a_log: a_log tensor of shape [n_v].
        dt_bias: dt_bias tensor of shape [n_v]; [n_v, d_k] under KDA, whose
            gate is per-channel. Kept 2D rather than flattened because the
            KDA path reshapes it to broadcast over (head, channel), and
            Mosaic rejects that shape cast from a flat vector
            ("infer-vector-layout: unsupported shape cast").
        query_start_loc: Start locations of sequences of shape [num_seqs + 1].
        state_indices: Indices mapping sequences to state cache slots of shape
            [num_seqs]. With speculative decoding these are the *base* slots
            of per-request groups of `num_spec_tokens + 1` consecutive slots.
        distribution: Tensor of shape [3] int32 — [decode_end, prefill_end,
            mixed_end]. With `num_spec_tokens > 0`, the first segment holds
            speculative verify windows of up to `num_spec_tokens + 1` tokens
            rather than 1-token decodes.
        seq_lens: Sequence lengths for each sequence of shape [num_seqs].
        read_offsets: Optional [num_seqs] int32 — per-sequence state read
            offset (num_accepted - 1 from the last verify step). Windowed
            sequences read their initial state from
            `state_indices[s] + read_offsets[s]` and write one checkpoint
            per window position to `state_indices[s] + t`. Required when
            `num_spec_tokens > 0`.
        n_kq: Number of key/query heads.
        n_v: Number of value heads.
        d_k: Key/query dimension.
        d_v: Value dimension.
        kernel_size: Convolution kernel size.
        attention_mode: `GDN` for the per-head scalar gate, `KDA` for the
            per-channel one. Selects which compute path runs.
        gate_lower_bound: KDA only, and must be negative. `None` gives the
            unbounded gate `-exp(A_log) * softplus(g + dt_bias)`
            (Kimi-Linear-48B); a float gives the bounded
            `gate_lower_bound * sigmoid(exp(A_log) * (g + dt_bias))` (every K3
            variant, at -5.0). Different functions of the same weights, so a
            mismatch with the model's KDA config silently changes the decay.
        state_source: Optional indexed external state source (e.g. the unified
            KV pool) replacing the dense state tensors: both state regions are
            streamed between it and the kernel pipeline per `state_plan`, with
            `state_indices` addressing source block windows. Donated and
            returned in place of the dense states.
        state_plan: Static copy-plan describing the source's state regions.
            Must be set iff `state_source` is set.
        num_spec_tokens: Number of speculative draft tokens (0 gives the
            plain 1-token-per-sequence decode path).
        batched_only: Run only the leading decode/verify segment.
        prefill_only: Run only PER_SEQ, leaving decode/verify checkpoints
            untouched. Mutually exclusive with batched_only.
        zero_initialize_out: Whether to zero-initialize the output buffer before
            executing non-batched sequences.
        compute_precision: Computation precision dtype.
        decode_tile_size: Tile size along sequence dimension for decode sequences.
        per_seq_inputs: Optional `metadata.roll_per_seq_inputs(query_start_loc,
            seq_lens, state_indices, read_offsets, distribution[0],
            ckpt_indices)` (read offsets and checkpoint ids as int32), rolled
            once per step by the caller instead of once per layer here.
            Ignored when TPU_ENABLE_GDN_DYNAMIC_TILING is set.
        mixed_tile_size: Tile size along token/chunk dimension for prefill/mixed
            sequences. Ignored when TPU_ENABLE_GDN_DYNAMIC_TILING is set.
        prefill_ckpt: Optional `(offsets, blocks)`, int32 [num_seqs] each:
            internal prefill checkpoints (VLLM_TPU_MAMBA_TAIL_FOLD). A PER_SEQ
            sequence also writes its state after its first `offsets[s]` query
            tokens to checkpoint block `blocks[s]`; 0 means none. See
            `metadata.compute_per_seq_metadata`. A third array, int32
            [num_seqs], is `state_rows` (micro-batched sequence-parallel
            halves, VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN): each PER_SEQ sequence
            writes its final state after its first `state_rows[s]` query
            tokens, if fewer than its query tokens. Offsets are then kept
            for every bucket size: a half is shorter than the whole step it
            belongs to.
        prefill_ckpt_alignment: Every nonzero checkpoint offset is a multiple
            of this; the PER_SEQ tile must divide it.
        packed_metadata: Optional int32 vector from a `metadata_only` call
            with the same shapes and step inputs (VLLM_TPU_GDN_STEP_KERNEL_METADATA):
            both segments' kernel metadata, built once per step and shared by
            every layer, replacing the per-call metadata computation. Pooled
            calls running both segments only.
        metadata_only: Return the call's packed kernel metadata (see
            `pack_kernel_metadata`) instead of running the kernel.
        packed_size: With `metadata_only`, zero-pad the packed vector to this
            static length (`packed_kernel_metadata_size`), so its shape does
            not depend on the token count of the call; 0 keeps it exact.

    Returns:
        (new_conv_state, new_recurrent_state): Updated convolution state cache and
            recurrent state cache tensors. With a state source: the updated
            source (aliased in place) instead of the state pair.
        out: Fused output tensor.
    """
    step_metadata = packed_metadata is not None or metadata_only
    if step_metadata and (prefill_ckpt is not None or per_seq_inputs is not None):
        raise ValueError(
            "packed GDN kernel metadata excludes prefill_ckpt and per_seq_inputs"
        )
    state_rows = None
    if prefill_ckpt is not None and len(prefill_ckpt) == 3:
        state_rows = prefill_ckpt[2]
        prefill_ckpt = (prefill_ckpt[0], prefill_ckpt[1])
    # QKVColumns: the conv input is the first `cols` columns of a wider bf16
    # projection. The raw 2D kernel DMAs those columns in place; every other
    # path slices them out below.
    qkv_cols: int | None = None
    if isinstance(qkv, QKVColumns):
        qkv_cols = qkv.cols
        qkv = qkv.values
        if qkv.ndim != 2 or not 0 < qkv_cols <= qkv.shape[1]:
            raise ValueError("QKVColumns requires [tokens, width >= cols]")
    # Conv1D consumes FP32 while outputs retain the projection activation dtype.
    prepared_qkv = isinstance(qkv, Conv1DInput)
    if isinstance(qkv, Conv1DInput):
        act_out_dtype = qkv.output_dtype
        qkv = qkv.values
        if qkv.ndim != 3 or qkv.shape[1] != 1 or qkv.dtype != jnp.float32:
            raise ValueError("Conv1DInput requires FP32 [tokens, 1, features]")
    else:
        act_out_dtype = qkv.dtype
    pooled = state_plan is not None
    # CheckpointMode.LOG runs exactly when the plan carries the draft log.
    window_log = pooled and state_plan.log is not None
    if lean_glue is None:
        lean_glue = bool(envs.VLLM_TPU_GDN_LEAN_GLUE or envs.VLLM_TPU_GDN_LEAN_GLUE3)
    pieces = (
        frozenset(LEAN_GLUE_PIECES if lean_glue is True else ())
        if isinstance(lean_glue, bool)
        else frozenset(lean_glue)
    )
    if pieces - set(LEAN_GLUE_PIECES):
        raise ValueError(
            f"unknown lean_glue pieces {sorted(pieces - set(LEAN_GLUE_PIECES))}"
        )
    if "no_ckpt" in pieces and window_log:
        # LOG mode reads and writes checkpoint 0 only (CheckpointMode.LOG,
        # state_out_positions == 1), and without the index array the kernels
        # take checkpoint 0 from state_indices.
        ckpt_indices = None

    if pooled:
        assert conv_state is None and recurrent_state is None
        assert state_source is not None
        # Checkpoints are individually addressable source blocks; without
        # the index array they would all alias onto the slot's own block.
        assert num_spec_tokens == 0 or ckpt_indices is not None or window_log, (
            "num_spec_tokens > 0 requires ckpt_indices"
        )
    else:
        assert state_source is None
        assert conv_state is not None and recurrent_state is not None
        conv_out_dtype = conv_state.dtype
        recurrent_out_dtype = recurrent_state.dtype
        conv_state = conv_state.astype(jnp.float32)

    if factored_window and not window_log:
        raise ValueError("factored_window needs the draft log (state_plan.log)")
    if window_log:
        assert state_source is not None and state_plan is not None
        if attention_mode != config.AttentionMode.GDN:
            raise NotImplementedError("the draft log is GDN only")
        config.validate_log_plan(
            state_plan,
            log_positions=num_spec_tokens,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            kq_head_dim=d_k,
            v_head_dim=d_v,
            dim_size=qkv_cols or qkv.shape[-1],
            block_rows=state_source.shape[1],
            raw_lanes=state_source.shape[-1],
            raw_row_bytes=math.prod(state_source.shape[2:])
            * jnp.dtype(state_source.dtype).itemsize,
        )

    # 2D bf16 rows skip the HBM f32 cast; see `bf16_qkv_2d_eligible`.
    if bf16_qkv_2d is None:
        bf16_qkv_2d = envs.VLLM_TPU_GDN_PREFILL_BF16_QKV_2D
    if g1_body is None:
        g1_body = bool(
            envs.VLLM_TPU_GDN_G1_BODY or envs.VLLM_TPU_GDN_LOG_TILE8_G1
        )
    if pack_kb3_dma is None:
        pack_kb3_dma = envs.VLLM_TPU_GDN_PACK_KB3_DMA
    if window_tile_mode is None:
        window_tile_mode = bool(
            envs.VLLM_TPU_GDN_WINDOW_TILE or envs.VLLM_TPU_GDN_V3_WINDOW_VERIFY
        )

    # Step 1: Validate inputs.
    is_kda = attention_mode == config.AttentionMode.KDA
    if gate_lower_bound is not None:
        if not is_kda:
            raise ValueError(
                "gate_lower_bound only applies to KDA; got "
                f"attention_mode={attention_mode}."
            )
        # The chunked solve needs every causal exponent g_r - g_t to stay
        # non-positive, which `gate_lower_bound * sigmoid(.)` only satisfies
        # for a negative bound.
        if gate_lower_bound >= 0:
            raise ValueError(
                "gate_lower_bound must be negative (it bounds a log-decay); "
                f"got {gate_lower_bound}. A non-negative bound makes the gate "
                "increase along the chunk, which this kernel does not "
                "support."
            )

    num_seqs = state_indices.size
    batch_size, dim = qkv.shape[0], (qkv_cols or qkv.shape[-1])
    if conv_weight_kmajor:
        # Already float32 in the kernel's [kernel_size, 1, dim] order.
        assert conv_weight.shape == (kernel_size, 1, dim)
        assert conv_weight.dtype == jnp.float32
    else:
        assert conv_weight.shape == (dim, 1, kernel_size)
    if conv_bias is not None:
        assert conv_bias.shape == (dim,)
    assert query_start_loc.shape == (num_seqs + 1,)
    assert state_indices.shape == (num_seqs,)
    assert distribution.shape == (3,)
    if num_spec_tokens > 0:
        assert read_offsets is not None or slot_rows is not None, (
            "read_offsets is required when num_spec_tokens > 0"
        )
    if read_offsets is None:
        read_offsets = jnp.zeros((num_seqs,), dtype=jnp.int32)
    if slot_rows is not None and (
        slot_rows.state_indices.shape != slot_rows.read_offsets.shape
        or slot_rows.state_indices.shape[-1] != num_seqs
        or slot_rows.row.shape != (1,)
    ):
        raise ValueError(
            f"slot_rows: stacks {slot_rows.state_indices.shape} / "
            f"{slot_rows.read_offsets.shape}, row {slot_rows.row.shape}, "
            f"for {num_seqs} sequences"
        )
    assert read_offsets.shape == (num_seqs,)
    read_offsets = read_offsets.astype(jnp.int32)
    if ckpt_indices is not None:
        # One source block per checkpoint (vLLM's ssm_state_indices scheme):
        # checkpoint t of sequence s lives at block ckpt_indices[s, t], so
        # the pool block only ever has to hold a single state.
        assert ckpt_indices.shape == (num_seqs, num_spec_tokens + 1), (
            ckpt_indices.shape,
            num_seqs,
            num_spec_tokens,
        )
        ckpt_indices = ckpt_indices.astype(jnp.int32)

    num_lanes = pltpu.get_tpu_info().num_lanes
    decode_capacity = num_seqs * (num_spec_tokens + 1)
    qkv_2d_shape = qkv.shape if qkv_cols is None else (qkv.shape[0], qkv_cols)
    qkv_2d = not prepared_qkv and bf16_qkv_2d_eligible(
        enabled=bool(bf16_qkv_2d),
        shape=qkv_2d_shape,
        dtype=qkv.dtype,
        decode_capacity=decode_capacity,
        mixed_tile_size=min(mixed_tile_size, qkv.shape[0]),
        num_lanes=num_lanes,
        is_kda=is_kda,
        batched_only=batched_only,
    )

    # Raw inputs: the kernel DMAs tile-aligned row blocks of the unpadded 2D
    # projection outputs and casts in VMEM (see RowBlockInBufferedRef), so
    # the token count must be a whole number of HBM row tiles.
    def raw_row_align(x: jax.Array) -> int:
        itemsize = jnp.dtype(x.dtype).itemsize
        return 8 * (4 // itemsize) if itemsize in (2, 4) else 0

    def raw_eligible(x: jax.Array) -> bool:
        align = raw_row_align(x)
        return x.ndim == 2 and align > 0 and x.shape[0] % align == 0

    use_raw_qkv = (
        envs.TPU_GDN_RAW_QKV
        and not qkv_2d
        and not prepared_qkv
        and raw_eligible(qkv)
        and (qkv_cols is None or qkv_cols % num_lanes == 0)
    )
    if qkv_cols is not None and not (qkv_2d or use_raw_qkv):
        qkv = qkv[:, :qkv_cols]
        qkv_cols = None
    ba_pre_packed = a is None
    if ba_pre_packed:
        if is_kda or b.ndim != 2 or b.shape[1] != 2 * n_v:
            raise ValueError(
                "packed ba (a=None) requires 2D GDN b of shape [batch_size, 2 * n_v]"
            )
        if envs.TPU_GDN_RAW_BA or "ba_packed" not in pieces:
            b, a = b[:, :n_v], b[:, n_v:]
            ba_pre_packed = False
    use_raw_ba = (
        not ba_pre_packed
        and envs.TPU_GDN_RAW_BA
        and not is_kda
        and raw_eligible(b)
        and a is not None
        and raw_eligible(a)
        and b.shape[0] == a.shape[0] == qkv.shape[0]
        and raw_row_align(b) == raw_row_align(a)
    )
    use_kernel_zero_out = (
        envs.TPU_GDN_KERNEL_ZERO_OUT and zero_initialize_out and not prefill_only
    )
    if use_raw_qkv or use_raw_ba or use_kernel_zero_out:
        _key = (use_raw_qkv, use_raw_ba, use_kernel_zero_out, qkv.shape[0])
        if _key not in _RAW_PATH_LOGGED:
            _RAW_PATH_LOGGED.add(_key)
            logger.info(
                "GDN_RAW_PATH raw_qkv=%s raw_ba=%s kernel_zero_out=%s rows=%d",
                *_key,
            )

    if not prepared_qkv and not use_raw_qkv and not qkv_2d:
        qkv = qkv.astype(jnp.float32)
    if not use_raw_ba:
        b = b.astype(jnp.float32)
        if a is not None:
            a = a.astype(jnp.float32)

    act_in_dtype = jnp.dtype(jnp.float32)
    assert use_raw_ba or (
        b.dtype == act_in_dtype and (a is None or a.dtype == act_in_dtype)
    )

    # 2D bf16 rows DMA whole 16-row tiles, so pad the tokens to one.
    packing = config.QKV_2D_ROW_ALIGN if qkv_2d else 4 // act_in_dtype.itemsize
    padded_batch_size = pl.cdiv(batch_size, packing) * packing
    aligned_num_v_heads = pl.cdiv(n_v, num_lanes) * num_lanes
    window_size = num_spec_tokens + 1

    decode_tile_size, mixed_tile_size, dynamic_tiling = g1_select.tile_sizes(
        batch_size=batch_size,
        num_seqs=num_seqs,
        padded_batch_size=padded_batch_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        dim=dim,
        conv_state_dim_size=dim if conv_state is None else conv_state.shape[-1],
        act_out_dtype=act_out_dtype,
        recurrent_state_dtype=(
            jnp.float32 if recurrent_state is None else recurrent_state.dtype
        ),
        num_lanes=num_lanes,
        num_spec_tokens=num_spec_tokens,
        is_kda=is_kda,
        qkv_2d=qkv_2d,
        decode_tile_size=decode_tile_size,
        mixed_tile_size=mixed_tile_size,
        window_log=window_log,
        factored_window=factored_window,
    )
    if dynamic_tiling:
        if qkv_2d and mixed_tile_size % 8:
            # The VMEM fit can cap the chunk below a multiple of 8, which 2D
            # rows do not take; the 16-padded tokens still suit f32 rows.
            qkv_2d = False
            qkv = qkv[:, :dim].astype(jnp.float32)
        logger.info_once(
            "GDN dynamic tiling: num_seqs=%d batch=%d window=%d -> T=%d C=%d",
            num_seqs,
            batch_size,
            window_size,
            decode_tile_size,
            mixed_tile_size,
        )

    batch_padding_size = padded_batch_size - batch_size
    num_v_padding_size = aligned_num_v_heads - n_v
    # KDA's gate carries d_k channels per value head, so it pads out to a
    # lane multiple of n_v * d_k rather than of n_v.
    gate_dim = n_v * d_k if is_kda else n_v
    gate_padding_size = (pl.cdiv(gate_dim, num_lanes) * num_lanes) - gate_dim
    # FP32 activations need no batch padding (packing is 1); the raw path
    # relies on that to read the unpadded inputs with batch_size rows.
    assert not (use_raw_qkv or use_raw_ba) or padded_batch_size == batch_size
    if not use_raw_qkv:
        qkv_padding = ((0, batch_padding_size),) + ((0, 0),) * (qkv.ndim - 1)
        qkv = jnp.pad(qkv, qkv_padding)
        if not qkv_2d:
            qkv = qkv.reshape(padded_batch_size, 1, -1)
    ba_packed = "ba_packed" in pieces and not is_kda and not use_raw_ba
    if ba_packed:
        # One pad builds both gate inputs, b's lanes then a's (GDN's gate is
        # as wide as b); the kernels slice them out of it.
        assert num_v_padding_size == gate_padding_size
        if ba_pre_packed:
            b = jnp.pad(
                b.reshape(batch_size, 2, n_v),
                ((0, batch_padding_size), (0, 0), (0, num_v_padding_size)),
            ).reshape(padded_batch_size, 1, -1)
        else:
            assert a is not None
            b = pack_gate_inputs(
                b, a, batch_padding_size, num_v_padding_size, padded_batch_size
            )
        a = None
    elif not use_raw_ba:
        assert a is not None
        b = jnp.pad(b, ((0, batch_padding_size), (0, num_v_padding_size)))
        a = jnp.pad(a, ((0, batch_padding_size), (0, gate_padding_size)))
        b = b.reshape(padded_batch_size, 1, -1)
        a = a.reshape(padded_batch_size, 1, -1)

    # Operand of the BATCHED kernel, which keeps f32 compact rows. Its rows
    # are decode/verify windows of at most `num_spec_tokens + 1` tokens for
    # each of the first distribution[0] sequences (query_start_loc[0] == 0),
    # so they all lie in the leading `decode_capacity` rows: cast only those.
    batched_qkv = qkv
    if qkv_2d and not prefill_only:
        batched_qkv = qkv[:decode_capacity, :dim].astype(jnp.float32)
        batched_qkv = batched_qkv.reshape(decode_capacity, 1, dim)

    # Step 3: States and weights pre-processing.
    # TODO(kyuyeunk): To eliminate runtime cost, move this logic into model
    # loading stage.
    if not pooled:
        conv_state_shape = cast(jax.Array, conv_state).shape
        conv_state = cast(jax.Array, conv_state).reshape(-1, kernel_size - 1, 1, dim)
    if not conv_weight_kmajor:
        conv_weight = conv_weight.swapaxes(0, 2).astype(jnp.float32)
    conv_bias = conv_bias.astype(jnp.float32) if conv_bias is not None else None

    # Step 4: Wrap inputs for the kernel.
    conv_weights = memory_ref.ConvWeightsRef(weight=conv_weight, bias=conv_bias)
    gdn_weights = memory_ref.GDNWeightsRef(a_log=a_log, dt_bias=dt_bias)
    weights = memory_ref.WeightRefs(conv=conv_weights, gdn=gdn_weights)

    # Step 5: Create specs.
    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    weights_spec = jax.tree.map(lambda _: vmem_spec, weights)

    def make_cfg_and_metadata(
        in_conv_state: jax.Array,
        in_recurrent_state: jax.Array | None,
        in_act: jax.Array | None,
        mode: config.GDNMode,
    ) -> tuple[config.GDNConfig, memory_ref.MetadataRef, jax.Array]:
        # With a state source, it rides the conv-state slot and the dense
        # recurrent-state input is absent.
        chunk_pair = False
        vhead_tile = 0
        if mode == config.GDNMode.PER_SEQ:
            tile_size = mixed_tile_size
            # Prefill / mixed sequences keep a single state checkpoint.
            window_size = 1
            kernel_qkv = qkv
            # Two chunks per grid step (chunked GDN only; chunk 1 is the
            # token-recurrent scan).
            if (
                _OPTIONS["TPU_GDN_CHUNK_PAIR"]
                and not is_kda
                and tile_size > 1
                and 2 * tile_size <= padded_batch_size
            ):
                tile_size, chunk_pair = 2 * tile_size, True
            if (
                not is_kda
                and tile_size > 1
                and not window_log
                and not use_raw_qkv
                and not use_raw_ba
                and d_k % num_lanes == 0
                and d_v % num_lanes == 0
                and (
                    envs.VLLM_TPU_GDN_PAIR_VMEM_SAFE
                    or envs.VLLM_TPU_GDN_PREFILL_VHEAD_TILE > 0
                )
            ):
                vhead_tile = tiling.resolve_prefill_vhead_tile(
                    n_kq,
                    n_v,
                    requested=envs.VLLM_TPU_GDN_PREFILL_VHEAD_TILE,
                    auto_safe=envs.VLLM_TPU_GDN_PAIR_VMEM_SAFE,
                )
        else:
            tile_size = decode_tile_size
            window_size = num_spec_tokens + 1
            kernel_qkv = batched_qkv

        # Rows a tile's tokens span (seq_tile_size * chunk_size, both modes).
        tile_rows = tile_size * (1 if mode == config.GDNMode.PER_SEQ else window_size)

        def raw_rows(x: jax.Array) -> int:
            # A block starting up to align - 1 rows before the tile's first
            # token still covers all of its tokens.
            align = raw_row_align(x)
            return min(pl.cdiv(tile_rows, align) * align + align, batch_size)

        # The first kernel of the call zero-fills the rows no kernel writes:
        # those past the PER_SEQ segment, or past the BATCHED one when
        # PER_SEQ does not run.
        zero_out_from = -1
        if use_kernel_zero_out and in_act is None:
            zero_out_from = 0 if batched_only else 2

        cfg = config.GDNConfig(
            mode=mode,
            batch_size=padded_batch_size,
            kernel_size=kernel_size,
            tile_size=tile_size,
            window_size=window_size,
            dim_size=dim,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            kq_head_dim=d_k,
            v_head_dim=d_v,
            attention_mode=attention_mode,
            gate_lower_bound=gate_lower_bound,
            chunk_pair=chunk_pair,
            dtypes=config.Dtypes(
                # bf16 only for 2D rows into PER_SEQ (GDNConfig.qkv_2d).
                act_in=(
                    jnp.dtype(kernel_qkv.dtype)
                    if (qkv_2d and mode == config.GDNMode.PER_SEQ)
                    else act_in_dtype
                ),
                act_out=act_out_dtype,
                compute=compute_precision,
                recurrent_state=(
                    jnp.float32.dtype
                    if pooled
                    else cast(jax.Array, in_recurrent_state).dtype
                ),
                conv_state=(jnp.float32.dtype if pooled else in_conv_state.dtype),
            ),
            state_plan=state_plan,
            raw_qkv_rows=raw_rows(qkv) if use_raw_qkv else 0,
            raw_qkv_align=raw_row_align(qkv) if use_raw_qkv else 0,
            raw_ba_rows=raw_rows(b) if use_raw_ba else 0,
            raw_ba_align=raw_row_align(b) if use_raw_ba else 0,
            zero_out_from=zero_out_from,
            checkpoint_mode=(
                config.CheckpointMode.LOG
                if window_log
                else config.CheckpointMode.SELECT
            ),
            log_positions=num_spec_tokens if window_log else 0,
            factored_window=factored_window and mode == config.GDNMode.BATCHED,
            ba_packed=ba_packed,
            pack_kb3_dma=bool(pack_kb3_dma and window_log),
            vhead_tile=vhead_tile,
            direct_solve=bool(envs.VLLM_TPU_GDN_DIRECT_SOLVE),
        )
        if mode != config.GDNMode.PER_SEQ and g1_body:
            if g1_select.g1_reason(cfg) is None:
                cfg = dataclasses.replace(
                    cfg,
                    g1_body=True,
                    g1_fast_vmem=bool(envs.VLLM_TPU_GDN_G1_FAST_VMEM),
                )
            g1_select.record_trace(
                rows=batch_size,
                num_seqs=num_seqs,
                window=window_size,
                seq_tile_size=cfg.seq_tile_size,
                kernel=cfg.get_kernel_name(),
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                dim=dim,
            )
        if (
            "zero_fill" in pieces
            and in_act is None
            and zero_initialize_out
            and not cfg.kernel_zero_out
            and mode == config.GDNMode.BATCHED
        ):
            cfg = dataclasses.replace(cfg, zero_fill_rows=True)
        if (
            window_tile_mode
            and pooled
            and mode == config.GDNMode.BATCHED
            and window_size > 1
            and not is_kda
            and not window_log
        ):
            window_cfg = dataclasses.replace(cfg, window_verify=True)
            if window_tile.supported(
                window_cfg, in_conv_state.shape, in_conv_state.dtype
            ):
                cfg = window_cfg
            else:
                logger.info_once(
                    "GDN window verify: pool layout not supported by "
                    "window_tile; verify keeps inner_kernel"
                )

        if mode == config.GDNMode.PER_SEQ and not cfg.use_recurrent and not cfg.is_kda:
            chunked_opts = config.ChunkedOpts.from_env()
            if chunked_opts is not None:
                cfg = dataclasses.replace(cfg, chunked_opts=chunked_opts)

        # Step 6: Metadata preprocessing. Runs once per layer: each layer's
        # op is its own program, so XLA does not share it across layers
        # (pass `per_seq_inputs` to hoist the PER_SEQ roll).
        ckpt = prefill_ckpt if mode == config.GDNMode.PER_SEQ else None
        if ckpt is not None:
            if prefill_ckpt_alignment <= 0:
                raise ValueError("prefill_ckpt needs a prefill_ckpt_alignment")
            # A checkpoint needs a query longer than one alignment unit, so
            # smaller buckets (and their odd tile sizes) never carry one.
            if padded_batch_size <= prefill_ckpt_alignment and state_rows is None:
                ckpt = None
            elif prefill_ckpt_alignment % cfg.chunk_size:
                raise ValueError(
                    f"GDN prefill tile {cfg.chunk_size} does not divide the "
                    f"checkpoint alignment {prefill_ckpt_alignment}"
                )
        metadata_obj = kernel_metadata(
            cfg,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            read_offsets=read_offsets,
            distribution=distribution,
            ckpt_indices=ckpt_indices,
            per_seq_inputs=per_seq_inputs,
            prefill_ckpt=ckpt,
            tile_sized=step_metadata or bool(envs.VLLM_TPU_GDN_SKIP_EMPTY_PER_SEQ),
            state_rows=state_rows if mode == config.GDNMode.PER_SEQ else None,
            slot_rows=slot_rows,
        )

        if cfg.kernel_zero_out:
            metadata_obj = dataclasses.replace(
                metadata_obj,
                zero_out_query_start_loc=query_start_loc,
                zero_out_distribution=distribution,
            )
        return cfg, metadata_obj, kernel_qkv

    def call_kernel(
        in_conv_state: jax.Array,
        in_recurrent_state: jax.Array | None,
        in_act: jax.Array | None,
        mode: config.GDNMode,
        metadata_override: memory_ref.MetadataRef | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array | None]:
        cfg, metadata_obj, kernel_qkv = make_cfg_and_metadata(
            in_conv_state, in_recurrent_state, in_act, mode
        )
        if metadata_override is not None:
            metadata_obj = metadata_override
        metadata_spec = jax.tree.map(lambda _: smem_spec, metadata_obj)

        # Step 7: Handle case where write needs to be done in existing out.
        # Flat aliasing indices account for the absent recurrent-state
        # input in source mode and absent `a` input when ba_packed (None
        # contributes no leaves).
        in_out_spec = None
        num_state_inputs = 1 if pooled else 2
        state_pos = len(metadata_obj) + (2 if a is None else 3)
        input_output_aliases = {state_pos: 1}
        if not pooled:
            input_output_aliases[state_pos + 1] = 2
        out_shape = cfg.get_out_shape()

        zero_from = None
        if cfg.zero_fill_rows:
            zero_from = query_start_loc[distribution[0]].reshape(1).astype(jnp.int32)
        elif in_act is None and zero_initialize_out and not cfg.kernel_zero_out:
            in_act = jnp.zeros_like(out_shape)
        if in_act is not None:
            out_shape = in_act
            in_out_spec = hbm_spec
            input_output_aliases[state_pos + num_state_inputs] = 0

        vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(cfg.window_size)
        skip_empty_ps = bool(
            envs.VLLM_TPU_GDN_SKIP_EMPTY_PER_SEQ and cfg.mode == config.GDNMode.PER_SEQ
        )
        kernel_name = cfg.get_kernel_name()
        if skip_empty_ps and not cfg.zero_fill_rows and not cfg.kernel_zero_out:
            kernel_name = f"{kernel_name}_skip_empty_ps"

        return pl.pallas_call(
            functools.partial(
                outer_kernel, cfg=cfg, skip_empty_per_seq=skip_empty_ps
            ),
            out_shape=(out_shape, in_conv_state, in_recurrent_state),
            in_specs=(
                metadata_spec,
                hbm_spec,
                hbm_spec,
                None if a is None else hbm_spec,
                hbm_spec,
                None if pooled else hbm_spec,
                in_out_spec,
                weights_spec,
                None if zero_from is None else smem_spec,
            ),
            out_specs=(hbm_spec, hbm_spec, None if pooled else hbm_spec),
            scratch_shapes=cfg.get_scratch_shape_dict(),
            input_output_aliases=input_output_aliases,
            compiler_params=pltpu.CompilerParams(
                disable_bounds_checks=True,
                vmem_limit_bytes=vmem_limit_bytes,
            ),
            name=kernel_name,
            metadata=cfg.get_metadata(),
        )(
            metadata_obj,
            kernel_qkv,
            b,
            a,
            in_conv_state,
            in_recurrent_state,
            in_act,
            weights,
            zero_from,
        )

    if batched_only and prefill_only:
        raise ValueError("batched_only and prefill_only are mutually exclusive")

    # VLLM_TPU_GDN_STEP_KERNEL_METADATA: both segments' metadata as one packed
    # int32 vector, built by a `metadata_only` call once per step.
    segment_metas = None
    if step_metadata:
        if not pooled or prefill_only or batched_only:
            raise ValueError(
                "packed GDN kernel metadata covers pooled calls running both "
                "segments only"
            )
        source = cast(jax.Array, state_source)

        def build(mode: config.GDNMode, in_act):
            return make_cfg_and_metadata(source, None, in_act, mode)[1]

        batched_build = functools.partial(build, config.GDNMode.BATCHED, None)
        batched_out = make_cfg_and_metadata(source, None, None, config.GDNMode.BATCHED)[
            0
        ].get_out_shape()
        per_seq_build = functools.partial(build, config.GDNMode.PER_SEQ, batched_out)
        if metadata_only:
            packed = pack_kernel_metadata((batched_build(), per_seq_build()))
            if packed_size:
                if packed.size > packed_size:
                    raise ValueError(
                        f"GDN kernel metadata needs {packed.size} entries, "
                        f"more than the static bound {packed_size}"
                    )
                packed = jnp.pad(packed, (0, packed_size - packed.size))
            return packed
        segment_metas = unpack_kernel_metadata(
            cast(jax.Array, packed_metadata),
            (jax.eval_shape(batched_build), jax.eval_shape(per_seq_build)),
        )

    skip_empty_per_seq = bool(envs.VLLM_TPU_GDN_SKIP_EMPTY_PER_SEQ)
    if (
        pooled
        and (envs.VLLM_TPU_GDN_V3_SINGLE_LAUNCH or skip_empty_per_seq)
        and not (prefill_only or batched_only)
        and not qkv_2d
        and batch_size <= _SINGLE_LAUNCH_MAX_ROWS
    ):
        # Both segments in one kernel (VLLM_TPU_GDN_V3_SINGLE_LAUNCH /
        # VLLM_TPU_GDN_SKIP_EMPTY_PER_SEQ), each with the configuration,
        # metadata and scratch it has as its own call; the BATCHED segment owns
        # the in-kernel zero-fill, and skip_empty_per_seq bypasses the PER_SEQ
        # segment outright whenever its dynamic num_tiles == 0.
        source = cast(jax.Array, state_source)
        batched_cfg, batched_meta, _ = make_cfg_and_metadata(
            source, None, None, config.GDNMode.BATCHED
        )
        if segment_metas is not None:
            batched_meta = segment_metas[0]
        zero_from = None
        in_act = None
        if batched_cfg.zero_fill_rows:
            zero_from = query_start_loc[distribution[0]].reshape(1).astype(jnp.int32)
        elif zero_initialize_out and not batched_cfg.kernel_zero_out:
            in_act = jnp.zeros_like(batched_cfg.get_out_shape())
        # The PER_SEQ segment writes into the BATCHED segment's output, as
        # its own call does through the aliased `in_act`.
        per_seq_cfg, per_seq_meta, _ = make_cfg_and_metadata(
            source,
            None,
            batched_cfg.get_out_shape(),
            config.GDNMode.PER_SEQ,
        )
        if segment_metas is not None:
            per_seq_meta = segment_metas[1]
        cfgs = (batched_cfg, per_seq_cfg)
        metas = (batched_meta, per_seq_meta)
        num_meta = len(batched_meta) + len(per_seq_meta)
        source_pos = num_meta + (2 if a is None else 3)
        aliases = {source_pos: 1}
        if in_act is not None:
            aliases[source_pos + 1] = 0
        kernel_suffix = (
            "_and_per_seq_skip_empty_ps" if skip_empty_per_seq else "_and_per_seq"
        )
        out_act, out_source = pl.pallas_call(
            functools.partial(
                _both_segments_kernel,
                cfgs=cfgs,
                skip_empty_per_seq=skip_empty_per_seq,
            ),
            out_shape=(batched_cfg.get_out_shape(), source),
            in_specs=(
                jax.tree.map(lambda _: smem_spec, metas),
                hbm_spec,
                hbm_spec,
                None if a is None else hbm_spec,
                hbm_spec,
                None if in_act is None else hbm_spec,
                weights_spec,
                None if zero_from is None else smem_spec,
            ),
            out_specs=(hbm_spec, hbm_spec),
            input_output_aliases=aliases,
            compiler_params=pltpu.CompilerParams(
                disable_bounds_checks=True,
                vmem_limit_bytes=max(
                    config.GDNConfig.get_vmem_limit_bytes(c.window_size) for c in cfgs
                ),
            ),
            name=f"{batched_cfg.get_kernel_name()}{kernel_suffix}",
            metadata=batched_cfg.get_metadata(),
        )(metas, qkv, b, a, source, in_act, weights, zero_from)
        out_act = out_act.reshape(padded_batch_size, -1)[:batch_size]
        return out_source, out_act

    if pooled:
        out_act, out_source = None, state_source
        if not prefill_only:
            out_act, out_source, _ = call_kernel(
                state_source,
                None,
                None,
                config.GDNMode.BATCHED,
                None if segment_metas is None else segment_metas[0],
            )
        if not batched_only:
            out_act, out_source, _ = call_kernel(
                out_source,
                None,
                out_act,
                config.GDNMode.PER_SEQ,
                None if segment_metas is None else segment_metas[1],
            )
        out_act = out_act.reshape(padded_batch_size, -1)[:batch_size]
        return out_source, out_act

    # The first segment holds verify windows of up to `num_spec_tokens + 1`
    # tokens, or plain 1-token decodes without speculative decoding.
    out_act, out_conv_state, out_recurrent_state = None, conv_state, recurrent_state
    if not prefill_only:
        out_act, out_conv_state, out_recurrent_state = call_kernel(
            conv_state, recurrent_state, None, config.GDNMode.BATCHED
        )
    if not batched_only:
        out_act, out_conv_state, out_recurrent_state = call_kernel(
            out_conv_state, out_recurrent_state, out_act, config.GDNMode.PER_SEQ
        )

    out_act = out_act.reshape(padded_batch_size, -1)[:batch_size]
    out_conv_state = out_conv_state.astype(conv_out_dtype)
    out_conv_state = out_conv_state.reshape(conv_state_shape)
    out_recurrent_state = out_recurrent_state.astype(recurrent_out_dtype)

    return (out_conv_state, out_recurrent_state), out_act
