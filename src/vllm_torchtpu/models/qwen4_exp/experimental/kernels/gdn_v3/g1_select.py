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
"""BATCHED decode tile sizing and G1 body eligibility as shared pure functions.

The G1 body (VLLM_TPU_GDN_G1_BODY, ``compute_g1``) is chosen at trace time
inside ``wrapper.fused_conv1d_gdn``, per compiled bucket: it needs the factored
LOG window and a BATCHED tile of exactly 8 sequences, and the tile follows the
bucket's rows and the static request capacity (``state_indices.size``).

Nothing here enters a program: ``tile_sizes`` and ``g1_reason`` are the
wrapper's own arithmetic, and the trace record is a process-level dict.
"""

import dataclasses
import inspect
from typing import Any

import jax.numpy as jnp
from jax.experimental import pallas as pl

from vllm_torchtpu.models.qwen4_exp.experimental import envs
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import (
    config,
    tiling,
)

# The BATCHED tile the G1 body is written for (compute_g1._Geom asserts it).
G1_SEQ_TILE = 8
G1_LANES = 128
G1_MAX_WINDOW = 4
G1_MAX_V_HEADS = 8


def tile_sizes(
    *,
    batch_size: int,
    num_seqs: int,
    padded_batch_size: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    dim: int,
    conv_state_dim_size: int,
    act_out_dtype: Any,
    recurrent_state_dtype: Any,
    num_lanes: int,
    num_spec_tokens: int,
    is_kda: bool,
    qkv_2d: bool,
    decode_tile_size: int,
    mixed_tile_size: int,
    window_log: bool = False,
    factored_window: bool = False,
) -> tuple[int, int, bool]:
    """(decode_tile_size, mixed_tile_size, dynamic) as ``fused_conv1d_gdn`` sizes
    its tiles: ``TPU_ENABLE_GDN_DYNAMIC_TILING``'s ``tiling.get_tile_sizes``
    (GDN only), else the static VMEM budget; KDA verify keeps one sequence per
    tile. ``dynamic`` says which branch ran."""
    log_tile8_g1 = bool(
        envs.VLLM_TPU_GDN_LOG_TILE8_G1
        and window_log
        and factored_window
        and not is_kda
    )
    if (
        log_tile8_g1
        and decode_tile_size == 4
        and batch_size >= G1_SEQ_TILE
        and num_seqs >= G1_SEQ_TILE
    ):
        decode_tile_size = G1_SEQ_TILE
    decode_tile_size = min(decode_tile_size, batch_size)
    # Round the static clip down to a power of two so a non-power-of-two token
    # bucket (24, 40 rows) stays divisible by the triangular solver's block size.
    mixed_tile_size = tiling.clip_mixed_tile_size(mixed_tile_size, batch_size)
    aligned_num_v_heads = pl.cdiv(n_v, num_lanes) * num_lanes
    window_size = num_spec_tokens + 1
    decode_vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(window_size)

    # KDA stays on static tiles until the VMEM estimate models its gate.
    dynamic = bool(envs.TPU_ENABLE_GDN_DYNAMIC_TILING and not is_kda)
    if dynamic:
        decode_tile_size, mixed_tile_size = tiling.get_tile_sizes(
            batch_size=batch_size,
            num_seqs=num_seqs,
            padded_batch_size=padded_batch_size,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            conv_state_dim_size=conv_state_dim_size,
            act_out_dtype=act_out_dtype,
            recurrent_state_dtype=recurrent_state_dtype,
            num_lanes=num_lanes,
            decode_vmem_limit_bytes=decode_vmem_limit_bytes,
            mixed_vmem_limit_bytes=config.GDNConfig.get_vmem_limit_bytes(),
            window_size=window_size,
            qkv_2d=qkv_2d,
        )
    else:
        # Each sequence holds 1 input state slot plus `window` output
        # checkpoint slots per buffer in VMEM. Shrink the tile so the
        # double-buffered windows fit in roughly half the scoped-VMEM budget.
        window = num_spec_tokens + 1
        num_buffers = config.GDNConfig.__dataclass_fields__["num_buffers"].default
        if log_tile8_g1:
            # CheckpointMode.LOG writes 1 recurrent/conv state slot (block 0)
            # plus num_spec_tokens draft-log rows, rather than `window` full
            # recurrent state checkpoints.
            state_positions = 2
            log_bytes_per_seq = (
                2 * num_spec_tokens * ((1 + n_kq + n_v) * d_v * 4 + dim * 4)
            )
        else:
            state_positions = 1 + window
            log_bytes_per_seq = 0
        recurrent_bytes_per_seq = state_positions * n_v * d_k * d_v * 4
        bytes_per_seq = (
            # Recurrent checkpoints (fp32) — the dominant term.
            recurrent_bytes_per_seq
            # Conv checkpoints (fp32) + LOG-mode draft log rows when applicable.
            + state_positions * (kernel_size - 1) * dim * 4
            + log_bytes_per_seq
            # qkv (fp32), b/a (fp32), out (act_out).
            + window * (dim * 4 + 2 * aligned_num_v_heads * 4 + n_v * d_v * 2)
        )
        spec_tile_budget = (decode_vmem_limit_bytes // 2) // num_buffers
        decode_tile_size = max(
            1, min(decode_tile_size, spec_tile_budget // bytes_per_seq)
        )

    if num_spec_tokens > 0 and is_kda:
        # KDA verify keeps one sequence per tile until multi-sequence KDA
        # verify tiles are sized by a KDA-aware VMEM estimate.
        decode_tile_size = 1
    return decode_tile_size, mixed_tile_size, dynamic


def g1_reason(cfg: config.GDNConfig) -> str | None:
    """None when the G1 body serves this kernel (the key aside), else why not."""
    if cfg.is_kda:
        return "kda"
    if not cfg.uses_factored_window:
        return "factored_window_off"
    if cfg.seq_tile_size != G1_SEQ_TILE:
        return f"seq_tile_size={cfg.seq_tile_size}"
    if cfg.kq_head_dim != G1_LANES or cfg.v_head_dim != G1_LANES:
        return f"head_dim=({cfg.kq_head_dim},{cfg.v_head_dim})"
    if cfg.dim_size % G1_LANES != 0:
        return f"dim_size={cfg.dim_size}"
    if cfg.chunk_size > G1_MAX_WINDOW:
        return f"window_size={cfg.chunk_size}"
    if cfg.num_v_heads > G1_MAX_V_HEADS:
        return f"num_v_heads={cfg.num_v_heads}"
    if cfg.raw_qkv or cfg.raw_ba:
        return "raw_inputs"
    return None


def wrapper_tile_defaults() -> tuple[int, int]:
    """``fused_conv1d_gdn``'s own decode / mixed tile defaults."""
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import wrapper

    params = inspect.signature(wrapper.fused_conv1d_gdn).parameters
    return params["decode_tile_size"].default, params["mixed_tile_size"].default


@dataclasses.dataclass(frozen=True)
class Prediction:
    """What the BATCHED kernel of one bucket is: its tile and name, and the
    reason the G1 body is not used (None: it is)."""

    rows: int
    num_seqs: int
    window: int
    seq_tile_size: int
    kernel: str
    reason: str | None
    n_kq: int
    n_v: int
    d_k: int
    d_v: int
    dim: int

    @property
    def engaged(self) -> bool:
        return self.reason is None


def predict(
    *,
    rows: int,
    num_seqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    dim: int,
    num_spec_tokens: int,
    act_dtype: Any,
    window_log: bool,
    factored_window: bool,
    qkv_2d: bool,
    num_lanes: int,
) -> Prediction:
    """The pooled BATCHED kernel ``fused_conv1d_gdn`` builds for ``rows`` tokens
    over ``num_seqs`` request slots, from the same functions the trace path
    calls.

    Pooled calls (the unified block pool) keep f32 recurrent and conv state, so
    the conv state width is ``dim``; f32 rows pack 1 per row, 2D bf16 rows
    (``qkv_2d``) 16. ``act_dtype`` is the projection dtype (the kernel's
    act_out)."""
    act_in_dtype = jnp.dtype(jnp.float32)
    packing = config.QKV_2D_ROW_ALIGN if qkv_2d else 4 // act_in_dtype.itemsize
    padded_batch_size = pl.cdiv(rows, packing) * packing
    decode_default, mixed_default = wrapper_tile_defaults()
    decode_tile, _, _ = tile_sizes(
        batch_size=rows,
        num_seqs=num_seqs,
        padded_batch_size=padded_batch_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        dim=dim,
        conv_state_dim_size=dim,
        act_out_dtype=jnp.dtype(act_dtype),
        recurrent_state_dtype=jnp.float32,
        num_lanes=num_lanes,
        num_spec_tokens=num_spec_tokens,
        is_kda=False,
        qkv_2d=qkv_2d,
        decode_tile_size=decode_default,
        mixed_tile_size=mixed_default,
        window_log=window_log,
        factored_window=factored_window,
    )
    window = num_spec_tokens + 1
    cfg = config.GDNConfig(
        mode=config.GDNMode.BATCHED,
        batch_size=padded_batch_size,
        kernel_size=kernel_size,
        tile_size=decode_tile,
        window_size=window,
        dim_size=dim,
        num_kq_heads=n_kq,
        num_v_heads=n_v,
        kq_head_dim=d_k,
        v_head_dim=d_v,
        attention_mode=config.AttentionMode.GDN,
        dtypes=config.Dtypes(
            act_in=act_in_dtype,
            act_out=jnp.dtype(act_dtype),
            compute=jnp.float32.dtype,
            recurrent_state=jnp.float32.dtype,
            conv_state=jnp.float32.dtype,
        ),
        checkpoint_mode=(
            config.CheckpointMode.LOG if window_log else config.CheckpointMode.SELECT
        ),
        log_positions=num_spec_tokens if window_log else 0,
        factored_window=factored_window,
    )
    reason = g1_reason(cfg)
    if reason is None:
        cfg = dataclasses.replace(cfg, g1_body=True)
    return Prediction(
        rows=rows,
        num_seqs=num_seqs,
        window=window,
        seq_tile_size=cfg.seq_tile_size,
        kernel=cfg.get_kernel_name(),
        reason=reason,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        dim=dim,
    )


# Trace-time record of the BATCHED kernels this process traced with the key on:
# (rows, num_seqs, window) -> what the trace chose.
_TRACED: dict[tuple[int, int, int], dict[str, Any]] = {}


def record_trace(
    *,
    rows: int,
    num_seqs: int,
    window: int,
    seq_tile_size: int,
    kernel: str,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    dim: int,
) -> None:
    _TRACED[(rows, num_seqs, window)] = dict(
        seq_tile_size=seq_tile_size,
        kernel=kernel,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        dim=dim,
    )


def traced(rows: int, num_seqs: int, window: int) -> dict[str, Any] | None:
    return _TRACED.get((rows, num_seqs, window))


def as_record(p: Prediction) -> dict[str, Any]:
    """A prediction in ``record_trace``'s form, for comparison."""
    return dict(
        seq_tile_size=p.seq_tile_size,
        kernel=p.kernel,
        n_kq=p.n_kq,
        n_v=p.n_v,
        d_k=p.d_k,
        d_v=p.d_v,
        dim=p.dim,
    )
