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
"""JAX/Pallas implementation of Mamba-2 Mixer core for TPU."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.ssd_scan import (
    RAGGED_SSD_CHUNK_SIZE,
    RaggedConvInput,
    mamba2_decode_fits_vmem,
    mamba2_decode_state_fits_resident,
    mamba2_decode_step,
    mamba2_decode_vmem_bytes,
    ragged_conv1d_block_tokens,
    ragged_conv1d_pallas,
    ragged_conv1d_supported,
    ragged_conv_ssd_supported,
    ragged_ssd_block_rows,
    ragged_ssd_pallas,
    ragged_ssd_supported,
)
from vllm_torchtpu.layers.core import causal_conv1d
from vllm_torchtpu.models.mamba.ops.mamba_utils import (
    TPU_SSD_BLOCK_LEN,
    broadcast_groups_to_heads,
    gather_active_mamba_states,
    jax_gated_rms_norm,
    pack_active_chunk_initial_states,
    pack_ragged_ssm_chunks,
    prepare_mamba_batch_metadata,
    run_replicated_shard_map,
    scatter_mamba_states,
    unpack_ragged_ssm_chunks,
)
from vllm_torchtpu.models.mamba.ops.ssd_scan import ssd_minimal_discrete_hybrid


def _use_decode_kernel(
    *,
    projected_states: jax.Array,
    num_rows: int,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    n_groups: int,
    interpret: bool,
) -> bool:
    """Whether pure-decode steps run ``mamba2_decode_step`` (static shapes)."""
    _, d_state, hp = recurrent_state.shape
    if not (
        projected_states.shape[0] > 0
        and projected_states.dtype == jnp.bfloat16
        and conv_state.ndim == 3
        and conv_state.dtype == jnp.float32
        and recurrent_state.dtype == jnp.float32
        and d_state % 128 == 0
        and (hp // n_groups) % 128 == 0
    ):
        return False
    if interpret:  # CPU tests: no TPU VMEM to fit
        return True
    return mamba2_decode_fits_vmem(
        mamba2_decode_vmem_bytes(
            num_rows,
            projected_states.shape[1],
            projected_states.dtype,
            _tap_major(conv_state).shape,
            recurrent_state.shape,
            n_groups=n_groups,
        ),
        pltpu.get_tpu_info().vmem_capacity_bytes,
    )


def _decode_state_resident(
    *,
    projected_states: jax.Array,
    num_rows: int,
    max_reqs: int,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    n_groups: int,
    interpret: bool,
) -> bool:
    """Whether ``mamba2_decode_step`` takes both caches whole in VMEM and
    updates each row in place, rather than copying rows through a VMEM ring.

    Only in programs no larger than a full decode batch (``num_tokens <=
    max_reqs``): larger ones take the decode branch for no step, and their
    prefill branch is the program's cost. Measured on NemotronH (TP8, 33
    slots, 23 layers per decode step, full-depth microbenchmark): the Mamba
    decode kernels take 223 -> 147 us per step with 32 live rows, 138 -> 111
    with 16, 94 -> 88 with 8, 88 -> 91 with 4 and 84 -> 93 with 1 (below ~8
    live rows the copies of the slots no live row wrote cost more than the
    ring kernel; those steps were host-bound there). Decode-only programs
    choose by ``_decode_only_runs_resident`` as well.
    """
    if projected_states.shape[0] > max_reqs:
        return False
    if interpret:  # CPU tests: no TPU VMEM to fit
        return True
    return mamba2_decode_state_fits_resident(
        num_rows,
        recurrent_state.shape[0],
        mamba2_decode_vmem_bytes(
            num_rows,
            projected_states.shape[1],
            projected_states.dtype,
            _tap_major(conv_state).shape,
            recurrent_state.shape,
            n_groups=n_groups,
            state_resident=True,
        ),
        pltpu.get_tpu_info().vmem_capacity_bytes,
    )


def _decode_only_runs_resident(num_rows: int, num_slots: int) -> bool:
    """Whether a decode-only program (``decode_only_bucket``) runs the resident
    kernel, whose caches XLA copies into VMEM and back whole, rather than the
    ring kernel, which copies only the live rows' slots.

    Measured on NemotronH (TP8, 33 slots, full-depth microbenchmark, decode
    step per device): with 32 rows the resident kernel (inside a cond, so its
    caches are prefetched beside other work) takes the c32 step 2960 -> 2926 us
    against the ring kernel; with 16 rows the ring kernel takes c16 2221 -> 2122
    and c1 1177 -> 1036 us against the conditional program, and the resident
    kernel gains only part of that.
    """
    return 2 * num_rows > num_slots


def mamba2_recurrent_state_shape(
    num_heads: int, head_dim: int, d_state: int
) -> tuple[int, int]:
    """Per-slot shape of the SSM state cache: ``(N, H * P)``, the state
    transposed, so the decode and prefill kernels update it with no transposes.
    """
    return d_state, num_heads * head_dim


def _states_to_hpn(states: jax.Array, num_heads: int) -> jax.Array:
    """``(k, N, H * P)`` states as ``(k, H, P, N)``."""
    k, d_state, hp = states.shape
    return jnp.transpose(
        states.reshape(k, d_state, num_heads, hp // num_heads), (0, 2, 3, 1)
    )


def _states_from_hpn(states: jax.Array) -> jax.Array:
    """``(k, H, P, N)`` states as ``(k, N, H * P)``."""
    k, n_heads, head_dim, d_state = states.shape
    return jnp.transpose(states, (0, 3, 1, 2)).reshape(k, d_state, n_heads * head_dim)


def _sublane_tiles(states: jax.Array) -> jax.Array:
    """``(k, N, H * P)`` states as ``(k, N / 8, 8, H * P)``, a bitcast: XLA's
    SparseCore scatter offload stages each update row whole, and a 3-D row
    of the transposed state does not fit its tile memory. States whose N is
    not a multiple of 8 stay as they are."""
    k, d_state, hp = states.shape
    if d_state % 8:
        return states
    return states.reshape(k, d_state // 8, 8, hp)


def _tap_major(conv_state: jax.Array) -> jax.Array:
    """``(S, K - 1, D)`` conv cache as ``(K - 1, S, D)``: TPU lays the cache out
    tap-major (its ``K - 1`` rows would pad a tile), so this swap is a bitcast
    and the decode kernel reads the cache with no relayout copy."""
    return jnp.swapaxes(conv_state, 0, 1)


def _runs_no_pure_decode(
    num_tokens: int, max_reqs: int, token_buckets: tuple[int, ...]
) -> bool:
    """Whether a program of ``num_tokens`` rows never gets a pure-decode batch.

    Such a batch has at most ``max_reqs`` tokens, so the runner pads it to at
    most the smallest of ``token_buckets`` (its token paddings) holding
    ``max_reqs``. With no buckets known, any program may get one.
    """
    decode_bucket = min((b for b in token_buckets if b >= max_reqs), default=None)
    return decode_bucket is not None and num_tokens > decode_bucket


def _ragged_ssd_block_rows(
    *,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    dtype: jax.typing.DTypeLike,
    state_dtype: jax.typing.DTypeLike,
    interpret: bool,
) -> int | None:
    """Rows per grid step of ``ragged_ssd_pallas`` (static shapes), or None
    when the prefill scan cannot run it."""
    chunk_size = RAGGED_SSD_CHUNK_SIZE
    if not ragged_ssd_supported(
        num_heads, head_dim, n_groups, d_state, chunk_size, dtype, state_dtype
    ):
        return None
    vmem_capacity = (
        1 << 62  # CPU tests: no TPU VMEM to fit
        if interpret
        else pltpu.get_tpu_info().vmem_capacity_bytes
    )
    return ragged_ssd_block_rows(
        num_heads, head_dim, n_groups, d_state, chunk_size, vmem_capacity
    )


def _conv_block_tokens(
    *,
    projected_states: jax.Array,
    conv_state: jax.Array,
    x_offset: int,
    dim: int,
    kernel_size: int,
    num_seqs: int,
    interpret: bool,
) -> int | None:
    """Tokens per grid step of ``ragged_conv1d_pallas`` (static shapes), or
    None when the prefill conv cannot run it."""
    num_tokens, width = projected_states.shape
    if conv_state.ndim != 3 or not ragged_conv1d_supported(
        width,
        num_tokens,
        x_offset,
        dim,
        kernel_size,
        projected_states.dtype,
        conv_state.dtype,
    ):
        return None
    vmem_capacity = (
        1 << 62  # CPU tests: no TPU VMEM to fit
        if interpret
        else pltpu.get_tpu_info().vmem_capacity_bytes
    )
    return ragged_conv1d_block_tokens(num_tokens, dim, num_seqs, vmem_capacity)


def _use_ragged_ssd(**kwargs) -> bool:
    """Whether the prefill scan runs ``ragged_ssd_pallas`` (static shapes)."""
    return _ragged_ssd_block_rows(**kwargs) is not None


def run_jax_mamba_mixer_local(
    j_projected_states: jax.Array,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    j_conv_weight: jax.Array,
    j_conv_bias: jax.Array | None,
    j_A: jax.Array,
    j_D: jax.Array,
    j_dt_bias: jax.Array,
    j_norm_weight: jax.Array | None,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    tped_intermediate_size: int,
    tped_conv_size: int,
    tped_dt_size: int,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    kernel_size: int,
    chunk_size: int,
    rms_norm_eps: float,
    apply_rms_norm: bool = True,
    has_silu_activation: bool = True,
    token_buckets: tuple[int, ...] = (),
    decode_only_bucket: int | None = None,
    interpret: bool = False,
    decode_in_proj: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run local per-rank Mamba-2 mixer over a ragged batch.

    ``recurrent_state`` is ``(S, N, H * P)``, each slot's state transposed
    (``mamba2_recurrent_state_shape``). ``token_buckets`` are the token counts
    the runner pads steps to: programs too large for any pure-decode batch run
    the prefill path alone. Programs of at most ``decode_only_bucket`` tokens,
    which the runner keeps for pure-decode batches
    (``vllm_torchtpu.runner.decode_only_buckets``), run the decode path alone.

    With ``decode_in_proj`` ``(hidden_states, weight)``, decode-only programs
    project ``hidden_states`` with ``weight`` (the in_proj weight, columns
    padded past its width) in place of ``j_projected_states``.
    """
    expected_state = mamba2_recurrent_state_shape(num_heads, head_dim, d_state)
    if recurrent_state.shape[1:] != expected_state:
        raise ValueError(
            f"Expected a (slots, {expected_state[0]}, {expected_state[1]}) "
            f"recurrent state, got {recurrent_state.shape}."
        )
    num_tokens = j_projected_states.shape[0]
    max_reqs = seq_lens.shape[0]
    num_slots = recurrent_state.shape[0]

    prefill_only = _runs_no_pure_decode(num_tokens, max_reqs, token_buckets)
    decode_only = (
        not prefill_only
        and decode_only_bucket is not None
        and num_tokens <= decode_only_bucket
    )
    if decode_only and decode_in_proj is not None:
        # The barrier keeps the projection a bf16 array, as the in_proj's
        # output is: XLA may otherwise feed the norm's gate the f32 product.
        j_projected_states = jax.lax.optimization_barrier(jnp.matmul(*decode_in_proj))

    X_MLP_local = j_projected_states[..., :tped_intermediate_size]
    hidden_states_B_C = j_projected_states[
        ...,
        tped_intermediate_size : tped_intermediate_size + tped_conv_size,
    ]
    dt_raw = j_projected_states[
        ...,
        tped_intermediate_size + tped_conv_size : tped_intermediate_size
        + tped_conv_size
        + tped_dt_size,
    ]

    meta = prepare_mamba_batch_metadata(
        query_start_loc,
        seq_lens,
        distribution,
        state_indices,
        num_tokens=num_tokens,
        num_slots=num_slots,
    )

    # Decode-bucket programs keep the XLA conv in their (never taken in
    # serving) prefill branch.
    conv_block_tokens = (
        _conv_block_tokens(
            projected_states=j_projected_states,
            conv_state=conv_state,
            x_offset=tped_intermediate_size,
            dim=tped_conv_size,
            kernel_size=kernel_size,
            num_seqs=state_indices.shape[0],
            interpret=interpret,
        )
        if prefill_only
        else None
    )

    def _conv_input() -> RaggedConvInput:
        total_tokens = jnp.minimum(meta.effective_query_start_loc[-1], num_tokens)
        return RaggedConvInput(
            projected_t=j_projected_states.T,
            conv_state=_tap_major(conv_state),
            weight=jnp.swapaxes(j_conv_weight[:, 0, :], 0, 1),
            bias=j_conv_bias,
            state_slots=state_indices,
            read_window=meta.valid_state_slot & meta.has_initial_state,
            write_window=meta.valid_state_slot
            & (meta.effective_query_start_loc[1:] <= total_tokens),
            total_tokens=total_tokens,
            x_offset=tped_intermediate_size,
            silu=has_silu_activation,
        )

    def _conv() -> tuple[jax.Array, jax.Array]:
        if conv_block_tokens is not None:
            c = _conv_input()
            out_conv, tap_major_state = ragged_conv1d_pallas(
                c.projected_t,
                c.conv_state,
                c.weight,
                c.bias,
                meta.effective_query_start_loc,
                c.state_slots,
                c.read_window,
                c.write_window,
                c.total_tokens,
                x_offset=c.x_offset,
                dim=tped_conv_size,
                silu=c.silu,
                block_tokens=conv_block_tokens,
                interpret=interpret,
            )
            # Back to slot-major: the inverse of `_tap_major`, also a bitcast.
            return jnp.swapaxes(tap_major_state, 0, 1), out_conv
        out_conv, new_conv_state = causal_conv1d.ragged_causal_conv1d(
            hidden_states_B_C,
            conv_state,
            j_conv_weight,
            j_conv_bias,
            query_start_loc,
            state_indices,
            distribution,
            meta.has_initial_state,
            activation="silu" if has_silu_activation else None,
            kernel_size=kernel_size,
        )
        return new_conv_state, out_conv

    def _split(out_conv: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        local_groups_ssm = n_groups * d_state
        X_raw, B_raw, C_raw = jnp.split(
            out_conv,
            [tped_intermediate_size, tped_intermediate_size + local_groups_ssm],
            axis=-1,
        )

        X = X_raw.reshape(num_tokens, num_heads, head_dim)
        B_grouped = B_raw.reshape(num_tokens, n_groups, d_state)
        C_grouped = C_raw.reshape(num_tokens, n_groups, d_state)
        return X, B_grouped, C_grouped

    dt = jax.nn.softplus(dt_raw.astype(jnp.float32) + j_dt_bias.astype(jnp.float32))
    decay = dt * j_A.astype(jnp.float32)

    compact_ids = meta.compact_seq_ids
    k_cap = compact_ids.shape[0]
    compact_slots = state_indices[compact_ids]
    compact_safe_slots = meta.safe_state_indices[compact_ids]
    compact_valid_slot = meta.compact_valid & meta.valid_state_slot[compact_ids]
    compact_need_init = compact_valid_slot & meta.has_initial_state[compact_ids]

    def _decode_ssm(out_conv: jax.Array) -> tuple[jax.Array, jax.Array]:
        X, B_grouped, C_grouped = _split(out_conv)
        if num_tokens == 0:
            return (
                jnp.zeros((k_cap, *expected_state), dtype=jnp.float32),
                jnp.zeros(
                    (num_tokens, num_heads * head_dim),
                    dtype=j_projected_states.dtype,
                ),
            )

        tok_pos = jnp.clip(
            meta.effective_query_start_loc[compact_ids],
            0,
            jnp.maximum(num_tokens - 1, 0),
        )
        init_h = _states_to_hpn(
            gather_active_mamba_states(
                recurrent_state,
                compact_safe_slots,
                compact_need_init,
                num_active=meta.num_nonempty_seqs,
            ),
            num_heads,
        )

        x_f32 = X[tok_pos].astype(jnp.float32)
        b_f32 = broadcast_groups_to_heads(B_grouped[tok_pos], num_heads).astype(
            jnp.float32
        )
        c_f32 = broadcast_groups_to_heads(C_grouped[tok_pos], num_heads).astype(
            jnp.float32
        )
        dA = jnp.exp(decay[tok_pos])
        x_dt_f32 = x_f32 * dt[tok_pos, :, None]

        new_h = (
            init_h * dA[:, :, None, None]
            + x_dt_f32[:, :, :, None] * b_f32[:, :, None, :]
        )
        # Preserve float32 state carry during decode readout contraction.
        y_k = (
            jnp.einsum(
                "khpn,khn->khp",
                new_h,
                c_f32,
                precision=jax.lax.Precision.HIGHEST,
            )
            + x_f32 * j_D.astype(jnp.float32)[None, :, None]
        )
        y_k = y_k.reshape(k_cap, num_heads * head_dim).astype(j_projected_states.dtype)
        dst_tok = jnp.where(meta.compact_valid, tok_pos, num_tokens)
        y_final = (
            jnp.zeros(
                (num_tokens, num_heads * head_dim), dtype=j_projected_states.dtype
            )
            .at[dst_tok]
            .set(y_k, mode="drop")
        )
        return _states_from_hpn(new_h), y_final

    ragged_ssd_shapes = dict(
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        d_state=d_state,
        dtype=j_projected_states.dtype,
        state_dtype=recurrent_state.dtype,
        interpret=interpret,
    )

    use_ragged_ssd = _use_ragged_ssd(**ragged_ssd_shapes)
    ssd_block_rows = _ragged_ssd_block_rows(**ragged_ssd_shapes)
    # Past the decode bucket the conv runs in the scan's grid steps, its rows
    # staying in VMEM, when the ragged scan and the conv kernel both run.
    fuse_conv = (
        conv_block_tokens is not None
        and use_ragged_ssd
        and ragged_conv_ssd_supported(
            num_heads,
            head_dim,
            n_groups,
            d_state,
            RAGGED_SSD_CHUNK_SIZE,
            ssd_block_rows,
            num_tokens,
            state_indices.shape[0],
            1 << 62  # CPU tests: no TPU VMEM to fit
            if interpret
            else pltpu.get_tpu_info().vmem_capacity_bytes,
        )
    )

    def _ragged_prefill_ssm(
        out_conv: jax.Array | None,
    ) -> tuple[jax.Array, jax.Array, jax.Array | None]:
        """The ragged scan on the conv's rows, or with ``out_conv`` None on
        rows the fused conv computes; with the fused conv's new state."""
        outs = ragged_ssd_pallas(
            out_conv,
            dt,
            j_A,
            j_D,
            recurrent_state,
            meta.effective_query_start_loc,
            meta.num_valid_seqs,
            meta.safe_state_indices,
            meta.valid_state_slot & meta.has_initial_state,
            n_heads=num_heads,
            head_dim=head_dim,
            n_groups=n_groups,
            d_state=d_state,
            num_out_states=k_cap,
            chunk_size=RAGGED_SSD_CHUNK_SIZE,
            block_rows=ssd_block_rows,
            # y meets the in_proj output's gate in the fused gated norm;
            # written token-minor like it, it needs no relayout copy.
            y_transposed=prefill_only and apply_rms_norm,
            conv=None if out_conv is not None else _conv_input(),
            interpret=interpret,
        )
        y_final, final_states = outs[:2]
        new_conv_state = None if out_conv is not None else outs[2]
        return final_states, y_final.astype(j_projected_states.dtype), new_conv_state

    def _chunked_prefill_ssm(out_conv: jax.Array) -> tuple[jax.Array, jax.Array]:
        X, B_grouped, C_grouped = _split(out_conv)
        X_dt = (X.astype(jnp.float32) * dt[..., None]).astype(X.dtype)
        (
            X_c,
            B_c,
            C_c,
            decay_c,
            reset_mask,
            last_chunk_indices,
            active_chunk_seq,
            padded_indices_valid,
        ) = pack_ragged_ssm_chunks(
            X_dt,
            B_grouped,
            C_grouped,
            decay,
            query_start_loc,
            distribution,
            chunk_size,
            compute_dtype=X.dtype,
        )

        active_chunk_compact = meta.compact_valid & active_chunk_seq[compact_ids]
        should_read_init = compact_need_init & active_chunk_compact
        init_states_compact = _states_to_hpn(
            gather_active_mamba_states(
                recurrent_state,
                compact_safe_slots,
                should_read_init,
                num_active=meta.num_nonempty_seqs,
            ),
            num_heads,
        )
        init_h_per_seq = pack_active_chunk_initial_states(
            init_states_compact,
            active_chunk_compact,
            jnp.any(should_read_init),
            num_active=meta.num_nonempty_seqs,
            max_chunk_seqs=min(max_reqs, max(1, num_tokens)),
        )

        Y_c, new_recurrent_states = ssd_minimal_discrete_hybrid(
            X_c,
            decay_c,
            B_c,
            C_c,
            last_chunk_indices[compact_ids],
            init_h_per_seq,
            reset_mask,
            interpret=interpret,
        )

        y_scan_tokens = unpack_ragged_ssm_chunks(
            Y_c, padded_indices_valid, chunk_size
        ).astype(jnp.float32)
        y_final = (
            y_scan_tokens
            + X.reshape(num_tokens, num_heads * head_dim).astype(jnp.float32)
            * jnp.repeat(j_D.astype(jnp.float32), head_dim)[None, :]
        ).astype(j_projected_states.dtype)
        return _states_from_hpn(new_recurrent_states), y_final

    def _ragged_prefill_ssm_only(out_conv: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _ragged_prefill_ssm(out_conv)[:2]

    _prefill_ssm = _ragged_prefill_ssm_only if use_ragged_ssd else _chunked_prefill_ssm

    def _scatter_states(new_states_compact: jax.Array) -> jax.Array:
        return scatter_mamba_states(
            _sublane_tiles(recurrent_state),
            compact_slots,
            compact_valid_slot,
            _sublane_tiles(new_states_compact),
            num_active=meta.num_nonempty_seqs,
        ).reshape(recurrent_state.shape)

    def _fused_conv_prefill_step() -> tuple[jax.Array, jax.Array, jax.Array]:
        new_states_compact, Y_final, tap_major_state = _ragged_prefill_ssm(None)
        # Back to slot-major: the inverse of `_tap_major`, also a bitcast.
        new_conv_state = jnp.swapaxes(tap_major_state, 0, 1)
        return new_conv_state, _scatter_states(new_states_compact), Y_final

    def _xla_step(ssm_fn) -> tuple[jax.Array, jax.Array, jax.Array]:
        new_conv_state, out_conv = _conv()
        new_states_compact, Y_final = ssm_fn(out_conv)
        return new_conv_state, _scatter_states(new_states_compact), Y_final

    # In a pure-decode step request k owns token row k (k < k_cap). The
    # kernel takes whole 8-row blocks; padded rows are past n, so idle.
    rows = -(-k_cap // 8) * 8

    def _kernel_decode_step() -> tuple[jax.Array, jax.Array, jax.Array]:
        valid_slot = meta.valid_state_slot[:k_cap]
        row_meta = jnp.concatenate(
            [
                meta.num_valid_seqs.reshape(1),
                jnp.pad(valid_slot & meta.has_initial_state[:k_cap], (0, rows - k_cap)),
                jnp.pad(
                    jnp.where(valid_slot, state_indices[:k_cap], -1),
                    (0, rows - k_cap),
                    constant_values=-1,
                ),
            ]
        ).astype(jnp.int32)
        conv_bias = (
            jnp.zeros((tped_conv_size,), j_projected_states.dtype)
            if j_conv_bias is None
            else j_conv_bias
        )
        y, decode_conv_state, decode_recurrent_state = mamba2_decode_step(
            jnp.pad(j_projected_states[:k_cap], ((0, rows - k_cap), (0, 0))),
            _tap_major(conv_state),
            recurrent_state,
            jnp.swapaxes(j_conv_weight[:, 0, :], 0, 1),
            conv_bias.reshape(1, tped_conv_size),
            jnp.stack([j_A, j_D, j_dt_bias]).astype(jnp.float32),
            row_meta,
            x_offset=tped_intermediate_size,
            dt_offset=tped_intermediate_size + tped_conv_size,
            n_groups=n_groups,
            silu=has_silu_activation,
            state_resident=state_resident,
            interpret=interpret,
        )
        y = jnp.pad(
            y[:k_cap].astype(j_projected_states.dtype),
            ((0, num_tokens - k_cap), (0, 0)),
        )
        # Back to slot-major: the inverse of `_tap_major`, also a bitcast.
        return jnp.swapaxes(decode_conv_state, 0, 1), decode_recurrent_state, y

    use_decode_kernel = _use_decode_kernel(
        projected_states=j_projected_states,
        num_rows=k_cap,
        conv_state=conv_state,
        recurrent_state=recurrent_state,
        n_groups=n_groups,
        interpret=interpret,
    )
    state_resident = (
        use_decode_kernel
        and not prefill_only
        and _decode_state_resident(
            projected_states=j_projected_states,
            num_rows=rows,
            max_reqs=max_reqs,
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            n_groups=n_groups,
            interpret=interpret,
        )
        and (not decode_only or _decode_only_runs_resident(rows, num_slots))
    )
    # Without the lax.cond, the batch-only metadata is shared by every layer
    # of the step instead of rebuilt inside each layer's branch, and XLA may
    # overlap copies with it.
    if prefill_only and fuse_conv:
        new_conv_state, updated_recurrent_state, Y_final = _fused_conv_prefill_step()
    elif prefill_only:
        new_conv_state, updated_recurrent_state, Y_final = _xla_step(_prefill_ssm)
    elif decode_only and use_decode_kernel and state_resident:
        # XLA prefetches the caches into VMEM for a kernel inside a cond, as in
        # the programs that keep the prefill branch; outside one it leaves them
        # in HBM, and the resident kernel would stage both whole per call.
        new_conv_state, updated_recurrent_state, Y_final = jax.lax.cond(
            meta.num_valid_seqs > 0,
            _kernel_decode_step,
            lambda: (
                conv_state,
                recurrent_state,
                jnp.zeros((num_tokens, num_heads * head_dim), j_projected_states.dtype),
            ),
        )
    elif decode_only and use_decode_kernel:
        new_conv_state, updated_recurrent_state, Y_final = _kernel_decode_step()
    elif decode_only:
        new_conv_state, updated_recurrent_state, Y_final = _xla_step(_decode_ssm)
    elif use_decode_kernel:
        new_conv_state, updated_recurrent_state, Y_final = jax.lax.cond(
            meta.is_pure_decode,
            _kernel_decode_step,
            functools.partial(_xla_step, _prefill_ssm),
        )
    else:
        new_conv_state, updated_recurrent_state, Y_final = _xla_step(
            functools.partial(
                jax.lax.cond, meta.is_pure_decode, _decode_ssm, _prefill_ssm
            )
        )

    if apply_rms_norm:
        Y_out = jax_gated_rms_norm(
            x=Y_final,
            gate=X_MLP_local,
            weight=j_norm_weight,
            eps=rms_norm_eps,
            n_groups=n_groups,
        )
    else:
        Y_out = Y_final.astype(j_projected_states.dtype)

    return new_conv_state, updated_recurrent_state, Y_out


def run_jax_mamba_mixer(
    j_projected_states: jax.Array,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    j_conv_weight: jax.Array,
    j_conv_bias: jax.Array | None,
    j_A: jax.Array,
    j_D: jax.Array,
    j_dt_bias: jax.Array,
    j_norm_weight: jax.Array | None,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    mesh: jax.sharding.Mesh,
    tped_intermediate_size: int,
    tped_conv_size: int,
    tped_dt_size: int,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    kernel_size: int,
    chunk_size: int = TPU_SSD_BLOCK_LEN,
    rms_norm_eps: float = 1e-5,
    apply_rms_norm: bool = True,
    has_silu_activation: bool = True,
    token_buckets: tuple[int, ...] = (),
    decode_only_bucket: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run Mamba-2 mixer over the worker's single-device TPU mesh."""
    local_fn = functools.partial(
        run_jax_mamba_mixer_local,
        tped_intermediate_size=tped_intermediate_size,
        tped_conv_size=tped_conv_size,
        tped_dt_size=tped_dt_size,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        d_state=d_state,
        kernel_size=kernel_size,
        chunk_size=chunk_size,
        rms_norm_eps=rms_norm_eps,
        apply_rms_norm=apply_rms_norm,
        has_silu_activation=has_silu_activation,
        token_buckets=token_buckets,
        decode_only_bucket=decode_only_bucket,
        interpret=interpret,
    )
    return run_replicated_shard_map(
        local_fn,
        mesh,
        j_projected_states,
        conv_state,
        recurrent_state,
        j_conv_weight,
        j_conv_bias,
        j_A,
        j_D,
        j_dt_bias,
        j_norm_weight,
        state_indices,
        query_start_loc,
        distribution,
        seq_lens,
    )


def run_jax_mamba_mixer_decode_in_proj(
    j_projected_states: jax.Array,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    j_hidden_states: jax.Array,
    j_in_proj_weight: jax.Array,
    j_conv_weight: jax.Array,
    j_conv_bias: jax.Array | None,
    j_A: jax.Array,
    j_D: jax.Array,
    j_dt_bias: jax.Array,
    j_norm_weight: jax.Array | None,
    state_indices: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    *,
    mesh: jax.sharding.Mesh,
    tped_intermediate_size: int,
    tped_conv_size: int,
    tped_dt_size: int,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    kernel_size: int,
    chunk_size: int = TPU_SSD_BLOCK_LEN,
    rms_norm_eps: float = 1e-5,
    apply_rms_norm: bool = True,
    has_silu_activation: bool = True,
    token_buckets: tuple[int, ...] = (),
    decode_only_bucket: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``run_jax_mamba_mixer`` whose decode-only programs project
    ``j_hidden_states`` with ``j_in_proj_weight`` themselves
    (``run_jax_mamba_mixer_local``'s ``decode_in_proj``). Every program takes
    the same operands, as vLLM's one trace of the model needs."""

    def local_fn(projected, conv, recurrent, hidden, in_proj_weight, *rest):
        return run_jax_mamba_mixer_local(
            projected,
            conv,
            recurrent,
            *rest,
            tped_intermediate_size=tped_intermediate_size,
            tped_conv_size=tped_conv_size,
            tped_dt_size=tped_dt_size,
            num_heads=num_heads,
            head_dim=head_dim,
            n_groups=n_groups,
            d_state=d_state,
            kernel_size=kernel_size,
            chunk_size=chunk_size,
            rms_norm_eps=rms_norm_eps,
            apply_rms_norm=apply_rms_norm,
            has_silu_activation=has_silu_activation,
            token_buckets=token_buckets,
            decode_only_bucket=decode_only_bucket,
            interpret=interpret,
            decode_in_proj=(hidden, in_proj_weight),
        )

    return run_replicated_shard_map(
        local_fn,
        mesh,
        j_projected_states,
        conv_state,
        recurrent_state,
        j_hidden_states,
        j_in_proj_weight,
        j_conv_weight,
        j_conv_bias,
        j_A,
        j_D,
        j_dt_bias,
        j_norm_weight,
        state_indices,
        query_start_loc,
        distribution,
        seq_lens,
    )
