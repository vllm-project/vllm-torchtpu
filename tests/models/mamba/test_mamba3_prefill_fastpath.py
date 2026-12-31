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
"""Parity and safety tests for 2-level segmented angle scan and prefill packing."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.mamba.ops.mamba_mixer3 import (
    _segmented_angle_cumsum,
    _wrap_2pi,
    pack_ragged_ssd3_prefill,
    run_jax_mamba_mixer3_local,
)

_TWO_PI = float(2.0 * math.pi)


def _reference_angle_scan(step_angles: jax.Array, is_seq_start: jax.Array) -> jax.Array:
    def _seg_angle_combine(
        left: tuple[jax.Array, jax.Array],
        right: tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        a_l, r_l = left
        a_r, r_r = right
        combined = jnp.where(r_r[:, None, None], a_r, _wrap_2pi(a_l + a_r))
        return combined, r_l | r_r

    angles, _ = jax.lax.associative_scan(
        _seg_angle_combine, (step_angles, is_seq_start), axis=0
    )
    return angles


@pytest.mark.parametrize(
    ("num_tokens", "reset_positions"),
    [
        (1, [0]),
        (7, [0, 3]),
        (128, [0]),
        (128, [0, 1, 5, 127]),
        (129, [0, 127, 128]),
        (256, [0]),
        (256, [0, 7, 127, 128, 129, 255]),
        (300, [0, 1, 2, 126, 127, 128, 255, 256, 299]),
        (512, [0, 15, 250]),
        (512, []),
    ],
)
def test_segmented_angle_cumsum_matches_associative_scan(
    num_tokens: int, reset_positions: list[int]
) -> None:
    key = jax.random.PRNGKey(num_tokens + len(reset_positions) * 31)
    step_angles = jax.random.uniform(
        key, (num_tokens, 8, 16), minval=0.0, maxval=_TWO_PI, dtype=jnp.float32
    )
    step_angles = _wrap_2pi(step_angles)
    is_seq_start = jnp.zeros((num_tokens,), dtype=jnp.bool_)
    if reset_positions:
        is_seq_start = is_seq_start.at[jnp.array(reset_positions, dtype=jnp.int32)].set(
            True
        )

    got = _segmented_angle_cumsum(step_angles, is_seq_start)
    ref = _reference_angle_scan(step_angles, is_seq_start)

    got_np = np.asarray(got, dtype=np.float32)
    assert np.isfinite(got_np).all()
    assert float(got_np.min()) >= 0.0
    assert float(got_np.max()) < _TWO_PI
    assert not np.any(np.signbit(got_np))

    # Compare on the unit circle so wrap-around at 0 / 2*pi is continuous.
    cos_err = float(np.max(np.abs(np.cos(got_np) - np.cos(np.asarray(ref)))))
    sin_err = float(np.max(np.abs(np.sin(got_np) - np.sin(np.asarray(ref)))))
    assert cos_err < 2e-4, f"cos_err={cos_err}"
    assert sin_err < 2e-4, f"sin_err={sin_err}"


def _make_mixer3_inputs(
    *,
    num_tokens: int,
    max_reqs: int,
    num_slots: int,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    d_state: int,
    num_rope_angles: int,
    is_mimo: bool,
    mimo_rank: int,
    seed: int,
):
    r = mimo_rank if is_mimo else 1
    local_inter = num_heads * head_dim
    local_bc = r * n_groups * d_state
    proj_dim = 2 * local_inter + 2 * local_bc + 3 * num_heads + num_rope_angles
    aux_dim = r * head_dim + r * d_state + num_rope_angles

    keys = jax.random.split(jax.random.PRNGKey(seed), 14)
    proj = jax.random.normal(keys[0], (num_tokens, proj_dim), dtype=jnp.float32) * 0.2
    aux = (
        jax.random.normal(keys[1], (num_slots, num_heads, aux_dim), dtype=jnp.float32)
        * 0.1
    )
    rec = (
        jax.random.normal(
            keys[2], (num_slots, num_heads, head_dim, d_state), dtype=jnp.float32
        )
        * 0.1
    )
    B_nw = jax.random.uniform(keys[3], (d_state,), minval=0.5, maxval=1.5)
    C_nw = jax.random.uniform(keys[4], (d_state,), minval=0.5, maxval=1.5)
    bc_shape = (num_heads, r, d_state) if is_mimo else (num_heads, d_state)
    B_bias = jax.random.normal(keys[5], bc_shape, dtype=jnp.float32) * 0.05
    C_bias = jax.random.normal(keys[6], bc_shape, dtype=jnp.float32) * 0.05
    D = jax.random.normal(keys[7], (num_heads,), dtype=jnp.float32) * 0.5
    dt_bias = jax.random.normal(keys[8], (num_heads,), dtype=jnp.float32) * 0.1
    norm_w = jax.random.uniform(keys[9], (local_inter,), minval=0.5, maxval=1.5)
    mimo_x = (
        jax.random.normal(keys[10], (num_heads, r, head_dim), dtype=jnp.float32) * 0.2
        if is_mimo
        else None
    )
    mimo_o = (
        jax.random.normal(keys[11], (num_heads, r, head_dim), dtype=jnp.float32) * 0.2
        if is_mimo
        else None
    )
    mimo_z = (
        jax.random.normal(keys[12], (num_heads, r, head_dim), dtype=jnp.float32) * 0.2
        if is_mimo
        else None
    )
    return (
        proj,
        aux,
        rec,
        B_nw,
        C_nw,
        B_bias,
        C_bias,
        D,
        dt_bias,
        norm_w,
        mimo_x,
        mimo_o,
        mimo_z,
    )


@pytest.mark.parametrize("is_mimo", [False, True])
@pytest.mark.parametrize(
    ("num_tokens", "seq_q_lens", "seq_total_lens"),
    [
        # Pure single-request prefill (exact chunk multiple & non-multiple).
        (64, [64], [64]),
        (64, [53], [53]),
        (64, [45], [109]),  # chunked prefill with initial state
        # Mixed prefill_heavy: D=1, 3, 7, 8, 15 leading decodes + 1 contiguous prefill.
        (64, [1, 63], [10, 63]),
        (64, [1, 1, 1, 50], [10, 12, 14, 150]),
        (64, [1, 1, 1, 1, 1, 1, 1, 57], [5, 6, 7, 8, 9, 10, 11, 57]),
        (64, [1] * 8 + [56], [8] * 8 + [120]),
        (64, [1] * 15 + [49], [9] * 15 + [49]),
        # Trailing decode after single prefill.
        (64, [1, 40, 1], [5, 40, 8]),
        # Multi-prefill 8-aligned (is_identity_pack streams + scatter scalars).
        (64, [16, 24, 16], [16, 48, 16]),
        # Multi-prefill unaligned (general scatter fallback).
        (64, [13, 19, 11], [13, 50, 11]),
        # Non-chunk-multiple num_tokens bucket.
        (48, [1, 1, 1, 41], [4, 5, 6, 41]),
    ],
)
def test_fused_prefill_fastpath_matches_hybrid(
    is_mimo: bool,
    num_tokens: int,
    seq_q_lens: list[int],
    seq_total_lens: list[int],
) -> None:
    num_heads, head_dim, n_groups, d_state, num_rope = 4, 8, 2, 16, 4
    mimo_rank = 2 if is_mimo else 1
    chunk_size = 16 if is_mimo else 32
    max_reqs = max(len(seq_q_lens) + 2, 18)
    num_slots = max_reqs + 4

    inputs = _make_mixer3_inputs(
        num_tokens=num_tokens,
        max_reqs=max_reqs,
        num_slots=num_slots,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        d_state=d_state,
        num_rope_angles=num_rope,
        is_mimo=is_mimo,
        mimo_rank=mimo_rank,
        seed=100 + len(seq_q_lens) + (500 if is_mimo else 0),
    )

    qsl_list = [0]
    for q in seq_q_lens:
        qsl_list.append(qsl_list[-1] + q)
    while len(qsl_list) < max_reqs + 1:
        qsl_list.append(qsl_list[-1])
    query_start_loc = jnp.array(qsl_list, dtype=jnp.int32)

    n_dec = sum(1 for q in seq_q_lens if q == 1)
    n_valid = len(seq_q_lens)
    distribution = jnp.array([n_dec, n_valid, n_valid], dtype=jnp.int32)

    state_idx_list = list(range(n_valid)) + [-1] * (max_reqs - n_valid)
    state_indices = jnp.array(state_idx_list, dtype=jnp.int32)
    seq_lens_list = list(seq_total_lens) + [0] * (max_reqs - n_valid)
    seq_lens = jnp.array(seq_lens_list, dtype=jnp.int32)

    kwargs = dict(
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        d_state=d_state,
        num_rope_angles=num_rope,
        chunk_size=chunk_size,
        is_mimo=is_mimo,
        mimo_rank=mimo_rank,
        apply_rms_norm=True,
        interpret=True,
    )
    aux_hyb, rec_hyb, y_hyb = run_jax_mamba_mixer3_local(
        *inputs,
        state_indices,
        query_start_loc,
        distribution,
        seq_lens,
        ssd_backend="hybrid",
        **kwargs,
    )
    aux_fus, rec_fus, y_fus = run_jax_mamba_mixer3_local(
        *inputs,
        state_indices,
        query_start_loc,
        distribution,
        seq_lens,
        ssd_backend="fused",
        **kwargs,
    )

    valid_tok_count = sum(seq_q_lens)
    np.testing.assert_allclose(
        np.asarray(y_fus[:valid_tok_count]),
        np.asarray(y_hyb[:valid_tok_count]),
        atol=5e-4,
        rtol=5e-4,
    )
    np.testing.assert_allclose(
        np.asarray(rec_fus[:n_valid]),
        np.asarray(rec_hyb[:n_valid]),
        atol=5e-4,
        rtol=5e-4,
    )
    np.testing.assert_allclose(
        np.asarray(aux_fus[:n_valid]),
        np.asarray(aux_hyb[:n_valid]),
        atol=5e-4,
        rtol=5e-4,
    )


def test_pack_single_prefill_contiguous_alignment_and_bounds() -> None:
    """Verify chunk_tok_start is always 8-aligned and in-bounds for shifted prefills."""
    num_tokens, H, P, N, chunk_size = 64, 4, 8, 16, 16
    max_reqs = 16
    v = jnp.ones((num_tokens, H, P), dtype=jnp.bfloat16)
    k = jnp.ones((num_tokens, H, N), dtype=jnp.bfloat16)
    q = jnp.ones((num_tokens, H, N), dtype=jnp.bfloat16)
    sc = jnp.ones((num_tokens, H), dtype=jnp.float32)

    for d_lead in (0, 1, 3, 7, 8, 11, 15):
        p_len = num_tokens - d_lead
        qsl_list = list(range(d_lead + 1)) + [num_tokens]
        while len(qsl_list) < max_reqs + 1:
            qsl_list.append(num_tokens)
        qsl = jnp.array(qsl_list, dtype=jnp.int32)
        n_valid = d_lead + 1
        dist = jnp.array([d_lead, n_valid, n_valid], dtype=jnp.int32)
        slots = jnp.arange(max_reqs, dtype=jnp.int32)
        valid_slot = jnp.arange(max_reqs) < n_valid
        has_init = jnp.zeros((max_reqs,), dtype=jnp.bool_)

        packed = pack_ragged_ssd3_prefill(
            v,
            k,
            q,
            sc,
            sc,
            sc,
            None,
            qsl,
            dist,
            slots,
            valid_slot,
            has_init,
            chunk_size,
            is_mimo=False,
            mimo_rank=1,
            compute_dtype=jnp.bfloat16,
        )
        t_pad = packed.kernel_inputs.v_packed.shape[1]
        n_act = int(packed.kernel_inputs.num_active_chunks)
        starts = np.asarray(packed.kernel_inputs.chunk_tok_start[:n_act])
        assert n_act == (p_len + chunk_size - 1) // chunk_size
        assert np.all(starts % 8 == 0)
        assert np.all(starts >= 0)
        assert np.all(starts <= t_pad - chunk_size)
        assert int(starts[0]) == d_lead - (d_lead % 8)
