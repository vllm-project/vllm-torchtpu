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
"""CPU and TPU tests for the 1-phase deferred-replay GDN spec kernel."""

import dataclasses
import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import spec_deferred_replay, wrapper

N_KQ = 8
N_V = 24
D_K = 128
D_V = 128
KERNEL_SIZE = 4
NUM_SPEC_TOKENS = 3
WINDOW_SIZE = NUM_SPEC_TOKENS + 1
DIM = 2 * N_KQ * D_K + N_V * D_V
REC_GRANULES = (N_V * D_K * D_V) // 128
CONV_GRANULES = ((KERNEL_SIZE - 1) * DIM * 4) // 512
BLOCK_GRANULES = REC_GRANULES + CONV_GRANULES


def _make_weights(seed: int = 999, *, sharp_decay: bool = False):
    keys = jax.random.split(jax.random.key(seed), 4)
    cw = (
        jax.random.normal(keys[0], (DIM, 1, KERNEL_SIZE), dtype=jnp.float32) * 0.1
    ).astype(jnp.bfloat16)
    cb = (jax.random.normal(keys[1], (DIM,), dtype=jnp.float32) * 0.05).astype(
        jnp.bfloat16
    )
    if sharp_decay:
        # Spans slow (~-0.05) to sharp (~-45) log-decay across v-heads.
        a_log = jnp.linspace(-2.0, 3.8, N_V, dtype=jnp.float32)
        dt_bias = jnp.linspace(0.0, 1.5, N_V, dtype=jnp.float32)
    else:
        a_log = jax.random.normal(keys[2], (N_V,), dtype=jnp.float32) * 0.2 - 1.0
        dt_bias = jax.random.normal(keys[3], (N_V,), dtype=jnp.float32) * 0.2
    return cw, cb, a_log, dt_bias


def _make_step_inputs(
    tokens: int,
    seed: int,
    *,
    qkv_cols: int = DIM,
):
    keys = jax.random.split(jax.random.key(seed), 3)
    qkv = (
        jax.random.normal(keys[0], (tokens, qkv_cols), dtype=jnp.float32) * 0.1
    ).astype(jnp.bfloat16)
    b = (jax.random.normal(keys[1], (tokens, N_V), dtype=jnp.float32) * 0.5).astype(
        jnp.bfloat16
    )
    a = (
        jax.random.normal(keys[2], (tokens, N_V), dtype=jnp.float32) * 0.5 - 1.0
    ).astype(jnp.bfloat16)
    return qkv, b, a


def _make_shared_pool(init_conv: jax.Array, init_rec: jax.Array) -> jax.Array:
    num_blocks = init_rec.shape[0]
    return jnp.concatenate(
        [
            init_rec.reshape(num_blocks, REC_GRANULES, 1, 128),
            init_conv.reshape(num_blocks, CONV_GRANULES, 1, 128),
        ],
        axis=1,
    )


def _advance_meta(
    meta_np: np.ndarray,
    ro_np: np.ndarray,
    next_ro: np.ndarray,
    seq_lens_np: np.ndarray,
    mm_np: np.ndarray,
    active_seqs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    new_meta = meta_np.copy()
    for s in range(active_seqs):
        has_init_s = seq_lens_np[s] > WINDOW_SIZE
        can_defer_s = (mm_np[s] == 0) and has_init_s
        if not can_defer_s:
            new_meta[s] = 0
        elif meta_np[s] == 2:
            new_meta[s] = 1 if ro_np[s] == 3 else 2
        else:
            new_meta[s] = 2 if ro_np[s] == 3 else 1
    new_sl = seq_lens_np.copy()
    new_sl[:active_seqs] += next_ro[:active_seqs] + 1
    return new_meta, next_ro.copy(), new_sl


def test_replay_layout_alignment():
    rows_128, qkv_groups, ba_groups, rep_groups, rep_granules = (
        spec_deferred_replay._get_replay_layout(
            DIM, N_V, NUM_SPEC_TOKENS, num_lanes=128, num_sublanes=8
        )
    )
    assert rows_128 == 120
    assert qkv_groups == 8
    assert ba_groups == 1
    assert rep_groups == 9
    assert rep_granules == 72
    assert rep_granules <= REC_GRANULES
    with pytest.raises(AssertionError):
        spec_deferred_replay._get_replay_layout(5121, 24, 3, 128, 8)


def test_no_pool_adapters_import():
    kernel_path = Path(spec_deferred_replay.__file__)
    assert "pool_adapters" not in kernel_path.read_text()


def test_partition_tables_routing_and_padding():
    # 12 sequences testing every Bucket A/B/C transition + padded rows.
    end_seq = jnp.int32(10)
    seq_lens = jnp.array([16, 16, 16, 16, 16, 16, 4, 16, 9, 16, 0, 16], dtype=jnp.int32)
    r_sizes = [4, 4, 4, 4, 4, 4, 4, 4, 1, 4, 4, 4]
    qsl = jnp.array([0, *np.cumsum(r_sizes)], dtype=jnp.int32)
    ckpt_indices = jnp.array(
        [
            [10, 11, 12, 13],  # 0: Bucket A (meta=0, acc=0 -> in=B0, end=B3)
            [14, 15, 16, 17],  # 1: Bucket A (meta=1, acc=3 -> in=B3, end=B0)
            [18, 19, 20, 21],  # 2: Bucket A (meta=2, acc=3 -> in=B0, end=B3)
            [22, 23, 24, 25],  # 3: Bucket B (meta=0, acc=1 -> rlen=0, in=ckpt[1]=23)
            [
                26,
                27,
                28,
                29,
            ],  # 4: Bucket B (meta=1, acc=2 -> rlen=3, in=B0, commit=B0, end=B3)
            [
                30,
                31,
                32,
                33,
            ],  # 5: Bucket B (meta=2, acc=0 -> rlen=1, in=B3, commit=B3, end=B0)
            [34, 35, 36, 37],  # 6: Bucket C (has_init=False since seq_len==4)
            [38, 39, 40, 41],  # 7: Bucket C (must_materialize=1)
            [42, 0, 0, 0],  # 8: Bucket C (non-spec r_size=1)
            [43, 0, 0, 0],  # 9: Bucket C (distinct_ok=False)
            [0, 0, 0, 0],  # 10: padded row (b0==0 AND s>=end_seq)
            [44, 45, 46, 47],  # 11: padded row (s>=end_seq)
        ],
        dtype=jnp.int32,
    )
    read_offsets = jnp.array([0, 3, 3, 1, 2, 0, 0, 1, 0, 0, 0, 0], dtype=jnp.int32)
    replay_meta = jnp.array([0, 1, 2, 0, 1, 2, 1, 2, 0, 0, 0, 0], dtype=jnp.int32)
    must_materialize = jnp.array([0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0], dtype=jnp.int32)

    cfg = spec_deferred_replay.DeferredReplayConfig(
        mode="wy",
        batch_size=int(qsl[-1]),
        dim_size=DIM,
        kernel_size=KERNEL_SIZE,
        window_size=WINDOW_SIZE,
        num_spec_tokens=NUM_SPEC_TOKENS,
        num_kq_heads=N_KQ,
        num_v_heads=N_V,
        kq_head_dim=D_K,
        v_head_dim=D_V,
        spec_tile_size=4,
        acc_tile_size=4,
        rej_tile_size=4,
        mat_tile_size=1,
        spec_buffer_count=2,
        mat_buffer_count=1,
        unified_spec=True,
        qkv_rows_128=120,
        qkv_u32_groups=8,
        ba_u32_groups=1,
        replay_u32_groups=9,
        replay_granules=72,
        is_shared=True,
        recurrent_hbm_offset=0,
        conv_hbm_offset=REC_GRANULES,
        num_lanes=128,
        num_sublanes=8,
        act_out_dtype=jnp.bfloat16.dtype,
        compute_precision=jax.lax.Precision.DEFAULT,
    )
    t_spec, t_mat = spec_deferred_replay._compute_partition_tables(
        cfg=cfg,
        seq_lens=seq_lens,
        query_start_loc=qsl,
        ckpt_indices=ckpt_indices,
        read_offsets=read_offsets,
        replay_meta=replay_meta,
        must_materialize=must_materialize,
        end_seq=end_seq,
    )
    assert int(t_spec.num_tiles) == 2
    assert int(t_mat.num_tiles) == 4
    # First 3 entries are Bucket A (commit_slot=0, rlen=0), next 3 are Bucket B.
    assert list(np.asarray(t_spec.p_id_to_in_slot.data[:6])) == [10, 17, 18, 23, 26, 33]
    assert list(np.asarray(t_spec.p_id_to_commit_slot.data[:6])) == [
        0,
        0,
        0,
        22,
        26,
        33,
    ]
    assert list(np.asarray(t_spec.p_id_to_end_slot.data[:6])) == [
        13,
        14,
        21,
        25,
        29,
        30,
    ]
    assert list(np.asarray(t_spec.p_id_to_rlen.data[:6])) == [0, 0, 0, 0, 3, 1]
    assert list(np.asarray(t_spec.p_id_to_has_replay.data[:2])) == [0, 1]
    assert not bool(t_spec.p_id_to_valid.data[6])
    assert not bool(t_spec.p_id_to_valid.data[7])
    assert list(np.asarray(t_mat.p_id_to_rlen.data[:4])) == [0, 2, 0, 0]
    assert list(np.asarray(t_mat.p_id_to_in_slot.data[:4])) == [34, 41, 42, 43]

    cfg_2pipe = dataclasses.replace(cfg, unified_spec=False, mat_buffer_count=2)
    t_acc, t_rej, t_mat_2p = spec_deferred_replay._compute_partition_tables(
        cfg=cfg_2pipe,
        seq_lens=seq_lens,
        query_start_loc=qsl,
        ckpt_indices=ckpt_indices,
        read_offsets=read_offsets,
        replay_meta=replay_meta,
        must_materialize=must_materialize,
        end_seq=end_seq,
    )
    assert int(t_acc.num_tiles) == 1
    assert int(t_rej.num_tiles) == 1
    assert int(t_mat_2p.num_tiles) == 4
    assert list(np.asarray(t_acc.p_id_to_in_slot.data[:3])) == [10, 17, 18]
    assert list(np.asarray(t_acc.p_id_to_end_slot.data[:3])) == [13, 14, 21]
    assert list(np.asarray(t_rej.p_id_to_in_slot.data[:3])) == [23, 26, 33]
    assert list(np.asarray(t_rej.p_id_to_commit_slot.data[:3])) == [22, 26, 33]
    assert list(np.asarray(t_rej.p_id_to_end_slot.data[:3])) == [25, 29, 30]
    assert list(np.asarray(t_rej.p_id_to_rlen.data[:3])) == [0, 3, 1]


def test_live_padded_pipe_schedule_dispatch():
    """With live max_num_seqs=128 padding, batch_size // window_size selects 1-pipe."""
    expected = {
        4: (True, 1, 1, 1),  # M=4  (1 spec seq) -> 1-pipe t=1, bc=1, mat_bc=1
        16: (True, 1, 2, 1),  # M=16 (4 spec seqs) -> 1-pipe t=1, bc=2, mat_bc=1
        32: (True, 1, 2, 1),  # M=32 (8 spec seqs) -> 1-pipe t=1, bc=2, mat_bc=1
        64: (True, 2, 2, 1),  # M=64 (16 spec seqs) -> 1-pipe t=2, bc=2, mat_bc=1
        128: (True, 4, 2, 1),  # M=128 (32 spec seqs) -> 1-pipe t=4, bc_out=2, mat_bc=1
        512: (True, 4, 2, 1),  # M=512 (128 spec seqs) -> 1-pipe t=4, bc_out=2, mat_bc=1
    }
    for m_tok, (exp_uni, exp_t, exp_sbc, exp_mbc) in expected.items():
        uni, s_t, _, _, s_bc, m_bc = spec_deferred_replay._select_pipe_schedule(
            num_seqs=128,
            batch_size=m_tok,
            window_size=4,
            acc_tile_size=4,
            rej_tile_size=4,
            spec_tile_size=None,
            spec_buffer_count=None,
            unified_low_batch=None,
        )
        assert (uni, s_t, s_bc, m_bc) == (exp_uni, exp_t, exp_sbc, exp_mbc)


@pytest.mark.tpu_test
@pytest.mark.parametrize("is_shared", [False, True])
def test_rec_mode_bit_exact_multi_step(is_shared):
    b_total = 8
    active = 7  # Trailing row 7 is padded with b0=0 and must be untouched.
    num_blocks = 1 + active * 4
    k_init = jax.random.split(jax.random.key(10), 2)
    init_conv = (
        jax.random.normal(k_init[0], (num_blocks, 3, DIM), dtype=jnp.float32) * 0.05
    )
    init_rec = (
        jax.random.normal(k_init[1], (num_blocks, N_V, D_K, D_V), dtype=jnp.float32)
        * 0.05
    )
    # Non-contiguous block layout + padded trailing row [0, 0, 0, 0].
    perm = np.random.default_rng(77).permutation(
        np.arange(1, num_blocks, dtype=np.int32)
    )
    ckpt_np = np.zeros((b_total, 4), dtype=np.int32)
    ckpt_np[:active] = perm.reshape(active, 4)
    ckpt_indices = jnp.asarray(ckpt_np, dtype=jnp.int32)
    state_indices = ckpt_indices[:, 0]

    @functools.partial(jax.jit, donate_argnames=("states",))
    def run_cand(
        qkv, b, a, states, cw, cb, a_log, dt_bias, qsl, si, ci, ro, rm, mm, sl, end_s
    ):
        return spec_deferred_replay.run_spec_deferred_replay_batched(
            qkv,
            b,
            a,
            states,
            cw,
            cb,
            a_log,
            dt_bias,
            qsl,
            si,
            ci,
            ro,
            rm,
            mm,
            sl,
            end_s,
            mode="rec",
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D_K,
            d_v=D_V,
            kernel_size=KERNEL_SIZE,
            num_spec_tokens=NUM_SPEC_TOKENS,
            is_shared=is_shared,
        )

    @functools.partial(jax.jit, donate_argnames=("states",))
    def run_stock(qkv, b, a, states, cw, cb, a_log, dt_bias, qsl, si, ci, ro, dist, sl):
        return wrapper.fused_conv1d_gdn(
            qkv,
            b,
            a,
            states,
            cw,
            cb,
            a_log,
            dt_bias,
            qsl,
            si,
            dist,
            sl,
            read_offsets=ro,
            ckpt_indices=ci,
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D_K,
            d_v=D_V,
            kernel_size=KERNEL_SIZE,
            num_spec_tokens=NUM_SPEC_TOKENS,
            recurrent_dtype=jnp.float32,
            conv_dtype=jnp.float32,
        )

    if is_shared:
        pool0 = _make_shared_pool(init_conv, init_rec)
        st_ref = jax.device_put(jnp.array(pool0))
        st_cand = jax.device_put(jnp.array(pool0))
    else:
        st_ref = (
            jax.device_put(jnp.array(init_conv)),
            jax.device_put(jnp.array(init_rec)),
        )
        st_cand = (
            jax.device_put(jnp.array(init_conv)),
            jax.device_put(jnp.array(init_rec)),
        )

    cw, cb, a_log, dt_bias = _make_weights(seed=999)
    acc_history = [
        [0, 0, 1, 2, 3, 0, 1, 0],
        [3, 3, 2, 1, 0, 0, 0, 0],
        [1, 2, 0, 3, 1, 2, 3, 0],
        [2, 0, 0, 1, 3, 2, 0, 0],
        [3, 1, 2, 0, 0, 3, 1, 0],
        [0, 3, 1, 2, 2, 0, 3, 0],
        [0, 0, 0, 0, 3, 3, 3, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ]
    meta_np = np.zeros((b_total,), dtype=np.int32)
    ro_np = np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=np.int32)
    seq_lens_np = np.array([4, 16, 16, 16, 16, 16, 16, 0], dtype=np.int32)
    qsl = jnp.array([0, 4, 8, 12, 16, 20, 24, 28, 32], dtype=jnp.int32)
    dist = jnp.array([active, active, active], dtype=jnp.int32)
    end_s = jnp.int32(active)

    # Final step 7 forces full materialization so all 4 checkpoints align bitwise.
    for step in range(8):
        qkv, b, a = _make_step_inputs(b_total * WINDOW_SIZE, seed=100 + step)
        mm_np = (
            np.ones((b_total,), dtype=np.int32)
            if step in (3, 6, 7)
            else np.zeros((b_total,), dtype=np.int32)
        )
        if step == 0:
            mm_np[0] = 0  # seq 0 uses has_init=False Bucket C naturally
        ro = jnp.asarray(ro_np, dtype=jnp.int32)
        sl = jnp.asarray(seq_lens_np, dtype=jnp.int32)

        st_ref, out_ref = run_stock(
            qkv,
            b,
            a,
            st_ref,
            cw,
            cb,
            a_log,
            dt_bias,
            qsl,
            state_indices,
            ckpt_indices,
            ro,
            dist,
            sl,
        )
        st_cand, out_cand = run_cand(
            qkv,
            b,
            a,
            st_cand,
            cw,
            cb,
            a_log,
            dt_bias,
            qsl,
            state_indices,
            ckpt_indices,
            ro,
            jnp.asarray(meta_np, dtype=jnp.int32),
            jnp.asarray(mm_np, dtype=jnp.int32),
            sl,
            end_s,
        )
        out_ref_act = out_ref[: active * WINDOW_SIZE]
        out_cand_act = out_cand.reshape(b_total * WINDOW_SIZE, -1)[
            : active * WINDOW_SIZE
        ]
        out_ref_f = out_ref_act.astype(jnp.float32)
        out_cand_f = out_cand_act.astype(jnp.float32)
        max_diff = float(jnp.max(jnp.abs(out_ref_f - out_cand_f)))
        assert max_diff < 5e-3, f"Step {step} max_diff={max_diff} >= 5e-3"

        next_ro = np.array(
            [acc_history[s][step] for s in range(b_total)], dtype=np.int32
        )
        meta_np, ro_np, seq_lens_np = _advance_meta(
            meta_np, ro_np, next_ro, seq_lens_np, mm_np, active
        )

    # Verify slot 0 untouched and active materialized checkpoints stay closely aligned.
    if is_shared:
        assert jnp.array_equal(st_cand[0].view(jnp.int16), pool0[0].view(jnp.int16))
        st_diff = float(jnp.max(jnp.abs(st_cand[1:] - st_ref[1:])))
        assert st_diff < 5e-3, f"st_diff={st_diff} >= 5e-3"
    else:
        assert jnp.array_equal(
            st_cand[0][0].view(jnp.uint32), init_conv[0].view(jnp.uint32)
        )
        assert jnp.array_equal(
            st_cand[1][0].view(jnp.uint32), init_rec[0].view(jnp.uint32)
        )
        assert jnp.array_equal(
            st_cand[0][1:].view(jnp.uint32), st_ref[0][1:].view(jnp.uint32)
        )
        st_diff = float(jnp.max(jnp.abs(st_cand[1][1:] - st_ref[1][1:])))
        assert st_diff < 5e-3, f"st_diff={st_diff} >= 5e-3"


def _fp32_gdn_step(
    qkv: jax.Array,
    b: jax.Array,
    a: jax.Array,
    conv_prev: jax.Array,  # [B, 3, DIM]
    rec_prev: jax.Array,  # [B, N_V, D_K, D_V]
    cw: jax.Array,
    cb: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact pure-FP32 GDN reference step across w=4 tokens per sequence."""
    bsz = conv_prev.shape[0]
    qkv_4 = qkv.astype(jnp.float32).reshape(bsz, WINDOW_SIZE, DIM)
    lhs = jnp.concatenate([conv_prev.astype(jnp.float32), qkv_4], axis=1)
    cw_4 = cw[:, 0, :].T[None, :, :]  # [1, 4, DIM] -> broadcast [B, 4, DIM]
    conv_outs = []
    for t in range(WINDOW_SIZE):
        acc = jnp.sum(lhs[:, t : t + KERNEL_SIZE] * cw_4, axis=1) + cb.astype(
            jnp.float32
        )
        conv_outs.append(jax.nn.silu(acc))
    conv_silu = jnp.stack(conv_outs, axis=1)
    k_dim = N_KQ * D_K
    q_all = conv_silu[..., :k_dim].reshape(bsz, WINDOW_SIZE, N_KQ, D_K)
    k_all = conv_silu[..., k_dim : 2 * k_dim].reshape(bsz, WINDOW_SIZE, N_KQ, D_K)
    v_all = conv_silu[..., 2 * k_dim :].reshape(bsz, WINDOW_SIZE, N_V, D_V)

    def _l2(x):
        return x / jnp.sqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1e-6)

    q_all = jnp.repeat(_l2(q_all) * (D_K**-0.5), N_V // N_KQ, axis=2)
    k_all = jnp.repeat(_l2(k_all), N_V // N_KQ, axis=2)
    beta_all = jax.nn.sigmoid(b.astype(jnp.float32).reshape(bsz, WINDOW_SIZE, N_V))
    g_all = jnp.exp(
        -jnp.exp(a_log.astype(jnp.float32))[None, None, :]
        * jax.nn.softplus(
            a.astype(jnp.float32).reshape(bsz, WINDOW_SIZE, N_V)
            + dt_bias.astype(jnp.float32)[None, None, :]
        )
    )
    conv_ckpts = jnp.stack(
        [lhs[:, t + 1 : t + KERNEL_SIZE] for t in range(WINDOW_SIZE)], axis=1
    )
    s = rec_prev.astype(jnp.float32)
    outs, s_ckpts = [], []
    for t in range(WINDOW_SIZE):
        s_dec = s * g_all[:, t, :, None, None]
        v_pred = jnp.einsum("bhd,bhde->bhe", k_all[:, t], s_dec)
        v_new = beta_all[:, t, :, None] * (v_all[:, t] - v_pred)
        s = s_dec + k_all[:, t, :, :, None] * v_new[:, :, None, :]
        o_t = jnp.einsum("bhd,bhde->bhe", q_all[:, t], s)
        outs.append(o_t)
        s_ckpts.append(s)
    return (
        conv_ckpts,
        jnp.stack(s_ckpts, axis=1),
        jnp.stack(outs, axis=1).reshape(bsz * WINDOW_SIZE, N_V, D_V),
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("sharp_decay", [False, True])
def test_wy_mode_32_steps_bounded_drift(sharp_decay):
    b_total = 8
    num_blocks = 1 + b_total * 4
    k_init = jax.random.split(jax.random.key(21), 2)
    init_conv = (
        jax.random.normal(k_init[0], (num_blocks, 3, DIM), dtype=jnp.float32) * 0.05
    )
    init_rec = (
        jax.random.normal(k_init[1], (num_blocks, N_V, D_K, D_V), dtype=jnp.float32)
        * 0.05
    )
    pool0 = _make_shared_pool(init_conv, init_rec)

    ckpt_indices = jnp.arange(1, num_blocks, dtype=jnp.int32).reshape(b_total, 4)
    state_indices = ckpt_indices[:, 0]
    cw, cb, a_log, dt_bias = _make_weights(seed=777, sharp_decay=sharp_decay)
    qsl = jnp.arange(0, b_total * WINDOW_SIZE + 1, WINDOW_SIZE, dtype=jnp.int32)
    dist = jnp.array([b_total, b_total, b_total], dtype=jnp.int32)
    end_s = jnp.int32(b_total)

    @functools.partial(jax.jit, donate_argnames=("states",), static_argnames=("prec",))
    def run_wy(qkv, b, a, states, ro, rm, mm, sl, prec):
        return spec_deferred_replay.run_spec_deferred_replay_batched(
            qkv,
            b,
            a,
            states,
            cw,
            cb,
            a_log,
            dt_bias,
            qsl,
            state_indices,
            ckpt_indices,
            ro,
            rm,
            mm,
            sl,
            end_s,
            mode="wy",
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D_K,
            d_v=D_V,
            is_shared=True,
            dot_precision=prec,
        )

    @functools.partial(jax.jit, donate_argnames=("states",))
    def run_stock(qkv, b, a, states, ro, sl):
        return wrapper.fused_conv1d_gdn(
            qkv,
            b,
            a,
            states,
            cw,
            cb,
            a_log,
            dt_bias,
            qsl,
            state_indices,
            dist,
            sl,
            read_offsets=ro,
            ckpt_indices=ckpt_indices,
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D_K,
            d_v=D_V,
            kernel_size=KERNEL_SIZE,
            num_spec_tokens=NUM_SPEC_TOKENS,
            recurrent_dtype=jnp.float32,
            conv_dtype=jnp.float32,
        )

    @jax.jit
    def run_fp32_step(qkv, b, a, conv_hist, rec_hist, ro):
        idx = jnp.arange(b_total)
        c_in = conv_hist[idx, ro]
        r_in = rec_hist[idx, ro]
        return _fp32_gdn_step(qkv, b, a, c_in, r_in, cw, cb, a_log, dt_bias)

    rng = np.random.default_rng(42)
    ro_trace = [rng.integers(0, 4, size=(b_total,), dtype=np.int32) for _ in range(32)]

    # Generate pure-FP32 exact reference across all 32 steps once.
    conv_hist = jnp.repeat(init_conv[ckpt_indices[:, 0]][:, None], 4, axis=1)
    rec_hist = jnp.repeat(init_rec[ckpt_indices[:, 0]][:, None], 4, axis=1)
    fp32_outs = []
    ro_np_ref = np.zeros((b_total,), dtype=np.int32)
    for step in range(32):
        qkv, b, a = _make_step_inputs(b_total * WINDOW_SIZE, seed=300 + step)
        conv_hist, rec_hist, o_fp32 = run_fp32_step(
            qkv, b, a, conv_hist, rec_hist, jnp.asarray(ro_np_ref, dtype=jnp.int32)
        )
        fp32_outs.append(o_fp32.reshape(b_total * WINDOW_SIZE, -1))
        ro_np_ref = ro_trace[step]

    results = {}
    for label, prec in (
        ("default", jax.lax.Precision.DEFAULT),
        ("highest", jax.lax.Precision.HIGHEST),
    ):
        st_ref = jax.device_put(jnp.array(pool0))
        st_cand = jax.device_put(jnp.array(pool0))
        meta_np = np.zeros((b_total,), dtype=np.int32)
        ro_np = np.zeros((b_total,), dtype=np.int32)
        seq_lens_np = np.full((b_total,), 16, dtype=np.int32)
        err_at_8 = 0.0
        err_at_32 = 0.0
        fp32_err_32 = 0.0
        for step in range(32):
            qkv, b, a = _make_step_inputs(b_total * WINDOW_SIZE, seed=300 + step)
            mm_np = (
                np.ones((b_total,), dtype=np.int32)
                if step == 31
                else np.zeros((b_total,), dtype=np.int32)
            )
            ro = jnp.asarray(ro_np, dtype=jnp.int32)
            sl = jnp.asarray(seq_lens_np, dtype=jnp.int32)
            st_ref, out_ref = run_stock(qkv, b, a, st_ref, ro, sl)
            st_cand, out_cand = run_wy(
                qkv,
                b,
                a,
                st_cand,
                ro,
                jnp.asarray(meta_np, dtype=jnp.int32),
                jnp.asarray(mm_np, dtype=jnp.int32),
                sl,
                prec,
            )
            o_ref = out_ref.astype(jnp.float32)
            o_fp32 = fp32_outs[step]
            o_cand = out_cand.reshape(b_total * WINDOW_SIZE, -1).astype(jnp.float32)
            rel_stock = float(
                jnp.max(jnp.abs(o_ref - o_cand))
                / jnp.maximum(jnp.max(jnp.abs(o_ref)), 1e-6)
            )
            rel_fp32 = float(
                jnp.max(jnp.abs(o_fp32 - o_cand))
                / jnp.maximum(jnp.max(jnp.abs(o_fp32)), 1e-6)
            )
            assert jnp.all(jnp.isfinite(o_cand))
            if step < 8:
                err_at_8 = max(err_at_8, rel_stock)
            err_at_32 = max(err_at_32, rel_stock)
            fp32_err_32 = max(fp32_err_32, rel_fp32)
            meta_np, ro_np, seq_lens_np = _advance_meta(
                meta_np, ro_np, ro_trace[step], seq_lens_np, mm_np, b_total
            )
        cand_rec = st_cand[ckpt_indices, :REC_GRANULES].reshape(
            b_total, WINDOW_SIZE, N_V, D_K, D_V
        )
        state_rel_32 = float(
            jnp.max(jnp.abs(rec_hist - cand_rec))
            / jnp.maximum(jnp.max(jnp.abs(rec_hist)), 1e-6)
        )
        results[label] = (err_at_8, err_at_32, fp32_err_32, state_rel_32)

    assert results["default"][1] < 2e-2
    assert results["default"][1] <= max(8e-3, 1.5 * results["default"][0])
    assert results["default"][3] < 2e-2
    assert results["highest"][2] < 1e-2  # bf16 output (~1 ULP)
    # Step 31 Bucket C materialization uses recurrent_gdn (bf16 dot_general ~3.3e-4).
    assert results["highest"][3] < 1e-3


@pytest.mark.tpu_test
@pytest.mark.parametrize("active_seqs", [1, 3, 7, 16, 17])
def test_odd_batch_sizes_and_nan_guard(active_seqs):
    total_seqs = active_seqs + 1  # Last row is padded (b0=0, NaN activations).
    num_blocks = 1 + active_seqs * 4
    k_init = jax.random.split(jax.random.key(30 + active_seqs), 2)
    init_conv = (
        jax.random.normal(k_init[0], (num_blocks, 3, DIM), dtype=jnp.float32) * 0.05
    )
    init_rec = (
        jax.random.normal(k_init[1], (num_blocks, N_V, D_K, D_V), dtype=jnp.float32)
        * 0.05
    )
    pool0 = _make_shared_pool(init_conv, init_rec)

    ckpt_np = np.zeros((total_seqs, 4), dtype=np.int32)
    ckpt_np[:active_seqs] = np.arange(1, num_blocks, dtype=np.int32).reshape(
        active_seqs, 4
    )
    ckpt_indices = jnp.asarray(ckpt_np, dtype=jnp.int32)
    state_indices = ckpt_indices[:, 0]

    qkv, b, a = _make_step_inputs(total_seqs * WINDOW_SIZE, seed=500 + active_seqs)
    qkv = qkv.at[active_seqs * WINDOW_SIZE :].set(jnp.nan)
    b = b.at[active_seqs * WINDOW_SIZE :].set(jnp.nan)
    a = a.at[active_seqs * WINDOW_SIZE :].set(jnp.nan)

    cw, cb, a_log, dt_bias = _make_weights(seed=600)
    qsl = jnp.arange(0, total_seqs * WINDOW_SIZE + 1, WINDOW_SIZE, dtype=jnp.int32)
    ro0 = jnp.zeros((total_seqs,), dtype=jnp.int32)
    rm0 = jnp.zeros((total_seqs,), dtype=jnp.int32)
    ro1 = jnp.array([(i % 4) for i in range(total_seqs)], dtype=jnp.int32)
    rm1 = jnp.ones((total_seqs,), dtype=jnp.int32)
    mm = jnp.zeros((total_seqs,), dtype=jnp.int32)
    sl0 = jnp.full((total_seqs,), 32, dtype=jnp.int32)
    sl1 = sl0 + ro1 + 1

    # First run with finite inactive tokens for clean stock reference.
    qkv_clean = qkv.at[active_seqs * WINDOW_SIZE :].set(0.0)
    b_clean = b.at[active_seqs * WINDOW_SIZE :].set(0.0)
    a_clean = a.at[active_seqs * WINDOW_SIZE :].set(0.0)
    run_stock = jax.jit(
        lambda s, ro_, sl_: wrapper.fused_conv1d_gdn(
            qkv_clean,
            b_clean,
            a_clean,
            s,
            cw,
            cb,
            a_log,
            dt_bias,
            qsl,
            state_indices,
            jnp.array([active_seqs, active_seqs, active_seqs], dtype=jnp.int32),
            sl_,
            read_offsets=ro_,
            ckpt_indices=ckpt_indices,
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D_K,
            d_v=D_V,
            kernel_size=KERNEL_SIZE,
            num_spec_tokens=NUM_SPEC_TOKENS,
            recurrent_dtype=jnp.float32,
            conv_dtype=jnp.float32,
        ),
        donate_argnames=("s",),
    )
    run_cand = jax.jit(
        lambda s, ro_, rm_, sl_: spec_deferred_replay.run_spec_deferred_replay_batched(
            qkv,
            b,
            a,
            s,
            cw,
            cb,
            a_log,
            dt_bias,
            qsl,
            state_indices,
            ckpt_indices,
            ro_,
            rm_,
            mm,
            sl_,
            jnp.int32(active_seqs),
            mode="rec",
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D_K,
            d_v=D_V,
            is_shared=True,
            zero_initialize_out=True,
        ),
        donate_argnames=("s",),
    )

    st_ref, out_ref0 = run_stock(jnp.array(pool0), ro0, sl0)
    st_cand, out_cand0 = run_cand(jnp.array(pool0), ro0, rm0, sl0)
    act_n = active_seqs * WINDOW_SIZE
    out_cand0_act = out_cand0.reshape(total_seqs * WINDOW_SIZE, -1)[:act_n]
    assert jnp.all(jnp.isfinite(out_cand0_act))
    assert (
        float(
            jnp.max(
                jnp.abs(
                    out_cand0_act.astype(jnp.float32)
                    - out_ref0[:act_n].astype(jnp.float32)
                )
            )
        )
        < 5e-3
    )

    # Step 1 exercises Bucket A + partial-tile Bucket B with padded-row NaNs.
    st_ref, out_ref1 = run_stock(st_ref, ro1, sl1)
    st_cand, out_cand1 = run_cand(st_cand, ro1, rm1, sl1)
    out_cand1_act = out_cand1.reshape(total_seqs * WINDOW_SIZE, -1)[:act_n]
    assert jnp.all(jnp.isfinite(out_cand1_act))
    assert (
        float(
            jnp.max(
                jnp.abs(
                    out_cand1_act.astype(jnp.float32)
                    - out_ref1[:act_n].astype(jnp.float32)
                )
            )
        )
        < 5e-3
    )
    # Slot 0 (null slot) must remain byte-identical even with NaNs in inactive rows.
    assert jnp.array_equal(st_cand[0].view(jnp.int16), pool0[0].view(jnp.int16))
    assert jnp.all(jnp.isfinite(st_cand))


@pytest.mark.tpu_test
def test_wide_qkv_n13e_compat():
    b_total = 8
    num_blocks = 1 + b_total * 4
    k_init = jax.random.split(jax.random.key(88), 2)
    pool0 = _make_shared_pool(
        jax.random.normal(k_init[0], (num_blocks, 3, DIM), dtype=jnp.float32) * 0.05,
        jax.random.normal(k_init[1], (num_blocks, N_V, D_K, D_V), dtype=jnp.float32)
        * 0.05,
    )
    qkv_wide, b, a = _make_step_inputs(b_total * WINDOW_SIZE, seed=701, qkv_cols=8192)
    qkv_narrow = qkv_wide[:, :DIM]
    cw, cb, a_log, dt_bias = _make_weights(seed=702)
    ckpt_indices = jnp.arange(1, num_blocks, dtype=jnp.int32).reshape(b_total, 4)
    state_indices = ckpt_indices[:, 0]
    qsl = jnp.arange(0, b_total * WINDOW_SIZE + 1, WINDOW_SIZE, dtype=jnp.int32)
    ro0 = jnp.zeros((b_total,), dtype=jnp.int32)
    rm0 = jnp.zeros((b_total,), dtype=jnp.int32)
    ro1 = jnp.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=jnp.int32)
    rm1 = jnp.ones((b_total,), dtype=jnp.int32)
    mm = jnp.zeros((b_total,), dtype=jnp.int32)
    sl = jnp.full((b_total,), 32, dtype=jnp.int32)
    end_s = jnp.int32(b_total)

    @functools.partial(jax.jit, donate_argnames=("s",))
    def _run(q_in, s, ro_, rm_):
        return spec_deferred_replay.run_spec_deferred_replay_batched(
            q_in,
            b,
            a,
            s,
            cw,
            cb,
            a_log,
            dt_bias,
            qsl,
            state_indices,
            ckpt_indices,
            ro_,
            rm_,
            mm,
            sl,
            end_s,
            mode="rec",
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D_K,
            d_v=D_V,
            is_shared=True,
        )

    st_narrow, out_narrow0 = _run(qkv_narrow, jnp.array(pool0), ro0, rm0)
    st_wide, out_wide0 = _run(qkv_wide, jnp.array(pool0), ro0, rm0)
    assert jnp.array_equal(out_narrow0.view(jnp.uint16), out_wide0.view(jnp.uint16))
    st_narrow, out_narrow1 = _run(qkv_narrow, st_narrow, ro1, rm1)
    st_wide, out_wide1 = _run(qkv_wide, st_wide, ro1, rm1)
    assert jnp.array_equal(out_narrow1.view(jnp.uint16), out_wide1.view(jnp.uint16))
    assert jnp.array_equal(st_narrow.view(jnp.uint32), st_wide.view(jnp.uint32))


@pytest.mark.tpu_test
def test_hbm_donation_and_vmem_budget():
    b_total = 16
    num_blocks = 1 + b_total * 4
    k_init = jax.random.split(jax.random.key(91), 2)
    pool0 = _make_shared_pool(
        jax.random.normal(k_init[0], (num_blocks, 3, DIM), dtype=jnp.float32) * 0.05,
        jax.random.normal(k_init[1], (num_blocks, N_V, D_K, D_V), dtype=jnp.float32)
        * 0.05,
    )
    qkv, b, a = _make_step_inputs(b_total * WINDOW_SIZE, seed=92)
    cw, cb, a_log, dt_bias = _make_weights(seed=93)
    ckpt_indices = jnp.arange(1, num_blocks, dtype=jnp.int32).reshape(b_total, 4)
    state_indices = ckpt_indices[:, 0]
    qsl = jnp.arange(0, b_total * WINDOW_SIZE + 1, WINDOW_SIZE, dtype=jnp.int32)
    ro = jnp.array([i % 4 for i in range(b_total)], dtype=jnp.int32)
    rm = jnp.ones((b_total,), dtype=jnp.int32)
    mm = jnp.zeros((b_total,), dtype=jnp.int32)
    sl = jnp.full((b_total,), 32, dtype=jnp.int32)
    end_s = jnp.int32(b_total)

    tpu_info = pltpu.get_tpu_info()
    vmem_budget = int(0.90 * tpu_info.vmem_capacity_bytes)
    assert vmem_budget <= 64 * 1024 * 1024

    for mode in ("wy", "rec"):
        fn = functools.partial(
            jax.jit,
            donate_argnames=("s",),
        )(
            lambda s, _m=mode: spec_deferred_replay.run_spec_deferred_replay_batched(
                qkv,
                b,
                a,
                s,
                cw,
                cb,
                a_log,
                dt_bias,
                qsl,
                state_indices,
                ckpt_indices,
                ro,
                rm,
                mm,
                sl,
                end_s,
                mode=_m,
                n_kq=N_KQ,
                n_v=N_V,
                d_k=D_K,
                d_v=D_V,
                is_shared=True,
            )
        )
        compiled = fn.lower(pool0).compile()
        mem = compiled.memory_analysis()
        # Donated states must not duplicate the full pool in temp HBM.
        pool_bytes = int(np.prod(pool0.shape)) * 4
        assert mem.temp_size_in_bytes < pool_bytes // 2, (
            f"mode={mode}: temp_size_in_bytes={mem.temp_size_in_bytes} >= "
            f"half pool={pool_bytes // 2}"
        )
        hlo = compiled.as_text()
        assert "input_output_alias" in hlo or "must-alias" in hlo


@pytest.mark.tpu_test
@pytest.mark.parametrize("mode", ["rec", "wy"])
def test_two_pipe_high_batch_regime(mode):
    """Exercise num_seqs > 16 (2-pipe _acc + _rej + _mat) end-to-end on TPU."""
    b_total = 18
    active = 17
    num_blocks = 1 + active * 4
    k_init = jax.random.split(jax.random.key(111), 2)
    pool0 = _make_shared_pool(
        jax.random.normal(k_init[0], (num_blocks, 3, DIM), dtype=jnp.float32) * 0.05,
        jax.random.normal(k_init[1], (num_blocks, N_V, D_K, D_V), dtype=jnp.float32)
        * 0.05,
    )
    ckpt_np = np.zeros((b_total, 4), dtype=np.int32)
    ckpt_np[:active] = np.arange(1, num_blocks, dtype=np.int32).reshape(active, 4)
    ckpt_indices = jnp.asarray(ckpt_np, dtype=jnp.int32)
    state_indices = ckpt_indices[:, 0]
    cw, cb, a_log, dt_bias = _make_weights(seed=112)
    qsl = jnp.arange(0, b_total * WINDOW_SIZE + 1, WINDOW_SIZE, dtype=jnp.int32)
    dist = jnp.array([active, active, active], dtype=jnp.int32)
    end_s = jnp.int32(active)

    @functools.partial(jax.jit, donate_argnames=("s",))
    def run_cand(qkv, b, a, s, ro, rm, mm, sl):
        return spec_deferred_replay.run_spec_deferred_replay_batched(
            qkv,
            b,
            a,
            s,
            cw,
            cb,
            a_log,
            dt_bias,
            qsl,
            state_indices,
            ckpt_indices,
            ro,
            rm,
            mm,
            sl,
            end_s,
            mode=mode,
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D_K,
            d_v=D_V,
            is_shared=True,
            zero_initialize_out=True,
        )

    @functools.partial(jax.jit, donate_argnames=("s",))
    def run_stock(qkv, b, a, s, ro, sl):
        return wrapper.fused_conv1d_gdn(
            qkv,
            b,
            a,
            s,
            cw,
            cb,
            a_log,
            dt_bias,
            qsl,
            state_indices,
            dist,
            sl,
            read_offsets=ro,
            ckpt_indices=ckpt_indices,
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D_K,
            d_v=D_V,
            kernel_size=KERNEL_SIZE,
            num_spec_tokens=NUM_SPEC_TOKENS,
            recurrent_dtype=jnp.float32,
            conv_dtype=jnp.float32,
        )

    st_ref = jax.device_put(jnp.array(pool0))
    st_cand = jax.device_put(jnp.array(pool0))
    meta_np = np.zeros((b_total,), dtype=np.int32)
    ro_np = np.zeros((b_total,), dtype=np.int32)
    sl_np = np.full((b_total,), 32, dtype=np.int32)
    sl_np[0] = WINDOW_SIZE  # Bucket C has_init=False on step 0

    for step in range(4):
        qkv, b, a = _make_step_inputs(b_total * WINDOW_SIZE, seed=200 + step)
        if step == 3:
            mm_np = np.ones((b_total,), dtype=np.int32)
        else:
            mm_np = np.zeros((b_total,), dtype=np.int32)
            mm_np[1] = 1  # Mix Bucket C into every step
        ro = jnp.asarray(ro_np, dtype=jnp.int32)
        rm = jnp.asarray(meta_np, dtype=jnp.int32)
        mm = jnp.asarray(mm_np, dtype=jnp.int32)
        sl = jnp.asarray(sl_np, dtype=jnp.int32)
        st_ref, out_ref = run_stock(qkv, b, a, st_ref, ro, sl)
        st_cand, out_cand = run_cand(qkv, b, a, st_cand, ro, rm, mm, sl)
        act_n = active * WINDOW_SIZE
        c_act = out_cand.reshape(b_total * WINDOW_SIZE, -1)[:act_n].astype(jnp.float32)
        r_act = out_ref[:act_n].astype(jnp.float32)
        assert jnp.all(jnp.isfinite(c_act))
        if mode == "rec":
            assert float(jnp.max(jnp.abs(c_act - r_act))) < 5e-3
        else:
            assert float(jnp.max(jnp.abs(c_act - r_act))) < 0.04
        next_ro = np.array([(s + step + 1) % 4 for s in range(b_total)], dtype=np.int32)
        meta_np, ro_np, sl_np = _advance_meta(
            meta_np, ro_np, next_ro, sl_np, mm_np, active
        )

    assert jnp.array_equal(st_cand[0].view(jnp.uint32), pool0[0].view(jnp.uint32))
    assert float(jnp.max(jnp.abs(st_cand[1:] - st_ref[1:]))) < (
        5e-3 if mode == "rec" else 0.03
    )
