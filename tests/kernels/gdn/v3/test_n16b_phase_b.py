"""N16b Phase B tests: 1-pass MXU dr4 _rec_step_per_seq accuracy & replay parity."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import config as gdn_config
from vllm_torchtpu.kernels.gdn.v3 import spec_deferred_replay as sdr
from vllm_torchtpu.kernels.gdn.v3 import wrapper as gdn_wrapper

_N_KQ = 8
_N_V = 24
_D_K = 128
_D_V = 128
_DIM = 2 * _N_KQ * _D_K + _N_V * _D_V
_K_SIZE = 4
_POOL_BLOCKS = 680


def _require_tpu():
    if jax.default_backend() != "tpu":
        pytest.skip("TPU backend required")


def _fp64_gdn_step(q_seq, k_seq, v_seq, g_log_seq, beta_seq, s_init):
    q = np.asarray(q_seq, dtype=np.float64)
    k = np.asarray(k_seq, dtype=np.float64)
    v = np.asarray(v_seq, dtype=np.float64)
    gl = np.asarray(g_log_seq[0], dtype=np.float64)[:, :_N_V].T
    bt = np.asarray(beta_seq[0], dtype=np.float64)[:, :_N_V].T
    s = np.asarray(s_init, dtype=np.float64).copy()
    k_rep = np.repeat(k, _N_V // _N_KQ, axis=0)
    q_rep = np.repeat(q, _N_V // _N_KQ, axis=0)
    chunk = k.shape[1]
    outs = np.zeros((chunk, _N_V, _D_V), dtype=np.float64)
    for t in range(chunk):
        s *= np.exp(gl[:, t])[:, None, None]
        p = np.einsum("hd,hde->he", k_rep[:, t], s)
        vn = bt[:, t : t + 1] * (v[:, t] - p)
        s += k_rep[:, t, :, None] * vn[:, None, :]
        outs[t] = np.einsum("hd,hde->he", q_rep[:, t], s)
    return outs, s


@pytest.mark.parametrize("case", ["normal_10step", "sharp_g45"])
def test_rec_step_dr4_mxu_matches_fp64(case):
    _require_tpu()
    gdn_cfg = SimpleNamespace(
        num_kq_heads=_N_KQ,
        num_v_heads=_N_V,
        v_per_kq_head=_N_V // _N_KQ,
        kq_head_dim=_D_K,
        v_head_dim=_D_V,
    )

    def _run(q, k, v, gl, bt, s0):
        def _kern(qr, kr, vr, glr, btr, sr, or_, ser):
            o, se = sdr._rec_step_per_seq(
                qr[...],
                kr[...],
                vr[...],
                glr[...],
                btr[...],
                sr,
                None,
                None,
                gdn_cfg,
                head_chunk=8,
                compute_out=True,
                return_state=True,
            )
            or_[...] = o
            ser[...] = se

        return pl.pallas_call(
            _kern,
            out_shape=(
                jax.ShapeDtypeStruct((4, _N_V, _D_V), jnp.float32),
                jax.ShapeDtypeStruct((_N_V, _D_K, _D_V), jnp.float32),
            ),
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM) for _ in range(6)],
            out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM) for _ in range(2)],
        )(q, k, v, gl, bt, s0)

    jrun = jax.jit(_run)
    rng = np.random.default_rng(7)
    steps = 10 if case == "normal_10step" else 1
    s_scale = 0.5 if case == "normal_10step" else 2.0
    s_f32 = jnp.array(rng.normal(0, s_scale, (_N_V, _D_K, _D_V)).astype(np.float32))
    s_64 = np.asarray(s_f32, dtype=np.float64)

    for _ in range(steps):
        q = jnp.array(rng.normal(0, 0.3, (_N_KQ, 4, _D_K)).astype(np.float32))
        k = rng.normal(0, 1.0, (_N_KQ, 4, _D_K))
        k = jnp.array(
            (k / np.linalg.norm(k, axis=-1, keepdims=True)).astype(np.float32)
        )
        v = jnp.array(rng.normal(0, 0.5, (_N_V, 4, _D_V)).astype(np.float32))
        if case == "sharp_g45":
            gl_arr = np.broadcast_to(
                np.array([[[-1.0], [-45.0], [-0.2], [-45.0]]], dtype=np.float32),
                (1, 4, 128),
            ).copy()
        else:
            gl_arr = (-rng.uniform(0.01, 0.25, (1, 4, 128))).astype(np.float32)
        gl = jnp.array(gl_arr)
        bt = jnp.array(rng.uniform(0.1, 0.99, (1, 4, 128)).astype(np.float32))
        o_tpu, s_f32 = jrun(q, k, v, gl, bt, s_f32)
        o_64, s_64 = _fp64_gdn_step(q, k, v, gl, bt, s_64)
        o_rel = float(
            np.linalg.norm(np.asarray(o_tpu, dtype=np.float64) - o_64)
            / max(1e-12, np.linalg.norm(o_64))
        )
        s_rel = float(
            np.linalg.norm(np.asarray(s_f32, dtype=np.float64) - s_64)
            / max(1e-12, np.linalg.norm(s_64))
        )
        assert o_rel < 5e-3, f"out_rel={o_rel} >= 5e-3"
        assert s_rel < 5e-3, f"st_rel={s_rel} >= 5e-3"


def test_rec_step_dr4_rlen_zero_preserves_state():
    _require_tpu()
    gdn_cfg = SimpleNamespace(
        num_kq_heads=_N_KQ,
        num_v_heads=_N_V,
        v_per_kq_head=_N_V // _N_KQ,
        kq_head_dim=_D_K,
        v_head_dim=_D_V,
    )

    def _run(k, v, gl, bt, s0, rlen):
        def _kern(kr, vr, glr, btr, sr, rlr, ser):
            _, se = sdr._rec_step_per_seq(
                None,
                kr[...],
                vr[...],
                glr[...],
                btr[...],
                sr,
                None,
                None,
                gdn_cfg,
                head_chunk=8,
                compute_out=False,
                rlen_scalar=rlr[0],
                return_state=True,
            )
            ser[...] = se

        return pl.pallas_call(
            _kern,
            out_shape=jax.ShapeDtypeStruct((_N_V, _D_K, _D_V), jnp.float32),
            grid=(1,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        )(k, v, gl, bt, s0, rlen)

    rng = np.random.default_rng(11)
    k = jnp.array(rng.normal(0, 0.2, (_N_KQ, 3, _D_K)).astype(np.float32))
    v = jnp.array(rng.normal(0, 0.5, (_N_V, 3, _D_V)).astype(np.float32))
    gl = jnp.array((-rng.uniform(0.01, 0.5, (1, 3, 128))).astype(np.float32))
    bt = jnp.array(rng.uniform(0.1, 0.9, (1, 3, 128)).astype(np.float32))
    s0 = jnp.array(rng.normal(0, 0.3, (_N_V, _D_K, _D_V)).astype(np.float32))
    se = _run(k, v, gl, bt, s0, jnp.array([0], dtype=jnp.int32))
    np.testing.assert_array_equal(np.asarray(se), np.asarray(s0))


def test_n16b_phase_b_mixed_replay_matches_per_seq(monkeypatch):
    _require_tpu()
    B = 32
    M = B * 4
    keys = jax.random.split(jax.random.key(99), 8)
    rec_g = (_N_V * _D_K * _D_V) // 128
    conv_g = ((_K_SIZE - 1) * _DIM) // 128
    pool0 = (
        jax.random.normal(
            keys[0], (_POOL_BLOCKS, rec_g + conv_g, 1, 128), dtype=jnp.float32
        )
        * 0.02
    )
    cw = (
        jax.random.normal(keys[1], (_DIM, 1, _K_SIZE), dtype=jnp.float32) * 0.05
    ).astype(jnp.bfloat16)
    cb = (jax.random.normal(keys[2], (_DIM,), dtype=jnp.float32) * 0.02).astype(
        jnp.bfloat16
    )
    a_log = jax.random.uniform(
        keys[3], (_N_V,), dtype=jnp.float32, minval=-2.0, maxval=0.0
    )
    dt_bias = jax.random.uniform(
        keys[4], (_N_V,), dtype=jnp.float32, minval=-0.5, maxval=0.5
    )

    q_lens = np.full(B, 4, dtype=np.int32)
    q_lens[5] = 2
    qsl = np.zeros(B + 1, dtype=np.int32)
    np.cumsum(q_lens, out=qsl[1:])
    si = np.arange(B, dtype=np.int32) * 5 + 1
    ck = np.stack([si + j for j in range(4)], axis=1)
    dist = np.array([B, B, B], dtype=np.int32)
    seq_lens = np.full(B, 64, dtype=np.int32)
    r_offs = np.zeros(B, dtype=np.int32)
    must_mat = np.array([1 if q_lens[i] != 4 else 0 for i in range(B)], dtype=np.int32)

    qkv0 = (jax.random.normal(keys[5], (M, 8192), dtype=jnp.float32) * 0.03).astype(
        jnp.bfloat16
    )
    b0 = (jax.random.normal(keys[6], (M, _N_V), dtype=jnp.float32) * 0.1).astype(
        jnp.bfloat16
    )
    a0 = (jax.random.normal(keys[7], (M, _N_V), dtype=jnp.float32) * 0.1).astype(
        jnp.bfloat16
    )

    def _step(mode, pool_in, q_in, b_in, a_in, r_meta, mm, ql):
        monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", mode)
        return gdn_wrapper.fused_conv1d_gdn(
            q_in,
            b_in,
            a_in,
            pool_in,
            cw,
            cb,
            a_log,
            dt_bias,
            jnp.array(ql),
            jnp.array(si),
            jnp.array(dist),
            jnp.array(seq_lens),
            read_offsets=jnp.array(r_offs),
            ckpt_indices=jnp.array(ck),
            replay_meta=jnp.array(r_meta),
            must_materialize=jnp.array(mm),
            n_kq=_N_KQ,
            n_v=_N_V,
            d_k=_D_K,
            d_v=_D_V,
            kernel_size=_K_SIZE,
            num_spec_tokens=3,
            recurrent_dtype=jnp.float32,
            conv_dtype=jnp.float32,
            attention_mode=gdn_config.AttentionMode.GDN,
            batched_only=False,
            prefill_only=False,
        )

    # Step 0 populates ckpt[1] replay slabs; Step 1 exercises mixed replay.
    st_ref0, _ = _step(
        "off", pool0.copy(), qkv0, b0, a0, np.zeros(B, np.int32), must_mat, qsl
    )
    st_rec0, _ = _step(
        "rec", pool0.copy(), qkv0, b0, a0, np.zeros(B, np.int32), must_mat, qsl
    )
    qsl1 = np.arange(B + 1, dtype=np.int32) * 4
    r_meta1 = np.array(
        [(i % 3) + 1 if (i % 3 == 0) else 0 for i in range(B)], dtype=np.int32
    )
    mm1 = np.zeros(B, dtype=np.int32)
    _, out_ref = _step("off", st_ref0, qkv0, b0, a0, r_meta1, mm1, qsl1)
    _, out_rec = _step("rec", st_rec0, qkv0, b0, a0, r_meta1, mm1, qsl1)
    jax.block_until_ready((out_ref, out_rec))

    out_diff = float(
        jnp.max(jnp.abs(out_ref.astype(jnp.float32) - out_rec.astype(jnp.float32)))
    )
    assert out_diff < 2e-2, f"out_diff={out_diff} >= 2e-2"
    assert not bool(jnp.isnan(out_rec).any())
