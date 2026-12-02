"""N15a 2-D activation input regression tests for spec_deferred_replay."""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.gdn.v3 import config as gdn_config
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


def _make_weights():
    keys = jax.random.split(jax.random.key(123), 5)
    rec_g = (_N_V * _D_K * _D_V) // 128
    conv_g = ((_K_SIZE - 1) * _DIM) // 128
    pool = (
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
    return pool, cw, cb, a_log, dt_bias


def _make_batch(
    M: int,
    num_seqs: int,
    decode_seqs: int,
    prefill_lens: list[int],
    *,
    q_lens_override: list[int] | None = None,
    qkv_cols: int = 8192,
    dtype=jnp.bfloat16,
    seed: int = 7,
):
    q_lens = np.zeros(num_seqs, dtype=np.int32)
    r_meta = np.zeros(num_seqs, dtype=np.int32)
    must_mat = np.zeros(num_seqs, dtype=np.int32)
    r_offs = np.zeros(num_seqs, dtype=np.int32)
    seq_lens = np.full(num_seqs, 64, dtype=np.int32)

    for i in range(decode_seqs):
        q_lens[i] = q_lens_override[i] if q_lens_override is not None else 4
        if q_lens[i] == 4:
            r_offs[i] = (i * 7) % 4
        else:
            must_mat[i] = 1
    for idx, pl_len in enumerate(prefill_lens):
        s = decode_seqs + idx
        q_lens[s] = pl_len
        seq_lens[s] = pl_len

    qsl = np.zeros(num_seqs + 1, dtype=np.int32)
    np.cumsum(q_lens, out=qsl[1:])
    assert qsl[-1] <= M

    state_indices = np.arange(num_seqs, dtype=np.int32) * 5 + 1
    ckpt_indices = np.stack([state_indices + j for j in range(4)], axis=1)
    dist = np.array(
        [decode_seqs, decode_seqs, decode_seqs + len(prefill_lens)], dtype=np.int32
    )

    keys = jax.random.split(jax.random.key(seed), 3)
    # Keep q, k bounded so unnormalized recurrence never overflows in tests.
    qkv = (jax.random.normal(keys[0], (M, qkv_cols), dtype=jnp.float32) * 0.03).astype(
        dtype
    )
    b = (jax.random.normal(keys[1], (M, _N_V), dtype=jnp.float32) * 0.1).astype(dtype)
    a = (jax.random.normal(keys[2], (M, _N_V), dtype=jnp.float32) * 0.1).astype(dtype)
    return (
        qkv,
        b,
        a,
        jnp.array(qsl),
        jnp.array(state_indices),
        jnp.array(dist),
        jnp.array(seq_lens),
        jnp.array(r_offs),
        jnp.array(ckpt_indices),
        jnp.array(r_meta),
        jnp.array(must_mat),
    )


def test_n15a_hlo_2d_operands(monkeypatch):
    """Verify spec_deferred_replay_rec receives 2-D bf16 qkv and sliced b/a in HLO."""
    _require_tpu()
    monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", "rec")
    pool, cw, cb, a_log, dt_bias = _make_weights()

    def _compile_hlo(M: int, ns: int, ds: int, pls: list[int]) -> str:
        (
            qkv,
            b,
            a,
            qsl,
            si,
            dist,
            sl,
            ro,
            ck,
            rm,
            mm,
        ) = _make_batch(M, ns, ds, pls, qkv_cols=8192, dtype=jnp.bfloat16)

        @jax.jit
        def _fn(qkv_, b_, a_, pool_, qsl_, si_, dist_, sl_, ro_, ck_, rm_, mm_):
            return gdn_wrapper.fused_conv1d_gdn(
                qkv_,
                b_,
                a_,
                pool_,
                cw,
                cb,
                a_log,
                dt_bias,
                qsl_,
                si_,
                dist_,
                sl_,
                read_offsets=ro_,
                ckpt_indices=ck_,
                replay_meta=rm_,
                must_materialize=mm_,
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

        return (
            _fn.lower(qkv, b, a, pool, qsl, si, dist, sl, ro, ck, rm, mm)
            .compile()
            .as_text()
        )

    for M, ns, ds, pls, exp_ba_rows in [
        (512, 128, 128, [], 512),
        (16384, 65, 64, [8001], 272),
    ]:
        hlo = _compile_hlo(M, ns, ds, pls)
        dr_calls = [
            line
            for line in hlo.splitlines()
            if "spec_deferred_replay_rec" in line and "custom-call(" in line
        ]
        assert len(dr_calls) == 1, (
            f"Expected 1 replay call for M={M}, got {len(dr_calls)}"
        )
        olc = (
            dr_calls[0]
            .split("operand_layout_constraints=")[1]
            .split(", output_to_operand_aliasing=")[0]
        )
        assert f"f32[{M},1,{_DIM}]" not in olc
        assert f"f32[{M},1,128]" not in olc
        assert f"bf16[{M},8192]{{1,0}}" in olc
        ba_matches = re.findall(rf"bf16\[{exp_ba_rows},256\]\{{1,0\}}", olc)
        assert len(ba_matches) == 1, f"Expected 1x bf16[{exp_ba_rows},256] in {olc}"


@pytest.mark.parametrize(
    "M,q_lens,qkv_cols,dtype,atol",
    [
        (20, [3, 4, 4, 2, 4], 5120, jnp.bfloat16, 2e-2),
        (24, [1, 4, 2, 4, 4, 3], 8192, jnp.bfloat16, 2e-2),
        (32, [4, 3, 4, 1, 4, 4, 2, 4], 8192, jnp.float32, 1e-4),
    ],
)
def test_n15a_2d_unaligned_and_wide_qkv_matches_per_seq(
    monkeypatch, M, q_lens, qkv_cols, dtype, atol
):
    """Verify 2-D replay matches per_seq on unaligned r_base, N13e wide qkv, and f32."""
    _require_tpu()
    pool, cw, cb, a_log, dt_bias = _make_weights()
    ns = len(q_lens)
    qkv, b, a, qsl, si, dist, sl, ro, ck, rm, mm = _make_batch(
        M,
        ns,
        ns,
        [],
        q_lens_override=q_lens,
        qkv_cols=qkv_cols,
        dtype=dtype,
        seed=19 + M,
    )

    def _run(mode: str):
        monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", mode)

        @jax.jit
        def _fn(pool_):
            return gdn_wrapper.fused_conv1d_gdn(
                qkv,
                b,
                a,
                pool_,
                cw,
                cb,
                a_log,
                dt_bias,
                qsl,
                si,
                dist,
                sl,
                read_offsets=ro,
                ckpt_indices=ck,
                replay_meta=rm,
                must_materialize=mm,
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

        out_pool, out = _fn(pool.copy())
        jax.block_until_ready(out)
        return np.asarray(out, dtype=np.float32), np.asarray(out_pool, dtype=np.float32)

    out_rec, pool_rec = _run("rec")
    out_ref, _ = _run("off")

    active_tokens = int(qsl[-1])
    assert not np.any(np.isnan(out_rec[:active_tokens]))
    assert not np.any(np.isnan(pool_rec))
    np.testing.assert_allclose(
        out_rec[:active_tokens], out_ref[:active_tokens], atol=atol, rtol=1e-2
    )
