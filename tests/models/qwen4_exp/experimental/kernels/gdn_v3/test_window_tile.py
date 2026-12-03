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
"""CPU unit tests for VLLM_TPU_GDN_WINDOW_TILE and window_tile.py."""

import dataclasses
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import (
    compute_conv1d,
    compute_gdn,
    config,
    memory_ref,
    vmem_ldst,
    window_tile,
    wrapper,
)

D, KS, LANES = 128, 4, 128
F32 = jnp.dtype(jnp.float32)
BF16 = jnp.dtype(jnp.bfloat16)
U32 = jnp.dtype(jnp.uint32)


def _q38_tp8_plan(*, window_log: bool = False) -> config.StateSourcePlan:
    """Qwen3.8-Flash TP8 NHD FP32 pool plan (n_kq=2, n_v=6, dim=1280, rows=10)."""
    plan = config.StateSourcePlan(
        stride=1,
        conv=config.StateRegion(0, 1, 384, 16, F32, 1, 15),
        recurrent=config.StateRegion(0, 1, 0, 384, F32, 2, 768),
    )
    if window_log:
        plan = dataclasses.replace(
            plan,
            log=config.StateRegion(0, 1, 400, 14, F32, 2, 27),
            log_conv=config.StateRegion(0, 1, 414, 15, F32, 1, 15),
        )
    return plan


def _aligned_plan(*, conv_dtype=BF16, rec_dtype=U32) -> config.StateSourcePlan:
    """8-row aligned pool plan (n_kq=2, n_v=4, dim=1024, rows=8, 128-lane pool)."""
    # Recurrent: 4 heads * 128 rows; uint32 packs 2 bf16 rows -> 64 rows/head = 256.
    rec_rows = 256 if rec_dtype == U32 else 512
    conv_rows = 3 * 8  # 24 typed rows of 128 lanes
    # Store raw pool as f32 [num_blocks, block_rows, 128]:
    # bf16 view doubles row count (12 f32 rows = 24 bf16 rows).
    conv_nrows = 12 if conv_dtype == BF16 else 24
    return config.StateSourcePlan(
        stride=1,
        conv=config.StateRegion(0, 1, rec_rows, conv_nrows, conv_dtype, 1, conv_rows),
        recurrent=config.StateRegion(0, 1, 0, rec_rows, rec_dtype, 1, rec_rows),
    )


def _cfg(
    *,
    n_kq: int = 2,
    n_v: int = 6,
    window_size: int = 3,
    tile_size: int = 2,
    plan: config.StateSourcePlan | None = None,
    mode: config.GDNMode = config.GDNMode.BATCHED,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    window_log: bool = False,
) -> config.GDNConfig:
    dim = (2 * n_kq + n_v) * D
    return config.GDNConfig(
        mode=mode,
        dtypes=config.Dtypes(
            act_in=F32, act_out=BF16, compute=F32, recurrent_state=F32, conv_state=F32
        ),
        batch_size=tile_size * window_size,
        dim_size=dim,
        kernel_size=KS,
        tile_size=tile_size,
        num_kq_heads=n_kq,
        num_v_heads=n_v,
        kq_head_dim=D,
        v_head_dim=D,
        attention_mode=attention_mode,
        state_plan=plan,
        window_size=window_size,
        window_verify=True,
        checkpoint_mode=(
            config.CheckpointMode.LOG if window_log else config.CheckpointMode.SELECT
        ),
        log_positions=window_size - 1 if window_log else 0,
    )


# --------------------------------------------------------------------------
# Eligibility and scratch sizing (TP8 Flash rows=10 -> padded 16, aligned 8).
# --------------------------------------------------------------------------


def test_window_tile_supported_q38_tp8_nhd_fp32():
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    plan = _q38_tp8_plan()
    source_shape = (16, 400, 256)
    with use_abstract_mesh(mesh):
        cfg = _cfg(n_kq=2, n_v=6, window_size=3, plan=plan)
        assert cfg.window_tile_rows == 16  # 10 rows padded to multiple of 8
        assert window_tile.supported(cfg, source_shape, F32)

        # Window size 4 (num_spec=3) also supported.
        cfg4 = _cfg(n_kq=2, n_v=6, window_size=4, plan=plan)
        assert window_tile.supported(cfg4, source_shape, F32)

        # LOG mode is refused (window_tile is SELECT-mode only).
        cfg_log = _cfg(
            n_kq=2,
            n_v=6,
            window_size=4,
            plan=_q38_tp8_plan(window_log=True),
            window_log=True,
        )
        assert not window_tile.supported(cfg_log, (16, 430, 256), F32)

        # Window size 1, PER_SEQ, KDA, and unaligned BF16 conv are refused.
        assert not window_tile.supported(
            _cfg(n_kq=2, n_v=6, window_size=1, plan=plan), source_shape, F32
        )
        assert not window_tile.supported(
            _cfg(n_kq=2, n_v=6, window_size=3, plan=plan, mode=config.GDNMode.PER_SEQ),
            source_shape,
            F32,
        )
        assert not window_tile.supported(
            _cfg(
                n_kq=2,
                n_v=6,
                window_size=3,
                plan=plan,
                attention_mode=config.AttentionMode.KDA,
            ),
            source_shape,
            F32,
        )
        bf16_conv_plan = dataclasses.replace(
            plan, conv=dataclasses.replace(plan.conv, view_dtype=BF16)
        )
        assert not window_tile.supported(
            _cfg(n_kq=2, n_v=6, window_size=3, plan=bf16_conv_plan),
            source_shape,
            F32,
        )


def test_window_tile_supported_aligned_bf16_and_fp32():
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        for conv_dt, rec_dt in ((BF16, U32), (F32, F32)):
            plan = _aligned_plan(conv_dtype=conv_dt, rec_dtype=rec_dt)
            cfg = _cfg(n_kq=2, n_v=4, window_size=3, plan=plan)
            assert cfg.window_tile_rows == 8
            pool_rows = plan.conv.row0 + plan.conv.nrows
            assert window_tile.supported(cfg, (16, pool_rows, 128), F32)


# --------------------------------------------------------------------------
# Lowering tests: VLLM_TPU_GDN_WINDOW_TILE + VLLM_TPU_GDN_LEAN_GLUE3 combo.
# --------------------------------------------------------------------------


def _lower_q38_window_tile(
    *,
    num_spec: int = 2,
    window_tile_mode: bool | None = None,
    lean_glue: bool | None = None,
    window_log: bool = False,
) -> str:
    w = num_spec + 1
    num_seqs = 8
    rows = num_seqs * w
    dim = 1280
    plan = _q38_tp8_plan(window_log=window_log)
    pool_rows = (
        plan.log_conv.row0 + plan.log_conv.nrows
        if plan.log_conv is not None
        else plan.conv.row0 + plan.conv.nrows
    )
    pool = jax.ShapeDtypeStruct((num_seqs * w + 1, pool_rows, 256), F32)
    qkv = jax.ShapeDtypeStruct((rows, dim), BF16)
    b = jax.ShapeDtypeStruct((rows, 6), BF16)
    a = jax.ShapeDtypeStruct((rows, 6), BF16)
    conv_w = jax.ShapeDtypeStruct((KS, 1, dim), F32)
    a_log = jax.ShapeDtypeStruct((6,), F32)
    dt_bias = jax.ShapeDtypeStruct((6,), F32)
    q_loc = jax.ShapeDtypeStruct((num_seqs + 1,), jnp.int32)
    state_idx = jax.ShapeDtypeStruct((num_seqs,), jnp.int32)
    dist = jax.ShapeDtypeStruct((3,), jnp.int32)
    seq_lens = jax.ShapeDtypeStruct((num_seqs,), jnp.int32)
    read_off = jax.ShapeDtypeStruct((num_seqs,), jnp.int32)
    ckpt_idx = jax.ShapeDtypeStruct((num_seqs, w), jnp.int32)

    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        traced = jax.jit(
            lambda *xs: wrapper.fused_conv1d_gdn(
                xs[0],
                xs[1],
                xs[2],
                None,
                None,
                xs[4],
                None,
                xs[5],
                xs[6],
                xs[7],
                xs[8],
                xs[9],
                xs[10],
                xs[11],
                xs[12],
                n_kq=2,
                n_v=6,
                d_k=D,
                d_v=D,
                kernel_size=KS,
                state_source=xs[3],
                state_plan=plan,
                num_spec_tokens=num_spec,
                conv_weight_kmajor=True,
                batched_only=True,
                decode_tile_size=2,
                window_tile_mode=window_tile_mode,
                lean_glue=lean_glue,
            )
        ).trace(
            qkv,
            b,
            a,
            pool,
            conv_w,
            a_log,
            dt_bias,
            q_loc,
            state_idx,
            dist,
            seq_lens,
            read_off,
            ckpt_idx,
        )
        return traced.lower(lowering_platforms=("tpu",)).as_text()


def test_window_tile_env_gate_and_oxpd_combo(monkeypatch):
    monkeypatch.setenv("TPU_ENABLE_GDN_DYNAMIC_TILING", "0")
    monkeypatch.setenv("VLLM_TPU_GDN_WINDOW_TILE", "0")
    monkeypatch.setenv("VLLM_TPU_GDN_V3_WINDOW_VERIFY", "0")
    monkeypatch.setenv("VLLM_TPU_GDN_LEAN_GLUE", "0")
    monkeypatch.setenv("VLLM_TPU_GDN_LEAN_GLUE3", "0")
    jax.clear_caches()

    off = _lower_q38_window_tile(window_tile_mode=False, lean_glue=False)
    assert _lower_q38_window_tile(window_tile_mode=None, lean_glue=None) == off
    assert "_wt" not in off
    assert "window_verify" not in off

    on = _lower_q38_window_tile(window_tile_mode=True, lean_glue=False)
    assert on != off
    assert "_wt" in on
    assert "window_verify" in on

    # VLLM_TPU_GDN_WINDOW_TILE=1 engages window_tile via env.
    monkeypatch.setenv("VLLM_TPU_GDN_WINDOW_TILE", "1")
    jax.clear_caches()
    assert _lower_q38_window_tile(window_tile_mode=None, lean_glue=False) == on

    # Exact conc-4..64 oxpd combo: WINDOW_TILE=1 + LEAN_GLUE3=1.
    monkeypatch.setenv("VLLM_TPU_GDN_LEAN_GLUE3", "1")
    jax.clear_caches()
    oxpd_hlo = _lower_q38_window_tile(window_tile_mode=None, lean_glue=None)
    assert "_wt" in oxpd_hlo
    assert "zero_fill_rows" in oxpd_hlo
    assert "ba_packed" in oxpd_hlo
    # LEAN_GLUE3 lowers identically to LEAN_GLUE in SELECT mode.
    monkeypatch.setenv("VLLM_TPU_GDN_LEAN_GLUE3", "0")
    monkeypatch.setenv("VLLM_TPU_GDN_LEAN_GLUE", "1")
    jax.clear_caches()
    assert _lower_q38_window_tile(window_tile_mode=None, lean_glue=None) == oxpd_hlo

    # WINDOW_TILE=1 stays disabled under LOG mode.
    log_hlo = _lower_q38_window_tile(
        num_spec=3, window_tile_mode=True, lean_glue=False, window_log=True
    )
    assert "_wt" not in log_hlo
    assert "_log" in log_hlo


# --------------------------------------------------------------------------
# CPU bitwise parity: window_tile.run vs recurrent_gdn + causal_conv1d.
# --------------------------------------------------------------------------


def _to_slice(idx):
    if isinstance(idx, pl.Slice):
        start = int(idx.start)
        size = int(idx.size)
        stride = int(idx.stride)
        return slice(start, start + size * stride, stride)
    if isinstance(idx, tuple):
        return tuple(_to_slice(x) for x in idx)
    if isinstance(idx, (jax.Array, np.ndarray)) and idx.ndim == 0:
        return int(idx)
    return idx


class _AtProxy:
    def __init__(self, ref):
        self._ref = ref

    def __getitem__(self, idx):
        return _MemRef(self._ref._arr[_to_slice(idx)])


class _MemRef:
    def __init__(self, arr: np.ndarray):
        self._arr = arr

    @property
    def shape(self):
        return self._arr.shape

    @property
    def dtype(self):
        return jnp.dtype(self._arr.dtype)

    @property
    def at(self):
        return _AtProxy(self)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _MemRef(self._arr.reshape(shape))

    def bitcast(self, dtype):
        dt = np.dtype(jnp.dtype(dtype))
        s = self._arr.shape
        new_rows = s[-2] * self._arr.dtype.itemsize // dt.itemsize
        return _MemRef(self._arr.view(dt).reshape(*s[:-2], new_rows, s[-1]))

    def __getitem__(self, idx):
        if idx is Ellipsis:
            return jnp.asarray(self._arr.copy())
        return jnp.asarray(self._arr[_to_slice(idx)].copy())

    def __setitem__(self, idx, value):
        val = np.asarray(value, dtype=self._arr.dtype)
        if idx is Ellipsis:
            self._arr[...] = val
        else:
            self._arr[_to_slice(idx)] = val


@pytest.mark.parametrize(
    "n_kq,n_v,pool_lanes,with_bias",
    [
        # Qwen3.8-Flash TP8 padded path: rows=10 -> window_tile_rows=16, 256-lane pool.
        (2, 6, 256, False),
        (2, 6, 256, True),
        # Aligned FP32 path: rows=8 -> window_tile_rows=8, 128-lane pool.
        (2, 4, 128, False),
    ],
)
def test_window_tile_matches_reference_bitwise(n_kq, n_v, pool_lanes, with_bias):
    """window_tile.run matches causal_conv1d + recurrent_gdn bit for bit on
    outputs and every checkpoint position, including padded TP8 rows (10 -> 16)."""
    rng = np.random.default_rng(42 + n_v * 10 + int(with_bias))
    nb, w = 2, 3
    dim = (2 * n_kq + n_v) * D
    plan = (
        _q38_tp8_plan()
        if pool_lanes == 256
        else _aligned_plan(conv_dtype=F32, rec_dtype=F32)
    )
    cfg = _cfg(n_kq=n_kq, n_v=n_v, window_size=w, tile_size=nb, plan=plan)

    real_sizes = np.array([w, 2], dtype=np.int32)
    has_init = np.array([True, False])
    s_idx = np.arange(nb, dtype=np.int32)

    qkv_np = rng.normal(0, 0.3, (nb, w, 1, dim)).astype(np.float32)
    b_np = rng.normal(0, 0.5, (nb, w, 1, LANES)).astype(np.float32)
    a_np = rng.normal(-0.5, 0.5, (nb, w, 1, LANES)).astype(np.float32)
    conv_w_np = rng.normal(0, 0.2, (KS, 1, dim)).astype(np.float32)
    conv_b_np = rng.normal(0, 0.1, (dim,)).astype(np.float32) if with_bias else None
    a_log_np = rng.normal(0, 0.4, (n_v,)).astype(np.float32)
    dt_bias_np = rng.normal(-1.0, 0.5, (n_v,)).astype(np.float32)

    def make_tile(n_pos, region):
        return _MemRef(
            np.zeros((nb, n_pos, 1, region.nrows, pool_lanes), dtype=np.float32)
        )

    conv_in_wt = make_tile(1, plan.conv)
    rec_in_wt = make_tile(1, plan.recurrent)
    init_conv = np.zeros((nb, KS - 1, 1, dim), dtype=np.float32)
    init_rec = np.zeros((nb, n_v, D, D), dtype=np.float32)
    for i in range(nb):
        c0 = rng.normal(0, 0.3, (KS - 1, 1, dim)).astype(np.float32)
        r0 = rng.normal(0, 0.2, (n_v, D, D)).astype(np.float32)
        vmem_ldst.store_state_region(conv_in_wt.at[i, 0], plan.conv, jnp.asarray(c0))
        vmem_ldst.store_state_region(
            rec_in_wt.at[i, 0], plan.recurrent, jnp.asarray(r0)
        )
        if has_init[i]:
            init_conv[i] = c0
            init_rec[i] = r0

    meta = SimpleNamespace(
        p_id_to_s_idx=s_idx[None, :],
        s_idx_has_initial_state=has_init,
        p_id_to_r_size=real_sizes[None, :],
    )
    weights = memory_ref.WeightRefs(
        conv=memory_ref.ConvWeightsRef(
            weight=_MemRef(conv_w_np),
            bias=_MemRef(conv_b_np) if conv_b_np is not None else None,
        ),
        gdn=memory_ref.GDNWeightsRef(
            a_log=_MemRef(a_log_np),
            dt_bias=_MemRef(dt_bias_np),
        ),
    )

    out_wt = _MemRef(np.full((nb, w, n_v, D), np.nan, dtype=np.dtype(BF16)))
    conv_out_wt = make_tile(w, plan.conv)
    rec_out_wt = make_tile(w, plan.recurrent)

    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        padded_rows = cfg.window_tile_rows
        state_ref = _MemRef(np.zeros((nb, n_v, D, D), dtype=np.float32))
        lhs_ref = _MemRef(
            np.full((nb, w + KS - 1, padded_rows, LANES), np.nan, dtype=np.float32)
        )
        conv_w_ref = _MemRef(
            np.full((KS + 1, padded_rows, LANES), np.nan, dtype=np.float32)
        )
        window_tile.run(
            _MemRef(qkv_np.copy()),
            _MemRef(b_np.copy()),
            _MemRef(a_np.copy()),
            conv_in_wt,
            rec_in_wt,
            out_wt,
            conv_out_wt,
            rec_out_wt,
            meta,
            weights,
            state_ref,
            lhs_ref,
            conv_w_ref,
            cfg=cfg,
            p_id=jnp.int32(0),
        )

        # Reference: causal_conv1d + silu + recurrent_gdn + store_state_region.
        rs_arr = jnp.asarray(real_sizes)
        qkv_in = jnp.concat([jnp.asarray(init_conv), jnp.asarray(qkv_np)], axis=1)
        qkv_out, new_conv = compute_conv1d.causal_conv1d(
            real_sizes=rs_arr,
            lhs=qkv_in,
            conv_weight=jnp.asarray(conv_w_np),
            conv_bias=jnp.asarray(conv_b_np) if conv_b_np is not None else None,
            cfg=cfg,
        )
        qkv_out = jax.nn.silu(qkv_out)
        q_c = qkv_out[:, :, :, : n_kq * D].reshape(nb, w, n_kq, 1, D).swapaxes(1, 2)
        k_c = (
            qkv_out[:, :, :, n_kq * D : 2 * n_kq * D]
            .reshape(nb, w, n_kq, 1, D)
            .swapaxes(1, 2)
        )
        v_c = qkv_out[:, :, :, 2 * n_kq * D :].reshape(nb, w, n_v, 1, D).swapaxes(1, 2)
        pad = cfg.aligned_num_v_heads - n_v
        ref_out, ref_rec = compute_gdn.recurrent_gdn(
            q_compact=q_c,
            k_compact=k_c,
            v_compact=v_c,
            b_compact=jnp.expand_dims(jnp.asarray(b_np), axis=1),
            a_compact=jnp.expand_dims(jnp.asarray(a_np), axis=1),
            state_prev=jnp.asarray(init_rec),
            a_log=jnp.pad(jnp.asarray(a_log_np), (0, pad)),
            dt_bias=jnp.pad(jnp.asarray(dt_bias_np), (0, pad)),
            cfg=cfg,
            real_sizes=rs_arr,
        )
        conv_out_ref = make_tile(w, plan.conv)
        rec_out_ref = make_tile(w, plan.recurrent)
        for i in range(nb):
            for pos in range(w):
                vmem_ldst.store_state_region(
                    conv_out_ref.at[i, pos], plan.conv, new_conv[i, pos]
                )
                vmem_ldst.store_state_region(
                    rec_out_ref.at[i, pos], plan.recurrent, ref_rec[i, pos]
                )

    ref_out_bf16 = np.asarray(ref_out.astype(BF16))
    for name, got, want in (
        ("out", out_wt._arr, ref_out_bf16),
        ("conv_out", conv_out_wt._arr, conv_out_ref._arr),
        ("rec_out", rec_out_wt._arr, rec_out_ref._arr),
    ):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        np.testing.assert_array_equal(
            got.view(np.uint8),
            want.view(np.uint8),
            err_msg=f"window_tile vs reference mismatch on {name}",
        )
