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
"""CPU unit tests for the G1 factored LOG-mode body (VLLM_TPU_GDN_G1_BODY)."""

import dataclasses
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import (
    compute_conv1d,
    compute_g1,
    compute_gdn,
    config,
    g1_select,
    memory_ref,
    vmem_ldst,
    wrapper,
)

N_KQ, N_V, D, KS = 2, 6, 128, 4
DIM = 2 * N_KQ * D + N_V * D  # 1280 (Qwen3.8-Flash TP8 per rank)
F32 = jnp.dtype(jnp.float32)
BF16 = jnp.dtype(jnp.bfloat16)
LANES = 128


def _log_plan(num_spec: int) -> config.StateSourcePlan:
    """Qwen3.8-Flash TP8 NHD FP32 pool plan with draft log (block_lanes=256)."""
    _, _, log_rows = config.log_layout_rows(num_spec, N_KQ, N_V)
    # Pool row: [1, 256] f32 (each row = 256 f32 = 2x 128-lane rows).
    # Recurrent: 6 * 128 = 768 128-lane rows -> 384 pool rows (lane_split=2).
    # Conv: 3 * 1280 / 256 = 15 256-lane rows -> 16 pool rows (lane_split=1).
    # Log: log_rows 128-lane rows -> cdiv(log_rows, 2) pool rows (lane_split=2).
    # Log conv: num_spec * 1280 / 256 = 5 * num_spec 256-lane rows (lane_split=1).
    log_nrows = (log_rows + 1) // 2
    lconv_rows = num_spec * (DIM // 256)
    return config.StateSourcePlan(
        stride=1,
        conv=config.StateRegion(0, 1, 384, 16, F32, 1, 15),
        recurrent=config.StateRegion(0, 1, 0, 384, F32, 2, 768),
        log=config.StateRegion(0, 1, 400, log_nrows, F32, 2, log_rows),
        log_conv=config.StateRegion(
            0, 1, 400 + log_nrows, lconv_rows, F32, 1, lconv_rows
        ),
    )


def _g1_cfg(
    *,
    num_spec: int = 2,
    tile_size: int = 8,
    factored: bool = True,
    window_log: bool = True,
    n_kq: int = N_KQ,
    n_v: int = N_V,
    d_k: int = D,
    d_v: int = D,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    act_out: jnp.dtype = BF16,
) -> config.GDNConfig:
    dim = 2 * n_kq * d_k + n_v * d_v
    plan = _log_plan(num_spec) if (window_log and dim == DIM and n_v == N_V) else None
    return config.GDNConfig(
        mode=config.GDNMode.BATCHED,
        dtypes=config.Dtypes(
            act_in=F32,
            act_out=act_out,
            compute=F32,
            recurrent_state=F32,
            conv_state=F32,
        ),
        batch_size=tile_size * (num_spec + 1),
        dim_size=dim,
        kernel_size=KS,
        tile_size=tile_size,
        num_kq_heads=n_kq,
        num_v_heads=n_v,
        kq_head_dim=d_k,
        v_head_dim=d_v,
        attention_mode=attention_mode,
        state_plan=plan,
        window_size=num_spec + 1,
        checkpoint_mode=(
            config.CheckpointMode.LOG if window_log else config.CheckpointMode.SELECT
        ),
        log_positions=num_spec if window_log else 0,
        factored_window=factored,
    )


# --------------------------------------------------------------------------
# g1_select eligibility, tile sizing, and prediction tests.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("num_spec", [2, 3])
def test_g1_reason_accepts_q38_tp8_factored_log(num_spec):
    cfg = _g1_cfg(num_spec=num_spec, tile_size=8, factored=True, window_log=True)
    assert g1_select.g1_reason(cfg) is None


def test_g1_reason_rejects_ineligible_configs():
    assert g1_select.g1_reason(_g1_cfg(attention_mode=config.AttentionMode.KDA)) == (
        "kda"
    )
    assert g1_select.g1_reason(_g1_cfg(factored=False)) == "factored_window_off"
    assert g1_select.g1_reason(_g1_cfg(window_log=False)) == "factored_window_off"
    assert g1_select.g1_reason(_g1_cfg(tile_size=4)) == "seq_tile_size=4"
    assert g1_select.g1_reason(_g1_cfg(num_spec=4)) == "window_size=5"
    assert g1_select.g1_reason(_g1_cfg(n_kq=4, n_v=12)) == "num_v_heads=12"
    assert g1_select.g1_reason(_g1_cfg(d_k=64, d_v=128)) == "head_dim=(64,128)"
    raw_cfg = dataclasses.replace(_g1_cfg(), raw_qkv_rows=16, raw_qkv_align=16)
    assert g1_select.g1_reason(raw_cfg) == "raw_inputs"


def test_g1_select_tile_sizes_clips_mixed_to_power_of_two(monkeypatch):
    monkeypatch.setenv("TPU_ENABLE_GDN_DYNAMIC_TILING", "0")
    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        dec, mixed, dynamic = g1_select.tile_sizes(
            batch_size=24,
            num_seqs=16,
            padded_batch_size=24,
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D,
            d_v=D,
            kernel_size=KS,
            dim=DIM,
            conv_state_dim_size=DIM,
            act_out_dtype=BF16,
            recurrent_state_dtype=F32,
            num_lanes=LANES,
            num_spec_tokens=2,
            is_kda=False,
            qkv_2d=False,
            decode_tile_size=4,
            mixed_tile_size=64,
        )
    assert not dynamic
    assert mixed == 16  # Power-of-two clip of 24 (#2438 preserved)
    assert dec >= 1


def test_g1_scratch_shapes_and_coefficient_table():
    for num_spec in (2, 3):
        cfg = _g1_cfg(num_spec=num_spec)
        g = compute_g1._Geom(cfg)
        assert g.hist_rows % 8 == 0 and g.hist_rows % 32 != 0
        assert g.log_pad % 8 == 0 and g.log_pad % 32 != 0
        scratches = compute_g1.g1_scratch_shapes(cfg)
        assert set(scratches) >= {"hist", "act", "conv_out", "out", "log_out"}

        # coefficient_table agrees with compute_gdn.factored_masks.
        enters, _, valid_m = compute_gdn.factored_masks(cfg)
        table = compute_g1.coefficient_table(cfg)
        for r in range(2 * g.w):
            for j in range(g.n_cols):
                valid, t_j, p_r = table[(r, j)]
                assert bool(valid_m[0, r, j] > 0.5) == valid
                for m in range(g.k + g.w):
                    expected = t_j < m <= p_r
                    assert bool(enters[m][0, r, j] > 0.5) == expected


# --------------------------------------------------------------------------
# Lowering checks on TPU7x abstract mesh (wrapper.fused_conv1d_gdn).
# --------------------------------------------------------------------------


def _lower_pooled_g1(
    *,
    num_spec: int = 2,
    num_seqs: int = 32,
    rows: int | None = None,
    decode_tile_size: int = 8,
    g1_body: bool | None = None,
    lean_glue: bool = False,
    factored_window: bool = True,
) -> str:
    w = num_spec + 1
    rows = rows or num_seqs * w
    plan = _log_plan(num_spec)
    pool_rows = plan.log_conv.row0 + plan.log_conv.nrows
    pool = jax.ShapeDtypeStruct((num_seqs + 1, pool_rows, 256), F32)
    qkv = jax.ShapeDtypeStruct((rows, DIM), BF16)
    b = jax.ShapeDtypeStruct((rows, N_V), BF16)
    a = jax.ShapeDtypeStruct((rows, N_V), BF16)
    conv_w = jax.ShapeDtypeStruct((KS, 1, DIM), F32)
    a_log = jax.ShapeDtypeStruct((N_V,), F32)
    dt_bias = jax.ShapeDtypeStruct((N_V,), F32)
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
                n_kq=N_KQ,
                n_v=N_V,
                d_k=D,
                d_v=D,
                kernel_size=KS,
                state_source=xs[3],
                state_plan=plan,
                num_spec_tokens=num_spec,
                conv_weight_kmajor=True,
                batched_only=True,
                decode_tile_size=decode_tile_size,
                factored_window=factored_window,
                g1_body=g1_body,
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


def test_g1_body_lowering_and_env_gate(monkeypatch):
    monkeypatch.setenv("TPU_ENABLE_GDN_DYNAMIC_TILING", "0")
    monkeypatch.setenv("VLLM_TPU_GDN_G1_BODY", "0")
    jax.clear_caches()
    off = _lower_pooled_g1(g1_body=False)
    assert _lower_pooled_g1(g1_body=None) == off
    assert "_log_fact_g1" not in off
    assert "g1_body" not in off

    on = _lower_pooled_g1(g1_body=True)
    assert on != off
    assert "_log_fact_g1" in on
    assert "g1_body" in on

    # Env var enables the exact same lowered program.
    monkeypatch.setenv("VLLM_TPU_GDN_G1_BODY", "1")
    jax.clear_caches()
    assert _lower_pooled_g1(g1_body=None) == on

    # Ineligible tile size (4 != 8) falls back cleanly to factored body.
    assert _lower_pooled_g1(decode_tile_size=4, g1_body=True) == _lower_pooled_g1(
        decode_tile_size=4, g1_body=False
    )

    # Works combined with lean_glue=True (served conc-192/212 combo).
    on_lean = _lower_pooled_g1(g1_body=True, lean_glue=True)
    assert "_log_fact_g1" in on_lean
    assert "zero_fill_rows" in on_lean
    assert "ba_packed" in on_lean


def test_g1_predict_matches_recorded_trace(monkeypatch):
    monkeypatch.setenv("TPU_ENABLE_GDN_DYNAMIC_TILING", "1")
    monkeypatch.setenv("VLLM_TPU_GDN_G1_BODY", "1")
    monkeypatch.setattr(wrapper, "logger", mock.MagicMock())
    g1_select._TRACED.clear()
    jax.clear_caches()

    num_seqs, num_spec = 128, 2
    rows = 384
    hlo = _lower_pooled_g1(
        num_spec=num_spec, num_seqs=num_seqs, rows=rows, g1_body=None
    )
    assert "_log_fact_g1" in hlo

    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        pred = g1_select.predict(
            rows=rows,
            num_seqs=num_seqs,
            n_kq=N_KQ,
            n_v=N_V,
            d_k=D,
            d_v=D,
            kernel_size=KS,
            dim=DIM,
            num_spec_tokens=num_spec,
            act_dtype=BF16,
            window_log=True,
            factored_window=True,
            qkv_2d=False,
            num_lanes=LANES,
        )
    assert pred.engaged
    assert pred.seq_tile_size == 8
    assert g1_select.traced(rows, num_seqs, num_spec + 1) == g1_select.as_record(pred)


# --------------------------------------------------------------------------
# CPU bitwise parity: compute_g1.g1_factored_tile vs compute_gdn.factored_gdn.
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
    """Mutable numpy-backed stand-in for a Pallas VMEM ref on CPU."""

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


def _eager_when(cond):
    def deco(fn):
        if bool(cond):
            fn()
        return fn

    return deco


@pytest.mark.parametrize("num_spec", [2, 3])
@pytest.mark.parametrize("with_bias", [False, True])
def test_g1_factored_tile_matches_served_factored_bitwise(
    monkeypatch, num_spec, with_bias
):
    """compute_g1.g1_factored_tile reproduces the served factored LOG path's
    outputs, checkpoint-0 states, and draft log bytes bit for bit across full
    windows, partial windows, fresh sequences, and every read offset."""
    rng = np.random.default_rng(17 + num_spec * 10 + int(with_bias))
    nb = 8
    w = num_spec + 1
    k = num_spec
    cfg = _g1_cfg(num_spec=num_spec, tile_size=nb, act_out=BF16)
    plan = cfg.state_plan
    assert plan is not None and plan.log is not None and plan.log_conv is not None

    # Mix of full windows, partial windows, zero-length padding slot, fresh
    # sequences, and every read_offset in [0, K].
    real_sizes = np.array([w, w, 1, 2, w, 0, w - 1, w], dtype=np.int32)
    has_init = np.array([True, False, True, True, False, False, True, True])
    read_off = np.array([i % (k + 1) for i in range(nb)], dtype=np.int32)
    s_idx = np.arange(nb, dtype=np.int32)

    qkv_np = rng.normal(0, 0.3, (nb, w, 1, DIM)).astype(np.float32)
    b_np = rng.normal(0, 0.5, (nb, w, 1, LANES)).astype(np.float32)
    a_np = rng.normal(-0.5, 0.5, (nb, w, 1, LANES)).astype(np.float32)
    conv_w_np = rng.normal(0, 0.2, (KS, 1, DIM)).astype(np.float32)
    conv_b_np = rng.normal(0, 0.1, (DIM,)).astype(np.float32) if with_bias else None
    a_log_np = rng.normal(0, 0.4, (N_V,)).astype(np.float32)
    dt_bias_np = rng.normal(-1.0, 0.5, (N_V,)).astype(np.float32)

    # Initial pool region tiles (filled via vmem_ldst.store_state_region so
    # both paths see realistic raw pool tiles).
    def make_region_tile(n_pos, region):
        return _MemRef(np.zeros((nb, n_pos, 1, region.nrows, 256), dtype=np.float32))

    conv_in_g1 = make_region_tile(1, plan.conv)
    rec_in_g1 = make_region_tile(1, plan.recurrent)
    log_in_g1 = make_region_tile(1, plan.log)
    lconv_in_g1 = make_region_tile(1, plan.log_conv)

    conv_in_ref = make_region_tile(1, plan.conv)
    rec_in_ref = make_region_tile(1, plan.recurrent)
    log_in_ref = make_region_tile(1, plan.log)
    lconv_in_ref = make_region_tile(1, plan.log_conv)

    for i in range(nb):
        c0 = rng.normal(0, 0.3, (KS - 1, 1, DIM)).astype(np.float32)
        r0 = rng.normal(0, 0.2, (N_V, D, D)).astype(np.float32)
        lg_g = rng.uniform(0.5, 0.99, (k, D)).astype(np.float32)
        lg_k = rng.normal(0, 0.2, (k * N_KQ, D)).astype(np.float32)
        lg_u = rng.normal(0, 0.2, (k * N_V, D)).astype(np.float32)
        lg_all = np.concatenate([lg_g, lg_k, lg_u], axis=0)
        lc0 = rng.normal(0, 0.3, (k, 1, DIM)).astype(np.float32)
        for ci, ri, li, lci in (
            (conv_in_g1, rec_in_g1, log_in_g1, lconv_in_g1),
            (conv_in_ref, rec_in_ref, log_in_ref, lconv_in_ref),
        ):
            vmem_ldst.store_state_region(ci.at[i, 0], plan.conv, jnp.asarray(c0))
            vmem_ldst.store_state_region(ri.at[i, 0], plan.recurrent, jnp.asarray(r0))
            vmem_ldst.store_state_region(li.at[i, 0], plan.log, jnp.asarray(lg_all))
            vmem_ldst.store_state_region(lci.at[i, 0], plan.log_conv, jnp.asarray(lc0))

    meta = SimpleNamespace(
        p_id_to_s_idx=s_idx[None, :],
        s_idx_has_initial_state=has_init,
        s_idx_to_read_offset=read_off,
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

    out_g1 = _MemRef(np.full((nb, w, N_V, D), np.nan, dtype=np.dtype(BF16)))
    conv_out_g1 = make_region_tile(1, plan.conv)
    rec_out_g1 = make_region_tile(1, plan.recurrent)
    log_out_g1 = make_region_tile(1, plan.log)
    lconv_out_g1 = make_region_tile(1, plan.log_conv)

    scr = {
        name: _MemRef(np.full(spec.shape, np.nan, dtype=np.dtype(spec.dtype)))
        for name, spec in compute_g1.g1_scratch_shapes(cfg).items()
    }

    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh), mock.patch.object(pl, "when", _eager_when):
        compute_g1.g1_factored_tile(
            cfg=cfg,
            metadata_ref=meta,
            p_id=jnp.int32(0),
            qkv_ref=_MemRef(qkv_np.copy()),
            b_ref=_MemRef(b_np.copy()),
            a_ref=_MemRef(a_np.copy()),
            conv_in_ref=conv_in_g1,
            rec_in_ref=rec_in_g1,
            log_in_refs=(log_in_g1, lconv_in_g1),
            out_ref=out_g1,
            conv_out_ref=conv_out_g1,
            rec_out_ref=rec_out_g1,
            log_out_refs=(log_out_g1, lconv_out_g1),
            weights_ref=weights,
            scr=scr,
        )

        # Reference: served factored path (load_states_factored + causal_conv1d
        # + silu + factored_gdn + store_window_log_rows + _log_conv_inputs).
        rs_arr, prev_conv, prev_rec, log_rows, log_counts = (
            vmem_ldst.load_states_factored(
                metadata_ref=meta,
                p_id=jnp.int32(0),
                conv_state_in_slot_ref=conv_in_ref,
                recurrent_in_slot_ref=rec_in_ref,
                log_in_slot_refs=(log_in_ref, lconv_in_ref),
                cfg=cfg,
            )
        )
        qkv_rows = jnp.asarray(qkv_np)
        qkv_in = jnp.concat([prev_conv, qkv_rows], axis=1)
        qkv_out, new_conv = compute_conv1d.causal_conv1d(
            real_sizes=rs_arr,
            lhs=qkv_in,
            conv_weight=jnp.asarray(conv_w_np),
            conv_bias=jnp.asarray(conv_b_np) if conv_b_np is not None else None,
            cfg=cfg,
        )
        qkv_out = jax.nn.silu(qkv_out)
        q_large = qkv_out[:, :, 0, : N_KQ * D].reshape(nb, w, N_KQ, D).swapaxes(1, 2)
        k_large = (
            qkv_out[:, :, 0, N_KQ * D : 2 * N_KQ * D]
            .reshape(nb, w, N_KQ, D)
            .swapaxes(1, 2)
        )
        v_large = qkv_out[:, :, 0, 2 * N_KQ * D :].reshape(nb, w, N_V, D).swapaxes(1, 2)
        b_large = jnp.expand_dims(jnp.asarray(b_np[:, :, 0, :]), axis=1)
        a_large = jnp.expand_dims(jnp.asarray(a_np[:, :, 0, :]), axis=1)
        pad = cfg.aligned_num_v_heads - N_V
        ref_out, ref_rec, ref_log = compute_gdn.factored_gdn(
            real_sizes=rs_arr,
            q_large=q_large,
            k_large=k_large,
            v_large=v_large,
            b_large=b_large,
            a_large=a_large,
            base=prev_rec,
            log_rows=log_rows,
            log_counts=log_counts,
            a_log=jnp.pad(jnp.asarray(a_log_np), (0, pad)),
            dt_bias=jnp.pad(jnp.asarray(dt_bias_np), (0, pad)),
            cfg=cfg,
        )
        conv_out_ref = make_region_tile(1, plan.conv)
        rec_out_ref = make_region_tile(1, plan.recurrent)
        log_out_ref = make_region_tile(1, plan.log)
        lconv_out_ref = make_region_tile(1, plan.log_conv)
        for i in range(nb):
            vmem_ldst.store_state_region(
                conv_out_ref.at[i, 0], plan.conv, new_conv[i, 0]
            )
            vmem_ldst.store_state_region(
                rec_out_ref.at[i, 0], plan.recurrent, ref_rec[i, 0]
            )
            vmem_ldst.store_window_log_rows(
                log_out_ref.at[i, 0],
                lconv_out_ref.at[i, 0],
                ref_log[i],
                wrapper._log_conv_inputs(qkv_rows, meta, jnp.int32(0), i),
                cfg,
            )

    ref_out_bf16 = np.asarray(ref_out.astype(BF16))
    for name, got, want in (
        ("out", out_g1._arr, ref_out_bf16),
        ("conv_out", conv_out_g1._arr, conv_out_ref._arr),
        ("rec_out", rec_out_g1._arr, rec_out_ref._arr),
        ("log_out", log_out_g1._arr, log_out_ref._arr),
        ("log_conv_out", lconv_out_g1._arr, lconv_out_ref._arr),
    ):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        np.testing.assert_array_equal(
            got.view(np.uint8),
            want.view(np.uint8),
            err_msg=f"g1_factored_tile vs served factored mismatch on {name}",
        )
