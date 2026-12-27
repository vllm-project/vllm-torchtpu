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
"""nvfp4_dense: the fp4 dense kernels (Pallas interpret mode on CPU) against a jnp
reference on the same fp4 weights, the load-time MXFP8 -> fp4 requantization, the knob's
target-only linear selection (never the DSpark draft), the knob-off path and the -nvfp4d
profiles.

Shapes are the served per-rank slices: K = H = 6144; shared expert F/rank 384 (TP8) and
1536 (TP2), dense layers 0-2 F/rank 1536 (TP8) and 6144 (TP2); o_proj K = 8192/TP; rows
8, 64, 136, 512."""

import math
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.model_executor.layers.linear import LinearBase

from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import dense
from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import kernel as moe_kernel
from vllm_torchtpu.models.minimax_m3.experimental import nvfp4_dense, profiles, quant
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan

H = 6144
FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def _rel(a, b):
    a, b = jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)
    return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


def _fp4(rng, *shape):
    return jnp.asarray(FP4[rng.integers(0, 15, shape)]).astype(jnp.float4_e2m1fn)


def _scales(rng, *shape):
    return jnp.asarray(rng.uniform(0.002, 0.01, shape).astype(np.float32))


def _x(rng, t, k):
    return jnp.asarray(rng.standard_normal((t, k)), jnp.bfloat16)


# ------------------------------------------------------------------------- kernels


@pytest.mark.parametrize(
    "rows,k,n",
    [
        (8, 384, H),  # TP8 shared down_proj
        (64, 1024, H),  # TP8 o_proj
        (136, 1536, H),  # TP2 shared down / TP8 dense down
        (512, 384, H),
        (8, H, 1280),  # qkv-like (256-column tiles)
    ],
)
def test_matmul_kernel_vs_reference(rows, k, n):
    rng = np.random.default_rng(rows + k)
    x, w, s = _x(rng, rows, k), _fp4(rng, k, n), _scales(rng, k // 128, n)
    out = dense.dense_matmul(x, w, s, interpret=True)
    assert out.shape == (rows, n) and out.dtype == jnp.bfloat16
    assert _rel(out, dense.reference_matmul(x, w, s)) < 1e-2


def test_matmul_kernel_block64_grouped():
    """Block 64 (a numerics option) and the gate_up slice layout [G, K, Ng]."""
    rng = np.random.default_rng(3)
    x, w, s = (
        _x(rng, 16, 1024),
        _fp4(rng, 3, 1024, 256),
        _scales(rng, 3, 1024 // 64, 256),
    )
    out = dense.dense_matmul(x, w, s, block=64, interpret=True)
    assert out.shape == (16, 768)
    assert _rel(out, dense.reference_matmul(x, w, s, block=64)) < 1e-2


@pytest.mark.parametrize(
    "rows,fs",
    [
        (8, 384),  # TP8 shared: 3 slices of 128
        (64, 384),
        (136, 1536),  # TP2 shared / TP8 dense L0-2: 4 slices of 384
        (256, 384),  # FUSED_MAX_ROWS
        (8, 6144),  # TP2 dense L0-2: 16 slices of 384
    ],
)
def test_mlp_kernel_vs_reference(rows, fs):
    rng = np.random.default_rng(rows + fs)
    fsp = dense.pick_fsp(fs)
    g = fs // fsp
    x = _x(rng, rows, H) * 0.3
    w1, s1 = _fp4(rng, g, H, 2 * fsp), _scales(rng, g, H // 128, 2 * fsp)
    w2, s2 = _fp4(rng, fs, H), _scales(rng, fs // 128, H)
    assert dense.mlp_fits(rows, H, fsp, H, g)
    out = dense.dense_mlp(x, w1, s1, w2, s2, interpret=True)
    assert out.shape == (rows, H)
    assert _rel(out, dense.reference_mlp(x, w1, s1, w2, s2)) < 1e-2


def test_pick_fsp():
    assert dense.pick_fsp(384) == 128
    assert dense.pick_fsp(1536) == 384
    assert dense.pick_fsp(6144) == 384
    assert dense.pick_fsp(3072) == 384


def test_gw_ones_same_bits_as_unit_weights():
    """The kernel change for the dense MLP: gw_ones gives gw = ones' bits; the MoE call
    (gw_ones off) is the unchanged code path."""
    rng = np.random.default_rng(5)
    e, k, fs, mp = 2, 256, 128, 16
    x = _x(rng, mp, k)
    w1, s1 = _fp4(rng, e, k, 2 * fs), _scales(rng, e, k // 128, 2 * fs)
    w2, s2 = _fp4(rng, e, fs, k), _scales(rng, e, fs // 128, k)
    hit, nhit = jnp.arange(e, dtype=jnp.int32), jnp.array([e], jnp.int32)
    ones = jnp.ones((e, mp, 128), jnp.float32)
    a = moe_kernel.tp_dense_moe(
        x, ones, w1, s1, w2, s2, hit, nhit, act="swigluoai", interpret=True
    )
    b = moe_kernel.tp_dense_moe(
        x,
        jnp.zeros((e, 8, 128), jnp.float32),
        w1,
        s1,
        w2,
        s2,
        hit,
        nhit,
        act="swigluoai",
        gw_ones=True,
        interpret=True,
    )
    np.testing.assert_array_equal(
        np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
    )


def test_row_tile_same_bits_as_untiled():
    """gw_ones row_tile (large Mp): the weights stay in their slot and rt rows run at a
    time; the same bits as the untiled call."""
    rng = np.random.default_rng(6)
    e, k, fs, mp = 3, 256, 128, 48
    x = _x(rng, mp, k)
    w1, s1 = _fp4(rng, e, k, 2 * fs), _scales(rng, e, k // 128, 2 * fs)
    w2, s2 = _fp4(rng, e, fs, k), _scales(rng, e, fs // 128, k)
    hit, nhit = jnp.arange(e, dtype=jnp.int32), jnp.array([e], jnp.int32)
    gw = jnp.zeros((e, 8, 128), jnp.float32)
    a, b = (
        moe_kernel.tp_dense_moe(
            x,
            gw,
            w1,
            s1,
            w2,
            s2,
            hit,
            nhit,
            act="swigluoai",
            gw_ones=True,
            row_tile=rt,
            interpret=True,
        )
        for rt in (None, 16)
    )
    np.testing.assert_array_equal(
        np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
    )


def test_mlp_rows():
    assert dense.mlp_rows(8) == (16, None)
    assert dense.mlp_rows(256) == (256, None)
    assert dense.mlp_rows(264) == (288, 96)  # 3 tiles of 96, not Mp 384
    assert dense.mlp_rows(384) == (384, 128)
    assert dense.mlp_rows(512) == (512, 128)


def test_dense_mlp_row_tiled(monkeypatch):
    """dense_mlp above FUSED_UNTILED_ROWS (row-tiled kernel): the same bits as untiled
    on the same padded rows."""
    rng = np.random.default_rng(8)
    k, fs = 256, 256
    w1, s1 = _fp4(rng, 2, k, 256), _scales(rng, 2, k // 128, 256)
    w2, s2 = _fp4(rng, fs, k), _scales(rng, fs // 128, k)
    x = _x(rng, 40, k) * 0.3
    monkeypatch.setattr(dense, "FUSED_UNTILED_ROWS", 16)
    monkeypatch.setattr(dense, "FUSED_ROW_TILE", 16)
    assert dense.mlp_rows(40) == (48, 16)
    tiled = dense.dense_mlp(x, w1, s1, w2, s2, interpret=True)
    monkeypatch.setattr(dense, "FUSED_UNTILED_ROWS", 48)
    assert dense.mlp_rows(40) == (48, None)
    untiled = dense.dense_mlp(x, w1, s1, w2, s2, interpret=True)
    np.testing.assert_array_equal(
        np.asarray(tiled.astype(jnp.float32)), np.asarray(untiled.astype(jnp.float32))
    )
    assert _rel(tiled, dense.reference_mlp(x, w1, s1, w2, s2)) < 1e-2


# ---------------------------------------------------------------- load + model ops


def _mxfp8(rng, n, k):
    """A random MXFP8 weight [N, K] (e4m3, e8m0 per 1x32) with heavy-ish per-block
    scales."""
    w = torch.from_numpy(rng.standard_normal((n, k)).astype(np.float32) * 64).to(
        torch.float8_e4m3fn
    )
    sc = torch.from_numpy(
        rng.integers(127 - 14, 127 - 8, (n, k // 32)).astype(np.uint8)
    )
    return w, sc


def _jax(t: torch.Tensor):
    if t.dtype == torch.float8_e4m3fn:
        return jax.lax.bitcast_convert_type(
            jnp.asarray(t.view(torch.uint8).numpy()), jnp.float8_e4m3fn
        )
    if t.dtype == torch.bfloat16:
        return jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)
    return jnp.asarray(t.numpy())


@pytest.mark.parametrize("n,k,groups", [(768, H, 3), (H, 384, 0), (3072, H, 4)])
def test_load_requant_round_trip(n, k, groups):
    """quantize_mxfp8 = dequantize_mxfp8 (bf16, exact) -> K-major -> fp4 block 128: the
    fp4 weight against the bf16 one (relative Frobenius error, printed), and the gate_up
    slice layout holds the same values as the plain [K, N] quantization in [gate | up]
    order (the column order `linear` restores)."""
    rng = np.random.default_rng(n + k)
    w8, sc = _mxfp8(rng, n, k)
    ref = _jax(quant.dequantize_mxfp8(w8, sc)).astype(jnp.float32).T  # [K, N]
    q, s = nvfp4_dense.quantize_mxfp8(_jax(w8), _jax(sc), block=128, groups=groups)
    qp, sp = nvfp4_dense.quantize_mxfp8(_jax(w8), _jax(sc), block=128, groups=0)
    plain = dense.dequantize(qp, sp, 128)
    err = _rel(plain, ref)
    print(f"[nvfp4_dense] fp4 b128 weight rel err vs bf16 MXFP8, [{k}, {n}]: {err:.4f}")
    assert 0.02 < err < 0.2
    if groups:
        sliced = dense.dequantize(q, s, 128)  # [G, K, 2 fsp]
        x = _x(rng, 8, k)
        got = nvfp4_dense.linear(x, q, s, block=128, max_rows=1024, interpret=True)
        want = nvfp4_dense.linear(x, qp, sp, block=128, max_rows=1024, interpret=True)
        np.testing.assert_array_equal(
            np.asarray(got.astype(jnp.float32)), np.asarray(want.astype(jnp.float32))
        )
        fsp = n // 2 // groups
        np.testing.assert_array_equal(
            np.asarray(sliced[1, :, :fsp]), np.asarray(plain[:, fsp : 2 * fsp])
        )
        np.testing.assert_array_equal(
            np.asarray(sliced[1, :, fsp:]),
            np.asarray(plain[:, n // 2 + fsp : n // 2 + 2 * fsp]),
        )


@pytest.mark.parametrize("rows,fs", [(64, 384), (136, 1536)])
def test_mlp_op_vs_bf16_mxfp8(rows, fs):
    """`nvfp4_dense.mlp` (fused kernel) and its split fallback (rows above max_rows:
    dequantized dots) against the bf16 MXFP8 MLP; prints the fp4 output error (the
    real-checkpoint numbers are a separate study)."""
    rng = np.random.default_rng(rows)
    gu8, gusc = _mxfp8(rng, 2 * fs, H)
    dn8, dnsc = _mxfp8(rng, H, fs)
    groups = nvfp4_dense.groups_of("x.shared_experts.gate_up_proj", 2 * fs)
    w1, s1 = nvfp4_dense.quantize_mxfp8(_jax(gu8), _jax(gusc), block=128, groups=groups)
    w2, s2 = nvfp4_dense.quantize_mxfp8(_jax(dn8), _jax(dnsc), block=128, groups=0)
    x = _x(rng, rows, H) * 0.5
    fused = nvfp4_dense.mlp(x, w1, s1, w2, s2, block=128, max_rows=1024, interpret=True)
    split = nvfp4_dense.mlp(x, w1, s1, w2, s2, block=128, max_rows=0, interpret=True)
    assert _rel(fused, split) < 2e-2
    gu = _jax(quant.dequantize_mxfp8(gu8, gusc)).astype(jnp.float32).T
    dn = _jax(quant.dequantize_mxfp8(dn8, dnsc)).astype(jnp.float32).T
    h = (
        moe_kernel._act(x.astype(jnp.float32) @ gu, fs, "swigluoai")
        .astype(jnp.bfloat16)
        .astype(jnp.float32)
    )
    err = _rel(fused, h @ dn)
    print(
        f"[nvfp4_dense] MLP fp4 b128 vs bf16 MXFP8, rows {rows} F {fs}: "
        f"rel err {err:.4f}"
    )
    assert err < 0.3


def test_linear_fallback_above_max_rows():
    rng = np.random.default_rng(11)
    x, w, s = _x(rng, 40, 1024), _fp4(rng, 1024, 512), _scales(rng, 8, 512)
    out = nvfp4_dense.linear(
        x, w, s, block=128, max_rows=32
    )  # 40 > 32: dequantized bf16 dot, no kernel
    assert _rel(out, dense.reference_matmul(x, w, s)) < 1e-2


def test_smoke_construct_ops():
    """Every new jax_op constructs (torch_tpu builds them at load, never in a traced
    forward)."""
    for block in (128, 64):
        assert nvfp4_dense.linear_op(block, 1024) is nvfp4_dense.linear_op(block, 1024)
        nvfp4_dense.mlp_op(block, 1024)
        nvfp4_dense.linear_split_op(block, 1024)
        nvfp4_dense._quantize_split_op(block, 1280)
        for groups in (0, 3, 4, 16):
            nvfp4_dense._quantize_op(block, groups)


# ------------------------------------------------------------------ knob selection

BASE = {
    "weight_block_size": [1, quant.MXFP8_BLOCK],
    "activation_scheme": "dynamic",
    "moe_quant_algo": "NVFP4",
    "moe_quant_format": "nvfp4-pack-quantized",
    "group_size": quant._NVFP4_GROUP,
}
PHASE2 = "gate_up_proj,down_proj,o_proj,qkv_proj"
MLP = (
    "model.layers.0.mlp.gate_up_proj",
    "model.layers.1.mlp.down_proj",
    "model.layers.5.block_sparse_moe.shared_experts.gate_up_proj",
    "model.layers.59.block_sparse_moe.shared_experts.down_proj",
)
ATTN = ("model.layers.0.self_attn.qkv_proj", "model.layers.7.self_attn.o_proj")


class _Linear(LinearBase):
    def __init__(self):  # no weights: only the isinstance check matters
        pass


def _cfg(draft):
    ignored = (
        [quant._DSPARK_PREFIX[0] + "fc"]
        if draft
        else ["lm_head", "model.layers.3.block_sparse_moe.gate"]
    )
    return quant.MiniMaxM3QuantConfig.from_config(dict(BASE, ignored_layers=ignored))


def _block(cfg, prefix):
    method = cfg._get_checkpoint_quant_method(_Linear(), prefix)
    return getattr(method, "nvfp4_block", None)


@pytest.fixture
def knobs(monkeypatch):
    def set_(on, linears=None, draft_fp8=False):
        model_plan.pin_value("fp8_linears", True, monkeypatch)
        model_plan.pin_value("fp8_draft_linears", draft_fp8, monkeypatch)
        model_plan.pin_value("nvfp4_dense", on, monkeypatch)
        model_plan.pin_value("nvfp4_dense_linears", linears, monkeypatch)

    return set_


def test_knob_off_selects_nothing(knobs):
    knobs(False)
    for cfg in (_cfg(False), _cfg(True)):
        for p in MLP + ATTN:
            assert _block(cfg, p) is None
            assert cfg._get_checkpoint_quant_method(_Linear(), p).keep_fp8 == (
                not cfg.is_draft
            )


def test_phase1_target_mlps_only(knobs):
    knobs(True)
    target = _cfg(False)
    for p in MLP:
        assert _block(target, p) == nvfp4_dense.BLOCK
    for p in ATTN:
        assert _block(target, p) is None
    # The router and lm_head are excluded layers (not MXFP8 linears at all).
    for p in ("model.layers.3.block_sparse_moe.gate", "lm_head"):
        assert not isinstance(
            target._get_checkpoint_quant_method(_Linear(), p),
            quant.MiniMaxM3Mxfp8LinearMethod,
        )


def test_phase2_adds_attention(knobs):
    knobs(True, PHASE2)
    target = _cfg(False)
    for p in MLP + ATTN:
        assert _block(target, p) == nvfp4_dense.BLOCK


@pytest.mark.parametrize("draft_fp8", [False, True])
def test_never_the_dspark_draft(knobs, draft_fp8):
    """Compliance: the knob is target-only; the draft's linears never become fp4 (and
    keep their own fp8 rule)."""
    knobs(True, PHASE2, draft_fp8)
    draft = _cfg(True)
    assert draft.is_draft
    for p in MLP + ATTN + ("model.fc", "model.layers.0.mlp.gate_up_proj"):
        assert _block(draft, p) is None
    assert (
        nvfp4_dense.block_for("model.layers.0.mlp.gate_up_proj", is_draft=True) is None
    )


class _Act:
    alpha, swiglu_limit, beta = 1.702, 7.0, 1.0


class _Lin(torch.nn.Module):
    pass


class _Mlp:
    def __init__(self):
        self.gate_up_proj, self.down_proj, self.act_fn = _Lin(), _Lin(), _Act()


def test_mlp_forward_off_without_fp4_linears():
    """Knob off (no fp4 linears): MiniMaxM3MLP.forward keeps its own path."""
    m = _Mlp()
    x = torch.zeros(8, H, dtype=torch.bfloat16)
    assert nvfp4_dense.mlp_forward(m, x) is None
    m.gate_up_proj.__dict__[nvfp4_dense.ATTR] = 128  # one fp4 linear only
    assert nvfp4_dense.mlp_forward(m, x) is None
    m.down_proj.__dict__[nvfp4_dense.ATTR] = 128
    assert (
        nvfp4_dense.mlp_forward(m, (x, x)) is None
    )  # e4m3 rows tuple: per-linear path
    m.act_fn = type("A", (), {"alpha": 1.0, "swiglu_limit": 7.0, "beta": 1.0})()
    assert nvfp4_dense.mlp_forward(m, x) is None  # not the kernel's activation


# ------------------------------------------------------------------------ profiles

def test_profiles():
    """Default off in every profile but the low-batch D leg profiles."""
    fp4 = {
        "agentx-disagg-decode-s18c2-dk-fp4": "256",
        "agentx-disagg-decode-s18c2-dk-lc": "256",
        "agentx-disagg-decode-s18c2-dk-lb": "64",
        "agentx-disagg-decode-s18c2-dk-lb2": "64",
        "agentx-disagg-decode-s18c2-v11a": "64",
        "agentx-disagg-decode-s18c2-v11a-fa": "64",
        "agentx-disagg-decode-s18c2-v12-v11a": "64",
        "agentx-disagg-decode-s18c2-v12-v11a-os": "64",
    }
    for name, prof in profiles.PROFILES.items():
        if name in fp4:
            assert prof["nvfp4_dense"] == ("on",), name
            assert prof["nvfp4_dense_max_rows"] == (fp4[name],), name
            assert prof["nvfp4_dense_split"] == ("0",), name
            continue
        assert prof["nvfp4_dense"] == ("off",), name
        assert prof["nvfp4_dense_max_rows"] == ("0",), name
        assert prof["nvfp4_dense_split"] == ("0",), name


def test_exclude_clears_draft_linears():
    """The DSpark model's second guard (`nvfp4_dense.exclude` in its __init__)."""
    model = torch.nn.Sequential(_Lin(), _Lin())
    model[0].quant_method = quant.MiniMaxM3Mxfp8LinearMethod(True, 128)
    model[1].quant_method = quant.MiniMaxM3Mxfp8LinearMethod(True, None)
    assert nvfp4_dense.exclude(model) == 1
    assert model[0].quant_method.nvfp4_block is None
    assert nvfp4_dense.exclude(model) == 0


def test_qkv_index_columns_stay_e4m3():
    """Phase 2 qkv_proj: q | k | v fp4, index_q | index_k e4m3 per channel (the same
    values as `quant.requantize_mxfp8_per_channel`), output columns in order."""
    rng = np.random.default_rng(13)
    widths = [1024, 128, 128, 512, 128]  # TP8-like q | k | v | iq | ik
    n, k = sum(widths), 1024
    w8, sc = _mxfp8(rng, n, k)
    lin = _Lin()
    lin.prefix, lin.logical_widths = "model.layers.3.self_attn.qkv_proj", widths
    fp4_cols = nvfp4_dense.index_split(lin)
    assert fp4_cols == 1280
    lin.prefix = "model.layers.3.self_attn.o_proj"
    assert nvfp4_dense.index_split(lin) == 0
    q, s, wi, si = nvfp4_dense.quantize_mxfp8_split(
        _jax(w8), _jax(sc), block=128, fp4_cols=fp4_cols
    )
    ref_w, ref_s, _ = quant.requantize_mxfp8_per_channel(w8[fp4_cols:], sc[fp4_cols:])
    np.testing.assert_array_equal(
        np.asarray(wi.astype(jnp.float32)), _jax(ref_w).astype(jnp.float32)
    )
    np.testing.assert_array_equal(
        np.asarray(si.astype(jnp.float32)), ref_s.numpy().astype(np.float32)
    )
    x = _x(rng, 8, k)
    out = nvfp4_dense.linear_split(
        x, q, s, wi, si, block=128, max_rows=1024, interpret=True
    )
    assert out.shape == (8, n)
    full = _jax(quant.dequantize_mxfp8(w8, sc)).astype(jnp.float32).T
    want_idx = x.astype(jnp.float32) @ full[:, fp4_cols:]
    assert _rel(out[:, fp4_cols:], want_idx) < 1e-2  # e4m3 part: exact weights
    assert _rel(out[:, :fp4_cols], dense.reference_matmul(x, q, s)) < 1e-2


# ------------------------------------------------------------------------------ VMEM
# Analytic budgets against the kernels' 48 MiB scoped limit (Mosaic does not lower for
# TPU on CPU). Calibrated on the v7x compile failure of tp_dense_moe_ones-e4-m512-fs384
# (53.95 MB allocated).

ROWS = (8, 64, 136, 256, 512)
# (name, per-rank intermediate F) of the MLPs on the D layouts.
MLPS = (
    ("tp8_shared", 384),
    ("tp8_dense", 1536),
    ("tp2_shared", 1536),
    ("tp2_dense", 6144),
)
# (name, K, N) of the per-linear matmuls (qkv N = q | k | v fp4 columns).
MATMULS = (
    ("tp8_qkv", H, 1280),
    ("tp8_o", 1024, H),
    ("tp8_gate_up", H, 768),
    ("tp8_down", 384, H),
    ("tp8_dense_gate_up", H, 3072),
    ("tp8_dense_down", 1536, H),
    ("tp2_qkv", H, 4608),
    ("tp2_o", 4096, H),
    ("tp2_gate_up", H, 3072),
    ("tp2_dense_gate_up", H, 12288),
    ("tp2_dense_down", 6144, H),
)


def test_vmem_calibration_case():
    """The failed compile (untiled, Mp 512) is over budget in the estimate; the same
    call row-tiled (what dense_mlp runs at 512 rows) is within it."""
    assert dense.mlp_vmem_bytes(512, H, 384, H, 3) >= 53.95e6
    assert dense.mlp_vmem_bytes(512, H, 384, H, 3) > dense.VMEM_BUDGET
    assert dense.mlp_rows(512) == (512, dense.FUSED_ROW_TILE)
    assert dense.mlp_vmem_bytes(512, H, 384, H, 3, 128) <= dense.VMEM_BUDGET
    assert dense.mlp_fits(512, H, 384, H, 4)


@pytest.mark.parametrize("name,fs", MLPS)
@pytest.mark.parametrize("rows", ROWS + (264, 384, 1024))
def test_mlp_vmem_budget(name, fs, rows):
    """Every D row bucket runs the fused MLP kernel within VMEM: one call (weights
    streamed once) up to FUSED_MAX_ROWS = 512 rows, FUSED_MAX_ROWS-row calls above."""
    fsp = dense.pick_fsp(fs)
    g = fs // fsp
    chunk = dense.mlp_chunk_rows(rows, H, fsp, H, g)
    assert chunk == min(rows, dense.FUSED_MAX_ROWS), (name, rows)
    mp, rt = dense.mlp_rows(chunk)
    assert mp <= dense.FUSED_MAX_ROWS and (rt is None or mp % rt == 0)
    est = dense.mlp_vmem_bytes(mp, H, fsp, H, dense.mlp_slots(g), rt)
    assert est <= dense.VMEM_LIMIT, (name, rows, est)


@pytest.mark.parametrize("name,k,n", MATMULS)
@pytest.mark.parametrize("rows", ROWS + (1024,))
def test_matmul_vmem_budget(name, k, n, rows):
    chunk = dense.matmul_chunk_rows(rows, k, n, 128)
    assert chunk, (name, rows)
    mp = dense.pad_rows(chunk)
    tn = dense._pick_tn(n, mp, k, 128)
    assert dense.matmul_vmem_bytes(mp, k, tn, 128) <= dense.VMEM_LIMIT
    if rows <= 512:
        assert chunk == rows  # qkv / o at m512: one call, the weight streamed once


def test_matmul_m_tiling(monkeypatch):
    """Rows that do not fit at once run in MATMUL_CHUNK_ROWS chunks (same result)."""
    rng = np.random.default_rng(17)
    x, w, s = _x(rng, 80, 1024), _fp4(rng, 1024, 256), _scales(rng, 8, 256)
    monkeypatch.setattr(dense, "MATMUL_CHUNK_ROWS", 32)
    monkeypatch.setattr(
        dense, "VMEM_BUDGET", dense.matmul_vmem_bytes(32, 1024, 256, 128)
    )
    assert dense.matmul_chunk_rows(80, 1024, 256, 128) == 32
    out = nvfp4_dense.linear(x, w, s, block=128, max_rows=1024, interpret=True)
    assert out.shape == (80, 256)
    assert _rel(out, dense.reference_matmul(x, w, s)) < 1e-2


def test_mlp_fused_chunks_above_fused_rows(monkeypatch):
    """Above FUSED_MAX_ROWS the MLP runs as several fused calls (same result)."""
    rng = np.random.default_rng(23)
    k, fs = 512, 256
    w1, s1 = _fp4(rng, 2, k, 256), _scales(rng, 2, k // 128, 256)
    w2, s2 = _fp4(rng, fs, k), _scales(rng, fs // 128, k)
    x = _x(rng, 48, k) * 0.3
    monkeypatch.setattr(dense, "FUSED_MAX_ROWS", 32)
    assert not dense.mlp_fits(48, k, 128, k, 2)
    assert dense.mlp_chunk_rows(48, k, 128, k, 2) == 32
    calls = []
    real = dense.dense_mlp
    monkeypatch.setattr(
        dense,
        "dense_mlp",
        lambda *a, **kw: calls.append(a[0].shape[0]) or real(*a, **kw),
    )
    out = nvfp4_dense.mlp(x, w1, s1, w2, s2, block=128, max_rows=1024, interpret=True)
    assert calls == [32, 16]
    assert _rel(out, dense.reference_mlp(x, w1, s1, w2, s2)) < 1e-2


def test_mlp_split_without_fused_kernel(monkeypatch):
    """No fused call fits: the MLP runs as its two fp4 linears (no dequantized dot)."""
    rng = np.random.default_rng(19)
    k, fs = 512, 256
    w1, s1 = _fp4(rng, 2, k, 256), _scales(rng, 2, k // 128, 256)
    w2, s2 = _fp4(rng, fs, k), _scales(rng, fs // 128, k)
    x = _x(rng, 48, k) * 0.3
    monkeypatch.setattr(dense, "mlp_chunk_rows", lambda *a, **kw: None)
    calls = []
    real = dense.dense_matmul
    monkeypatch.setattr(
        dense, "dense_matmul", lambda *a, **kw: calls.append(1) or real(*a, **kw)
    )
    out = nvfp4_dense.mlp(x, w1, s1, w2, s2, block=128, max_rows=1024, interpret=True)
    assert len(calls) == 2
    assert _rel(out, dense.reference_mlp(x, w1, s1, w2, s2)) < 2e-2


# ------------------------------------------------------------------------ row gate


class _Mx(torch.nn.Module):
    """An MXFP8 linear as loaded (e4m3 weight [N, K], e8m0 scale [N, K/32])."""

    def __init__(self, prefix, n, k):
        super().__init__()
        w8, sc = _mxfp8(np.random.default_rng(n), n, k)
        self.weight = torch.nn.Parameter(w8, requires_grad=False)
        self.weight_scale = torch.nn.Parameter(sc, requires_grad=False)
        self.prefix = prefix


def _fake_quantize(block, groups):
    def op(w, s):
        n, k = w.shape
        return (
            torch.zeros(k, n // 2, dtype=torch.uint8),
            torch.ones(k // block, n, dtype=torch.float32),
        )

    return op


@pytest.mark.parametrize("gate", [0, 256])
def test_row_gate_weights(knobs, monkeypatch, gate):
    """nvfp4_dense_max_rows 0: the fp4 weights replace the e4m3 ones (every bucket on
    fp4). N > 0 (-nvfp4d2r): the e4m3 weights stay (today's processing) next to the fp4
    buffers, and only buckets of <= N padded rows take fp4."""
    knobs(True, PHASE2)
    model_plan.pin_value("nvfp4_dense_max_rows", gate, monkeypatch)
    monkeypatch.setattr(nvfp4_dense, "_quantize_op", _fake_quantize)
    lin = _Mx("model.layers.5.block_sparse_moe.shared_experts.down_proj", 512, 256)
    quant.MiniMaxM3Mxfp8LinearMethod(True, 128).process_weights_after_loading(lin)
    assert nvfp4_dense.is_fp4(lin)
    w, s = nvfp4_dense.fp4_tensors(lin)
    assert w.dtype == torch.uint8 and s.dtype == torch.float32
    x8, x264 = torch.zeros(8, 256), torch.zeros(2, 132, 256)
    if gate:
        assert lin.weight.dtype == torch.float8_e4m3fn  # kept, per-channel e4m3
        assert lin.weight_scale.dtype == torch.bfloat16
        assert nvfp4_dense.GATED_WEIGHT in lin._buffers
        # Every bucket goes to the gated op (fp4 / e4m3 chosen inside the op).
        assert nvfp4_dense.GATED_OP in lin.__dict__
        assert nvfp4_dense.applies(lin, x8) and nvfp4_dense.applies(lin, x264)
        assert nvfp4_dense.takes(250) and not nvfp4_dense.takes(264)
    else:
        assert lin.weight is w and nvfp4_dense.GATED_WEIGHT not in lin._buffers
        assert nvfp4_dense.applies(lin, x8) and nvfp4_dense.applies(lin, x264)


def test_row_gate_mlp_forward(knobs, monkeypatch):
    """Row-gated MLP above the gate: the module's own (e4m3) path."""
    knobs(True, PHASE2)
    model_plan.pin_value("nvfp4_dense_max_rows", 256, monkeypatch)
    m = _Mlp()
    for lin in (m.gate_up_proj, m.down_proj):
        lin.__dict__[nvfp4_dense.ATTR] = 128
        lin.register_buffer(nvfp4_dense.GATED_WEIGHT, torch.zeros(1))
        lin.register_buffer(nvfp4_dense.GATED_SCALE, torch.zeros(1))
    assert nvfp4_dense.mlp_forward(m, torch.zeros(264, H, dtype=torch.bfloat16)) is None


def _e4m3(rng, k, n):
    w8 = jnp.asarray(rng.standard_normal((k, n)) * 2, jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    return w8, jnp.full((n,), 2.0**-6, jnp.bfloat16)


@pytest.fixture
def e4m3_knobs(monkeypatch):
    model_plan.pin_value("fp8_split_max_rows", 96, monkeypatch)
    model_plan.pin_value("fp8_split_min_rows", 0, monkeypatch)
    model_plan.pin_value("fp8_split_bf16", True, monkeypatch)
    model_plan.pin_value("fp8_split_vmem_linears", "", monkeypatch)
    model_plan.pin_value("fp8_split_qkv_vmem", False, monkeypatch)
    model_plan.pin_value("fp8_w8a8_max_rows", 0, monkeypatch)
    model_plan.pin_value("fp8_cast_min_rows", 0, monkeypatch)


def test_gated_linear_dispatch(e4m3_knobs):
    """Row gate inside the op: fp4 for <= gate padded rows; above, the e4m3 path the
    MXFP8 linear takes for that bucket (fp8_split range, else the widen dot)."""
    from vllm_torchtpu.models.minimax_m3.experimental.fp8_split import (
        split_e4m3_matmul,
    )

    rng = np.random.default_rng(29)
    k, n = 256, 256
    w4, s4 = _fp4(rng, k, n), _scales(rng, k // 128, n)
    w8, s8 = _e4m3(rng, k, n)
    lin = _Lin()
    lin.prefix = "model.layers.5.block_sparse_moe.shared_experts.down_proj"
    e4m3 = quant.e4m3_bucket_fn(lin)
    kw = dict(block=128, max_rows=1024, e4m3=e4m3, interpret=True)

    def run(rows, gate):
        x = _x(rng, rows, k)
        out = nvfp4_dense.gated_linear(x, w8, s8, w4, s4, gate=gate, **kw)
        return x, np.asarray(out.astype(jnp.float32))

    x, got = run(8, 16)  # fp4
    want = nvfp4_dense.linear(x, w4, s4, block=128, max_rows=1024, interpret=True)
    np.testing.assert_array_equal(got, np.asarray(want.astype(jnp.float32)))
    x, got = run(64, 16)  # e4m3, fp8_split range
    want = split_e4m3_matmul(x, w8, s8, bf16=True)
    np.testing.assert_array_equal(got, np.asarray(want.astype(jnp.float32)))
    x, got = run(264, 256)  # e4m3 widen dot, as the torch path
    xt = torch.from_numpy(np.asarray(x.astype(jnp.float32))).to(torch.bfloat16)
    wt = torch.from_numpy(np.asarray(w8.astype(jnp.float32))).to(torch.bfloat16)
    ref = (torch.matmul(xt, wt) * torch.tensor(2.0**-6, dtype=torch.bfloat16)).float()
    assert _rel(got, ref.numpy()) < 1e-2


def test_e4m3_bucket_fn_takes_widen_plan(e4m3_knobs, monkeypatch):
    """Above the gate, rows inside the linear's fp8_widen_linears range go through
    widen_planned_matmul (as `apply` does), not the XLA upcast dot."""
    model_plan.pin_value(
        "fp8_widen_linears", "shared_experts.gate_up_proj@64-512", monkeypatch
    )
    calls = []

    def spy(x, w, w_scale, plan):  # the kernel needs a TPU; its bits = the dot
        calls.append((math.prod(x.shape[:-1]), plan))
        return jnp.dot(x, w.astype(x.dtype)) * w_scale.astype(x.dtype)

    monkeypatch.setattr(quant, "widen_planned_matmul", spy)
    rng = np.random.default_rng(31)
    k, n = 256, 256
    w8, s8 = _e4m3(rng, k, n)
    lin = _Lin()
    lin.prefix = "model.layers.5.block_sparse_moe.shared_experts.gate_up_proj"
    e4m3 = quant.e4m3_bucket_fn(lin)
    x = _x(rng, 128, k)
    got = np.asarray(e4m3(x, w8, s8).astype(jnp.float32))
    assert calls and calls[0][0] == 128
    want = jnp.matmul(x, w8.astype(x.dtype)) * s8.astype(x.dtype)
    np.testing.assert_array_equal(got, np.asarray(want.astype(jnp.float32)))
    calls.clear()
    e4m3(_x(rng, 64, k), w8, s8)  # fp8_split range keeps the split dot
    assert not calls


def test_e4m3_bucket_fn_refuses_uncovered_paths(e4m3_knobs, monkeypatch):
    model_plan.pin_value("fp8_w8a8_max_rows", 16384, monkeypatch)
    with pytest.raises(ValueError):
        quant.e4m3_bucket_fn(_Lin())


class _GatedLinear(torch.nn.Module):
    """A row-gated fp4 linear as `prepare_linear(keep=True)` leaves it (meta)."""

    def __init__(self, prefix, k, n):
        super().__init__()
        self.prefix = prefix
        meta = dict(device="meta")
        self.weight = torch.nn.Parameter(
            torch.empty((k, n), dtype=torch.float8_e4m3fn, **meta), requires_grad=False
        )
        self.weight_scale = torch.nn.Parameter(
            torch.empty((n,), dtype=torch.bfloat16, **meta), requires_grad=False
        )
        self.register_buffer(
            nvfp4_dense.GATED_WEIGHT,
            torch.empty((k, n // 2), dtype=torch.float4_e2m1fn_x2, **meta),
        )
        self.register_buffer(
            nvfp4_dense.GATED_SCALE,
            torch.empty((k // 128, n), dtype=torch.float32, **meta),
        )
        self.__dict__[nvfp4_dense.ATTR] = 128
        self.__dict__[nvfp4_dense.GATED_OP] = nvfp4_dense.gated_linear_op(
            128, 1024, nvfp4_dense.row_gate(), quant.e4m3_bucket_fn(self), False
        )


def test_row_gate_keeps_placeholders(knobs, e4m3_knobs, monkeypatch):
    """d2r compile failure (shape_variants: a trace that cannot compile the bucket and
    whose inputs differ): the fp4 bucket (T=64) and the e4m3 bucket (T=264) of a
    row-gated linear and MLP give the compiled region the same inputs."""
    pytest.importorskip("torch_tpu")
    from tests.utils.placeholder_signature import assert_same_placeholders

    knobs(True, PHASE2)
    model_plan.pin_value("nvfp4_dense_max_rows", 256, monkeypatch)
    method = quant.MiniMaxM3Mxfp8LinearMethod(True, 128)
    qkv = _GatedLinear("model.layers.3.self_attn.qkv_proj", 256, 384)
    m = _Mlp()
    m.gate_up_proj = _GatedLinear("x.shared_experts.gate_up_proj", 256, 512)
    m.down_proj = _GatedLinear("x.shared_experts.down_proj", 256, 256)
    m.down_proj.reduce_results, m.down_proj.tp_size = False, 1

    def forward(x):
        y = method.apply(qkv, x)
        out = nvfp4_dense.mlp_forward(m, y[..., :256].contiguous())
        if out is None:  # MiniMaxM3MLP.forward's own path
            gu = method.apply(m.gate_up_proj, y[..., :256].contiguous())
            out = method.apply(
                m.down_proj, gu[..., :256] * torch.sigmoid(gu[..., 256:])
            )
        return out

    nvfp4_dense.gated_mlp_op(128, 1024)  # built at load, as prepare_linear does
    calls = []
    real = nvfp4_dense.gated_mlp_op
    monkeypatch.setattr(
        nvfp4_dense, "gated_mlp_op", lambda *a: calls.append(1) or real(*a)
    )
    assert_same_placeholders(
        {"gated": forward},
        lambda t: (torch.empty((t, 256), dtype=torch.bfloat16, device="meta"),),
        num_tokens=(64, 264),
    )
    assert calls == [1], "only the T=64 trace takes the fused fp4 MLP"


# -------------------------------------------------------- attention shard layout
# M3 attention: 64 q heads, 4 KV heads (and 4 index_q heads), 1 index_k head, head
# dim 128, hidden 6144. Split 1 = replicated (DDP3 disable_tp), 2 = TP2 in a TC pair.
HEADS, KV_HEADS, HD = 64, 4, 128
FULL_WIDTHS = nvfp4_dense.qkv_widths(1, HEADS, KV_HEADS, HD, HD)
SPLIT_ROWS = (8, 64, 136, 256, 512)


def test_qkv_widths_split():
    assert FULL_WIDTHS == (8192, 512, 512, 512, 128)
    # split 2: 32 q + 2 KV (+ 2 index_q) heads per TC, index_k replicated.
    assert nvfp4_dense.qkv_widths(2, HEADS, KV_HEADS, HD, HD) == (
        4096,
        256,
        256,
        256,
        128,
    )
    with pytest.raises(ValueError):
        nvfp4_dense.qkv_widths(8, HEADS, KV_HEADS, HD, HD)  # 4 KV heads, 8 ways


@pytest.mark.parametrize("split", [1, 2])
def test_split_shapes_tile_aligned(split):
    """Per-rank shard shapes at split 1 / 2: qkv K = H with q | k | v fp4 columns
    (index columns e4m3), o_proj K = 8192 / split; whole 128-row scale blocks,
    128-lane fp4 columns, and one `dense_matmul` call within VMEM for every
    bucket up to the 512-row cap."""
    widths = nvfp4_dense.qkv_widths(split, HEADS, KV_HEADS, HD, HD)
    qkv_fp4 = sum(widths[:3])
    o_k = HEADS * HD // split
    assert qkv_fp4 == 9216 // split and o_k == 8192 // split
    shapes = {"qkv_proj": (H, qkv_fp4), "o_proj": (o_k, H)}
    for kind, (k, n) in shapes.items():
        nvfp4_dense.check_shard(kind, k, n, split, nvfp4_dense.BLOCK)
        assert k % nvfp4_dense.BLOCK == 0 and n % 128 == 0
        for rows in SPLIT_ROWS:
            assert dense.pad_rows(rows) <= dense.FUSED_MAX_ROWS
            assert dense.matmul_chunk_rows(rows, k, n, nvfp4_dense.BLOCK) == rows, (
                kind,
                rows,
            )
    # the index columns (iq | ik) stay e4m3 next to them
    assert sum(widths[3:]) == 512 // split + 128


def test_check_shard_refuses_straddles():
    with pytest.raises(ValueError, match="straddles"):
        nvfp4_dense.check_shard("o_proj", 8192 // 128, H, 128, 128)  # K 64
    with pytest.raises(ValueError, match="128-lane"):
        nvfp4_dense.check_shard("qkv_proj", H, 4608 + 64, 2, 128)


def test_qkv_shard_columns():
    cols = [
        np.asarray(nvfp4_dense.qkv_shard_columns(FULL_WIDTHS, 2, r)) for r in (0, 1)
    ]
    assert len(cols[0]) == len(cols[1]) == 4096 + 3 * 256 + 128
    # q halves, then k / v / index_q halves, index_k (last 128) on both ranks
    assert cols[0][0] == 0 and cols[1][0] == 4096
    assert cols[0][4096] == 8192 and cols[1][4096] == 8192 + 256
    np.testing.assert_array_equal(cols[0][-128:], cols[1][-128:])
    np.testing.assert_array_equal(cols[0][-128:], np.arange(9728, 9856))
    both = np.union1d(cols[0], cols[1])
    np.testing.assert_array_equal(both, np.arange(sum(FULL_WIDTHS)))


def test_split_shards_match_full_fp4():
    """Requantizing a rank's MXFP8 shard = slicing the full-matrix fp4 result
    (bitwise: no scale block straddles the split). qkv at a reduced K (the column
    layout is K-independent), o_proj on its row split, plus the index columns'
    e4m3 per-channel copy."""
    rng = np.random.default_rng(29)
    k = 512
    w8, sc = _mxfp8(rng, sum(FULL_WIDTHS), k)
    fp4_full = sum(FULL_WIDTHS[:3])
    qf, sf, wif, sif = nvfp4_dense.quantize_mxfp8_split(
        _jax(w8), _jax(sc), block=128, fp4_cols=fp4_full
    )
    for rank in (0, 1):
        cols = np.asarray(nvfp4_dense.qkv_shard_columns(FULL_WIDTHS, 2, rank))
        local = nvfp4_dense.qkv_widths(2, HEADS, KV_HEADS, HD, HD)
        fp4_local = sum(local[:3])
        rows = torch.from_numpy(cols.copy())
        q, s, wi, si = nvfp4_dense.quantize_mxfp8_split(
            _jax(w8[rows]), _jax(sc[rows]), block=128, fp4_cols=fp4_local
        )
        qs, ss = nvfp4_dense.shard_fp4(
            qf, sf, "qkv_proj", 2, rank, full_widths=FULL_WIDTHS
        )
        np.testing.assert_array_equal(
            np.asarray(q.astype(jnp.float32)), np.asarray(qs.astype(jnp.float32))
        )
        np.testing.assert_array_equal(np.asarray(s), np.asarray(ss))
        idx = cols[fp4_local:] - fp4_full
        np.testing.assert_array_equal(
            np.asarray(wi.astype(jnp.float32)),
            np.asarray(wif[:, idx].astype(jnp.float32)),
        )
        np.testing.assert_array_equal(np.asarray(si), np.asarray(sif[idx]))
    # o_proj [N = H/8 reduced, K = 8192]: row split = input columns of the MXFP8 weight
    n, ko = 256, HEADS * HD
    w8, sc = _mxfp8(rng, n, ko)
    qf, sf = nvfp4_dense.quantize_mxfp8(_jax(w8), _jax(sc), block=128, groups=0)
    half = ko // 2
    for rank in (0, 1):
        q, s = nvfp4_dense.quantize_mxfp8(
            _jax(w8[:, rank * half : (rank + 1) * half].contiguous()),
            _jax(sc[:, rank * half // 32 : (rank + 1) * half // 32].contiguous()),
            block=128,
            groups=0,
        )
        qs, ss = nvfp4_dense.shard_fp4(qf, sf, "o_proj", 2, rank)
        assert q.shape == (half, n) and s.shape == (half // 128, n)
        np.testing.assert_array_equal(
            np.asarray(q.astype(jnp.float32)), np.asarray(qs.astype(jnp.float32))
        )
        np.testing.assert_array_equal(np.asarray(s), np.asarray(ss))
    # split 1 is the full matrix
    assert nvfp4_dense.shard_fp4(qf, sf, "o_proj", 1, 0)[0] is qf


class _QkvLayer(torch.nn.Module):
    def __init__(self, split):
        super().__init__()
        self.prefix = "model.layers.3.self_attn.qkv_proj"
        self.total_num_heads, self.num_heads = HEADS, HEADS // split
        widths = nvfp4_dense.qkv_widths(split, HEADS, KV_HEADS, HD, HD)
        self.logical_widths = list(widths)
        self.weight = torch.nn.Parameter(
            torch.empty(sum(self.logical_widths), H), requires_grad=False
        )


class _OLayer(torch.nn.Module):
    def __init__(self, split):
        super().__init__()
        self.prefix = "model.layers.3.self_attn.o_proj"
        self.input_size = HEADS * HD
        self.input_size_per_partition = HEADS * HD // split
        self.weight = torch.nn.Parameter(
            torch.empty(H, HEADS * HD // split), requires_grad=False
        )


@pytest.mark.parametrize("split", [1, 2])
def test_check_layout_knob(monkeypatch, split):
    """nvfp4_dense_split 1 / 2 accepts attention linears built that way and refuses
    the other layout; 0 (default) checks nothing; MLP linears are never checked."""
    model_plan.pin_value("nvfp4_dense_split", 0, monkeypatch)
    nvfp4_dense.check_layout(_OLayer(8), 128)  # TP8 today: unchecked
    model_plan.pin_value("nvfp4_dense_split", split, monkeypatch)
    for layer in (_QkvLayer(split), _OLayer(split)):
        assert nvfp4_dense.layer_split(layer) == split
        nvfp4_dense.check_layout(layer, 128)
    other = 3 - split
    for layer in (_QkvLayer(other), _OLayer(other)):
        with pytest.raises(ValueError, match="nvfp4_dense_split"):
            nvfp4_dense.check_layout(layer, 128)
    mlp = _Lin()
    mlp.prefix = "model.layers.3.block_sparse_moe.shared_experts.down_proj"
    nvfp4_dense.check_layout(mlp, 128)
