# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU unit tests for Wave 17 prefill optimizations.

Covers:
1. VLLM_TPU_QSA_LOAD_FP8 (Commit 5): upstream e00f2f43db port behind default-OFF flag
   in models/vllm/qwen4_exp/{ops/fp8_linear.py,quant.py,qsa.py}, off-path 100% untouched,
   chip gating, quantize_weight_per_channel, process_weights_after_loading, and
   fp8_linear_jax W8A16 (<=64) & W8A8 (>64) cos_sim > 0.999.
"""

from __future__ import annotations

import ast
import importlib
import os
import subprocess
import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vllm_torchtpu import envs  # noqa: E402


@contextmanager
def temp_env(**updates: str | None):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _sim_fp8_e4m3fn(x: np.ndarray) -> np.ndarray:
    """Bit-accurate float8_e4m3fn (1-4-3, bias=7, max=448, no inf) round-to-nearest-even."""
    xf = np.asarray(x, dtype=np.float32)
    sign = np.sign(xf)
    ax = np.minimum(np.abs(xf), np.float32(448.0))
    sub_step = np.float32(2.0 ** -9)
    sub_val = np.rint(ax / sub_step) * sub_step
    safe = np.maximum(ax, np.float32(2.0 ** -6))
    exp = np.floor(np.log2(safe))
    step = np.ldexp(np.float32(1.0), exp.astype(np.int32) - 3)
    norm_val = np.rint(ax / step) * step
    out = np.where(ax < np.float32(2.0 ** -6), sub_val, norm_val)
    return (sign * np.minimum(out, np.float32(448.0))).astype(np.float32)


class _Fp8Arr:
    """Numpy array wrapper preserving logical BF16 / FP8 E4M3FN dtype for CPU parity tests."""

    def __init__(self, arr: np.ndarray, dtype: str = "f32"):
        self._a = np.asarray(arr, dtype=np.float32)
        self.dtype = dtype

    @property
    def shape(self):
        return self._a.shape

    def astype(self, dt):
        if dt == "fp8":
            return _Fp8Arr(_sim_fp8_e4m3fn(self._a), "fp8")
        return _Fp8Arr(self._a.astype(np.float32), dt)

    def __getitem__(self, idx):
        return _Fp8Arr(self._a[idx], self.dtype)

    def __mul__(self, other):
        ov = other._a if isinstance(other, _Fp8Arr) else other
        return _Fp8Arr(self._a * ov, "f32")

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        ov = other._a if isinstance(other, _Fp8Arr) else other
        return _Fp8Arr(self._a / ov, "f32")

    def __rtruediv__(self, other):
        ov = other._a if isinstance(other, _Fp8Arr) else other
        return _Fp8Arr(ov / self._a, "f32")


@contextmanager
def _qsa_fp8_stubs():
    """Minimal torch/jax/vllm stubs for testing qwen4_exp/ops/fp8_linear.py and quant.py."""
    saved: dict[str, types.ModuleType | None] = {}
    mods: dict[str, types.ModuleType] = {}

    def pkg(name: str) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__path__ = []
        mods[name] = m
        return m

    def mod(name: str) -> types.ModuleType:
        m = types.ModuleType(name)
        mods[name] = m
        return m

    class _Dev:
        def __init__(self, t="cpu"):
            self.type = t

    class _NumTorchTensor:
        def __init__(self, arr: np.ndarray, dtype: str = "bf16", device: str = "cpu"):
            self._a = np.asarray(arr, dtype=np.float32)
            self.dtype = dtype
            self.device = _Dev(device)

        @property
        def data(self):
            return self

        @property
        def shape(self):
            return self._a.shape

        def dim(self):
            return self._a.ndim

        def to(self, dt):
            if dt == "fp8":
                return _NumTorchTensor(_sim_fp8_e4m3fn(self._a), "fp8", self.device.type)
            return _NumTorchTensor(self._a.astype(np.float32), dt, self.device.type)

        def abs(self):
            return _NumTorchTensor(np.abs(self._a), self.dtype, self.device.type)

        def amax(self, dim=1, keepdim=False):
            return _NumTorchTensor(np.max(self._a, axis=dim, keepdims=keepdim), self.dtype, self.device.type)

        def clamp(self, lo=None, hi=None, *, min=None, max=None):
            lo_v = min if min is not None else lo
            hi_v = max if max is not None else hi
            return _NumTorchTensor(np.clip(self._a, lo_v, hi_v), self.dtype, self.device.type)

        def t(self):
            return _NumTorchTensor(self._a.T.copy(), self.dtype, self.device.type)

        def transpose(self, d0, d1):
            return _NumTorchTensor(np.swapaxes(self._a, d0, d1).copy(), self.dtype, self.device.type)

        def contiguous(self):
            return self

        def reshape(self, *s):
            shp = s[0] if len(s) == 1 and isinstance(s[0], tuple) else s
            return _NumTorchTensor(self._a.reshape(shp).copy(), self.dtype, self.device.type)

        def new_empty(self, *s):
            return _NumTorchTensor(np.zeros(s, dtype=np.float32), self.dtype, self.device.type)

        def __truediv__(self, other):
            ov = other._a if isinstance(other, _NumTorchTensor) else other
            return _NumTorchTensor(self._a / ov, "f32", self.device.type)

        def __add__(self, other):
            ov = other._a if isinstance(other, _NumTorchTensor) else other
            return _NumTorchTensor(self._a + ov, self.dtype, self.device.type)

    torch_m = pkg("torch")
    torch_m.Tensor = _NumTorchTensor
    torch_m.dtype = object
    torch_m.float32 = "f32"
    torch_m.bfloat16 = "bf16"
    torch_m.float8_e4m3fn = "fp8"
    nn_m = mod("torch.nn")

    class _Module:
        pass

    nn_m.Module = _Module
    torch_m.nn = nn_m

    jax_m = pkg("jax")
    jnp_m = mod("jax.numpy")
    jnp_m.float32 = "f32"
    jnp_m.bfloat16 = "bf16"
    jnp_m.float8_e4m3fn = "fp8"
    jnp_m.finfo = lambda dt: (
        SimpleNamespace(max=448.0, tiny=float(np.finfo(np.float32).tiny))
        if dt == "fp8"
        else np.finfo(np.float32)
    )
    jnp_m.abs = lambda x: _Fp8Arr(np.abs(x._a), x.dtype)
    jnp_m.max = lambda x, axis=None, keepdims=False: _Fp8Arr(np.max(x._a, axis=axis, keepdims=keepdims), x.dtype)
    jnp_m.maximum = lambda a, b: _Fp8Arr(np.maximum(a._a, b._a if isinstance(b, _Fp8Arr) else b), a.dtype)
    jnp_m.clip = lambda x, lo, hi: _Fp8Arr(np.clip(x._a, lo, hi), x.dtype)
    jax_m.numpy = jnp_m
    jax_m.Array = _Fp8Arr

    lax_m = mod("jax.lax")
    dot_calls: list[tuple[str, str, tuple[int, ...], tuple[int, ...]]] = []

    def _dot_general(lhs, rhs, dims, preferred_element_type=None):
        dot_calls.append((lhs.dtype, rhs.dtype, lhs.shape, rhs.shape))
        return _Fp8Arr(lhs._a @ rhs._a, "f32")

    lax_m.dot_general = _dot_general
    jax_m.lax = lax_m

    pkg("jax.experimental")
    pkg("jax.experimental.pallas")
    pltpu_m = mod("jax.experimental.pallas.tpu")

    class _ChipVersion:
        TPU_5E = "v5e"
        TPU_6E = "v6e"
        TPU_7 = "v7"
        TPU_7X = "v7x"
        TPU_8I = "v8i"

    pltpu_m.ChipVersion = _ChipVersion
    chip_holder = [None]

    def _get_tpu_info():
        if chip_holder[0] is None:
            raise ValueError("not on TPU")
        return SimpleNamespace(chip_version=chip_holder[0])

    pltpu_m.get_tpu_info = _get_tpu_info

    # torch_tpu._internal.pallas stub
    pkg("torch_tpu")
    pkg("torch_tpu._internal")
    tt_pallas = mod("torch_tpu._internal.pallas")

    def _jax_op(name, fn):
        def _op(x, w_q, w_scale, w8a16_max_rows=0):
            res = fn(
                _Fp8Arr(x._a, x.dtype),
                _Fp8Arr(w_q._a, w_q.dtype),
                _Fp8Arr(w_scale._a, "f32"),
                w8a16_max_rows,
            )
            return _NumTorchTensor(res._a, res.dtype, x.device.type)

        _op.register_fake = lambda f: None
        return _op

    tt_pallas.jax_op = _jax_op

    # vllm stubs
    pkg("vllm")
    pkg("vllm.model_executor")
    pkg("vllm.model_executor.layers")
    lin_m = mod("vllm.model_executor.layers.linear")

    class LinearMethodBase:
        pass

    class UnquantizedLinearMethod(LinearMethodBase):
        def create_weights(self, layer, input_size_per_partition, output_partition_sizes, *a, **kw):
            layer.weight = _NumTorchTensor(
                np.zeros((sum(output_partition_sizes), input_size_per_partition), dtype=np.float32),
                "bf16",
            )

    class LinearBase(_Module):
        def __init__(self, prefix="", quant_method=None):
            self.prefix = prefix
            self.quant_method = quant_method or UnquantizedLinearMethod()

    lin_m.LinearBase = LinearBase
    lin_m.LinearMethodBase = LinearMethodBase
    lin_m.UnquantizedLinearMethod = UnquantizedLinearMethod

    vlog_m = mod("vllm.logger")
    vlog_m.init_logger = lambda _n: SimpleNamespace(
        info=lambda *a, **k: None,
        info_once=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        debug=lambda *a, **k: None,
    )
    vutils_m = mod("vllm.model_executor.utils")
    vutils_m.replace_parameter = lambda layer, name, val: setattr(layer, name, val)
    vutils_m.set_weight_attrs = lambda w, attrs: [setattr(w, k, v) for k, v in attrs.items()]

    # Stub parent package initializers that pull heavy vLLM registries on import
    m_vllm_pkg = pkg("vllm_torchtpu.models.vllm")
    m_vllm_pkg.__path__ = [str(SRC / "vllm_torchtpu/models/vllm")]
    m_q4_pkg = pkg("vllm_torchtpu.models.vllm.qwen4_exp")
    m_q4_pkg.__path__ = [str(SRC / "vllm_torchtpu/models/vllm/qwen4_exp")]
    # vllm_torchtpu.utils & linear_common stubs (avoid importing full torch-dependent utils.py)
    lc_m = mod("vllm_torchtpu.layers.adapter.linear_common")
    lc_m.KEEP_VLLM_LAYOUT_ATTR = "_tpu_keep_vllm_weight_layout"
    u_m = mod("vllm_torchtpu.utils")
    u_m.fresh_buffer = lambda t: _NumTorchTensor(t._a.copy(), t.dtype, t.device.type)
    synced: list = []
    u_m.synchronize_tensors = lambda ts: synced.extend(ts)

    for k, m in mods.items():
        saved[k] = sys.modules.get(k)
        sys.modules[k] = m
    for drop in (
        "vllm_torchtpu.models.vllm.qwen4_exp.ops.fp8_linear",
        "vllm_torchtpu.models.vllm.qwen4_exp.quant",
    ):
        saved[drop] = sys.modules.pop(drop, None)

    try:
        yield SimpleNamespace(
            Tensor=_NumTorchTensor,
            Fp8Arr=_Fp8Arr,
            ChipVersion=_ChipVersion,
            chip_holder=chip_holder,
            dot_calls=dot_calls,
            LinearBase=LinearBase,
            UnquantizedLinearMethod=UnquantizedLinearMethod,
            synced=synced,
        )
    finally:
        for drop in (
            "vllm_torchtpu.models.vllm.qwen4_exp.ops.fp8_linear",
            "vllm_torchtpu.models.vllm.qwen4_exp.quant",
        ):
            sys.modules.pop(drop, None)
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


class TestWave17PrefillEnvsAndForbidden(unittest.TestCase):
    def test_wave17_prefill_flags_default_off(self):
        for name in (
            "VLLM_TPU_QSA_LOAD_FP8",
            "VLLM_TPU_GDN_PREFILL_TRI_BLOCK_16",
        ):
            with temp_env(**{name: None}):
                self.assertFalse(getattr(envs, name), f"{name} must be default-OFF")

    def test_forbidden_files_clean(self):
        for rel in (
            "src/vllm_torchtpu/runner/candidate_sampling.py",
            "src/vllm_torchtpu/runner/rejection_sampler.py",
            "src/vllm_torchtpu/layers/core/attention_metadata.py",
            "src/vllm_torchtpu/layers/core/kv_offload/raiden_store.py",
        ):
            res = subprocess.run(
                ["git", "diff", "--name-only", "0ba78eb165", "--", rel],
                cwd=str(REPO),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(res.stdout.strip(), "", f"{rel} must not be modified")


class TestWave17QsaLoadFp8(unittest.TestCase):
    def test_qsa_py_wiring_is_gated_on_flag(self):
        src = (REPO / "src/vllm_torchtpu/models/vllm/qwen4_exp/qsa.py").read_text()
        tree = ast.parse(src)
        self.assertIn("envs.VLLM_TPU_QSA_LOAD_FP8", src)
        self.assertIn("enable_fp8_projection", src)
        # Ensure enable_fp8_projection is ONLY invoked inside an `if envs.VLLM_TPU_QSA_LOAD_FP8:` guard
        found_guarded = False
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                test_src = ast.get_source_segment(src, node.test) or ""
                if "VLLM_TPU_QSA_LOAD_FP8" in test_src:
                    body_src = "\n".join(ast.get_source_segment(src, s) or "" for s in node.body)
                    if "enable_fp8_projection" in body_src:
                        found_guarded = True
                        for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj"):
                            self.assertIn(proj, body_src)
        self.assertTrue(found_guarded, "enable_fp8_projection must be gated by VLLM_TPU_QSA_LOAD_FP8")

    def test_chip_gating_weight_quant_and_lifecycle(self):
        with _qsa_fp8_stubs() as st:
            quant = importlib.import_module("vllm_torchtpu.models.vllm.qwen4_exp.quant")

            # Off-TPU and v6e stay BF16
            for bad_chip in (None, st.ChipVersion.TPU_5E, st.ChipVersion.TPU_6E):
                st.chip_holder[0] = bad_chip
                lay = st.LinearBase("layers.3.self_attn.q_proj")
                self.assertFalse(quant.enable_fp8_projection(lay))
                self.assertIsInstance(lay.quant_method, st.UnquantizedLinearMethod)

            # v7, v7x, v8i switch cleanly
            for good_chip in (st.ChipVersion.TPU_7, st.ChipVersion.TPU_7X, st.ChipVersion.TPU_8I):
                st.chip_holder[0] = good_chip
                lay = st.LinearBase("layers.3.self_attn.q_proj")
                self.assertTrue(quant.enable_fp8_projection(lay))
                self.assertIsInstance(lay.quant_method, quant.Qwen4ExpFp8LinearMethod)

            # End-to-end quantize + process_weights_after_loading + apply (W8A16 & W8A8)
            st.chip_holder[0] = st.ChipVersion.TPU_7X
            rng = np.random.default_rng(1710)
            n_out, n_in = 512, 256
            w_np = rng.standard_normal((n_out, n_in)).astype(np.float32) * 0.04
            w_np[0, :] = 0.0  # all-zero row: must stay finite with normal float32 scale

            lay = st.LinearBase("layers.3.self_attn.q_proj")
            self.assertTrue(quant.enable_fp8_projection(lay, w8a16_max_rows=64))
            lay.weight = st.Tensor(w_np, "bf16", device="tpu")
            orig_w = lay.weight
            lay.quant_method.process_weights_after_loading(lay)

            self.assertTrue(getattr(orig_w, "requantization_source", False))
            self.assertEqual(lay.weight.dtype, "fp8")
            self.assertEqual(lay.weight.shape, (n_in, n_out))  # stored (k, n)
            self.assertEqual(lay.weight_scale.shape, (n_out,))
            self.assertTrue(np.all(np.isfinite(lay.weight._a)))
            self.assertTrue(np.all(np.isfinite(lay.weight_scale._a)))
            self.assertGreater(float(lay.weight_scale._a[0]), 0.0)
            np.testing.assert_array_equal(lay.weight._a[:, 0], 0.0)
            self.assertEqual(len(st.synced), 2)

            # Reload idempotency: second call is a no-op
            prev_w = lay.weight
            lay.quant_method.process_weights_after_loading(lay)
            self.assertIs(lay.weight, prev_w)

            # W8A16 branch (m = 32 <= 64): BF16 LHS x BF16-cast RHS
            st.dot_calls.clear()
            x_small = rng.standard_normal((32, n_in)).astype(np.float32)
            y_small = lay.quant_method.apply(lay, st.Tensor(x_small, "bf16"))
            y_small_ref = x_small @ w_np.T
            self.assertEqual(st.dot_calls[-1][0], "bf16")
            self.assertEqual(st.dot_calls[-1][1], "bf16")
            cos_w8a16 = float(
                np.sum(y_small._a * y_small_ref)
                / (np.linalg.norm(y_small._a) * np.linalg.norm(y_small_ref))
            )
            self.assertGreater(cos_w8a16, 0.999, f"W8A16 cos_sim={cos_w8a16}")

            # W8A8 branch (m = 128 > 64, with all-zero token row): FP8 LHS x FP8 RHS
            st.dot_calls.clear()
            x_big = rng.standard_normal((128, n_in)).astype(np.float32)
            x_big[5, :] = 0.0
            y_big = lay.quant_method.apply(lay, st.Tensor(x_big, "bf16"))
            y_big_ref = x_big @ w_np.T
            self.assertEqual(st.dot_calls[-1][0], "fp8")
            self.assertEqual(st.dot_calls[-1][1], "fp8")
            self.assertTrue(np.all(np.isfinite(y_big._a)))
            np.testing.assert_array_equal(y_big._a[5], 0.0)
            cos_w8a8 = float(
                np.sum(y_big._a * y_big_ref)
                / (np.linalg.norm(y_big._a) * np.linalg.norm(y_big_ref))
            )
            self.assertGreater(cos_w8a8, 0.999, f"W8A8 cos_sim={cos_w8a8}")

            # KEEP_VLLM_LAYOUT_ATTR keeps [n_out, n_in] storage and transposes in apply
            lay_k = st.LinearBase("layers.3.self_attn.o_proj")
            setattr(lay_k, "_tpu_keep_vllm_weight_layout", True)
            quant.enable_fp8_projection(lay_k, w8a16_max_rows=64)
            lay_k.weight = st.Tensor(w_np, "bf16")
            lay_k.quant_method.process_weights_after_loading(lay_k)
            self.assertEqual(lay_k.weight.shape, (n_out, n_in))
            y_k = lay_k.quant_method.apply(lay_k, st.Tensor(x_big, "bf16"))
            np.testing.assert_allclose(y_k._a, y_big._a, rtol=1e-6, atol=1e-6)



@contextmanager
def _gdn_v3_stubs():
    """Minimal jax/pallas stubs for GDN v3 config.py, tiling.py, and compute_gdn.py."""
    saved: dict[str, types.ModuleType | None] = {}
    mods: dict[str, types.ModuleType] = {}

    def pkg(name: str) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__path__ = []
        mods[name] = m
        return m

    def mod(name: str) -> types.ModuleType:
        m = types.ModuleType(name)
        mods[name] = m
        return m

    jax_m = pkg("jax")
    jnp_m = mod("jax.numpy")
    jnp_m.float32 = np.float32
    jnp_m.bfloat16 = np.float32
    jnp_m.int32 = np.int32
    jnp_m.int16 = np.int16
    jnp_m.uint8 = np.uint8
    jnp_m.dtype = np.dtype
    jnp_m.concatenate = np.concatenate
    jnp_m.concat = np.concatenate
    jnp_m.stack = np.stack
    jnp_m.sum = np.sum
    jnp_m.where = np.where
    jnp_m.sqrt = np.sqrt
    jnp_m.exp = np.exp
    jax_m.numpy = jnp_m
    jax_m.Array = np.ndarray
    jax_m.tree_util = SimpleNamespace(register_dataclass=lambda cls: cls)
    jax_m.ShapeDtypeStruct = lambda shape, dtype: SimpleNamespace(shape=shape, dtype=dtype)

    dot_calls = [0]
    lax_m = mod("jax.lax")

    def _dot(a, b, dimension_numbers=None, preferred_element_type=None):
        dot_calls[0] += 1
        # Batch dim (0,), contract (2,) with (1,) -> standard batched matmul
        return (np.asarray(a, dtype=np.float32) @ np.asarray(b, dtype=np.float32)).astype(np.float32)

    lax_m.dot = _dot
    lax_m.DotDimensionNumbers = object
    lax_m.broadcasted_iota = lambda dt, shp, dim: np.broadcast_to(
        np.arange(shp[dim], dtype=np.dtype(dt)).reshape(
            tuple(shp[dim] if i == dim else 1 for i in range(len(shp)))
        ),
        shp,
    ).copy()
    jax_m.lax = lax_m

    pkg("jax.experimental")
    pl_m = pkg("jax.experimental.pallas")
    pl_m.cdiv = lambda a, b: (a + b - 1) // b
    pltpu_m = mod("jax.experimental.pallas.tpu")
    pltpu_m.get_tpu_info = lambda: SimpleNamespace(num_lanes=128, vmem_capacity_bytes=67043328)
    pltpu_m.VMEM = lambda shp, dt: SimpleNamespace(shape=shp, dtype=dt)
    pltpu_m.SemaphoreType = SimpleNamespace(DMA=lambda shp: SimpleNamespace(shape=shp))
    pl_m.tpu = pltpu_m

    for k, m in mods.items():
        saved[k] = sys.modules.get(k)
        sys.modules[k] = m
    for drop in (
        "vllm_torchtpu.kernels.gdn.v3.config",
        "vllm_torchtpu.kernels.gdn.v3.compute_gdn",
        "vllm_torchtpu.kernels.gdn.v3.tiling",
    ):
        saved[drop] = sys.modules.pop(drop, None)
    try:
        yield SimpleNamespace(dot_calls=dot_calls)
    finally:
        for drop in (
            "vllm_torchtpu.kernels.gdn.v3.config",
            "vllm_torchtpu.kernels.gdn.v3.compute_gdn",
            "vllm_torchtpu.kernels.gdn.v3.tiling",
        ):
            sys.modules.pop(drop, None)
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


class TestWave17GdnPrefillTriBlock16(unittest.TestCase):
    def test_config_selection_and_guards(self):
        with _gdn_v3_stubs():
            cfg_mod = importlib.import_module("vllm_torchtpu.kernels.gdn.v3.config")
            cg_mod = importlib.import_module("vllm_torchtpu.kernels.gdn.v3.compute_gdn")

            def _make_cfg(*, n_v=48, chunk=128, is_kda=False, use_recurrent=False):
                return cfg_mod.GDNConfig(
                    mode=cfg_mod.GDNMode.BATCHED if use_recurrent else cfg_mod.GDNMode.PER_SEQ,
                    dtypes=cfg_mod.Dtypes(
                        act_in=np.float32,
                        act_out=np.float32,
                        compute=np.float32,
                        recurrent_state=np.float32,
                        conv_state=np.float32,
                    ),
                    batch_size=1,
                    dim_size=2 * 16 * 128 + n_v * 128,
                    kernel_size=4,
                    tile_size=1 if use_recurrent else chunk,
                    num_kq_heads=16,
                    num_v_heads=n_v,
                    kq_head_dim=128,
                    v_head_dim=128,
                    attention_mode=(
                        cfg_mod.AttentionMode.KDA if is_kda else cfg_mod.AttentionMode.GDN
                    ),
                    window_size=chunk if use_recurrent else 1,
                )

            for n_v in (16, 24, 48):
                cfg = _make_cfg(n_v=n_v, chunk=128)
                with temp_env(
                    VLLM_TPU_GDN_DIRECT_SOLVE="1",
                    VLLM_TPU_GDN_PREFILL_TRI_BLOCK_16="0",
                ):
                    self.assertEqual(cfg.triangular_block_size, 8)
                    self.assertEqual(cg_mod.resolve_tri_block_size(cfg), 8)
                    self.assertIn("_ds", cfg.get_kernel_name())
                    self.assertNotIn("_tb16", cfg.get_kernel_name())

                with temp_env(
                    VLLM_TPU_GDN_DIRECT_SOLVE="1",
                    VLLM_TPU_GDN_PREFILL_TRI_BLOCK_16="1",
                ):
                    self.assertEqual(cfg.triangular_block_size, 16)
                    self.assertEqual(cg_mod.resolve_tri_block_size(cfg), 16)
                    self.assertIn("_ds", cfg.get_kernel_name())
                    self.assertIn("_tb16", cfg.get_kernel_name())

            # Guards: KDA, recurrent, and small chunk (<16) must NOT be overridden to 16
            with temp_env(
                VLLM_TPU_GDN_DIRECT_SOLVE="1",
                VLLM_TPU_GDN_PREFILL_TRI_BLOCK_16="1",
            ):
                cfg_kda = _make_cfg(n_v=48, chunk=128, is_kda=True)
                self.assertEqual(cfg_kda.triangular_block_size, 4)
                self.assertEqual(cg_mod.resolve_tri_block_size(cfg_kda), 4)
                self.assertNotIn("_tb16", cfg_kda.get_kernel_name())

                cfg_rec = _make_cfg(n_v=48, chunk=16, use_recurrent=True)
                self.assertEqual(cfg_rec.triangular_block_size, 8)
                self.assertEqual(cg_mod.resolve_tri_block_size(cfg_rec), 8)
                self.assertNotIn("_tb16", cfg_rec.get_kernel_name())

                cfg_sm = _make_cfg(n_v=48, chunk=8)
                self.assertEqual(cfg_sm.triangular_block_size, 8)
                self.assertEqual(cg_mod.resolve_tri_block_size(cfg_sm), 8)

    def test_solve_triangular_rhs_and_invert_parity_and_dot_count(self):
        with _gdn_v3_stubs() as st:
            cg_mod = importlib.import_module("vllm_torchtpu.kernels.gdn.v3.compute_gdn")
            rng = np.random.default_rng(1711)
            H, C, D = 4, 128, 128
            # Realistic strictly lower triangular L with exponential causal decay
            raw = rng.standard_normal((H, C, C)).astype(np.float32) * 0.08
            idx = np.arange(C)
            decay = np.exp(-0.08 * np.maximum(idx[:, None] - idx[None, :], 0)).astype(np.float32)
            strict_lower = np.where(idx[:, None] > idx[None, :], raw * decay[None, :, :], 0.0).astype(np.float32)
            rhs = rng.standard_normal((H, C, D)).astype(np.float32)

            # Exact reference via numpy.linalg.solve((I + L), rhs)
            eye = np.broadcast_to(np.eye(C, dtype=np.float32), (H, C, C))
            x_exact = np.linalg.solve(eye + strict_lower, rhs)

            if hasattr(cg_mod, "solve_triangular_rhs"):
                st.dot_calls[0] = 0
                x_b8 = cg_mod.solve_triangular_rhs(strict_lower, rhs, block_size=8)
                dots_b8 = st.dot_calls[0]

                st.dot_calls[0] = 0
                x_b16 = cg_mod.solve_triangular_rhs(strict_lower, rhs, block_size=16)
                dots_b16 = st.dot_calls[0]

                # Sequential lax.dot chain halved: 15 -> 7!
                self.assertEqual(dots_b8, 15)
                self.assertEqual(dots_b16, 7)
                np.testing.assert_allclose(x_b16, x_b8, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(x_b16, x_exact, rtol=1e-5, atol=1e-5)

            # invert_triangular_matrix parity & 15 -> 7 lax.dot reduction
            t_mat = eye + strict_lower
            st.dot_calls[0] = 0
            inv_b8 = cg_mod.invert_triangular_matrix(t_mat, block_size=8)
            inv_dots_b8 = st.dot_calls[0]

            st.dot_calls[0] = 0
            inv_b16 = cg_mod.invert_triangular_matrix(t_mat, block_size=16)
            inv_dots_b16 = st.dot_calls[0]

            self.assertEqual(inv_dots_b8, 15)
            self.assertEqual(inv_dots_b16, 7)
            np.testing.assert_allclose(inv_b16, inv_b8, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(inv_b16 @ rhs, x_exact, rtol=1e-5, atol=1e-5)

    def test_vmem_budget_tri_block_16(self):
        with _gdn_v3_stubs():
            tiling = importlib.import_module("vllm_torchtpu.kernels.gdn.v3.tiling")
            vmem_limit = int(0.80 * 67043328)  # 51.15 MiB TPU v7x GDN VMEM cap
            import inspect
            has_vh = "vhead_tile" in inspect.signature(tiling.get_vmem_estimate_bytes).parameters
            for vhead_tile, chunk_sz in ((16, 128), (24, 128), (48, 64)):
                kw = {"vhead_tile": vhead_tile if vhead_tile < 48 else 0} if has_vh else {}
                base_est = tiling.get_vmem_estimate_bytes(
                    tile_b=1,
                    chunk_sz=chunk_sz,
                    n_kq=16,
                    n_v=48,
                    d_k=128,
                    d_v=128,
                    kernel_size=4,
                    act_out_bytes=2,
                    rec_state_bytes=2,
                    num_lanes=128,
                    conv_state_dim_size=10240,
                    is_decode=False,
                    **kw,
                )
                # Peak live VMEM delta from B=8 -> B=16 in solve_triangular_rhs:
                # l_block: +nv*(16*16-8*8)*4; target_b: +nv*(16-8)*128*4;
                # interaction_t: +nv*(16*(chunk-16)-8*(chunk-8))*4
                delta_b16 = vhead_tile * (
                    (256 - 64) * 4
                    + 8 * 128 * 4
                    + (16 * (chunk_sz - 16) - 8 * (chunk_sz - 8)) * 4
                )
                total_est = base_est + delta_b16
                self.assertLess(
                    total_est,
                    vmem_limit,
                    f"vhead_tile={vhead_tile} chunk={chunk_sz}: est={total_est/1048576:.2f} MiB >= {vmem_limit/1048576:.2f} MiB",
                )

if __name__ == "__main__":
    unittest.main()
