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
"""CPU parity, 0-ULP default-OFF, and SQNR/Top-128 recall tests for
``VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC``.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch import nn

SRC_ROOT = Path(__file__).resolve().parents[4] / "src" / "vllm_torchtpu"
EXP_ROOT = SRC_ROOT / "models" / "qwen4_exp" / "experimental"


def _load_module(
    name: str, path: Path, monkeypatch: pytest.MonkeyPatch | None = None
):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    if monkeypatch is not None:
        monkeypatch.setitem(sys.modules, name, mod)
    else:
        sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _bootstrap_exp_ops(monkeypatch: pytest.MonkeyPatch):
    """Load experimental envs + fp8_linear without requiring vllm/torch_tpu."""
    exp_pkg = "vllm_torchtpu.models.qwen4_exp.experimental"
    for sub, p in (
        ("vllm_torchtpu", SRC_ROOT),
        ("vllm_torchtpu.models", SRC_ROOT / "models"),
        ("vllm_torchtpu.models.qwen4_exp", SRC_ROOT / "models" / "qwen4_exp"),
        (exp_pkg, EXP_ROOT),
        (f"{exp_pkg}.ops", EXP_ROOT / "ops"),
    ):
        if sub not in sys.modules:
            m = types.ModuleType(sub)
            m.__path__ = [str(p)]
            monkeypatch.setitem(sys.modules, sub, m)
    log_mod = types.ModuleType("vllm_torchtpu.logger")

    class _Logger:
        def info(self, *args, **kwargs):
            pass

        def info_once(self, *args, **kwargs):
            pass

    log_mod.init_logger = lambda _name: _Logger()
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.logger", log_mod)
    exp_envs = _load_module(
        f"{exp_pkg}.envs", EXP_ROOT / "envs.py", monkeypatch
    )
    monkeypatch.setattr(sys.modules[exp_pkg], "envs", exp_envs, raising=False)
    fp8_lin = _load_module(
        f"{exp_pkg}.ops.fp8_linear",
        EXP_ROOT / "ops" / "fp8_linear.py",
        monkeypatch,
    )
    return exp_envs, fp8_lin


def _sqnr_db(ref: np.ndarray, cand: np.ndarray) -> float:
    ref64 = ref.astype(np.float64)
    err64 = ref64 - cand.astype(np.float64)
    denom = float(np.sum(err64 * err64))
    if denom == 0.0:
        return 120.0
    num = float(np.sum(ref64 * ref64))
    return 10.0 * float(np.log10(max(num, 1e-30) / denom))


def _quantize_np_dual(w_f32: np.ndarray, fp8_max: float, fp8_min_amax: float):
    """NumPy/JAX twin of quantize_weight_per_channel_with_residual ([n, k])."""
    w = jnp.asarray(w_f32, dtype=jnp.bfloat16).astype(jnp.float32)
    s_hi = jnp.maximum(jnp.max(jnp.abs(w), axis=1, keepdims=True), fp8_min_amax) / (
        fp8_max
    )
    w_q = jnp.clip(w / s_hi, -fp8_max, fp8_max).T.astype(jnp.float8_e4m3fn)
    residual = w - w_q.astype(jnp.float32).T * s_hi
    s_lo = (
        jnp.maximum(jnp.max(jnp.abs(residual), axis=1, keepdims=True), fp8_min_amax)
        / fp8_max
    )
    w_q_lo = jnp.clip(residual / s_lo, -fp8_max, fp8_max).T.astype(jnp.float8_e4m3fn)
    return w_q, s_hi.reshape(-1), w_q_lo, s_lo.reshape(-1), w.astype(jnp.bfloat16)


def test_flag_registered_default_off_and_plan_key(monkeypatch: pytest.MonkeyPatch):
    flag = "VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC"
    monkeypatch.delenv(flag, raising=False)

    envs_path = SRC_ROOT / "envs.py"
    tree = ast.parse(envs_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names)

    envs_mod = _load_module(
        "vllm_torchtpu.envs_check", envs_path, monkeypatch
    )
    exp_envs, _ = _bootstrap_exp_ops(monkeypatch)

    assert flag in envs_mod.environment_variables
    assert getattr(envs_mod, flag) is False
    assert flag in exp_envs.environment_variables
    assert getattr(exp_envs, flag) is False

    plan_src = (EXP_ROOT / "plan.py").read_text(encoding="utf-8")
    assert f'"{flag}"' in plan_src


def test_default_off_zero_ulp_bit_exactness(monkeypatch: pytest.MonkeyPatch):
    _, fp8_lin = _bootstrap_exp_ops(monkeypatch)
    monkeypatch.delenv("VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC", raising=False)

    rng = np.random.default_rng(123)
    w_q, w_s, w_q_lo, w_s_lo, _ = _quantize_np_dual(
        rng.standard_normal((192, 256)).astype(np.float32) * 0.04,
        fp8_lin.FP8_MAX,
        fp8_lin.FP8_MIN_AMAX,
    )
    dims = (((1,), (0,)), ((), ()))

    for fast_quant in ("0", "1"):
        monkeypatch.setenv("VLLM_TPU_FP8_LINEAR_FAST_QUANT", fast_quant)
        for rows in (32, 128):
            x = jnp.asarray(
                rng.standard_normal((rows, 256)).astype(np.float32),
                dtype=jnp.bfloat16,
            )
            got = fp8_lin.fp8_linear_jax(
                x, w_q, w_s, w8a16_max_rows=64, w_q_lo=w_q_lo, w_scale_lo=w_s_lo
            )
            if rows <= 64:
                out = jax.lax.dot_general(
                    x, w_q.astype(x.dtype), dims, preferred_element_type=jnp.float32
                )
                ref = (out * w_s[None, :]).astype(x.dtype)
            elif fast_quant == "1":
                amax = jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(jnp.float32)
                amax = jnp.maximum(amax, fp8_lin.FP8_MIN_AMAX)
                x_q = jnp.clip(
                    x.astype(jnp.float32) * (fp8_lin.FP8_MAX / amax),
                    -fp8_lin.FP8_MAX,
                    fp8_lin.FP8_MAX,
                ).astype(w_q.dtype)
                out = jax.lax.dot_general(
                    x_q, w_q, dims, preferred_element_type=jnp.float32
                )
                ref = (out * (amax / fp8_lin.FP8_MAX) * w_s[None, :]).astype(x.dtype)
            else:
                x32 = x.astype(jnp.float32)
                amax = jnp.maximum(
                    jnp.max(jnp.abs(x32), axis=1, keepdims=True),
                    fp8_lin.FP8_MIN_AMAX,
                )
                x_q = jnp.clip(
                    x32 * (fp8_lin.FP8_MAX / amax),
                    -fp8_lin.FP8_MAX,
                    fp8_lin.FP8_MAX,
                ).astype(w_q.dtype)
                out = jax.lax.dot_general(
                    x_q, w_q, dims, preferred_element_type=jnp.float32
                )
                ref = (out * (amax / fp8_lin.FP8_MAX) * w_s[None, :]).astype(x.dtype)

            got_bits = jax.lax.bitcast_convert_type(got, jnp.uint16)
            ref_bits = jax.lax.bitcast_convert_type(ref, jnp.uint16)
            np.testing.assert_array_equal(np.asarray(got_bits), np.asarray(ref_bits))


def test_decode_rows_ignore_residual_preserving_w8a16_bandwidth(
    monkeypatch: pytest.MonkeyPatch,
):
    _, fp8_lin = _bootstrap_exp_ops(monkeypatch)
    rng = np.random.default_rng(77)
    w_q, w_s, _, _, _ = _quantize_np_dual(
        rng.standard_normal((128, 256)).astype(np.float32) * 0.05,
        fp8_lin.FP8_MAX,
        fp8_lin.FP8_MIN_AMAX,
    )
    bogus_lo = jnp.full_like(w_q, jnp.asarray(240.0, dtype=jnp.float8_e4m3fn))
    bogus_s_lo = jnp.full_like(w_s, 100.0)

    for rows in (1, 16, 64):
        x = jnp.asarray(
            rng.standard_normal((rows, 256)).astype(np.float32), dtype=jnp.bfloat16
        )
        monkeypatch.setenv("VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC", "0")
        ref_dec = fp8_lin.fp8_linear_jax(x, w_q, w_s, w8a16_max_rows=64)
        monkeypatch.setenv("VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC", "1")
        got_dec = fp8_lin.fp8_linear_dual_jax(
            x, w_q, w_s, bogus_lo, bogus_s_lo, w8a16_max_rows=64
        )
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(got_dec, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(ref_dec, jnp.uint16)),
        )


def test_prefill_high_prec_sqnr_and_qsa_top128_recall(
    monkeypatch: pytest.MonkeyPatch,
):
    _, fp8_lin = _bootstrap_exp_ops(monkeypatch)
    rng = np.random.default_rng(20261208)
    k_dim = 512
    q_dim = 512
    kv_dim = 128
    idx_dim = 128
    inter_dim = 384
    dims = (((1,), (0,)), ((), ()))

    def _make_weight(n_out: int, n_in: int):
        w = rng.standard_normal((n_out, n_in)).astype(np.float32) * 0.03
        outlier_cols = rng.choice(n_in, size=max(4, n_in // 64), replace=False)
        w[:, outlier_cols] *= 4.5
        return _quantize_np_dual(w, fp8_lin.FP8_MAX, fp8_lin.FP8_MIN_AMAX)

    wq = _make_weight(q_dim, k_dim)
    wv = _make_weight(kv_dim, k_dim)
    wo = _make_weight(q_dim, q_dim)
    w_idx = _make_weight(idx_dim, k_dim)
    w_gate = _make_weight(inter_dim, k_dim)
    w_up = _make_weight(inter_dim, k_dim)
    w_down = _make_weight(k_dim, inter_dim)

    k_blocks = jnp.asarray(
        rng.standard_normal((1024, idx_dim)).astype(np.float32), dtype=jnp.bfloat16
    )
    k_blocks_norm = k_blocks.astype(jnp.float32) / (
        jnp.linalg.norm(k_blocks.astype(jnp.float32), axis=-1, keepdims=True) + 1e-6
    )

    def _bf16_linear(x_arr: jax.Array, w_bf16: jax.Array) -> jax.Array:
        return jax.lax.dot_general(
            x_arr, w_bf16.T, dims, preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

    for rows in (128, 512, 2048):
        x_np = rng.standard_normal((rows, k_dim)).astype(np.float32)
        spike_ch = rng.choice(k_dim, size=8, replace=False)
        x_np[:, spike_ch] *= 18.0
        x = jnp.asarray(x_np, dtype=jnp.bfloat16)

        # Exact BF16 QSA + Shared-Expert SwiGLU + Sparse Indexer Top-128 reference.
        q_ref = _bf16_linear(x, wq[4])
        v_ref = _bf16_linear(x, wv[4])
        attn_in_ref = (
            q_ref.reshape(rows, 4, kv_dim) * 0.5 + v_ref[:, None, :] * 0.5
        ).reshape(rows, q_dim)
        qsa_ref = _bf16_linear(attn_in_ref, wo[4])

        g_ref = _bf16_linear(x, w_gate[4]).astype(jnp.float32)
        u_ref = _bf16_linear(x, w_up[4]).astype(jnp.float32)
        h_ref = (jax.nn.silu(g_ref) * u_ref).astype(jnp.bfloat16)
        se_ref = _bf16_linear(h_ref, w_down[4])

        idx_q_ref = _bf16_linear(x[:128], w_idx[4]).astype(jnp.float32)
        scores_ref = idx_q_ref @ k_blocks_norm.T
        _, top128_ref = jax.lax.top_k(scores_ref, 128)
        top128_ref_np = np.asarray(top128_ref)

        # Opt-in high-precision prefill mode.
        monkeypatch.setenv("VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC", "1")
        q_hi = fp8_lin.fp8_linear_dual_jax(x, wq[0], wq[1], wq[2], wq[3], 64)
        v_hi = fp8_lin.fp8_linear_dual_jax(x, wv[0], wv[1], wv[2], wv[3], 64)
        attn_in_hi = (
            q_hi.reshape(rows, 4, kv_dim) * 0.5 + v_hi[:, None, :] * 0.5
        ).reshape(rows, q_dim)
        qsa_hi = fp8_lin.fp8_linear_dual_jax(
            attn_in_hi, wo[0], wo[1], wo[2], wo[3], 64
        )

        g_hi = fp8_lin.fp8_linear_dual_jax(
            x, w_gate[0], w_gate[1], w_gate[2], w_gate[3], 64
        ).astype(jnp.float32)
        u_hi = fp8_lin.fp8_linear_dual_jax(
            x, w_up[0], w_up[1], w_up[2], w_up[3], 64
        ).astype(jnp.float32)
        h_hi = (jax.nn.silu(g_hi) * u_hi).astype(jnp.bfloat16)
        se_hi = fp8_lin.fp8_linear_dual_jax(
            h_hi, w_down[0], w_down[1], w_down[2], w_down[3], 64
        )

        idx_q_hi = fp8_lin.fp8_linear_dual_jax(
            x[:128], w_idx[0], w_idx[1], w_idx[2], w_idx[3], 64
        ).astype(jnp.float32)
        _, top128_hi = jax.lax.top_k(idx_q_hi @ k_blocks_norm.T, 128)
        top128_hi_np = np.asarray(top128_hi)
        flips = sum(
            128 - len(set(top128_ref_np[r]).intersection(top128_hi_np[r]))
            for r in range(128)
        )
        flip_rate = flips / float(128 * 128)

        qsa_sqnr = _sqnr_db(
            np.asarray(qsa_ref, np.float32), np.asarray(qsa_hi, np.float32)
        )
        se_sqnr = _sqnr_db(
            np.asarray(se_ref, np.float32), np.asarray(se_hi, np.float32)
        )
        assert qsa_sqnr >= 38.0, f"rows={rows}: QSA SQNR {qsa_sqnr:.2f} dB < 38 dB"
        assert se_sqnr >= 38.0, f"rows={rows}: SE SQNR {se_sqnr:.2f} dB < 38 dB"
        assert flip_rate < 0.005, (
            f"rows={rows}: Top-128 flip {flip_rate * 100:.3f}% >= 0.5%"
        )

        # Standalone fp8_linear_jax without residual weight eliminates act quant drop.
        w8a16_ref = (
            jax.lax.dot_general(
                x, wq[0].astype(x.dtype), dims, preferred_element_type=jnp.float32
            )
            * wq[1][None, :]
        ).astype(x.dtype)
        standalone_hi = fp8_lin.fp8_linear_jax(x, wq[0], wq[1], w8a16_max_rows=64)
        act_sqnr = _sqnr_db(
            np.asarray(w8a16_ref, np.float32), np.asarray(standalone_hi, np.float32)
        )
        assert act_sqnr >= 45.0, f"rows={rows}: standalone act SQNR {act_sqnr:.2f} dB"


def test_quant_method_keep_vllm_layout_and_qproj_fill_dual(
    monkeypatch: pytest.MonkeyPatch,
):
    _, fp8_lin = _bootstrap_exp_ops(monkeypatch)
    exp_pkg = "vllm_torchtpu.models.qwen4_exp.experimental"

    # Minimal CPU stubs for vllm + torch_tpu._internal.pallas so quant.py &
    # qsa_qproj_fill_op.py execute end-to-end on CPU without TPU packages.
    pallas_mod = types.ModuleType("torch_tpu._internal.pallas")

    def _cpu_jax_op(_name: str, fn):
        def _wrapped(*args, **kwargs):
            jax_args = [
                jnp.asarray(
                    a.view(torch.uint16).numpy()
                    if a.dtype == torch.bfloat16
                    else (
                        a.view(torch.uint8).numpy()
                        if a.dtype == torch.float8_e4m3fn
                        else a.detach().numpy()
                    )
                )
                if isinstance(a, torch.Tensor)
                else a
                for a in args
            ]
            conv_args = []
            for orig, ja in zip(args, jax_args, strict=True):
                if isinstance(orig, torch.Tensor) and orig.dtype == torch.bfloat16:
                    conv_args.append(jax.lax.bitcast_convert_type(ja, jnp.bfloat16))
                elif (
                    isinstance(orig, torch.Tensor)
                    and orig.dtype == torch.float8_e4m3fn
                ):
                    conv_args.append(
                        jax.lax.bitcast_convert_type(ja, jnp.float8_e4m3fn)
                    )
                else:
                    conv_args.append(ja)
            res = fn(*conv_args, **kwargs)
            if res.dtype == jnp.bfloat16:
                bits = np.asarray(jax.lax.bitcast_convert_type(res, jnp.uint16))
                return torch.from_numpy(bits.copy()).view(torch.bfloat16)
            return torch.from_numpy(np.asarray(res).copy())

        _wrapped.register_fake = lambda fake_fn: fake_fn
        return _wrapped

    pallas_mod.jax_op = _cpu_jax_op
    torch_tpu_pkg = types.ModuleType("torch_tpu")
    torch_tpu_int = types.ModuleType("torch_tpu._internal")
    torch_tpu_int.pallas = pallas_mod
    monkeypatch.setitem(sys.modules, "torch_tpu", torch_tpu_pkg)
    monkeypatch.setitem(sys.modules, "torch_tpu._internal", torch_tpu_int)
    monkeypatch.setitem(sys.modules, "torch_tpu._internal.pallas", pallas_mod)

    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = []
    vllm_log = types.ModuleType("vllm.logger")
    vllm_log.init_logger = sys.modules["vllm_torchtpu.logger"].init_logger
    vllm_me = types.ModuleType("vllm.model_executor")
    vllm_layers = types.ModuleType("vllm.model_executor.layers")
    vllm_linear = types.ModuleType("vllm.model_executor.layers.linear")
    vllm_utils = types.ModuleType("vllm.model_executor.utils")

    class LinearBase(nn.Module):
        pass

    class LinearMethodBase:
        pass

    class UnquantizedLinearMethod(LinearMethodBase):
        def create_weights(self, layer, in_part, out_parts, *_args, **_kwargs):
            layer.register_parameter(
                "weight",
                nn.Parameter(
                    torch.empty(sum(out_parts), in_part, dtype=torch.bfloat16),
                    requires_grad=False,
                ),
            )

    def replace_parameter(mod: nn.Module, name: str, val: torch.Tensor) -> None:
        mod.register_parameter(name, nn.Parameter(val, requires_grad=False))

    vllm_linear.LinearBase = LinearBase
    vllm_linear.LinearMethodBase = LinearMethodBase
    vllm_linear.UnquantizedLinearMethod = UnquantizedLinearMethod
    vllm_utils.replace_parameter = replace_parameter
    vllm_utils.set_weight_attrs = lambda _w, _a: None
    for mod_name, mod_obj in (
        ("vllm", vllm_pkg),
        ("vllm.logger", vllm_log),
        ("vllm.model_executor", vllm_me),
        ("vllm.model_executor.layers", vllm_layers),
        ("vllm.model_executor.layers.linear", vllm_linear),
        ("vllm.model_executor.utils", vllm_utils),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    lin_common = types.ModuleType("vllm_torchtpu.layers.adapter.linear_common")
    lin_common.KEEP_VLLM_LAYOUT_ATTR = "_tpu_keep_vllm_weight_layout"
    tpu_utils = types.ModuleType("vllm_torchtpu.utils")
    tpu_utils.fresh_buffer = lambda t: t.clone()
    tpu_utils.synchronize_tensors = lambda _ts: None
    for mod_name, mod_obj in (
        ("vllm_torchtpu.layers", types.ModuleType("vllm_torchtpu.layers")),
        (
            "vllm_torchtpu.layers.adapter",
            types.ModuleType("vllm_torchtpu.layers.adapter"),
        ),
        ("vllm_torchtpu.layers.adapter.linear_common", lin_common),
        ("vllm_torchtpu.utils", tpu_utils),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    # Reset cached custom ops so they bind against our CPU jax_op wrapper.
    fp8_lin._fp8_linear_op = None
    fp8_lin._fp8_linear_dual_op = None
    quant_mod = _load_module(
        f"{exp_pkg}.quant", EXP_ROOT / "quant.py", monkeypatch
    )
    qfill_mod = _load_module(
        f"{exp_pkg}.ops.qsa_qproj_fill_op",
        EXP_ROOT / "ops" / "qsa_qproj_fill_op.py",
        monkeypatch,
    )

    torch.manual_seed(99)
    w_bf16 = (torch.randn(96, 128) * 0.05).to(torch.bfloat16)
    x_prefill = (torch.randn(128, 128) * 1.5).to(torch.bfloat16)
    x_prefill[:, 3] *= 15.0
    x_decode = (torch.randn(16, 128) * 1.5).to(torch.bfloat16)
    ref_prefill = (x_prefill.float() @ w_bf16.float().t()).to(torch.bfloat16)

    # Default-OFF: no residual parameters attached.
    monkeypatch.setenv("VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC", "0")
    layer_off = LinearBase()
    m_off = quant_mod.Qwen4ExpFp8LinearMethod(w8a16_max_rows=64)
    m_off.create_weights(layer_off, 128, [96], 128, 96, torch.bfloat16)
    layer_off.weight.data.copy_(w_bf16)
    m_off.process_weights_after_loading(layer_off)
    assert not hasattr(layer_off, "weight_residual")
    out_dec_off = m_off.apply(layer_off, x_decode)

    # Opt-in ON: test both keep_layout=False and keep_layout=True (GDN in_proj_qkvz).
    monkeypatch.setenv("VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC", "1")
    for keep_layout in (False, True):
        layer_on = LinearBase()
        if keep_layout:
            setattr(layer_on, lin_common.KEEP_VLLM_LAYOUT_ATTR, True)
        m_on = quant_mod.Qwen4ExpFp8LinearMethod(w8a16_max_rows=64)
        m_on.create_weights(layer_on, 128, [96], 128, 96, torch.bfloat16)
        layer_on.weight.data.copy_(w_bf16)
        m_on.process_weights_after_loading(layer_on)
        assert hasattr(layer_on, "weight_residual")
        assert hasattr(layer_on, "weight_residual_scale")

        out_dec_on = m_on.apply(layer_on, x_decode)
        assert torch.equal(
            out_dec_on.view(torch.uint16), out_dec_off.view(torch.uint16)
        )

        out_pre_on = m_on.apply(layer_on, x_prefill)
        sqnr = _sqnr_db(ref_prefill.float().numpy(), out_pre_on.float().numpy())
        assert sqnr >= 50.0, f"keep_layout={keep_layout}: SQNR {sqnr:.2f} dB < 50 dB"

    # Scheduled qproj_fill_fp8_dual (2048 rows -> 2 slices at chunk=512) bit-exact
    # vs unsliced fp8_linear_dual.
    x_2048 = (torch.randn(2048, 128) * 1.2).to(torch.bfloat16)
    layer_q = LinearBase()
    m_q = quant_mod.Qwen4ExpFp8LinearMethod(w8a16_max_rows=64)
    m_q.create_weights(layer_q, 128, [96], 128, 96, torch.bfloat16)
    layer_q.weight.data.copy_(w_bf16)
    m_q.process_weights_after_loading(layer_q)
    unsliced = m_q.apply(layer_q, x_2048)
    sliced = qfill_mod.qproj_fill_fp8_dual(
        x_2048,
        layer_q.weight,
        layer_q.weight_scale,
        layer_q.weight_residual,
        layer_q.weight_residual_scale,
        slots=2,
        max_query_len=16,
        group_base=100,
        chunk_override=512,
        w8a16_max_rows=64,
    )
    assert torch.equal(unsliced.view(torch.uint16), sliced.view(torch.uint16))
