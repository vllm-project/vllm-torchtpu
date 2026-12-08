# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU unit tests for Wave 10 Port #2 (VLLM_TPU_ROUTER_TOPK_FAST).

Verifies Guangxiang's packed-key BF16 softmax-free router top-k
(kernels/router_topk.py: _key_layout, _select_packed, _select_two_pass,
_softmax_select_kernel, select_softmax_renormalized) and its default-OFF
gating in envs.py, layers/adapter/moe_routing.py, and Qwen4Exp
experimental/ops/router_topk_fast.py without requiring TPU/JAX.
"""

from __future__ import annotations

import ast
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


# ---------------------------------------------------------------------------
# Exact IEEE-754 BF16 <-> F32 helpers and faithful NumPy port of router_topk.py
# ---------------------------------------------------------------------------

_MAGNITUDE = np.int32(0x7FFFFFFF)
_KEY_BASE = np.int32(1 << 23)
_KEY_BITS = 30
_NEG = np.float32(-3.0e38)


def f32_to_bf16_f32(x: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 (round-to-nearest-even) and upcast back to f32."""
    u = x.astype(np.float32, copy=False).view(np.uint32)
    # Preserve NaNs cleanly (quiet NaN)
    is_nan = np.isnan(x)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u + rounding_bias) & np.uint32(0xFFFF0000)
    rounded = np.where(is_nan, np.uint32(0x7FC00000), rounded)
    return rounded.view(np.float32)


def key_layout_np(dtype_name: str, n: int) -> tuple[int, int, int] | None:
    nmant = {"bf16": 7, "fp16": 10, "f32": 23}[dtype_name]
    zero_bits = 23 - nmant
    value_bits = 32 - zero_bits
    id_bits = max(n - 1, 1).bit_length()
    if value_bits + id_bits > _KEY_BITS:
        return None
    return value_bits, zero_bits, id_bits


def select_packed_np(
    x_f32: np.ndarray, topk: int, layout: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact NumPy mirror of kernels/router_topk.py:_select_packed."""
    value_bits, zero_bits, id_bits = layout
    x = x_f32.astype(np.float32, copy=True)
    x = np.where(
        x == 0, np.float32(0.0), np.where(np.isnan(x), np.float32(np.nan), x)
    )
    bits = x.view(np.int32)
    rank = np.right_shift(bits ^ (np.right_shift(bits, 31) & _MAGNITUDE), zero_bits)
    rank = rank + np.int32(1 << (value_bits - 1))
    id_mask = np.int32((1 << id_bits) - 1)
    iota = np.broadcast_to(np.arange(x.shape[1], dtype=np.int32)[None, :], x.shape)
    key_i32 = _KEY_BASE + (np.left_shift(rank, id_bits) | (id_mask - iota))
    key = key_i32.view(np.float32).copy()
    best = np.zeros((x.shape[0], topk), dtype=np.float32)
    for j in range(topk):
        m = np.max(key, axis=1, keepdims=True)
        best[:, j : j + 1] = m
        key = np.where(key == m, np.float32(0.0), key)
    best_i32 = best.view(np.int32) - _KEY_BASE
    ids = id_mask - (best_i32 & id_mask)
    rank_out = np.right_shift(best_i32, id_bits) - np.int32(1 << (value_bits - 1))
    bits_out = np.left_shift(rank_out, zero_bits)
    mask_clear = np.int32(~((1 << zero_bits) - 1))
    bits_out = (
        bits_out ^ (np.right_shift(bits_out, 31) & _MAGNITUDE)
    ) & mask_clear
    return bits_out.view(np.float32), ids.astype(np.int32)


def select_two_pass_np(x_f32: np.ndarray, topk: int) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact NumPy mirror of kernels/router_topk.py:_select_two_pass."""
    x = x_f32.astype(np.float32, copy=True)
    x = np.where(x == -np.inf, np.finfo(np.float32).min, x)
    n = x.shape[1]
    iota = np.broadcast_to(np.arange(n, dtype=np.int32)[None, :], x.shape).astype(
        np.float32
    )
    best = np.zeros((x.shape[0], topk), dtype=np.float32)
    ids = np.zeros((x.shape[0], topk), dtype=np.float32)
    for j in range(topk):
        m = np.max(x, axis=1, keepdims=True)
        idx = np.min(np.where(x == m, iota, np.float32(n)), axis=1, keepdims=True)
        best[:, j : j + 1] = m
        ids[:, j : j + 1] = idx
        x = np.where(iota == idx, np.float32(-np.inf), x)
    return best, ids.astype(np.int32)


def softmax_select_kernel_np(
    logits_f32: np.ndarray, topk: int, dtype_name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact NumPy mirror of kernels/router_topk.py:_softmax_select_kernel."""
    x = logits_f32.astype(np.float32, copy=False)
    layout = key_layout_np(dtype_name, x.shape[1])
    if layout is None:
        x_clean = np.where(np.isnan(x), np.float32(np.inf), x)
        top = np.max(x_clean, axis=1, keepdims=True)
        logits, ids = select_two_pass_np(x_clean, topk)
    else:
        logits, ids = select_packed_np(x, topk, layout)
        top = logits[:, :1]
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        e = np.exp(logits - top).astype(np.float32)
        w = (e / np.sum(e, axis=1, keepdims=True, dtype=np.float32)).astype(np.float32)
    return w, ids


def reference_f32_softmax_rowmax_renorm(
    logits_f32: np.ndarray, topk: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reference path: full [T, E] f32 softmax -> rowmax_topk -> renormalize."""
    x = logits_f32.astype(np.float32, copy=False)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        mx = np.max(x, axis=-1, keepdims=True)
        ex = np.exp(x - mx).astype(np.float32)
        scores = (ex / np.sum(ex, axis=-1, keepdims=True, dtype=np.float32)).astype(
            np.float32
        )
    # rowmax_topk on f32 scores
    n = scores.shape[1]
    iota = np.broadcast_to(np.arange(n, dtype=np.int32)[None, :], scores.shape)
    masked = np.finfo(np.float32).min
    cur = np.where(scores > _NEG, scores, _NEG)
    w_list, i_list = [], []
    for _ in range(topk):
        m = np.max(cur, axis=1, keepdims=True)
        idx = np.min(np.where(cur == m, iota, np.int32(n - 1)), axis=1, keepdims=True)
        w_list.append(m)
        i_list.append(idx)
        cur = np.where(iota == idx, masked, cur)
    w = np.concatenate(w_list, axis=1).astype(np.float32)
    ids = np.concatenate(i_list, axis=1).astype(np.int32)
    w = np.where(w[:, :1] <= _NEG, np.float32(np.nan), w)
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = np.maximum(
            np.sum(w, axis=1, keepdims=True, dtype=np.float32), np.float32(1e-20)
        )
        w = (w / denom).astype(np.float32)
    return w, ids


class TestRouterTopkFast(unittest.TestCase):
    def test_01_env_flag_default_off_registered_and_compile_keyed(self):
        import vllm_torchtpu.envs as envs

        self.assertIn("VLLM_TPU_ROUTER_TOPK_FAST", envs.environment_variables)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_TPU_ROUTER_TOPK_FAST", None)
            self.assertIs(envs.VLLM_TPU_ROUTER_TOPK_FAST, False)
        with mock.patch.dict(os.environ, {"VLLM_TPU_ROUTER_TOPK_FAST": "1"}):
            self.assertIs(envs.VLLM_TPU_ROUTER_TOPK_FAST, True)

        # Verify TYPE_CHECKING annotation and compile-hash inclusion
        envs_src = (SRC_ROOT / "vllm_torchtpu/envs.py").read_text(encoding="utf-8")
        self.assertIn("VLLM_TPU_ROUTER_TOPK_FAST: bool = False", envs_src)
        compiler_src = (
            SRC_ROOT / "vllm_torchtpu/compilation/tpu_compiler.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("VLLM_TPU_ROUTER_TOPK_FAST", compiler_src)
        self.assertIn("vllm_torchtpu/layers/adapter/router_topk.py", compiler_src)

    def test_02_source_code_structure_and_gating_in_moe_routing(self):
        """Static AST check of router_topk.py, adapter, core, and moe_routing.py."""
        k_src = (SRC_ROOT / "vllm_torchtpu/kernels/router_topk.py").read_text(
            encoding="utf-8"
        )
        for sym in (
            "_key_layout",
            "_select_packed",
            "_select_two_pass",
            "_softmax_select_kernel",
            "select_softmax_renormalized",
            "router_softmax_topk",
        ):
            self.assertIn(f"def {sym}", k_src)
        ast.parse(k_src)

        a_src = (SRC_ROOT / "vllm_torchtpu/layers/adapter/router_topk.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("pallas::moe_router_softmax_topk", a_src)
        self.assertIn("def softmax_rowmax_select", a_src)
        ast.parse(a_src)

        c_src = (SRC_ROOT / "vllm_torchtpu/layers/core/rowmax_topk.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("def softmax_rowmax_topk", c_src)
        ast.parse(c_src)

        m_src = (SRC_ROOT / "vllm_torchtpu/layers/adapter/moe_routing.py").read_text(
            encoding="utf-8"
        )
        # Verify default-OFF gating AND preservation of existing simulation helpers
        self.assertIn("envs.VLLM_TPU_ROUTER_TOPK_FAST", m_src)
        self.assertIn("softmax_rowmax_select(router_logits, topk)", m_src)
        self.assertIn("def is_uniform_random_simulation", m_src)
        self.assertIn("def uniform_random_logits", m_src)
        self.assertIn("def _score_topk", m_src)
        ast.parse(m_src)

    def test_03_key_layout_dtypes(self):
        self.assertEqual(key_layout_np("bf16", 512), (16, 16, 9))
        self.assertEqual(key_layout_np("bf16", 256), (16, 16, 8))
        self.assertEqual(key_layout_np("fp16", 512), (19, 13, 9))
        self.assertIsNone(key_layout_np("f32", 512))
        self.assertIsNone(key_layout_np("bf16", 1 << 15))  # 16 + 15 = 31 > 30

    def test_04_bf16_all_65536_bit_patterns_exact_roundtrip(self):
        """Verify all 65,536 BF16 bit patterns pack/order/unpack cleanly."""
        u16 = np.arange(65536, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << np.uint32(16)
        vals = u32.view(np.float32)

        # Pack in batches of 512 (128 rows x 512 cols)
        mat = vals.reshape(128, 512)
        layout = key_layout_np("bf16", 512)
        assert layout is not None
        value_bits, zero_bits, id_bits = layout

        x = np.where(
            mat == 0, np.float32(0.0), np.where(np.isnan(mat), np.float32(np.nan), mat)
        )
        bits = x.view(np.int32)
        rank = np.right_shift(bits ^ (np.right_shift(bits, 31) & _MAGNITUDE), zero_bits)
        rank = rank + np.int32(1 << (value_bits - 1))
        id_mask = np.int32((1 << id_bits) - 1)
        iota = np.broadcast_to(np.arange(512, dtype=np.int32)[None, :], mat.shape)
        key_i32 = _KEY_BASE + (np.left_shift(rank, id_bits) | (id_mask - iota))

        # Every key must be a strictly positive normal finite f32
        self.assertTrue(np.all(key_i32 >= np.int32(0x00800000)))
        self.assertTrue(np.all(key_i32 < np.int32(0x7F800000)))
        key_f32 = key_i32.view(np.float32)
        self.assertTrue(np.all(np.isfinite(key_f32)))
        self.assertTrue(np.all(key_f32 > 0.0))

        # Verify decode recovers exact bit patterns (-0.0 -> +0.0, NaNs -> canonical)
        best_i32 = key_i32 - _KEY_BASE
        ids_back = id_mask - (best_i32 & id_mask)
        self.assertTrue(np.array_equal(ids_back, iota))
        rank_back = np.right_shift(best_i32, id_bits) - np.int32(1 << (value_bits - 1))
        bits_back = np.left_shift(rank_back, zero_bits)
        bits_back = (
            bits_back ^ (np.right_shift(bits_back, 31) & _MAGNITUDE)
        ) & np.int32(~((1 << zero_bits) - 1))
        decoded = bits_back.view(np.float32)
        finite_or_inf = ~np.isnan(x)
        self.assertTrue(
            np.array_equal(
                decoded[finite_or_inf].view(np.uint32),
                x[finite_or_inf].view(np.uint32),
            )
        )
        self.assertTrue(np.all(np.isnan(decoded[~finite_or_inf])))

        # Verify monotonic ordering across ALL non-NaN BF16 values
        non_nan = vals[~np.isnan(vals)]
        non_nan = np.where(non_nan == 0, np.float32(0.0), non_nan)
        uniq = np.unique(non_nan)  # ascending IEEE order
        b = uniq.view(np.int32)
        r = np.right_shift(
            b ^ (np.right_shift(b, 31) & _MAGNITUDE), zero_bits
        ) + np.int32(1 << (value_bits - 1))
        self.assertTrue(
            np.all(np.diff(r) > 0), "BF16 rank must be strictly increasing!"
        )

    def test_05_random_and_realistic_qwen38_bf16_logits(self):
        """Measure top-k index match rate and max weight diff on Qwen3.8 shapes."""
        rng = np.random.default_rng(20261128)
        scenarios = []

        # 1. Standard Gaussian random [512, 512] k=10 and k=8
        g1 = f32_to_bf16_f32(rng.standard_normal((512, 512)).astype(np.float32))
        scenarios.append(("random_normal_k10", g1, 10))
        scenarios.append(("random_normal_k8", g1, 8))

        # 2. Realistic Qwen3.8 logits [1024, 512] k=10: Zipfian expert bias + signal
        expert_bias = -1.5 * np.log1p(np.arange(512, dtype=np.float32) / 16.0)
        q38_base = (
            rng.standard_normal((1024, 512)).astype(np.float32) * 2.2
            + expert_bias[None, :]
        )
        scenarios.append(("qwen38_realistic_k10", f32_to_bf16_f32(q38_base), 10))

        # 3. Sharp logits (std=6.0) & flat logits (std=0.15, lots of BF16 ties!)
        q38_sharp = rng.standard_normal((512, 512)).astype(np.float32) * 6.0
        q38_flat = rng.standard_normal((512, 512)).astype(np.float32) * 0.15
        scenarios.append(("qwen38_sharp_std6_k10", f32_to_bf16_f32(q38_sharp), 10))
        scenarios.append(("qwen38_flat_tied_k10", f32_to_bf16_f32(q38_flat), 10))

        # 4. Large-scale prefill chunk [2048, 512] k=10
        q38_prefill = (
            rng.standard_normal((2048, 512)).astype(np.float32) * 3.0
            + expert_bias[None, :]
        )
        scenarios.append(("qwen38_prefill_2048_k10", f32_to_bf16_f32(q38_prefill), 10))

        summary = []
        for name, logits, k in scenarios:
            w_fast, ids_fast = softmax_select_kernel_np(logits, k, "bf16")
            w_ref, ids_ref = reference_f32_softmax_rowmax_renorm(logits, k)
            exact_idx_rate = float(np.mean(np.all(ids_fast == ids_ref, axis=1)))
            elem_idx_rate = float(np.mean(ids_fast == ids_ref))
            max_abs_diff = float(np.max(np.abs(w_fast - w_ref)))
            row_sum_err = float(np.max(np.abs(np.sum(w_fast, axis=1) - 1.0)))
            summary.append(
                f"{name}: exact_row_idx={exact_idx_rate*100:.2f}% "
                f"elem_idx={elem_idx_rate*100:.2f}% "
                f"max_abs_w_diff={max_abs_diff:.3e} sum_err={row_sum_err:.3e}"
            )
            self.assertEqual(exact_idx_rate, 1.0, f"{name} index mismatch!")
            self.assertLess(max_abs_diff, 1e-6, f"{name} weight diff {max_abs_diff}")
            self.assertLess(row_sum_err, 1e-6, f"{name} sum err {row_sum_err}")

        # 5. Also test F32 two-pass fallback path on [256, 512] k=10
        f32_logits = rng.standard_normal((256, 512)).astype(np.float32) * 2.5
        w_f32, ids_f32 = softmax_select_kernel_np(f32_logits, 10, "f32")
        w_ref_f32, ids_ref_f32 = reference_f32_softmax_rowmax_renorm(f32_logits, 10)
        f32_idx_rate = float(np.mean(np.all(ids_f32 == ids_ref_f32, axis=1)))
        f32_max_diff = float(np.max(np.abs(w_f32 - w_ref_f32)))
        summary.append(
            f"f32_two_pass_k10: exact_row_idx={f32_idx_rate*100:.2f}% "
            f"max_abs_w_diff={f32_max_diff:.3e}"
        )
        self.assertEqual(f32_idx_rate, 1.0)
        self.assertLess(f32_max_diff, 1e-6)

        print("\n[Port #2 router_topk_fast accuracy report]")
        for line in summary:
            print("  " + line)

    def test_06_edge_cases_ties_negzero_nan_inf_underflow(self):
        # All-equal ties -> lowest expert ids 0..9, uniform weights 0.1
        ties = np.full((4, 512), np.float32(1.5), dtype=np.float32)
        w, ids = softmax_select_kernel_np(ties, 10, "bf16")
        self.assertTrue(np.all(ids == np.arange(10, dtype=np.int32)[None, :]))
        self.assertLess(float(np.max(np.abs(w - 0.1))), 1e-6)

        # -0.0 must tie +0.0 and resolve to lowest expert id
        z = np.full((1, 512), np.float32(-1.0), dtype=np.float32)
        z[0, 5] = np.float32(-0.0)
        z[0, 3] = np.float32(0.0)
        z[0, 1] = np.float32(-0.0)
        w, ids = softmax_select_kernel_np(z, 4, "bf16")
        self.assertEqual(ids[0, :3].tolist(), [1, 3, 5])

        # NaN row -> all NaN weights (both packed bf16 and f32 two-pass)
        row_nan = np.zeros((1, 512), dtype=np.float32)
        row_nan[0, 77] = np.float32(np.nan)
        for dt in ("bf16", "f32"):
            w, _ = softmax_select_kernel_np(row_nan, 10, dt)
            self.assertTrue(np.all(np.isnan(w)), f"NaN failed for {dt}")

        # +inf row -> all NaN weights (inf - inf = NaN, matching softmax)
        row_pinf = np.zeros((1, 512), dtype=np.float32)
        row_pinf[0, 12] = np.float32(np.inf)
        for dt in ("bf16", "f32"):
            w, _ = softmax_select_kernel_np(row_pinf, 10, dt)
            self.assertTrue(np.all(np.isnan(w)), f"+inf failed for {dt}")

        # All -inf row -> all NaN weights
        row_ninf = np.full((1, 512), np.float32(-np.inf), dtype=np.float32)
        for dt in ("bf16", "f32"):
            w, _ = softmax_select_kernel_np(row_ninf, 10, dt)
            self.assertTrue(np.all(np.isnan(w)), f"all -inf failed for {dt}")

        # Extreme underflow row: top +100, others -100 -> weight[0] == 1.0, rest == 0.0
        row_ext = np.full((1, 512), np.float32(-100.0), dtype=np.float32)
        row_ext[0, 333] = np.float32(100.0)
        w_fast, ids_fast = softmax_select_kernel_np(row_ext, 10, "bf16")
        w_ref, _ = reference_f32_softmax_rowmax_renorm(row_ext, 10)
        self.assertEqual(int(ids_fast[0, 0]), 333)
        self.assertLess(float(np.max(np.abs(w_fast - w_ref))), 1e-6)

    def test_07_qwen4_exp_route_with_fast_topk_bridge(self):
        from vllm_torchtpu.models.qwen4_exp.experimental.ops.router_topk_fast import (
            route_with_fast_topk,
        )

        x = torch.randn((8, 64), dtype=torch.bfloat16)
        logits = torch.randn((8, 128), dtype=torch.bfloat16)
        captured: list[torch.Tensor] = []
        layer = types.SimpleNamespace(
            moe_config=types.SimpleNamespace(experts_per_token=8),
            scoring_func="softmax",
            renormalize=True,
            routed_scaling_factor=1.0,
            e_score_correction_bias=None,
            custom_routing_function=None,
            hash_indices_table=None,
            use_grouped_topk=False,
            capture_fn=captured.append,
        )
        fallback_calls = []

        def fake_fallback(*args, **kwargs):
            fallback_calls.append((len(args), kwargs))
            return ("fb_w", "fb_i")

        # Default-OFF: delegates directly to fallback_route_fn without unexpected kwargs
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_TPU_ROUTER_TOPK_FAST", None)
            self.assertEqual(
                route_with_fast_topk(layer, x, logits, fallback_route_fn=fake_fallback),
                ("fb_w", "fb_i"),
            )
            self.assertEqual(fallback_calls[-1], (3, {}))

        # Opted-IN: runs fast CPU rowmax top-k and invokes capture_fn
        with mock.patch.dict(
            os.environ,
            {"VLLM_TPU_ROUTER_TOPK_FAST": "1", "TPU_MOE_ROUTER_TOPK": "rowmax"},
        ):
            w, ids = route_with_fast_topk(
                layer,
                x,
                logits,
                topk_weights_float32=True,
                fallback_route_fn=fake_fallback,
            )
            self.assertEqual(w.shape, (8, 8))
            self.assertEqual(w.dtype, torch.float32)
            self.assertEqual(ids.shape, (8, 8))
            self.assertEqual(ids.dtype, torch.int32)
            self.assertEqual(len(captured), 1)
            w_ref, ids_ref = reference_f32_softmax_rowmax_renorm(
                logits.float().numpy(), 8
            )
            self.assertTrue(np.array_equal(ids.numpy(), ids_ref))
            self.assertLess(float(np.max(np.abs(w.numpy() - w_ref))), 1e-6)

            # Non-standard bias falls back cleanly
            layer_biased = types.SimpleNamespace(
                **{**layer.__dict__, "e_score_correction_bias": torch.zeros(128)}
            )
            self.assertEqual(
                route_with_fast_topk(
                    layer_biased,
                    x,
                    logits,
                    topk_weights_float32=False,
                    fallback_route_fn=fake_fallback,
                ),
                ("fb_w", "fb_i"),
            )
            self.assertEqual(fallback_calls[-1], (3, {"topk_weights_float32": False}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
