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
"""Unit, race-detection, and TPU7x Mosaic MLIR tests for Brief #36 Whale A:
``dspark_fused_markov_step V2`` (``TPU_DSPARK_FUSED_MARKOV_V2=1``) and
``TPU_DSPARK_MARKOV_BF16_W2=1``.
"""

from __future__ import annotations

import base64
import json
import math
import re
from typing import Any

import jax
from jax import export as jax_export_mod
from jax._src.lib.mlir import ir
from jax._src.pallas.mosaic import lowering as _ml
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.spec_decode import dspark_fused_markov as dfm


def _audit_tpu7x_mlir(fn: Any, avals: list[jax.ShapeDtypeStruct]) -> dict[str, Any]:
    mesh = AbstractMesh(
        (1,), ("x",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    with use_abstract_mesh(mesh):
        exp = jax_export_mod.export(jax.jit(fn), platforms=("tpu",))(*avals)
    hlo = exp.mlir_module()
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    _ml.tpu.register_dialect(ctx)
    bcs = [
        b
        for b in re.findall(r'backend_config = "([^"]+)"', hlo)
        if "custom_call_config" in b
    ]
    assert bcs, "No Mosaic custom_call_config found!"
    cfg = re.sub(r"\\([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), bcs[0])
    full = str(
        ir.Module.parse(
            base64.b64decode(json.loads(cfg)["custom_call_config"]["body"]),
            context=ctx,
        )
    )
    max_v = 0.0
    gt16 = 0
    bf16_r8 = len(re.findall(r"vector<8x[0-9]+xbf16>", full))
    bits_map = {
        "f32": 32,
        "i32": 32,
        "u32": 32,
        "bf16": 16,
        "f16": 16,
        "i16": 16,
        "u16": 16,
        "i8": 8,
        "u8": 8,
        "f8E4M3FN": 8,
        "f8E5M2": 8,
        "i1": 1,
    }
    for dims_s, dt in re.findall(
        r"vector<([0-9x]+)x(f32|bf16|f16|i32|u32|i16|u16|i8|u8|i1|f8E4M3FN|f8E5M2)>",
        full,
    ):
        elems = 1
        for d in dims_s.split("x"):
            elems *= int(d)
        v = (elems * bits_map[dt]) / (8 * 128 * 32)
        if v > max_v:
            max_v = v
        if v > 16.0:
            gt16 += 1
    divf = len(re.findall(r"\barith\.divf\b", full))
    n_hbm = len(re.findall(r"#tpu\.memory_space<hbm>", full))

    # Lexical-scope SSA VREG liveness (ls < u <= le with O(N) sweep) + sub16 BF16 check.
    lines = full.splitlines()
    vec_re = re.compile(r"vector<([0-9x]+)x([a-zA-Z0-9]+)>")
    def_re = re.compile(r"^\s*(%[A-Za-z0-9_.\-]+)(?::\d+)?\s*=\s*(.*)$")
    ssa_use_re = re.compile(r"%[A-Za-z0-9_.\-]+")
    bf16_re = re.compile(r"vector<([0-9x]+)xbf16>")
    scope_stack: list[dict[str, int]] = [{}]
    loop_stack: list[tuple[int, int]] = []
    loop_ranges: list[tuple[int, int, int]] = []
    uid_counter = 0
    uid_info: dict[int, dict[str, Any]] = {}
    depth = 0
    sub16_sc: dict[str, int] = {}

    def _resolve(name: str) -> int | None:
        for sc in reversed(scope_stack):
            if name in sc:
                return sc[name]
        return None

    for idx, line in enumerate(lines):
        if "bitcast" in line or "shape_cast" in line:
            for bm in bf16_re.finditer(line):
                dims = [int(d) for d in bm.group(1).split("x")]
                if len(dims) >= 2 and dims[-2] < 16:
                    k = f"{dims[-2]}x{dims[-1]}"
                    sub16_sc[k] = sub16_sc.get(k, 0) + 1
        opens = line.count("{")
        closes = line.count("}")
        is_loop = bool(re.search(r"\bscf\.(for|while)\b", line))
        dm = def_re.match(line)
        if dm:
            lhs, rhs = dm.group(1), dm.group(2)
            for u in ssa_use_re.findall(rhs):
                uid = _resolve(u)
                if uid is not None:
                    uid_info[uid]["uses"].append(idx)
            is_const = rhs.startswith("arith.constant")
            is_alias = any(
                k in rhs
                for k in (
                    "tpu.memref_slice",
                    "tpu.memref_bitcast",
                    "memref.subview",
                    "tpu.assume_multiple",
                )
            )
            colon = rhs.rfind(":")
            tpart = rhs[colon:] if colon != -1 else rhs
            arrow = tpart.rfind("->")
            if arrow != -1:
                tpart = tpart[arrow:]
            vms = list(vec_re.finditer(tpart))
            v = 0.0
            if vms:
                dims = [int(d) for d in vms[-1].group(1).split("x")]
                if len(dims) >= 2:
                    dt = vms[-1].group(2)
                    v = (math.prod(dims) * bits_map.get(dt, 32)) / (8 * 128 * 32)
            uid = uid_counter
            uid_counter += 1
            scope_stack[-1][lhs] = uid
            uid_info[uid] = {
                "def": idx,
                "uses": [],
                "vregs": 0.0 if (is_const or is_alias) else v,
            }
        else:
            for u in ssa_use_re.findall(line):
                uid = _resolve(u)
                if uid is not None:
                    uid_info[uid]["uses"].append(idx)
        if opens > 0:
            if is_loop:
                loop_stack.append((idx, depth))
            for _ in range(opens):
                scope_stack.append({})
                depth += 1
        if closes > 0:
            for _ in range(closes):
                if len(scope_stack) > 1:
                    scope_stack.pop()
                depth = max(0, depth - 1)
            while loop_stack and depth <= loop_stack[-1][1]:
                ls, sd = loop_stack.pop()
                loop_ranges.append((ls, idx, sd))

    n_lines = len(lines)
    diff_s = [0.0] * (n_lines + 2)
    diff_h = [0.0] * (n_lines + 2)
    for info in uid_info.values():
        v = info["vregs"]
        if v == 0.0:
            continue
        d = info["def"]
        uses = info["uses"]
        lu = max(uses) if uses else d
        for ls, le, _ in loop_ranges:
            if d < ls and any(ls < u <= le for u in uses):
                if le > lu:
                    lu = le
        diff_s[d] += v
        diff_s[lu + 1] -= v
        diff_h[d] += v
        diff_h[lu if lu > d else d + 1] -= v
    peak_strict = peak_hw = cur_s = cur_h = 0.0
    for idx in range(n_lines):
        cur_s += diff_s[idx]
        cur_h += diff_h[idx]
        if cur_s > peak_strict:
            peak_strict = cur_s
        if cur_h > peak_hw:
            peak_hw = cur_h

    return {
        "lines": n_lines,
        "maxV": max_v,
        "hwLive": peak_hw,
        "strict": peak_strict,
        "gt16": gt16,
        "bf16_r8": bf16_r8,
        "sub16": sub16_sc,
        "divf": divf,
        "n_hbm_decl": n_hbm,
    }


def _make_inputs(
    rng: np.random.Generator,
    b: int,
    v_shard: int,
    r_dim: int,
    dtype: Any,
    *,
    greedy: bool = False,
    inject_ties: bool = False,
):
    logits = rng.standard_normal((b, v_shard)).astype(np.float32) * 0.5
    if inject_ties and v_shard >= 16:
        # Force exact ties at multiple columns to test lowest-index tie-breaking.
        peak = float(np.max(logits)) + 5.0
        logits[:, 7] = peak
        logits[:, v_shard - 3] = peak
        if v_shard >= 200:
            logits[:, 135] = peak
    me_f32 = rng.standard_normal((b, r_dim)).astype(np.float32) * 0.1
    w2_f32 = rng.standard_normal((r_dim, v_shard)).astype(np.float32) * 0.1
    if inject_ties:
        me_f32[:] = 0.0
    if greedy:
        denom = np.ones((b, 1), dtype=np.float32)
    else:
        choices = np.array([0.6, 0.7, 1.0, 1.3], dtype=np.float32)
        denom = rng.choice(choices, size=(b, 1)).astype(np.float32)
    seed_u = rng.uniform(0.01, 0.99, size=(b, 1)).astype(np.float32)
    return (
        jnp.asarray(logits, dtype=jnp.float32),
        jnp.asarray(me_f32, dtype=dtype),
        jnp.asarray(w2_f32, dtype=dtype),
        jnp.asarray(denom, dtype=jnp.float32),
        jnp.asarray(seed_u, dtype=jnp.float32),
        jnp.asarray([16384], dtype=jnp.int32),
        jnp.asarray([3], dtype=jnp.int32),
    )


@pytest.mark.parametrize("b,v_shard", [(1, 512), (8, 512), (16, 128), (16, 1024)])
def test_markov_v2_greedy_f32_zero_ulp_exact_with_ties(b: int, v_shard: int):
    rng = np.random.default_rng(100 + b + v_shard)
    args = _make_inputs(
        rng, b, v_shard, 256, jnp.float32, greedy=True, inject_ties=True
    )
    st_v1, exp_v1 = dfm.fused_markov_step_jax(*args, logit_scale=1.0, interpret=True)
    st_v2, exp_v2 = dfm.fused_markov_step_v2_jax(*args, logit_scale=1.0, interpret=True)

    np.testing.assert_array_equal(np.asarray(st_v2[:, 1]), np.asarray(st_v1[:, 1]))
    np.testing.assert_array_equal(np.asarray(st_v2[:, 4]), np.asarray(st_v1[:, 4]))
    assert float(np.max(np.abs(np.asarray(st_v2) - np.asarray(st_v1)))) == 0.0
    assert float(np.max(np.abs(np.asarray(exp_v2) - np.asarray(exp_v1)))) == 0.0


@pytest.mark.parametrize(
    "b,v_shard,dtype,scale",
    [
        (16, 1024, jnp.float32, 1.0),
        (24, 1024, jnp.bfloat16, 0.85),
        (48, 1024, jnp.float32, 0.85),
        (64, 1024, jnp.bfloat16, 1.0),
        (78, 1536, jnp.float32, 1.0),
        (78, 1536, jnp.bfloat16, 0.85),
        (96, 1024, jnp.float32, 1.0),
        (128, 1024, jnp.bfloat16, 1.0),
        (144, 1024, jnp.float32, 0.85),  # grid=(2,)
    ],
)
def test_markov_v2_cpu_parity_vs_v1(b: int, v_shard: int, dtype: Any, scale: float):
    rng = np.random.default_rng(2000 + b + v_shard + (1 if dtype == jnp.bfloat16 else 0))
    args = _make_inputs(rng, b, v_shard, 256, dtype, greedy=False)
    st_v1, exp_v1 = dfm.fused_markov_step_jax(*args, logit_scale=scale, interpret=True)
    st_v2, exp_v2 = dfm.fused_markov_step_v2_jax(*args, logit_scale=scale, interpret=True)

    np.testing.assert_array_equal(np.asarray(st_v2[:, 1]), np.asarray(st_v1[:, 1]))
    np.testing.assert_array_equal(np.asarray(st_v2[:, 4]), np.asarray(st_v1[:, 4]))
    s1 = np.asarray(st_v1)
    s2 = np.asarray(st_v2)
    e1 = np.asarray(exp_v1)
    e2 = np.asarray(exp_v2)
    # l_max (col 0): exact matmul/add parity; l_sum (col 2): ~100..500 magnitude so check rel err;
    # l_g_max (col 3) & exp: 1-ULP inv_denom multiply vs fdiv parity.
    assert float(np.max(np.abs(s2[:, 0] - s1[:, 0]))) <= 2e-6
    np.testing.assert_allclose(s2[:, 2], s1[:, 2], rtol=1e-6, atol=1e-5)
    assert float(np.max(np.abs(s2[:, 3] - s1[:, 3]))) <= 1e-5
    exp_abs = np.abs(e2 - e1)
    exp_tol = 5e-6 if dtype == jnp.float32 else 2e-4
    assert float(np.max(exp_abs)) <= exp_tol
    assert float(np.median(exp_abs)) <= 1e-6


@pytest.mark.parametrize("b", [16, 78, 128, 144])
def test_markov_v2_detect_races(b: int):
    rng = np.random.default_rng(3000 + b)
    args = _make_inputs(rng, b, 1024, 256, jnp.float32, greedy=False)
    interp = pltpu.InterpretParams(detect_races=True)
    st_v2, exp_v2 = dfm.fused_markov_step_v2_jax(
        *args, logit_scale=1.0, interpret=interp
    )
    assert st_v2.shape == (b, 5)
    assert exp_v2.shape == (b, 1024)


@pytest.mark.parametrize("b", [16, 48, 64, 78, 80, 96, 128, 144])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_markov_v2_tpu7x_mlir_xray(b: int, dtype: Any):
    v_shard = 16384
    r_dim = 256
    avals = [
        jax.ShapeDtypeStruct((b, v_shard), jnp.float32),
        jax.ShapeDtypeStruct((b, r_dim), dtype),
        jax.ShapeDtypeStruct((r_dim, v_shard), dtype),
        jax.ShapeDtypeStruct((b, 1), jnp.float32),
        jax.ShapeDtypeStruct((b, 1), jnp.float32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
    ]
    res = _audit_tpu7x_mlir(
        lambda l, m, w, d, u, st, si: dfm.fused_markov_step_v2_jax(
            l, m, w, d, u, st, si, logit_scale=1.0
        ),
        avals,
    )
    assert res["maxV"] <= 8.0, res
    assert res["hwLive"] <= 40.0, res
    assert res["strict"] <= 48.0, res
    assert res["gt16"] == 0, res
    assert res["bf16_r8"] == 0, res
    assert res["sub16"] == {}, res
    assert res["divf"] == 1, res
    assert res["n_hbm_decl"] == 0, res


def test_env_defaults_off_and_v2_enables_step(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("TPU_DSPARK_FUSED_MARKOV_STEP", raising=False)
    monkeypatch.delenv("TPU_DSPARK_FUSED_MARKOV_V2", raising=False)
    assert not dfm.fused_markov_step_v2_enabled()
    assert not dfm.fused_markov_step_enabled()

    monkeypatch.setenv("TPU_DSPARK_FUSED_MARKOV_V2", "1")
    assert dfm.fused_markov_step_v2_enabled()
    assert dfm.fused_markov_step_enabled()


def test_step_ops_registry_separates_v1_and_v2():
    """Verify V1 and V2 step ops use distinct registry keys."""
    dfm.reset()
    try:
        dfm._STEP_OPS[(1.0, False)] = "v1_op"
        dfm._STEP_OPS[(1.0, True)] = "v2_op"
        dfm._ACTIVE_STEP_V2[1.0] = True

        class _FakeTensor:
            def __init__(self, shape, dtype="f32"):
                self.shape = shape
                self.ndim = len(shape)
                self.dtype = dtype
                self.device = type("D", (), {"type": "tpu"})()

            def contiguous(self):
                return self

        ls = _FakeTensor((16, 16384), "f32")
        me = _FakeTensor((16, 256), "f32")
        w2 = _FakeTensor((256, 16384), "f32")
        assert dfm.can_use_fused_markov_step(ls, me, w2, 1.0, use_v2=False)
        assert dfm.can_use_fused_markov_step(ls, me, w2, 1.0, use_v2=True)
        assert dfm.can_use_fused_markov_step(ls, me, w2, 1.0)
        # Dtype mismatch (me=f32 vs w2=bf16) MUST be rejected.
        w2_bf16 = _FakeTensor((256, 16384), "bf16")
        assert not dfm.can_use_fused_markov_step(ls, me, w2_bf16, 1.0, use_v2=True)
        me_bf16 = _FakeTensor((16, 256), "bf16")
        assert dfm.can_use_fused_markov_step(ls, me_bf16, w2_bf16, 1.0, use_v2=True)
    finally:
        dfm.reset()
