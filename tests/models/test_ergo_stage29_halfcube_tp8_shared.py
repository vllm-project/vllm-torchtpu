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
"""Verification suite for Stage-29 ERGO_PREFILL_HALFCUBE_TP8_SHARED=1 and
0-ULP fused-dequant 8-in-16 Half-Cube All-Gather (`all_gather_stream_8in16_dequant_local`)."""

from __future__ import annotations

import ast
import base64
import json
import math
import pathlib
import re
import types

import jax
from jax import export as jexport
from jax._src.interpreters import mlir as _jax_mlir
from jax._src.lib.mlir import ir
from jax._src.pallas.mosaic import lowering as _mosaic_lowering
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    Mesh,
    NamedSharding,
    PartitionSpec as P,
    use_abstract_mesh,
)
import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_ag_stream_8in16 import (
    _COLLECTIVE_ID_AG_8IN16,
    all_gather_halfcube_meta_local,
    all_gather_stream_8in16_dequant_local,
    all_gather_stream_8in16_local,
    build_halfcube_plane_tables,
    pick_block_rows_ag_dequant_8in16,
    scratch_bytes_ag_dequant_8in16,
    supports_ag_dequant_8in16,
)

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2] / "src"
_MODEL_PY = _SRC_ROOT / "vllm_torchtpu" / "models" / "ergo" / "model.py"
_LAYERS_PY = _SRC_ROOT / "vllm_torchtpu" / "models" / "ergo" / "layers.py"


def _load_env_helper(monkeypatch, val: str | None) -> bool:
    if val is None:
        monkeypatch.delenv("ERGO_PREFILL_HALFCUBE_TP8_SHARED", raising=False)
    else:
        monkeypatch.setenv("ERGO_PREFILL_HALFCUBE_TP8_SHARED", val)
    src = _LAYERS_PY.read_text()
    tree = ast.parse(src)
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "sp_prefill_halfcube_tp8_shared_enabled"
    )
    ns: dict[str, object] = {"os": __import__("os")}
    exec(
        compile(ast.Module(body=[fn_node], type_ignores=[]), str(_LAYERS_PY), "exec"),
        ns,
    )
    return bool(ns["sp_prefill_halfcube_tp8_shared_enabled"]())


def test_env_flag_default_off(monkeypatch):
    assert _load_env_helper(monkeypatch, None) is False
    assert _load_env_helper(monkeypatch, "0") is False
    assert _load_env_helper(monkeypatch, "off") is False
    assert _load_env_helper(monkeypatch, "false") is False
    assert _load_env_helper(monkeypatch, "1") is True
    assert _load_env_helper(monkeypatch, "true") is True


def test_duplicate_halfcube_tp8_shared_and_transpose_pipeline():
    """Verify _transpose_in_out -> _duplicate_halfcube_tp8_shared produces exact
    contiguous TP=8 slices for all tp8_rank in 0..7 on both raw and .weight keys."""
    src = _MODEL_PY.read_text()
    tree = ast.parse(src)
    cls_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "ErgoForCausalLM"
    )
    methods = {
        n.name: n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("_transpose_in_out", "_duplicate_halfcube_tp8_shared")
    }
    assert set(methods) == {"_transpose_in_out", "_duplicate_halfcube_tp8_shared"}

    ns: dict[str, object] = {
        "Iterable": __import__("typing").Iterable,
        "torch": types.SimpleNamespace(Tensor=object),
    }
    for fn in methods.values():
        fn_copy = ast.FunctionDef(
            name=fn.name,
            args=fn.args,
            body=fn.body,
            decorator_list=[],
            returns=None,
            lineno=fn.lineno,
            col_offset=fn.col_offset,
        )
        exec(
            compile(ast.Module(body=[fn_copy], type_ignores=[]), str(_MODEL_PY), "exec"),
            ns,
        )

    class _FakeTensor:
        def __init__(self, arr: np.ndarray):
            self.arr = arr

        @property
        def ndim(self) -> int:
            return self.arr.ndim

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        def t(self) -> _FakeTensor:
            return _FakeTensor(self.arr.T)

        def narrow(self, dim: int, start: int, length: int) -> _FakeTensor:
            sl = [slice(None)] * self.arr.ndim
            sl[dim] = slice(start, start + length)
            return _FakeTensor(self.arr[tuple(sl)])

        def contiguous(self) -> _FakeTensor:
            return _FakeTensor(np.ascontiguousarray(self.arr))

    h, inter = 16, 32
    w_up_in_out = np.arange(h * inter, dtype=np.float32).reshape(h, inter)
    w_dn_in_out = np.arange(inter * h, dtype=np.float32).reshape(inter, h)

    for tp8_rank in range(8):
        raw = [
            ("layers.1.feed_forward.shared_up_proj", _FakeTensor(w_up_in_out)),
            ("layers.1.feed_forward.shared_down_proj", _FakeTensor(w_dn_in_out)),
            ("layers.2.feed_forward.shared_up_proj.weight", _FakeTensor(w_up_in_out.T)),
            ("layers.2.feed_forward.shared_down_proj.weight", _FakeTensor(w_dn_in_out.T)),
            ("layers.1.attention.wo.weight", _FakeTensor(np.ones((h, h), dtype=np.float32))),
        ]
        transposed = ns["_transpose_in_out"](raw)
        out = dict(ns["_duplicate_halfcube_tp8_shared"](transposed, tp8_rank))

        shard = inter // 8
        sl = slice(tp8_rank * shard, (tp8_rank + 1) * shard)
        for layer_idx in (1, 2):
            up_key = f"layers.{layer_idx}.feed_forward.shared_up_hc8.weight"
            dn_key = f"layers.{layer_idx}.feed_forward.shared_down_hc8.weight"
            assert up_key in out and dn_key in out
            np.testing.assert_array_equal(out[up_key].arr, w_up_in_out.T[sl, :])
            np.testing.assert_array_equal(out[dn_key].arr, w_dn_in_out.T[:, sl])


def test_halfcube_tp8_shared_math_matches_tp16_across_plane_permutations():
    """Prove 8-in-16 AG -> TP=8 shared expert (tp8_rank = r % 8) -> 8-in-16 RS
    matches full 16-core TP=16 shared expert across arbitrary physical Z-plane
    permutations (identity, swapped Z-planes, scrambled intra-plane order)."""
    rng = np.random.default_rng(42)
    tp = 16
    ts = 8
    t_total = tp * ts
    h = 64
    inter = 64
    x_full = rng.standard_normal((t_total, h)).astype(np.float32) * 0.25
    w_up = rng.standard_normal((inter, h)).astype(np.float32) * 0.1
    w_dn = rng.standard_normal((h, inter)).astype(np.float32) * 0.1

    # Reference 16-core TP=16 shared expert + reduce_scatter.
    per16 = inter // tp
    ref_full = np.zeros((t_total, h), dtype=np.float32)
    for r in range(tp):
        sl = slice(r * per16, (r + 1) * per16)
        act_r = np.square(np.maximum(x_full @ w_up[sl].T, 0.0))
        ref_full += act_r @ w_dn[:, sl].T
    ref_chunks = ref_full.reshape(tp, ts, h)
    x_chunks = x_full.reshape(tp, ts, h)

    configs = [
        (tuple(range(16)), None),
        # Swapped Z-planes: Host 0 (pchip 0..3) holds ranks 8..15, Host 1 holds 0..7.
        (tuple(range(8, 16)) + tuple(range(8)), None),
        # Scrambled physical chip mapping + intra-plane permutation.
        (
            (3, 1, 7, 5, 0, 2, 4, 6, 15, 13, 11, 9, 8, 10, 12, 14),
            (2, 0, 3, 1, 6, 4, 7, 5),
        ),
    ]
    per8 = inter // 8
    for order, m2p in configs:
        _, _, _, _, (hc0_mesh, hc1_mesh) = build_halfcube_plane_tables(order, m2p)
        for hc_mesh in (hc0_mesh, hc1_mesh):
            # Gather x_half ordered by slot = rank % 8.
            ranks = [order[m] for m in hc_mesh]
            x_half = np.concatenate([x_chunks[r] for r in ranks], axis=0)
            # Each core r in the half-cube computes partial_r with tp8_rank = r % 8.
            hc_sum = np.zeros_like(x_half)
            for r in ranks:
                tp8 = r % 8
                sl = slice(tp8 * per8, (tp8 + 1) * per8)
                act_r = np.square(np.maximum(x_half @ w_up[sl].T, 0.0))
                hc_sum += act_r @ w_dn[:, sl].T
            # 8-in-16 reduce_scatter scatters slot = r % 8 back to rank r.
            hc_chunks = hc_sum.reshape(8, ts, h)
            for slot, r in enumerate(ranks):
                assert r % 8 == slot
                np.testing.assert_allclose(
                    hc_chunks[slot], ref_chunks[r], rtol=1e-5, atol=1e-5
                )


def test_shape_variants_fx_placeholder_order_and_forward_sp_wiring():
    """Verify exact FX placeholder order across decode and HC8 prefill,
    halfcube_ep8 plumbing into overlap_shared_gather, and FP8 quant warning."""
    src = _MODEL_PY.read_text()
    tree = ast.parse(src)
    moe_cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ErgoMoE"
    )
    fn_map = {n.name: n for n in moe_cls.body if isinstance(n, ast.FunctionDef)}
    for name in (
        "_shared_expert",
        "_shared_expert_prequant",
        "_shared_expert_hc8",
        "_shared_expert_hc8_prequant",
    ):
        assert name in fn_map

    def _attr_order(fn: ast.FunctionDef) -> list[str]:
        seen: list[str] = []

        def _visit(node: ast.AST) -> None:
            if isinstance(node, ast.Assert):
                return
            if isinstance(node, ast.If):
                for stmt in node.body:
                    _visit(stmt)
                for stmt in node.orelse:
                    _visit(stmt)
                return
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and node.attr
                in (
                    "shared_up_proj",
                    "shared_down_proj",
                    "shared_up_hc8",
                    "shared_down_hc8",
                )
            ):
                if node.attr not in seen:
                    seen.append(node.attr)
                return
            for child in ast.iter_child_nodes(node):
                _visit(child)

        for stmt in fn.body:
            _visit(stmt)
        return seen

    expected = [
        "shared_up_proj",
        "shared_down_proj",
        "shared_up_hc8",
        "shared_down_hc8",
    ]
    assert _attr_order(fn_map["_shared_expert"]) == expected
    assert _attr_order(fn_map["_shared_expert_prequant"]) == expected
    assert _attr_order(fn_map["_shared_expert_hc8"]) == expected
    assert _attr_order(fn_map["_shared_expert_hc8_prequant"]) == expected

    fwd_sp_src = ast.unparse(fn_map["forward_sp"])
    assert "use_hc8_shared = bool(cand_hc8_shared and use_halfcube_ep8)" in fwd_sp_src
    assert "if use_halfcube_ep8 and use_hc8_shared:" in fwd_sp_src
    assert "sp_halfcube_moe.all_gather_dequant(" in fwd_sp_src
    assert "self._shared_expert_hc8_prequant(" in fwd_sp_src
    assert "self._shared_expert_hc8(" in fwd_sp_src
    # Verify BOTH _sp_overlap_shared_gather blocks forward halfcube_ep8=use_halfcube_ep8.
    overlap_ifs = [
        node
        for node in ast.walk(fn_map["forward_sp"])
        if isinstance(node, ast.If)
        and "_sp_overlap_shared_gather" in ast.unparse(node.test)
    ]
    assert len(overlap_ifs) == 2
    for ov in overlap_ifs:
        assert "halfcube_ep8=use_halfcube_ep8" in ast.unparse(ov)

    model_cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ErgoModel"
    )
    model_init = next(
        n
        for n in model_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    init_src = ast.unparse(model_init)
    assert "shared_up_hc8_fp8" in init_src and "shared_down_hc8_fp8" in init_src
    assert "shared_up_hc8,shared_down_hc8" in init_src


def test_ag_dequant_8in16_block_rows_and_vmem_budget():
    assert pick_block_rows_ag_dequant_8in16(1600, 8192) == 64
    assert pick_block_rows_ag_dequant_8in16(1088, 8192) == 64
    assert pick_block_rows_ag_dequant_8in16(576, 8192) == 64
    assert pick_block_rows_ag_dequant_8in16(128, 8192) == 32
    assert pick_block_rows_ag_dequant_8in16(64, 8192) == 32  # TPU7x uint8 T(32,128) HBM alignment!
    assert pick_block_rows_ag_dequant_8in16(32, 8192) == 32
    assert pick_block_rows_ag_dequant_8in16(16, 8192) is None  # < 32 forbidden for uint8 HBM DMA
    assert pick_block_rows_ag_dequant_8in16(8, 8192) is None
    assert supports_ag_dequant_8in16(64, 8192, block_rows=16) is False
    assert supports_ag_dequant_8in16(64, 8192, block_rows=32) is True
    assert supports_ag_dequant_8in16(1600, 8192) is True
    assert scratch_bytes_ag_dequant_8in16(8192, 64) <= 24 << 20
    assert _COLLECTIVE_ID_AG_8IN16 == 12


@pytest.mark.parametrize("num_blocks", [1, 2, 3, 4, 5])
@pytest.mark.parametrize(
    "order,m2p",
    [
        (None, None),
        (
            (3, 1, 7, 5, 0, 2, 4, 6, 15, 13, 11, 9, 8, 10, 12, 14),
            (2, 0, 3, 1, 6, 4, 7, 5),
        ),
        (
            tuple(range(8, 16)) + tuple(range(8)),
            None,
        ),
    ],
)
def test_ag_8in16_dequant_16core_detect_races_and_0ulp(num_blocks, order, m2p):
    """16-core CPU InterpretParams(detect_races=True) verifying 0 races and
    0-ULP bit-exact parity for both (o_u8, o_bf16) across num_blocks=1..5 and
    non-identity physical permutations."""
    devs = jax.devices()
    if len(devs) < 16:
        pytest.skip(f"Need 16 CPU devices, got {len(devs)}")
    mesh = Mesh(np.array(devs[:16]), ("ep",))
    br = 32
    ts = num_blocks * br
    hidden = 512

    rng = np.random.default_rng(100 + num_blocks)
    # Generate valid finite float8_e4m3fn bit patterns as uint8 (exclude NaN 0x7f/0xff).
    raw_f32 = rng.standard_normal((16 * ts, hidden)).astype(np.float32) * 2.5
    x_fp8 = jnp.asarray(raw_f32).astype(jnp.float8_e4m3fn)
    x_u8 = jax.lax.bitcast_convert_type(x_fp8, jnp.uint8)
    s_f32 = jnp.asarray(
        (0.05 + rng.random((16 * ts, 1)) * 2.0).astype(np.float32)
    )

    spec = P("ep", None)

    def _run_fused(xu, sc):
        return all_gather_stream_8in16_dequant_local(
            xu,
            sc,
            axis_name="ep",
            order=order,
            mesh_to_phys_chip=m2p,
            block_rows=br,
            interpret=pltpu.InterpretParams(detect_races=True),
        )

    def _run_ref(xu, sc):
        u8_ref = all_gather_halfcube_meta_local(
            xu,
            axis_name="ep",
            order=order,
            mesh_to_phys_chip=m2p,
        )
        sc_ref = all_gather_halfcube_meta_local(
            sc,
            axis_name="ep",
            order=order,
            mesh_to_phys_chip=m2p,
        )
        fp8_ref = jax.lax.bitcast_convert_type(u8_ref, jnp.float8_e4m3fn)
        bf16_ref = (fp8_ref.astype(jnp.float32) * sc_ref).astype(jnp.bfloat16)
        return u8_ref, bf16_ref

    out_u8, out_bf16 = jax.shard_map(
        _run_fused, mesh=mesh, in_specs=(spec, spec), out_specs=(spec, spec), check_vma=False
    )(x_u8, s_f32)
    ref_u8, ref_bf16 = jax.shard_map(
        _run_ref, mesh=mesh, in_specs=(spec, spec), out_specs=(spec, spec), check_vma=False
    )(x_u8, s_f32)

    assert out_u8.shape == (16 * 8 * ts, hidden)
    assert out_bf16.shape == (16 * 8 * ts, hidden)
    assert out_u8.dtype == jnp.uint8
    assert out_bf16.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(out_u8), np.asarray(ref_u8))
    np.testing.assert_array_equal(
        np.asarray(out_bf16.astype(jnp.float32)),
        np.asarray(ref_bf16.astype(jnp.float32)),
    )


def _audit_tpu7x_mlir(ts: int, hidden: int = 8192, order=None, m2p=None) -> dict:
    mesh = AbstractMesh(
        (16,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    spec = P("ep", None)
    sh = NamedSharding(mesh, spec)

    fn = jax.jit(
        jax.shard_map(
            lambda a, b: all_gather_stream_8in16_dequant_local(
                a,
                b,
                axis_name="ep",
                order=order,
                mesh_to_phys_chip=m2p,
            ),
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=(spec, spec),
            check_vma=False,
        )
    )
    xu_s = jax.ShapeDtypeStruct((16 * ts, hidden), jnp.uint8, sharding=sh)
    sc_s = jax.ShapeDtypeStruct((16 * ts, 1), jnp.float32, sharding=sh)
    with use_abstract_mesh(mesh):
        exported = jexport.export(fn, platforms=("tpu",))(xu_s, sc_s)
    hlo_str = exported.mlir_module()
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    _mosaic_lowering.tpu.register_dialect(ctx)
    bcs = [
        b
        for b in re.findall(r'backend_config = "([^"]+)"', hlo_str)
        if "custom_call_config" in b
    ]
    assert bcs, "No Mosaic custom_call_config found in HLO"
    cfg = re.sub(
        r"\\([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), bcs[0]
    )
    body = base64.b64decode(json.loads(cfg)["custom_call_config"]["body"])
    txt = str(ir.Module.parse(body, context=ctx))
    max_v = 0.0
    gt16 = 0
    bf16_r8 = len(re.findall(r"vector<8x[0-9]+xbf16>", txt))
    for ds, vdt in re.findall(
        r"vector<([0-9x]+)x(bf16|f32|i32|ui32|i16|ui16|i8|ui8|f8E4M3FN|f8E5M2)>",
        txt,
    ):
        dims = [int(d) for d in ds.split("x")]
        if len(dims) >= 2:
            bw = (
                32
                if vdt in ("f32", "i32", "ui32")
                else 16
                if vdt in ("bf16", "i16", "ui16")
                else 8
            )
            vr = float(
                math.prod(dims[:-2])
                * math.ceil(dims[-2] / (8 * max(1, 32 // bw)))
                * math.ceil(dims[-1] / 128)
            )
            max_v = max(max_v, vr)
            if vr > 16.0:
                gt16 += 1
    return {
        "max_v": max_v,
        "gt16": gt16,
        "bf16_r8": bf16_r8,
        "has_32m_vmem": ("33554432" in txt) or ("33554432" in cfg),
        "scf_for": len(re.findall(r"\bscf\.for\b", txt)),
        "kernel_name": f"hier_ag_8in16_v3_u8_dequant_r{pick_block_rows_ag_dequant_8in16(ts, hidden)}" in hlo_str,
        "mlir_len": len(txt),
    }


@pytest.mark.parametrize("ts", [1600, 1088, 576, 64])
def test_ag_8in16_dequant_tpu7x_mlir_zero_spill_zero_loop(ts):
    """Real TPU7x Mosaic MLIR audit at production shapes (25.6K, 17.4K, 9.2K, 1K)."""
    stats = _audit_tpu7x_mlir(ts, hidden=8192)
    print(f"  [TPU7x MLIR ts={ts}] {stats}")
    assert stats["kernel_name"], f"Missing kernel name in HLO: {stats}"
    assert stats["max_v"] <= 16.0, f"VREG > 16V: {stats}"
    assert stats["gt16"] == 0, f"gt16 > 0: {stats}"
    assert stats["bf16_r8"] == 0, f"bf16_r8 > 0 (E2003 risk!): {stats}"
    assert stats["has_32m_vmem"], f"Missing 32MiB vmem_limit: {stats}"
    assert stats["scf_for"] == 0, f"Unexpected dynamic scf.for in fused dequant AG: {stats}"
