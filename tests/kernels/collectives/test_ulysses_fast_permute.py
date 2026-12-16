"""Tests for ERGO_PREFILL_ULYSSES_FAST_PERMUTE=1 (Zero-Slice Pallas Ulysses WO & QKV)."""

import os
import sys
import types

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=16")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    Mesh,
    NamedSharding,
    PartitionSpec as P,
    use_abstract_mesh,
)


def _import_ulysses():
    """Import ulysses_a2a & quantize_tensor without triggering torch_tpu package __init__."""
    src_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")
    )
    for pkg, rel in [
        ("vllm_torchtpu", "vllm_torchtpu"),
        ("vllm_torchtpu.kernels", "vllm_torchtpu/kernels"),
        ("vllm_torchtpu.kernels.collectives", "vllm_torchtpu/kernels/collectives"),
        (
            "vllm_torchtpu.kernels.quantized_matmul",
            "vllm_torchtpu/kernels/quantized_matmul",
        ),
    ]:
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [os.path.join(src_root, rel)]
            sys.modules[pkg] = m
    from vllm_torchtpu.kernels.collectives import ulysses_a2a
    from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor

    return ulysses_a2a, quantize_tensor


IDENTITY_16 = tuple(range(16))
GRAY_ORDER_16 = (0, 1, 2, 3, 6, 7, 4, 5, 12, 13, 14, 15, 10, 11, 8, 9)
LIVE_TPU7X_144629_ORDER_16 = (
    8, 9, 14, 15, 10, 11, 12, 13, 0, 1, 6, 7, 2, 3, 4, 5,
)
FLIPPED_PAIR_ORDER_16 = (
    1, 0, 3, 2, 7, 6, 5, 4, 13, 12, 15, 14, 11, 10, 9, 8,
)
ALL_ORDERS = [
    IDENTITY_16,
    GRAY_ORDER_16,
    LIVE_TPU7X_144629_ORDER_16,
    FLIPPED_PAIR_ORDER_16,
]


def _make_16c_mesh() -> Mesh:
    devs = jax.devices()[:16]
    assert len(devs) == 16, f"Need 16 CPU devices, got {len(devs)}"
    return Mesh(np.array(devs), ("ep",))


def test_ulysses_wo_col_slices_and_fp8_scale_invariance():
    uly, quantize_tensor = _import_ulysses()
    rng = np.random.default_rng(101)
    w_orig = jnp.asarray(
        rng.standard_normal((128, 16 * 128)).astype(np.float32), dtype=jnp.bfloat16
    )
    wq_orig, ws_orig = jax.jit(lambda z: quantize_tensor(z, jnp.float8_e4m3fn))(w_orig)

    for order in ALL_ORDERS:
        slices = uly.ulysses_wo_col_slices(order, 128)
        assert len(slices) == 16
        w_packed = jnp.concatenate([w_orig[:, s : s + ln] for s, ln in slices], axis=1)
        wq_packed, ws_packed = jax.jit(lambda z: quantize_tensor(z, jnp.float8_e4m3fn))(
            w_packed
        )
        # Per-output-channel FP8 weight scale is 0-ULP invariant to column permutation!
        np.testing.assert_array_equal(np.asarray(ws_packed), np.asarray(ws_orig))
        # And quantized weight blocks match column-for-column bit-exactly!
        wq_orig_reordered = jnp.concatenate(
            [
                jax.lax.bitcast_convert_type(wq_orig, jnp.uint8)[:, s : s + ln]
                for s, ln in slices
            ],
            axis=1,
        )
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(wq_packed, jnp.uint8)),
            np.asarray(wq_orig_reordered),
        )

    with pytest.raises(ValueError, match="permutation"):
        uly.ulysses_wo_col_slices((0, 0, 1, 2), 128)


@pytest.mark.parametrize("order", ALL_ORDERS)
def test_wo_bf16_16c_fast_permute_and_mesh_weight_end_to_end_zero_ulp(order):
    uly, _ = _import_ulysses()
    mesh = _make_16c_mesh()
    spec = P("ep", None)
    n, ts, width, out_h = 16, 64, 128, 128
    rows = n * ts

    rng = np.random.default_rng(7)
    x_global = jnp.asarray(
        rng.standard_normal((n * rows, width)).astype(np.float32), dtype=jnp.bfloat16
    )
    w_orig = jnp.asarray(
        rng.standard_normal((out_h, n * width)).astype(np.float32), dtype=jnp.bfloat16
    )
    slices = uly.ulysses_wo_col_slices(order, width)
    w_packed = jnp.concatenate([w_orig[:, s : s + ln] for s, ln in slices], axis=1)

    ref_fn = uly.make_ulysses_heads_to_tokens(order, "ep", fp8_wire=False, fast_permute=False)
    fast_fn = uly.make_ulysses_heads_to_tokens(
        order, "ep", fp8_wire=False, fast_permute=True, weight_in_mesh_order=True, interpret=True
    )

    y_ref = jax.shard_map(ref_fn, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)(x_global)
    y_fast = jax.shard_map(fast_fn, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)(x_global)

    # Check column blocks of y_fast match order-permuted blocks of y_ref bit-exactly!
    y_ref_in_mesh = jnp.concatenate([y_ref[:, s : s + ln] for s, ln in slices], axis=1)
    np.testing.assert_array_equal(
        np.asarray(y_fast.view(jnp.uint16)), np.asarray(y_ref_in_mesh.view(jnp.uint16))
    )

    # End-to-end linear projection parity: y_fast @ w_packed.T == y_ref @ w_orig.T
    out_ref_f32 = y_ref.astype(jnp.float32) @ w_orig.astype(jnp.float32).T
    out_fast_f32 = y_fast.astype(jnp.float32) @ w_packed.astype(jnp.float32).T
    max_f32_diff = float(
        np.max(np.abs(np.asarray(out_fast_f32) - np.asarray(out_ref_f32)))
    )
    assert max_f32_diff <= 1e-4, f"Unexpected f32 matmul drift {max_f32_diff} for order={order}"
    # Every BF16 element matches within max(1e-4, 1 BF16 ULP) of f32 summation order.
    np.testing.assert_allclose(
        np.asarray(out_fast_f32.astype(jnp.bfloat16), dtype=np.float32),
        np.asarray(out_ref_f32.astype(jnp.bfloat16), dtype=np.float32),
        rtol=8e-3,
        atol=1e-4,
    )


@pytest.mark.parametrize("order", ALL_ORDERS)
@pytest.mark.parametrize("weight_in_mesh_order", [True, False])
def test_wo_fp8_16c_fast_permute_zero_ulp_vs_reference(order, weight_in_mesh_order):
    uly, _ = _import_ulysses()
    mesh = _make_16c_mesh()
    spec = P("ep", None)
    n, ts, width = 16, 64, 128
    rows = n * ts

    rng = np.random.default_rng(19)
    x_np = rng.standard_normal((n * rows, width)).astype(np.float32)
    # Include all-zero rows to test zero-scale guard.
    x_np[0, :] = 0.0
    x_np[rows + 63, :] = 0.0
    x_global = jnp.asarray(x_np, dtype=jnp.bfloat16)

    ref_fn = uly.make_ulysses_heads_to_tokens(
        order, "ep", fp8_wire=True, fast_permute=False, weight_in_mesh_order=weight_in_mesh_order
    )
    fast_fn = uly.make_ulysses_heads_to_tokens(
        order,
        "ep",
        fp8_wire=True,
        fast_permute=True,
        weight_in_mesh_order=weight_in_mesh_order,
        interpret=True,
    )

    y_ref = jax.jit(
        jax.shard_map(ref_fn, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)
    )(x_global)
    y_fast = jax.shard_map(fast_fn, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)(x_global)

    np.testing.assert_array_equal(
        np.asarray(y_fast.view(jnp.uint16)), np.asarray(y_ref.view(jnp.uint16))
    )


@pytest.mark.parametrize("order", ALL_ORDERS)
@pytest.mark.parametrize("fp8_wire", [False, True])
def test_qkv_2rep_16c_fast_permute_zero_ulp_vs_reference(order, fp8_wire):
    uly, _ = _import_ulysses()
    mesh = _make_16c_mesh()
    spec = P("ep", None)
    n, ts, q_w, kv_w = 16, 64, 512, 128
    block_w = q_w + kv_w

    rng = np.random.default_rng(31)
    x_np = rng.standard_normal((n * ts, n * block_w)).astype(np.float32)
    x_np[0, :] = 0.0
    x_np[ts + 17, :q_w] = 0.0
    x_np[2 * ts + 3, q_w : q_w + kv_w] = 0.0
    x_global = jnp.asarray(x_np, dtype=jnp.bfloat16)

    ref_fn = uly.make_ulysses_tokens_to_qkv_2rep(
        order, "ep", q_w, kv_w, fp8_wire=fp8_wire, weight_in_mesh_order=True, fast_permute=False
    )
    fast_fn = uly.make_ulysses_tokens_to_qkv_2rep(
        order,
        "ep",
        q_w,
        kv_w,
        fp8_wire=fp8_wire,
        weight_in_mesh_order=True,
        fast_permute=True,
        interpret=True,
    )

    y_ref = jax.jit(
        jax.shard_map(ref_fn, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)
    )(x_global)
    y_fast = jax.shard_map(fast_fn, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)(x_global)

    np.testing.assert_array_equal(
        np.asarray(y_fast.view(jnp.uint16)), np.asarray(y_ref.view(jnp.uint16))
    )


def test_fast_permute_small_unaligned_fallback_is_safe():
    uly, _ = _import_ulysses()
    mesh = _make_16c_mesh()
    spec = P("ep", None)
    order = LIVE_TPU7X_144629_ORDER_16
    # Small shape ts=4, width=64 -> must cleanly fall back to XLA path without crashing.
    x_wo = jnp.ones((16 * 64, 64), dtype=jnp.bfloat16)
    y_wo = jax.shard_map(
        uly.make_ulysses_heads_to_tokens(order, "ep", fp8_wire=False, fast_permute=True, weight_in_mesh_order=True),
        mesh=mesh,
        in_specs=spec,
        out_specs=spec,
        check_vma=False,
    )(x_wo)
    assert y_wo.shape == (16 * 4, 16 * 64)

    x_qkv = jnp.ones((16 * 4, 16 * 64), dtype=jnp.bfloat16)
    y_qkv = jax.shard_map(
        uly.make_ulysses_tokens_to_qkv_2rep(order, "ep", 32, 32, fp8_wire=True, fast_permute=True),
        mesh=mesh,
        in_specs=spec,
        out_specs=spec,
        check_vma=False,
    )(x_qkv)
    assert y_qkv.shape == (16 * 64, 32 + 64)


@pytest.mark.parametrize("T", [1024, 2048, 9216, 17408, 25600, 33792])
@pytest.mark.parametrize("fp8_wire", [False, True])
def test_wo_16c_tpu7x_mlir_export_zero_dus(T, fp8_wire):
    uly, _ = _import_ulysses()
    abstract_dev = AbstractDevice("TPU7x", 2, "tpu")
    amesh = AbstractMesh((16,), ("ep",), abstract_device=abstract_dev)
    spec = P("ep", None)
    sh = NamedSharding(amesh, spec)
    order = LIVE_TPU7X_144629_ORDER_16

    local_fn = uly.make_ulysses_heads_to_tokens(
        order, "ep", fp8_wire=fp8_wire, fast_permute=True, weight_in_mesh_order=True
    )

    def _fn(x):
        return jax.shard_map(local_fn, mesh=amesh, in_specs=spec, out_specs=spec, check_vma=False)(x)

    with use_abstract_mesh(amesh):
        mlir = export.export(jax.jit(_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((16 * T, 512), jnp.bfloat16, sharding=sh)
        ).mlir_module()

    assert "stablehlo.all_to_all" in mlir
    assert "stablehlo.dynamic_update_slice" not in mlir
    if fp8_wire:
        assert "ulysses_chunk_permute_fp8_w512" in mlir
        assert "ulysses_wo_dequant_fp8" not in mlir
    else:
        assert "ulysses_chunk_permute_bf16_" in mlir
        assert "stablehlo.concatenate" not in mlir


@pytest.mark.parametrize("T", [1024, 2048, 9216, 17408, 25600, 33792])
@pytest.mark.parametrize("fp8_wire", [False, True])
def test_qkv_2rep_16c_tpu7x_mlir_export_zero_dus(T, fp8_wire):
    uly, _ = _import_ulysses()
    abstract_dev = AbstractDevice("TPU7x", 2, "tpu")
    amesh = AbstractMesh((16,), ("ep",), abstract_device=abstract_dev)
    spec = P("ep", None)
    sh = NamedSharding(amesh, spec)
    order = LIVE_TPU7X_144629_ORDER_16
    ts = T // 16

    local_fn = uly.make_ulysses_tokens_to_qkv_2rep(
        order, "ep", 512, 128, fp8_wire=fp8_wire, weight_in_mesh_order=True, fast_permute=True
    )

    def _fn(x):
        return jax.shard_map(local_fn, mesh=amesh, in_specs=spec, out_specs=spec, check_vma=False)(x)

    with use_abstract_mesh(amesh):
        mlir = export.export(jax.jit(_fn), platforms=("tpu",))(
            jax.ShapeDtypeStruct((16 * ts, 16 * 640), jnp.bfloat16, sharding=sh)
        ).mlir_module()

    assert "stablehlo.all_to_all" in mlir
    assert "stablehlo.collective_permute" in mlir
    assert "stablehlo.dynamic_update_slice" not in mlir
    if fp8_wire:
        assert "ulysses_qkv_pre_fp8_b64" in mlir
        assert "ulysses_qkv_dequant_unperm_fp8" in mlir
    else:
        assert "ulysses_qkv_unperm_bf16_" in mlir
        assert "stablehlo.concatenate" not in mlir


def test_default_off_and_layers_model_wiring(monkeypatch):
    import ast
    import py_compile

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    layers_path = os.path.join(repo_root, "src/vllm_torchtpu/models/ergo/layers.py")
    model_path = os.path.join(repo_root, "src/vllm_torchtpu/models/ergo/model.py")
    uly_path = os.path.join(repo_root, "src/vllm_torchtpu/kernels/collectives/ulysses_a2a.py")
    for p in (layers_path, model_path, uly_path):
        py_compile.compile(p, doraise=True)

    with open(layers_path) as f:
        layers_src = f.read()
    tree = ast.parse(layers_src)
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "sp_ulysses_fast_permute_enabled"
    )
    ns = {"os": os}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), layers_path, "exec"), ns)
    fn = ns["sp_ulysses_fast_permute_enabled"]
    monkeypatch.delenv("ERGO_PREFILL_ULYSSES_FAST_PERMUTE", raising=False)
    assert fn() is False
    monkeypatch.setenv("ERGO_PREFILL_ULYSSES_FAST_PERMUTE", "0")
    assert fn() is False
    monkeypatch.setenv("ERGO_PREFILL_ULYSSES_FAST_PERMUTE", "1")
    assert fn() is True

    assert "weight_in_mesh_order=weight_in_mesh_order" in layers_src
    assert "fast_permute=fast_permute" in layers_src
    with open(model_path) as f:
        model_src = f.read()
    assert "ulysses_wo_col_slices" in model_src
    assert "self._duplicate_ulysses_wo(weights, uly_attn[0]._sp_ulysses)" in model_src


def _analyze_mosaic_liveness(full_mlir: str) -> dict:
    import collections
    import math
    import re

    vec_re = re.compile(
        r"vector<([0-9x]+)x(f32|bf16|f16|i32|u32|i16|u16|i8|u8|i1|f8E4M3FN|f8E5M2|f4E2M1FN)>"
    )
    bits = {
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
        "f4E2M1FN": 4,
        "i1": 1,
    }
    ssa_def_re = re.compile(r"^\s*(%[0-9A-Za-z_]+)\s*=\s*(.*)$")
    ssa_use_re = re.compile(r"%[0-9A-Za-z_]+")

    def _vec_vregs(m) -> float:
        elems = math.prod(int(d) for d in m.group(1).split("x"))
        return (elems * bits[m.group(2)]) / (8 * 128 * 32)

    lines = full_mlir.splitlines()
    scope_stack: list[dict[str, str]] = [{}]
    uid_info: dict[str, dict] = {}
    uid_uses: dict[str, list[int]] = collections.defaultdict(list)
    loop_ranges: list[tuple[int, int, int]] = []
    loop_stack: list[tuple[int, int]] = []
    uid_counter = 0

    def lookup(raw: str):
        for sc in reversed(scope_stack):
            if raw in sc:
                return sc[raw]
        return None

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("}"):
            if loop_stack and loop_stack[-1][1] == len(scope_stack) - 1:
                ls, sd = loop_stack.pop()
                loop_ranges.append((ls, idx, sd))
            if len(scope_stack) > 1:
                scope_stack.pop()
        md = ssa_def_re.match(line)
        if md:
            raw_def, rhs = md.group(1), md.group(2)
            rhs_uses = ssa_use_re.findall(rhs)
            for u in rhs_uses:
                uid = lookup(u)
                if uid is not None:
                    uid_uses[uid].append(idx)
            op_name = rhs.split("(")[0].strip().strip('"')
            if op_name.startswith("stable_mosaic."):
                op_name = op_name[len("stable_mosaic.") :]
            ms = list(vec_re.finditer(rhs))
            v = (
                _vec_vregs(ms[-1])
                if (ms and not op_name.startswith(("tpu.memref_", "memref.")))
                else 0.0
            )
            is_const = op_name == "arith.constant"
            is_alias = op_name in (
                "tpu.bitcast",
                "vector.shape_cast",
                "vector.bitcast",
                "tpu.reinterpret_cast",
                "vector.extract_strided_slice",
            )
            alias_of = None
            if is_alias and rhs_uses:
                root = lookup(rhs_uses[0])
                while root is not None and uid_info[root]["alias_of"] is not None:
                    root = uid_info[root]["alias_of"]
                alias_of = root
                if alias_of is not None:
                    uid_uses[alias_of].append(idx)
            uid_counter += 1
            uid = f"v{uid_counter}"
            scope_stack[-1][raw_def] = uid
            uid_info[uid] = {
                "line": idx,
                "vregs": 0.0 if (is_const or alias_of is not None) else v,
                "alias_of": alias_of,
            }
            if alias_of is None and not is_const and v > 0:
                uid_uses[uid].append(idx)
        else:
            for u in ssa_use_re.findall(line):
                uid = lookup(u)
                if uid is not None:
                    root = uid
                    while uid_info[root]["alias_of"] is not None:
                        root = uid_info[root]["alias_of"]
                    uid_uses[root].append(idx)
        if stripped.endswith("{"):
            scope_stack.append({})
            if "scf.for" in stripped:
                loop_stack.append((idx, len(scope_stack) - 1))

    for uid, info in uid_info.items():
        if info["alias_of"] is not None:
            uid_uses[info["alias_of"]].extend(uid_uses[uid])

    intervals = {}
    for uid, info in uid_info.items():
        if info["vregs"] <= 0:
            continue
        d = info["line"]
        uses = uid_uses[uid]
        lu = max(uses) if uses else d
        for ls, le, _ in loop_ranges:
            if d < ls and any(ls <= u <= le for u in uses):
                lu = max(lu, le)
        intervals[uid] = (d, lu, info["vregs"])

    peak_hw = 0.0
    peak_strict = 0.0
    for idx in range(len(lines)):
        tot_s = sum(v for _, (d, lu, v) in intervals.items() if d <= idx <= lu)
        if tot_s > peak_strict:
            peak_strict = tot_s
        tot_h = sum(
            v
            for _, (d, lu, v) in intervals.items()
            if (d <= idx < lu) or (d == idx)
        )
        if tot_h > peak_hw:
            peak_hw = tot_h

    max_v = 0.0
    gt16 = 0
    for m in vec_re.finditer(full_mlir):
        v = _vec_vregs(m)
        if v > max_v:
            max_v = v
        if v > 16.0:
            gt16 += 1
    bf16_r8 = len(re.findall(r"vector<8x[0-9]+xbf16>", full_mlir))
    bf16_2x1 = len(re.findall(r"vector<2x1x[0-9]+xbf16>", full_mlir))
    return {
        "maxV": max_v,
        "hwLive": peak_hw,
        "strict": peak_strict,
        "gt16": gt16,
        "bf16_r8": bf16_r8,
        "bf16_2x1": bf16_2x1,
    }


def _audit_single_pallas_mlir(fn, avals) -> dict:
    import base64
    import json
    import re
    from jax._src.pallas.mosaic import lowering as _ml
    from jaxlib.mlir import ir

    mesh = AbstractMesh((1,), ("x",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    with use_abstract_mesh(mesh):
        hlo = export.export(jax.jit(fn), platforms=("tpu",))(*avals).mlir_module()
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    _ml.tpu.register_dialect(ctx)
    bcs = [
        b
        for b in re.findall(r'backend_config = "([^"]+)"', hlo)
        if "custom_call_config" in b
    ]
    assert len(bcs) == 1, f"Expected 1 Pallas custom call, got {len(bcs)}"
    cfg = re.sub(r"\\([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), bcs[0])
    body = base64.b64decode(json.loads(cfg)["custom_call_config"]["body"])
    full = str(ir.Module.parse(body, context=ctx))
    return _analyze_mosaic_liveness(full)


@pytest.mark.parametrize("T", [9216, 17408, 25600, 33792])
def test_brief38_lane_c_zero_spill_vreg_liveness_gate(T):
    """Brief #38 Lane C: all Ulysses FP8 Pallas kernels pass strict TPU7x VREG gate."""
    uly, _ = _import_ulysses()
    order = LIVE_TPU7X_144629_ORDER_16
    inv = tuple(order.index(i) for i in range(16))
    ts = T // 16

    r_perm = _audit_single_pallas_mlir(
        lambda x: uly.pallas_chunk_permute_fp8_quant(x, order),
        [jax.ShapeDtypeStruct((T, 512), jnp.bfloat16)],
    )
    r_qkv_pre = _audit_single_pallas_mlir(
        lambda x: uly.pallas_qkv_pre_fp8_quant(x, 16, 512, 128),
        [jax.ShapeDtypeStruct((ts, 10240), jnp.bfloat16)],
    )
    r_qkv_post = _audit_single_pallas_mlir(
        lambda u, p, qs, ks, vs, fl: uly.pallas_qkv_dequant_select_concat_unpermute_fp8(
            u, p, qs, ks, vs, fl, inv, 512, 128, jnp.bfloat16
        ),
        [
            jax.ShapeDtypeStruct((T, 640), jnp.uint8),
            jax.ShapeDtypeStruct((T, 128), jnp.uint8),
            jax.ShapeDtypeStruct((16, ts), jnp.float32),
            jax.ShapeDtypeStruct((16, ts), jnp.float32),
            jax.ShapeDtypeStruct((16, ts), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.bool_),
        ],
    )
    for name, r in (
        ("chunk_permute_fp8_quant", r_perm),
        ("qkv_pre_fp8_quant", r_qkv_pre),
        ("qkv_dequant_unperm_fp8", r_qkv_post),
    ):
        assert r["maxV"] <= 16.0, f"{name} T={T}: maxV={r['maxV']}"
        assert r["gt16"] == 0, f"{name} T={T}: gt16={r['gt16']}"
        assert r["bf16_r8"] == 0, f"{name} T={T}: bf16_r8={r['bf16_r8']}"
        assert r["bf16_2x1"] == 0, f"{name} T={T}: bf16_2x1={r['bf16_2x1']}"
        assert r["hwLive"] <= 48.0, f"{name} T={T}: hwLive={r['hwLive']}"
        assert r["strict"] <= 56.0, f"{name} T={T}: strict={r['strict']}"


def test_brief38_lane_c_detect_races_and_zero_row_parity():
    """Verify detect_races=True and 0-ULP parity (incl. all-zero rows) on V2 kernels."""
    from jax.experimental.pallas import tpu as pltpu

    uly, _ = _import_ulysses()
    ts = 128
    rng = np.random.default_rng(123)
    interp = pltpu.InterpretParams(detect_races=True)

    # qkv_pre_fp8_quant with detect_races=True + all-zero rows
    x_np = rng.normal(0.0, 3.0, (ts, 16 * 640)).astype(np.float32)
    x_np[0, :] = 0.0
    x_np[31, :] = 0.0
    x_np[32, :] = 0.0
    x_np[63, :] = 0.0
    x_qkv = jnp.asarray(x_np, dtype=jnp.bfloat16)
    u_got, s_got = uly.pallas_qkv_pre_fp8_quant(x_qkv, 16, 512, 128, interpret=interp)

    @jax.jit
    def _qkv_ref(x_in):
        fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
        fp8_min = float(jnp.finfo(jnp.float8_e4m3fn).min)
        x_blk = x_in.reshape(ts, 16, 640)
        u_ref_blocks = []
        q_s_list = []
        kv_s_list = []
        for r in range(16):
            qv = x_blk[:, r, :512]
            kvv = x_blk[:, r, 512:]
            q_sc = jnp.max(jnp.abs(qv), axis=1, keepdims=True).astype(jnp.float32) / fp8_max
            q_sc = jnp.where(q_sc == 0.0, jnp.float32(1.0), q_sc)
            kv_sc = jnp.max(jnp.abs(kvv), axis=1, keepdims=True).astype(jnp.float32) / fp8_max
            kv_sc = jnp.where(kv_sc == 0.0, jnp.float32(1.0), kv_sc)
            q_q = jax.lax.bitcast_convert_type(
                jnp.clip(qv.astype(jnp.float32) / q_sc, fp8_min, fp8_max).astype(jnp.float8_e4m3fn),
                jnp.uint8,
            )
            kv_q = jax.lax.bitcast_convert_type(
                jnp.clip(kvv.astype(jnp.float32) / kv_sc, fp8_min, fp8_max).astype(jnp.float8_e4m3fn),
                jnp.uint8,
            )
            u_ref_blocks.append(jnp.concatenate([q_q, kv_q], axis=1))
            q_s_list.append(q_sc[:, 0])
            kv_s_list.append(kv_sc[:, 0])
        u_ref = jnp.concatenate(u_ref_blocks, axis=1)
        s_ref = jnp.concatenate([jnp.stack(q_s_list, axis=0), jnp.stack(kv_s_list, axis=0)], axis=1)
        return u_ref, s_ref

    u_ref, s_ref = _qkv_ref(x_qkv)
    np.testing.assert_array_equal(np.asarray(u_got), np.asarray(u_ref))
    np.testing.assert_array_equal(np.asarray(s_got), np.asarray(s_ref))

