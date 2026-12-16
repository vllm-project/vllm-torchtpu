"""Tests for opt-in per-row FP8 wire on Ulysses head->token all-to-all."""

import os
import sys
import types

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=16")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    Mesh,
    NamedSharding,
    PartitionSpec as P,
    use_abstract_mesh,
)


def _import_ulysses():
    """Import ulysses_a2a without triggering torch_tpu package __init__."""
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

    return ulysses_a2a


GRAY_ORDER_16 = (0, 1, 2, 3, 6, 7, 4, 5, 12, 13, 14, 15, 10, 11, 8, 9)


@pytest.mark.parametrize("order", [tuple(range(16)), GRAY_ORDER_16])
def test_ulysses_fp8_wire_16c_accuracy_and_layout(order):
    uly = _import_ulysses()
    n = 16
    ts = 16
    rows = n * ts
    width = 512

    rng = np.random.default_rng(42)
    # Mix orders of magnitude across rows (1e-3..1e3) plus an exact zero row
    # and an exact power-of-2 row per rank.
    scales = 10.0 ** rng.uniform(-3.0, 3.0, size=(n, rows, 1))
    raw = rng.standard_normal((n, rows, width)) * scales
    raw[:, 0, :] = 0.0
    raw[:, 1, :] = 2.0
    x_global = jnp.asarray(raw.reshape(n * rows, width), dtype=jnp.bfloat16)

    devices = np.array(jax.devices()[:n])
    mesh = Mesh(devices, ("ep",))
    spec = P("ep", None)
    x_sharded = jax.device_put(x_global, NamedSharding(mesh, spec))

    ref_fn = jax.shard_map(
        uly.make_ulysses_heads_to_tokens(order, "ep", fp8_wire=False),
        mesh=mesh,
        in_specs=spec,
        out_specs=spec,
        check_vma=False,
    )
    fp8_fn = jax.shard_map(
        uly.make_ulysses_heads_to_tokens(order, "ep", fp8_wire=True),
        mesh=mesh,
        in_specs=spec,
        out_specs=spec,
        check_vma=False,
    )

    y_ref = np.asarray(ref_fn(x_sharded), dtype=np.float32)
    y_fp8 = np.asarray(fp8_fn(x_sharded), dtype=np.float32)
    assert y_fp8.shape == (n * ts, n * width)
    assert y_fp8.shape == y_ref.shape

    # Check zero-row and power-of-2-row exactness on token chunk 0 (owned by mesh pos inv[0]).
    inv = uly.invert_order(order)
    chunk0_start = inv[0] * ts
    np.testing.assert_array_equal(y_fp8[chunk0_start], 0.0)
    np.testing.assert_array_equal(y_fp8[chunk0_start + 1], 2.0)

    # Check per-row cosine similarity and relative L2 across all non-zero rows.
    min_cos = 1.0
    max_rel = 0.0
    for r in range(y_ref.shape[0]):
        ref_n = float(np.linalg.norm(y_ref[r]))
        if ref_n == 0.0:
            continue
        fp8_n = float(np.linalg.norm(y_fp8[r]))
        cos = float(np.dot(y_ref[r], y_fp8[r]) / (ref_n * fp8_n))
        rel = float(np.linalg.norm(y_fp8[r] - y_ref[r]) / ref_n)
        min_cos = min(min_cos, cos)
        max_rel = max(max_rel, rel)
    assert min_cos > 0.9990, f"min_cos={min_cos}"
    assert max_rel < 0.04, f"max_rel={max_rel}"


@pytest.mark.parametrize("total_tokens", [9216, 17408, 25600, 33792])
def test_ulysses_fp8_wire_tpu7x_mlir_export(total_tokens):
    uly = _import_ulysses()
    n = 16
    width = 512
    abs_mesh = AbstractMesh(
        (n,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    spec = P("ep", None)

    with use_abstract_mesh(abs_mesh):
        local_fn = uly.make_ulysses_heads_to_tokens(GRAY_ORDER_16, "ep", fp8_wire=True)

        def _fn(x):
            return jax.shard_map(
                local_fn, mesh=abs_mesh, in_specs=spec, out_specs=spec, check_vma=False
            )(x)

        aval = jax.ShapeDtypeStruct(
            (n * total_tokens, width),
            jnp.bfloat16,
            sharding=NamedSharding(abs_mesh, spec),
        )
        exported = jax.export.export(jax.jit(_fn))(aval)
        mlir = exported.mlir_module()
        assert "all_to_all" in mlir
        assert "ui8" in mlir or "i8" in mlir
        # Verify dense [16, ts] f32 scale all_to_all (no 128x-padded [T, 1] f32).
        ts = total_tokens // n
        assert f"tensor<{n}x{ts}xf32>" in mlir
        assert f"tensor<{total_tokens}x1xf32>) {{concat_dimension = 1" not in mlir
        # Output shape per rank: [total_tokens // n, n * width] -> global [total_tokens, 8192]
        assert exported.out_avals[0].shape == (total_tokens, n * width)
        assert exported.out_avals[0].dtype == jnp.bfloat16


def test_ulysses_fp8_env_default_off(monkeypatch):
    import ast

    layers_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "..",
            "src",
            "vllm_torchtpu",
            "models",
            "ergo",
            "layers.py",
        )
    )
    src = open(layers_path).read()
    tree = ast.parse(src)
    fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "sp_ulysses_wo_fp8_enabled" in fn_names
    assert 'ERGO_PREFILL_ULYSSES_WO_FP8", "0"' in src
    assert "pallas::ergo_sp_ulysses_a2a_{num_devices}c_fp8" in src
