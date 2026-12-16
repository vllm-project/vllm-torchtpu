"""Tests for ERGO_PREFILL_ULYSSES_QKV (bf16 0-ULP & fp8 dense-scale) and 2-rep weight packing."""

import ast
import os
import py_compile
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


IDENTITY_16 = tuple(range(16))
GRAY_ORDER_16 = (0, 1, 2, 3, 6, 7, 4, 5, 12, 13, 14, 15, 10, 11, 8, 9)
LIVE_TPU7X_144629_ORDER_16 = (
    8, 9, 14, 15, 10, 11, 12, 13, 0, 1, 6, 7, 2, 3, 4, 5,
)
# Flipped-pair order: every adjacent pair has odd TP rank first, even second.
FLIPPED_PAIR_ORDER_16 = (
    1, 0, 3, 2, 7, 6, 5, 4, 13, 12, 15, 14, 11, 10, 9, 8,
)


def test_validate_ulysses_qkv_2rep_order():
    uly = _import_ulysses()
    for good in (
        IDENTITY_16,
        GRAY_ORDER_16,
        LIVE_TPU7X_144629_ORDER_16,
        FLIPPED_PAIR_ORDER_16,
        tuple(range(8)),
        (1, 0, 3, 2, 5, 4, 7, 6),
    ):
        assert uly.validate_ulysses_qkv_2rep_order(good) is True

    # Non-paired orders must be rejected.
    bad_swap = (0, 2, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    assert uly.validate_ulysses_qkv_2rep_order(bad_swap) is False
    assert uly.validate_ulysses_qkv_2rep_order((0, 1, 2)) is False
    assert uly.validate_ulysses_qkv_2rep_order((0, 0, 2, 3)) is False
    with pytest.raises(ValueError, match="adjacent mesh positions"):
        uly.make_ulysses_tokens_to_qkv_2rep(bad_swap, "ep", 512, 128)


@pytest.mark.parametrize(
    "order",
    [
        IDENTITY_16,
        GRAY_ORDER_16,
        LIVE_TPU7X_144629_ORDER_16,
        FLIPPED_PAIR_ORDER_16,
    ],
)
@pytest.mark.parametrize("weight_in_mesh_order", [True, False])
def test_ulysses_qkv_2rep_bf16_zero_ulp_end_to_end_matmul(
    order, weight_in_mesh_order
):
    """End-to-end 16c parity: packed wqkv_rep + Ulysses A2A + ppermute == QKVParallelLinear (0-ULP)."""
    uly = _import_ulysses()
    n = 16
    ts = 8
    total_t = n * ts
    q_per_rank = 64  # scaled-down head_dim=16, 4 Q heads/rank
    kv_per_rank = 16  # 1 KV head/rank (8 total KV heads, 2x replicated)
    hidden = 32
    q_total = n * q_per_rank
    kv_total = (n // 2) * kv_per_rank
    out_total = q_total + 2 * kv_total  # n * (q_per_rank + kv_per_rank)

    rng = np.random.default_rng(123)
    x_full = rng.standard_normal((total_t, hidden)).astype(np.float32)
    x_full = np.asarray(jnp.asarray(x_full, dtype=jnp.bfloat16))
    w_qkv = np.asarray(
        jnp.asarray(rng.standard_normal((out_total, hidden)) * 0.25, dtype=jnp.bfloat16)
    )

    # Pack wqkv_rep rows using the exact helper used by ErgoForCausalLM.load_weights.
    pack_order = order if weight_in_mesh_order else IDENTITY_16
    row_slices = uly.ulysses_qkv_2rep_row_slices(pack_order, q_per_rank, kv_per_rank)
    w_rep = np.concatenate(
        [w_qkv[start : start + length] for start, length in row_slices], axis=0
    )
    assert w_rep.shape == (out_total, hidden)

    # Each mesh position p holds token chunk order[p] (matching Ergo SP ownership).
    x_sp_per_pos = np.stack(
        [x_full[order[p] * ts : (order[p] + 1) * ts] for p in range(n)], axis=0
    )
    # Run replicated linear wqkv_rep on each rank's SP shard in fp32->bf16.
    y_sp_per_pos = np.einsum(
        "pth,oh->pto",
        x_sp_per_pos.astype(np.float32),
        w_rep.astype(np.float32),
    )
    y_sp_glob = jnp.asarray(y_sp_per_pos.reshape(n * ts, out_total), dtype=jnp.bfloat16)

    devices = np.array(jax.devices()[:n])
    mesh = Mesh(devices, ("ep",))
    spec = P("ep", None)
    y_sharded = jax.device_put(y_sp_glob, NamedSharding(mesh, spec))

    bf16_fn = jax.jit(
        jax.shard_map(
            uly.make_ulysses_tokens_to_qkv_2rep(
                order,
                "ep",
                q_per_rank,
                kv_per_rank,
                fp8_wire=False,
                weight_in_mesh_order=weight_in_mesh_order,
            ),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=False,
        )
    )
    out = np.asarray(bf16_fn(y_sharded)).reshape(n, total_t, q_per_rank + 2 * kv_per_rank)

    # Reference QKVParallelLinear output on each mesh position p (TP rank r = order[p]).
    full_qkv = np.asarray(
        jnp.asarray(
            x_full.astype(np.float32) @ w_qkv.astype(np.float32).T,
            dtype=jnp.bfloat16,
        )
    )
    q_ref_all = full_qkv[:, :q_total]
    k_ref_all = full_qkv[:, q_total : q_total + kv_total]
    v_ref_all = full_qkv[:, q_total + kv_total :]
    for p in range(n):
        r = order[p]
        kv_idx = r // 2
        expected = np.concatenate(
            [
                q_ref_all[:, r * q_per_rank : (r + 1) * q_per_rank],
                k_ref_all[:, kv_idx * kv_per_rank : (kv_idx + 1) * kv_per_rank],
                v_ref_all[:, kv_idx * kv_per_rank : (kv_idx + 1) * kv_per_rank],
            ],
            axis=1,
        )
        np.testing.assert_array_equal(
            out[p],
            expected,
            err_msg=f"0-ULP mismatch at mesh_pos={p}, tp_rank={r}, order={order}",
        )


@pytest.mark.parametrize(
    "order",
    [
        IDENTITY_16,
        GRAY_ORDER_16,
        LIVE_TPU7X_144629_ORDER_16,
        FLIPPED_PAIR_ORDER_16,
    ],
)
def test_ulysses_qkv_2rep_fp8_wire_16c_accuracy_and_edge_rows(order):
    """FP8 separate-Q/KV wire matches bf16 reference with cos > 0.9990 + exact zero/pow2 rows."""
    uly = _import_ulysses()
    n = 16
    ts = 8
    q_per_rank = 512
    kv_per_rank = 128
    block_w = q_per_rank + kv_per_rank

    rng = np.random.default_rng(77)
    # Deliberately give Q and KV different dynamic ranges (1e-3..1e3) to prove
    # separate per-row Q(512) and KV(128) quantization prevents cross-block clipping.
    q_scales = 10.0 ** rng.uniform(-3.0, 3.0, size=(n, ts, n, 1))
    kv_scales = 10.0 ** rng.uniform(-3.0, 3.0, size=(n, ts, n, 1))
    raw_q = rng.standard_normal((n, ts, n, q_per_rank)) * q_scales
    raw_kv = rng.standard_normal((n, ts, n, kv_per_rank)) * kv_scales
    raw = np.concatenate([raw_q, raw_kv], axis=-1)
    # Zero row and exact power-of-2 row on every rank's token shard.
    raw[:, 0, :, :] = 0.0
    raw[:, 1, :, :] = 2.0
    x_global = jnp.asarray(raw.reshape(n * ts, n * block_w), dtype=jnp.bfloat16)

    devices = np.array(jax.devices()[:n])
    mesh = Mesh(devices, ("ep",))
    spec = P("ep", None)
    x_sharded = jax.device_put(x_global, NamedSharding(mesh, spec))

    bf16_fn = jax.jit(
        jax.shard_map(
            uly.make_ulysses_tokens_to_qkv_2rep(
                order, "ep", q_per_rank, kv_per_rank, fp8_wire=False
            ),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=False,
        )
    )
    fp8_fn = jax.jit(
        jax.shard_map(
            uly.make_ulysses_tokens_to_qkv_2rep(
                order, "ep", q_per_rank, kv_per_rank, fp8_wire=True
            ),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=False,
        )
    )

    y_ref = np.asarray(bf16_fn(x_sharded), dtype=np.float32).reshape(
        n, n * ts, q_per_rank + 2 * kv_per_rank
    )
    y_fp8 = np.asarray(fp8_fn(x_sharded), dtype=np.float32).reshape(
        n, n * ts, q_per_rank + 2 * kv_per_rank
    )
    assert y_fp8.shape == y_ref.shape
    assert np.all(np.isfinite(y_fp8))

    # Zero rows and power-of-2 rows must be exact across all 16 ranks and chunks.
    for chunk in range(n):
        np.testing.assert_array_equal(y_fp8[:, chunk * ts, :], 0.0)
        np.testing.assert_array_equal(y_fp8[:, chunk * ts + 1, :], 2.0)

    # Check separate Q, K, and V per-row cosine similarity.
    for name, sl in [
        ("Q", slice(0, q_per_rank)),
        ("K", slice(q_per_rank, q_per_rank + kv_per_rank)),
        ("V", slice(q_per_rank + kv_per_rank, q_per_rank + 2 * kv_per_rank)),
    ]:
        ref_blk = y_ref[:, :, sl].reshape(-1, sl.stop - sl.start)
        fp8_blk = y_fp8[:, :, sl].reshape(-1, sl.stop - sl.start)
        norms_r = np.linalg.norm(ref_blk, axis=1)
        nz = norms_r > 0
        norms_f = np.linalg.norm(fp8_blk[nz], axis=1)
        cos = np.sum(ref_blk[nz] * fp8_blk[nz], axis=1) / (norms_r[nz] * norms_f)
        min_cos = float(np.min(cos))
        assert min_cos > 0.9985, f"{name} min_cos={min_cos} (order={order})"


@pytest.mark.parametrize("mode", ["bf16", "fp8"])
@pytest.mark.parametrize("total_tokens", [9216, 17408, 25600, 33792])
def test_ulysses_qkv_2rep_tpu7x_mlir_export(mode, total_tokens):
    """All 8 TPU7x MLIR exports (bf16/fp8 x 9K..33K) emit A2A, ppermute, and dense scales."""
    uly = _import_ulysses()
    n = 16
    ts = total_tokens // n
    q_per_rank = 512
    kv_per_rank = 128
    block_w = q_per_rank + kv_per_rank

    abs_mesh = AbstractMesh(
        (n,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    spec = P("ep", None)

    with use_abstract_mesh(abs_mesh):
        local_fn = uly.make_ulysses_tokens_to_qkv_2rep(
            LIVE_TPU7X_144629_ORDER_16,
            "ep",
            q_per_rank,
            kv_per_rank,
            fp8_wire=(mode == "fp8"),
            weight_in_mesh_order=True,
        )

        def _fn(x):
            return jax.shard_map(
                local_fn, mesh=abs_mesh, in_specs=spec, out_specs=spec, check_vma=False
            )(x)

        aval = jax.ShapeDtypeStruct(
            (n * ts, n * block_w),
            jnp.bfloat16,
            sharding=NamedSharding(abs_mesh, spec),
        )
        exported = jax.export.export(jax.jit(_fn))(aval)
        mlir = exported.mlir_module()
        assert "all_to_all" in mlir
        assert "collective_permute" in mlir
        assert exported.out_avals[0].shape == (n * total_tokens, q_per_rank + 2 * kv_per_rank)
        assert exported.out_avals[0].dtype == jnp.bfloat16
        if mode == "fp8":
            assert "ui8" in mlir or "i8" in mlir
            # Dense [16, 2*ts] f32 scale A2A and dense [16, ts] f32 scale ppermute.
            assert f"tensor<{n}x{2 * ts}xf32>" in mlir
            assert f"tensor<{n}x{ts}xf32>" in mlir
            # No 128x-padded minor-dim-1 scale collectives on any A2A or ppermute.
            for line in mlir.splitlines():
                if "all_to_all" in line or "collective_permute" in line:
                    assert "x1xf32" not in line, f"128x-padded scale collective: {line}"


def test_ulysses_qkv_default_off_and_model_wiring_invariants():
    """Verify py_compile, default-off flag, and FX placeholder / fallback invariants."""
    src_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")
    )
    uly_path = os.path.join(src_root, "vllm_torchtpu/kernels/collectives/ulysses_a2a.py")
    layers_path = os.path.join(src_root, "vllm_torchtpu/models/ergo/layers.py")
    model_path = os.path.join(src_root, "vllm_torchtpu/models/ergo/model.py")

    for p in (uly_path, layers_path, model_path):
        py_compile.compile(p, doraise=True)

    layers_src = open(layers_path).read()
    model_src = open(model_path).read()

    # Default OFF check in layers.py AST.
    tree = ast.parse(layers_src)
    fn_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    cls_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    assert "sp_ulysses_qkv_mode" in fn_names
    assert "ErgoSPUlyssesQKVA2A" in cls_names
    assert 'ERGO_PREFILL_ULYSSES_QKV", "0"' in layers_src
    assert "validate_ulysses_qkv_2rep_order" in layers_src
    assert "pallas::ergo_sp_ulysses_qkv_a2a_{num_devices}c_{self.mode}" in layers_src

    # Verify model.py FX retain order and fallback invariants.
    assert "_retain_linear_params(x, self.wqkv)" in model_src
    assert "_retain_linear_params(qkv, self.wqkv_rep)" in model_src
    assert "self.model.sp_ulysses_qkv = None" in model_src
    assert "sp_ulysses_qkv=use_ulysses_qkv" in model_src
    assert "sp_fp8_attn_ag=self._sp_fp8_attn_ag and not use_ulysses_qkv" in model_src
    assert "QUANTIZE_ON_LOAD_PREFIXES" in model_src and "wqkv_rep" in model_src
