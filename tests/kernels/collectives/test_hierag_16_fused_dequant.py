"""Tests for 0-ULP bit-exact fused FP8->BF16 dequant in 16c hier_ag_stream16."""

import ast
import os
import sys
import types

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=16")

import jax
from jax import lax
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


def _import_ag():
    src_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")
    )
    for pkg, rel in [
        ("vllm_torchtpu", "vllm_torchtpu"),
        ("vllm_torchtpu.kernels", "vllm_torchtpu/kernels"),
        ("vllm_torchtpu.kernels.collectives", "vllm_torchtpu/kernels/collectives"),
        (
            "vllm_torchtpu.kernels.collectives.hierrs_tc",
            "vllm_torchtpu/kernels/collectives/hierrs_tc",
        ),
    ]:
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [os.path.join(src_root, rel)]
            sys.modules[pkg] = m
    from vllm_torchtpu.kernels.collectives.hierrs_tc import kernel_ag_stream_16

    return kernel_ag_stream_16


GRAY_ORDER_16 = (8, 9, 14, 15, 10, 11, 12, 13, 0, 1, 6, 7, 2, 3, 4, 5)
GRAY_M2P_8 = (0, 1, 3, 2, 6, 7, 5, 4)


def test_vmem_and_num_blocks_guards():
    ag = _import_ag()
    assert ag.scratch_bytes_ag_dequant_16(8192, 32) <= (54 << 20)
    assert ag.pick_block_rows_ag_dequant_16(576, 8192) == 32  # T=9216
    assert ag.pick_block_rows_ag_dequant_16(1088, 8192) == 32  # T=17408
    assert ag.pick_block_rows_ag_dequant_16(1600, 8192) == 32  # T=25600
    assert ag.pick_block_rows_ag_dequant_16(2112, 8192) == 32  # T=33792
    # 1-byte (uint8/FP8) HBM alignment invariant (_U8_ROW_ALIGN = 32):
    assert ag.pick_block_rows_ag_dequant_16(64, 8192) == 32  # T=1024
    assert ag.supports_ag_dequant_16(64, 8192, block_rows=16) is False
    assert ag.supports_ag_dequant_16(16, 8192) is False
    assert ag.pick_block_rows_ag_dequant_16(16, 8192) is None
    assert ag.pick_block_rows_ag_16(64, 8192, 1) == 32
    assert ag.supports_ag_stream_16(64, 8192, 1, block_rows=16) is False
    assert ag.supports_ag_stream_16(16, 8192, 1) is False
    # num_blocks > 128 must be rejected
    assert not ag.supports_ag_dequant_16(129 * 32, 8192, block_rows=32)


@pytest.mark.parametrize(
    "num_blocks,order,m2p",
    [
        (1, None, None),
        (2, None, None),
        (3, None, None),
        (5, None, None),
        (5, GRAY_ORDER_16, GRAY_M2P_8),
    ],
)
def test_16c_interpret_detect_races_0ulp_bit_exact(num_blocks, order, m2p):
    ag = _import_ag()
    n = 16
    br = 32
    chunk_rows = num_blocks * br
    hidden = 512

    rng = np.random.default_rng(100 + num_blocks)
    x_raw = (
        rng.normal(0.0, 1.0, (n, chunk_rows, hidden))
        * (10.0 ** rng.uniform(-3.0, 2.5, (n, chunk_rows, 1)))
    ).astype(np.float32)
    amax = np.max(np.abs(x_raw), axis=-1, keepdims=True)
    scales_np = np.maximum(amax / 448.0, 1e-12).astype(np.float32)
    x_fp8 = jnp.clip(
        jnp.asarray(x_raw) / jnp.asarray(scales_np), -448.0, 448.0
    ).astype(jnp.float8_e4m3fn)
    x_u8_shards = lax.bitcast_convert_type(x_fp8, jnp.uint8)
    s_shards = jnp.asarray(scales_np, dtype=jnp.float32)  # [16, chunk_rows, 1]

    mesh = Mesh(np.array(jax.devices()[:n]), ("ep",))
    spec = P("ep", None)
    x_u8_j = jax.device_put(
        x_u8_shards.reshape(n * chunk_rows, hidden), NamedSharding(mesh, spec)
    )
    s_j = jax.device_put(s_shards.reshape(n * chunk_rows, 1), NamedSharding(mesh, spec))

    @jax.jit
    def _run(xu, sf):
        return jax.shard_map(
            lambda lx, ls: tuple(
                o[None]
                for o in ag.all_gather_stream_16_dequant_local(
                    lx,
                    ls,
                    axis_name="ep",
                    block_rows=br,
                    order=order,
                    mesh_to_phys_chip=m2p,
                    interpret=True,
                )
            ),
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=(P("ep"), P("ep")),
            check_vma=False,
        )(xu, sf)

    out_u8, out_bf16 = _run(x_u8_j, s_j)

    raw_order = tuple(range(n)) if order is None else order
    inv = [0] * n
    for src_m, dst_b in enumerate(raw_order):
        inv[dst_b] = src_m
    inv_np = np.array(inv)
    ref_u8 = np.asarray(x_u8_shards)[inv_np].reshape(n * chunk_rows, hidden)
    ref_bf16_shards = np.asarray(
        (x_fp8.astype(jnp.float32) * jnp.asarray(scales_np)).astype(jnp.bfloat16)
    )
    ref_bf16_u16 = (
        ref_bf16_shards[inv_np].reshape(n * chunk_rows, hidden).view(np.uint16)
    )

    got_u8 = np.asarray(out_u8)
    got_bf16_u16 = np.asarray(out_bf16).view(np.uint16)
    for rank in range(n):
        np.testing.assert_array_equal(got_u8[rank], ref_u8)
        np.testing.assert_array_equal(got_bf16_u16[rank], ref_bf16_u16)


@pytest.mark.parametrize("total_tokens", [512, 1024, 9216, 17408, 25600, 33792])
def test_tpu7x_mosaic_mlir_export(total_tokens):
    ag = _import_ag()
    n = 16
    hidden = 8192
    abs_mesh = AbstractMesh(
        (n,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    spec = P("ep", None)

    with use_abstract_mesh(abs_mesh):

        def _fn(x_u8, x_s):
            return jax.shard_map(
                lambda lx, ls: ag.all_gather_stream_16_dequant_local(
                    lx,
                    ls,
                    axis_name="ep",
                    order=GRAY_ORDER_16,
                    mesh_to_phys_chip=GRAY_M2P_8,
                    interpret=False,
                ),
                mesh=abs_mesh,
                in_specs=(spec, spec),
                out_specs=(spec, spec),
                check_vma=False,
            )(x_u8, x_s)

        x_aval = jax.ShapeDtypeStruct(
            (total_tokens, hidden), jnp.uint8, sharding=NamedSharding(abs_mesh, spec)
        )
        s_aval = jax.ShapeDtypeStruct(
            (total_tokens, 1), jnp.float32, sharding=NamedSharding(abs_mesh, spec)
        )
        exported = jax.export.export(jax.jit(_fn), platforms=("tpu",))(x_aval, s_aval)
        mlir = exported.mlir_module()
        assert "hier_ag_stream16_u8_dequant_r" in mlir
        assert exported.out_avals[0].dtype == jnp.uint8
        assert exported.out_avals[1].dtype == jnp.bfloat16


def test_env_default_off_and_meta_sp_preserves_scale():
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    layers_src = open(os.path.join(repo, "src/vllm_torchtpu/models/ergo/layers.py")).read()
    model_src = open(os.path.join(repo, "src/vllm_torchtpu/models/ergo/model.py")).read()
    ast.parse(layers_src)
    ast.parse(model_src)
    assert 'ERGO_SP_HIERAG_FUSED_DEQUANT", "0"' in layers_src
    assert 'ERGO_SP_HIERAG_FUSED_DEQUANT", False' in model_src
    assert "pallas::ergo_sp_hierag_tc_16_u8_dequant" in layers_src
    # x_scale_shard must stay in meta_sp for _shared_expert_prequant.
    assert "[x_scale_shard.float(), weights_sp.float(), ids_sp.float()]" in model_src
