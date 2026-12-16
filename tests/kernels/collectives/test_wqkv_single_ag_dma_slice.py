"""Unit, TPU7x HLO, and 16-core detect_races 0-BIT DIFF tests for ERGO_WQKV_FSDP_SINGLE_AG_DMA_SLICE=1."""

from __future__ import annotations

import re

import jax
from jax import export
from jax._src.mesh import AbstractDevice
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import AbstractMesh, Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives import shared_fsdp_mlp as sfsdp
from vllm_torchtpu.kernels.collectives import ulysses_fsdp_attn as ufa


def test_default_off_flag(monkeypatch):
    monkeypatch.delenv("ERGO_WQKV_FSDP_SINGLE_AG_DMA_SLICE", raising=False)
    assert not ufa.wqkv_fsdp_single_ag_dma_slice_enabled()
    monkeypatch.setenv("ERGO_WQKV_FSDP_SINGLE_AG_DMA_SLICE", "0")
    assert not ufa.wqkv_fsdp_single_ag_dma_slice_enabled()
    monkeypatch.setenv("ERGO_WQKV_FSDP_SINGLE_AG_DMA_SLICE", "1")
    assert ufa.wqkv_fsdp_single_ag_dma_slice_enabled()


def test_tpu7x_hlo_single_ag_zero_big_slice(monkeypatch):
    tpu16 = AbstractMesh((16,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    gate_s = jax.ShapeDtypeStruct((16,), jnp.int32, sharding=NamedSharding(tpu16, P("ep")))
    w_s = jax.ShapeDtypeStruct((8192, 16 * 768), jnp.float8_e4m3fn, sharding=NamedSharding(tpu16, P(None, "ep")))
    s_s = jax.ShapeDtypeStruct((16 * 768,), jnp.float32, sharding=NamedSharding(tpu16, P("ep")))
    oik_s = jax.ShapeDtypeStruct((16,), jnp.int32, sharding=NamedSharding(tpu16, P("ep")))
    x_s = jax.ShapeDtypeStruct((1600, 8192), jnp.bfloat16, sharding=NamedSharding(tpu16, P()))

    monkeypatch.setenv("ERGO_WQKV_FSDP_SINGLE_AG_DMA_SLICE", "1")
    monkeypatch.setenv("ERGO_FSDP_ROW_PACK_LARGE_TILE", "1")

    ag_fn = ufa.make_ulysses_wqkv_fsdp_ag("ep", q_per_rank=512, kv_per_rank=128, use_s32=True)

    def _fn(g, w, s, oik, x):
        def _loc(g_, w_, s_, oik_, x_):
            wf, sf = ag_fn(g_, w_, s_, oik_)
            assert wf.shape == (2056, 10240), f"Expected unsliced (2056, 10240), got {wf.shape}"
            return ufa.ulysses_wqkv_compute_bf16(x_, wf, sf, quantize_activation=False)

        return jax.shard_map(
            _loc,
            mesh=tpu16,
            in_specs=(P("ep"), P(None, "ep"), P("ep"), P("ep"), P()),
            out_specs=P(),
            check_vma=False,
        )(g, w, s, oik, x)

    with jax.sharding.use_abstract_mesh(tpu16):
        hlo = export.export(jax.jit(_fn), platforms=("tpu",))(gate_s, w_s, s_s, oik_s, x_s).mlir_module()

    ags = re.findall(r"stablehlo\.all_gather", hlo)
    assert len(ags) == 1, f"Expected strictly 1 SC-offloaded all_gather, got {len(ags)}"
    # Verify NO 80 MiB [0:2048, 0:10240] XLA slice copy exists!
    assert "[0:2048, 0:10240]" not in hlo, "Found forbidden 80 MiB XLA slice copy in HLO!"
    assert "ergo_row_i32_to_u8_dma_" in hlo, "Expected pure-DMA prefix unpack kernel!"


def test_tpu7x_hlo_prequant_single_ag_zero_big_slice(monkeypatch):
    tpu16 = AbstractMesh((16,), ("ep",), abstract_device=AbstractDevice("TPU7x", 2, "tpu"))
    gate_s = jax.ShapeDtypeStruct((16,), jnp.int32, sharding=NamedSharding(tpu16, P("ep")))
    w_s = jax.ShapeDtypeStruct((8192, 16 * 768), jnp.float8_e4m3fn, sharding=NamedSharding(tpu16, P(None, "ep")))
    s_s = jax.ShapeDtypeStruct((16 * 768,), jnp.float32, sharding=NamedSharding(tpu16, P("ep")))
    oik_s = jax.ShapeDtypeStruct((16,), jnp.int32, sharding=NamedSharding(tpu16, P("ep")))
    xq_s = jax.ShapeDtypeStruct((1600, 8192), jnp.uint8, sharding=NamedSharding(tpu16, P()))
    xs_s = jax.ShapeDtypeStruct((1600, 1), jnp.float32, sharding=NamedSharding(tpu16, P()))

    monkeypatch.setenv("ERGO_WQKV_FSDP_SINGLE_AG_DMA_SLICE", "1")

    ag_fn = ufa.make_ulysses_wqkv_fsdp_ag("ep", q_per_rank=512, kv_per_rank=128, use_s32=True)

    def _fn(g, w, s, oik, xq, xs):
        def _loc(g_, w_, s_, oik_, xq_, xs_):
            wf, sf = ag_fn(g_, w_, s_, oik_)
            return ufa.ulysses_wqkv_compute_prequant(xq_, xs_, wf, sf)

        return jax.shard_map(
            _loc,
            mesh=tpu16,
            in_specs=(P("ep"), P(None, "ep"), P("ep"), P("ep"), P(), P()),
            out_specs=P(),
            check_vma=False,
        )(g, w, s, oik, xq, xs)

    with jax.sharding.use_abstract_mesh(tpu16):
        hlo = export.export(jax.jit(_fn), platforms=("tpu",))(
            gate_s, w_s, s_s, oik_s, xq_s, xs_s
        ).mlir_module()
    assert len(re.findall(r"stablehlo\.all_gather", hlo)) == 1
    assert "[0:2048, 0:10240]" not in hlo
    assert "ergo_row_i32_to_u8_dma_" in hlo


@pytest.mark.parametrize("mode", ["bf16_w8a16", "bf16_fp8", "prequant"])
def test_16core_single_ag_dma_slice_zero_bit_diff(monkeypatch, mode: str):
    devs = jax.devices()
    if len(devs) < 16:
        pytest.skip("Requires 16 host CPU devices")
    mesh = Mesh(np.array(devs[:16]), ("ep",))
    interp = True

    # Small multiples satisfying row_align=8 (H//4 % 8 == 0 -> H=256), col_align=128 (q+kv=128 -> q=64, kv=64)
    H, q_w, kv_w, M = 256, 64, 64, 32
    cols_local = q_w + 2 * kv_w
    rng = np.random.default_rng(4141 + hash(mode) % 1000)
    w_f8 = jnp.asarray(rng.standard_normal((H, 16 * cols_local)).astype(np.float32) * 0.5, jnp.float8_e4m3fn)
    s_f32 = jnp.asarray(rng.uniform(0.01, 0.09, (16 * cols_local,)).astype(np.float32))
    gate = jax.device_put(jnp.zeros((16,), jnp.int32), NamedSharding(mesh, P("ep")))
    oik = jax.device_put(jnp.asarray([r % 2 for r in range(16)], jnp.int32), NamedSharding(mesh, P("ep")))
    w_sh = jax.device_put(w_f8, NamedSharding(mesh, P(None, "ep")))
    s_sh = jax.device_put(s_f32, NamedSharding(mesh, P("ep")))
    x_bf16 = jax.device_put(jnp.asarray(rng.standard_normal((M, H)).astype(np.float32) * 0.4, jnp.bfloat16), NamedSharding(mesh, P()))
    x_q = jax.device_put(
        jax.lax.bitcast_convert_type(
            jnp.asarray(rng.standard_normal((M, H)).astype(np.float32) * 0.4, jnp.float8_e4m3fn),
            jnp.uint8,
        ),
        NamedSharding(mesh, P()),
    )
    x_s = jax.device_put(jnp.asarray(rng.uniform(0.02, 0.08, (M, 1)).astype(np.float32)), NamedSharding(mesh, P()))

    def _run(single_dma: str):
        monkeypatch.setenv("ERGO_WQKV_FSDP_SINGLE_AG_DMA_SLICE", single_dma)
        ag_fn = ufa.make_ulysses_wqkv_fsdp_ag("ep", q_per_rank=q_w, kv_per_rank=kv_w, use_s32=True, interpret=interp)

        def _loc(g_, w_, s_, oik_, x_, xq_, xs_):
            wf, sf = ag_fn(g_, w_, s_, oik_)
            if mode == "prequant":
                return ufa.ulysses_wqkv_compute_prequant(xq_, xs_, wf, sf, interpret=interp)
            return ufa.ulysses_wqkv_compute_bf16(
                x_, wf, sf, quantize_activation=(mode == "bf16_fp8"), interpret=interp
            )

        return jax.shard_map(
            _loc,
            mesh=mesh,
            in_specs=(P("ep"), P(None, "ep"), P("ep"), P("ep"), P(), P(), P()),
            out_specs=P(),
            check_vma=False,
        )(gate, w_sh, s_sh, oik, x_bf16, x_q, x_s)

    ref = np.asarray(_run("0"))
    got = np.asarray(_run("1"))
    assert not np.isnan(got.astype(np.float32)).any()
    bdiff = int(np.sum(ref.view(np.uint16) != got.view(np.uint16)))
    assert bdiff == 0, f"Expected 0-BIT DIFF on mode={mode}, got bdiff={bdiff}"


def test_pallas_rowpacked_i32_to_u8_rows_i32_prefix_slice():
    interp = True
    rng = np.random.default_rng(77)
    raw = rng.integers(0, 256, size=(288, 256), dtype=np.uint8)  # 72 packed rows (64 data + 8 scale)
    packed = sfsdp.pallas_u8_to_rowpacked_i32(jnp.asarray(raw), interpret=interp)
    out = np.asarray(sfsdp.pallas_rowpacked_i32_to_u8(packed, rows_i32=64, interpret=interp))
    assert out.shape == (256, 256)
    assert np.array_equal(out, raw[:256, :])
