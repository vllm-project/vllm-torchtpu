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
"""16-core race-free + TPU7x Mosaic MLIR tests for ERGO_ULYSSES_CUBE3D_A2A_16."""

from __future__ import annotations

import base64
import json
import math
import os
import re

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=16")

import jax
from jax import export
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir
from jax.experimental.mosaic.dialects import tpu as tpu_dialect
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    AxisType,
    Mesh,
    NamedSharding,
    PartitionSpec as P,
    use_abstract_mesh,
)
import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives.ulysses_a2a import (
    make_ulysses_heads_to_tokens,
    make_ulysses_tokens_to_qkv_2rep,
)
from vllm_torchtpu.kernels.collectives.ulysses_cube3d_16 import (
    pick_ulysses_cube3d_block_rows,
    supports_ulysses_cube3d_qkv_16,
    supports_ulysses_cube3d_wo_16,
    ulysses_cube3d_fp8_wire_enabled,
    ulysses_cube3d_fp8_wire_mode,
    ulysses_cube3d_heads_to_tokens_16,
    ulysses_cube3d_tokens_to_qkv_2rep_16,
)

LIVE_P9A_M2P = (4, 6, 7, 5, 0, 2, 3, 1)
REVERSED_M2P = tuple(reversed(range(8)))
IDENTITY_ORDER = tuple(range(16))
LIVE_ORDER = (8, 9, 12, 13, 14, 15, 10, 11, 0, 1, 4, 5, 6, 7, 2, 3)
# Mixes flipped (odd, even) and normal (even, odd) Gray-code pairs on same mesh.
FLIPPED_GRAY_ORDER = (9, 8, 12, 13, 15, 14, 10, 11, 1, 0, 4, 5, 7, 6, 2, 3)


@pytest.fixture(scope="module")
def cpu_mesh_16():
    devs = jax.devices("cpu")
    if len(devs) < 16:
        pytest.skip(
            f"Need 16 host CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=16), got {len(devs)}"
        )
    return Mesh(np.array(devs[:16]), ("ep",))


@pytest.fixture(scope="module")
def tpu_mesh_16():
    return AbstractMesh(
        (16,),
        ("ep",),
        axis_types=(AxisType.Explicit,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )


def test_block_rows_and_eligibility():
    # Live Ergo prefill buckets (T = 16 * ts):
    assert pick_ulysses_cube3d_block_rows(64, 512, is_qkv=False) == 16  # T=1024 -> 4 blks
    assert pick_ulysses_cube3d_block_rows(96, 512, is_qkv=False) == 24  # T=1536 -> 4 blks
    assert pick_ulysses_cube3d_block_rows(128, 512, is_qkv=False) == 32  # T=2048 -> 4 blks
    assert pick_ulysses_cube3d_block_rows(576, 512, is_qkv=False) == 64  # T=9216 -> 9 blks
    assert pick_ulysses_cube3d_block_rows(1088, 512, is_qkv=False) == 64  # T=17408
    assert pick_ulysses_cube3d_block_rows(1600, 512, is_qkv=False) == 64  # T=25600
    assert pick_ulysses_cube3d_block_rows(2112, 512, is_qkv=False) == 64  # T=33792

    assert pick_ulysses_cube3d_block_rows(64, 640, is_qkv=True, kv_w=128) == 16
    assert pick_ulysses_cube3d_block_rows(96, 640, is_qkv=True, kv_w=128) == 24
    assert pick_ulysses_cube3d_block_rows(576, 640, is_qkv=True, kv_w=128) == 32
    assert pick_ulysses_cube3d_block_rows(1600, 640, is_qkv=True, kv_w=128) == 32
    assert pick_ulysses_cube3d_block_rows(2112, 640, is_qkv=True, kv_w=128) == 32

    # Unaligned / non-BF16 / non-16c fallback checks:
    assert not supports_ulysses_cube3d_wo_16(144, 512, jnp.bfloat16, 16)
    assert not supports_ulysses_cube3d_wo_16(1024, 512, jnp.float32, 16)
    assert not supports_ulysses_cube3d_wo_16(1024, 512, jnp.bfloat16, 8)
    assert not supports_ulysses_cube3d_wo_16(1024, 192, jnp.bfloat16, 16)
    assert not supports_ulysses_cube3d_qkv_16(9, 512, 128, jnp.bfloat16, 16)
    assert not supports_ulysses_cube3d_qkv_16(64, 512, 128, jnp.float32, 16)
    assert not supports_ulysses_cube3d_qkv_16(64, 512, 64, jnp.bfloat16, 16)


def test_invalid_qkv_order_rejected():
    bad_order = (0, 2, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    x = jnp.zeros((16, 16 * 256), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="adjacent mesh positions"):
        ulysses_cube3d_tokens_to_qkv_2rep_16(
            x,
            order=bad_order,
            axis_name="ep",
            q_per_rank=128,
            kv_per_rank=128,
        )


@pytest.mark.parametrize(
    "order_t,m2p,weight_in_mesh_order,ts,br",
    [
        # n_blocks = 8 (> 2 full %3 wraps!) across identity, live p9a, reversed, both column orders
        (IDENTITY_ORDER, None, True, 64, 8),
        (IDENTITY_ORDER, None, False, 64, 8),
        (LIVE_ORDER, LIVE_P9A_M2P, True, 64, 8),
        (LIVE_ORDER, LIVE_P9A_M2P, False, 64, 8),
        (LIVE_ORDER, REVERSED_M2P, False, 72, 8),  # n_blocks = 9
        # Exercises r_step=32 VPU sub-tiling loop (br=64 > 32, n_blocks=2)
        (LIVE_ORDER, LIVE_P9A_M2P, True, 128, 64),
        # Short-pipeline edge cases (n_blocks = 1, 2, 3)
        (LIVE_ORDER, LIVE_P9A_M2P, True, 8, 8),
        (LIVE_ORDER, LIVE_P9A_M2P, False, 16, 8),
        (LIVE_ORDER, LIVE_P9A_M2P, True, 24, 8),
    ],
)
def test_wo_cube3d_16_race_free_bit_exact(
    cpu_mesh_16, order_t, m2p, weight_in_mesh_order, ts, br
):
    rng = np.random.default_rng(100 + ts + (1 if weight_in_mesh_order else 0))
    width = 128
    x = jnp.asarray(
        rng.standard_normal((16, 16 * ts, width)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    interp = pltpu.InterpretParams(detect_races=True)

    ref_fn = make_ulysses_heads_to_tokens(
        order_t,
        "ep",
        fp8_wire=False,
        fast_permute=False,
        weight_in_mesh_order=weight_in_mesh_order,
    )
    ref = jax.shard_map(
        ref_fn, mesh=cpu_mesh_16, in_specs=P("ep", None), out_specs=P("ep", None), check_vma=False
    )(x.reshape(16 * 16 * ts, width)).reshape(16, ts, 16 * width)

    got = jax.shard_map(
        lambda blk: ulysses_cube3d_heads_to_tokens_16(
            blk,
            order=order_t,
            axis_name="ep",
            mesh_to_phys_chip=m2p,
            weight_in_mesh_order=weight_in_mesh_order,
            block_rows=br,
            interpret=interp,
        ),
        mesh=cpu_mesh_16,
        in_specs=P("ep", None),
        out_specs=P("ep", None),
        check_vma=False,
    )(x.reshape(16 * 16 * ts, width)).reshape(16, ts, 16 * width)

    diffs = int(np.sum(np.asarray(got).view(np.uint16) != np.asarray(ref).view(np.uint16)))
    assert diffs == 0


@pytest.mark.parametrize(
    "order_t,m2p,weight_in_mesh_order,ts,br",
    [
        # n_blocks = 8 (> 2 full %3 wraps!) across identity, live, flipped Gray pairs, both layouts
        (IDENTITY_ORDER, None, True, 64, 8),
        (IDENTITY_ORDER, None, False, 64, 8),
        (LIVE_ORDER, LIVE_P9A_M2P, True, 64, 8),
        (LIVE_ORDER, LIVE_P9A_M2P, False, 64, 8),
        # Flipped Gray-code pairs (9,8), (15,14), (1,0), (7,6) mixed with normal pairs!
        (FLIPPED_GRAY_ORDER, LIVE_P9A_M2P, True, 64, 8),
        (FLIPPED_GRAY_ORDER, LIVE_P9A_M2P, False, 64, 8),
        (FLIPPED_GRAY_ORDER, REVERSED_M2P, True, 72, 8),  # n_blocks = 9
        # Short-pipeline edge cases (n_blocks = 1, 2, 3)
        (FLIPPED_GRAY_ORDER, LIVE_P9A_M2P, True, 8, 8),
        (FLIPPED_GRAY_ORDER, LIVE_P9A_M2P, False, 16, 8),
        (LIVE_ORDER, LIVE_P9A_M2P, True, 24, 8),
    ],
)
def test_qkv_2rep_cube3d_16_race_free_bit_exact(
    cpu_mesh_16, order_t, m2p, weight_in_mesh_order, ts, br
):
    rng = np.random.default_rng(200 + ts + (1 if weight_in_mesh_order else 0))
    q_w, kv_w = 128, 128
    bw = q_w + kv_w
    x = jnp.asarray(
        rng.standard_normal((16, ts, 16 * bw)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    interp = pltpu.InterpretParams(detect_races=True)

    ref_fn = make_ulysses_tokens_to_qkv_2rep(
        order_t,
        "ep",
        q_w,
        kv_w,
        fp8_wire=False,
        weight_in_mesh_order=weight_in_mesh_order,
        fast_permute=False,
    )
    ref = jax.shard_map(
        ref_fn, mesh=cpu_mesh_16, in_specs=P("ep", None), out_specs=P("ep", None), check_vma=False
    )(x.reshape(16 * ts, 16 * bw)).reshape(16, 16 * ts, q_w + 2 * kv_w)

    got = jax.shard_map(
        lambda blk: ulysses_cube3d_tokens_to_qkv_2rep_16(
            blk,
            order=order_t,
            axis_name="ep",
            q_per_rank=q_w,
            kv_per_rank=kv_w,
            mesh_to_phys_chip=m2p,
            weight_in_mesh_order=weight_in_mesh_order,
            block_rows=br,
            interpret=interp,
        ),
        mesh=cpu_mesh_16,
        in_specs=P("ep", None),
        out_specs=P("ep", None),
        check_vma=False,
    )(x.reshape(16 * ts, 16 * bw)).reshape(16, 16 * ts, q_w + 2 * kv_w)

    diffs = int(np.sum(np.asarray(got).view(np.uint16) != np.asarray(ref).view(np.uint16)))
    assert diffs == 0


def test_back_to_back_invocations_and_wrapper_dispatch(cpu_mesh_16):
    rng = np.random.default_rng(303)
    ts, q_w, kv_w, w = 32, 128, 128, 128
    bw = q_w + kv_w
    interp = pltpu.InterpretParams(detect_races=True)

    wo_fn = make_ulysses_heads_to_tokens(
        LIVE_ORDER,
        "ep",
        fp8_wire=False,
        weight_in_mesh_order=True,
        cube3d_16=True,
        mesh_to_phys_chip=LIVE_P9A_M2P,
        interpret=interp,
    )
    wo_ref_fn = make_ulysses_heads_to_tokens(
        LIVE_ORDER, "ep", fp8_wire=False, weight_in_mesh_order=True
    )
    x1 = jnp.asarray(rng.standard_normal((16, 16 * ts, w)).astype(np.float32), dtype=jnp.bfloat16)
    x2 = jnp.asarray(rng.standard_normal((16, 16 * ts, w)).astype(np.float32), dtype=jnp.bfloat16)
    y1, y2 = jax.shard_map(
        lambda a, b: (wo_fn(a), wo_fn(b)),
        mesh=cpu_mesh_16,
        in_specs=(P("ep", None), P("ep", None)),
        out_specs=(P("ep", None), P("ep", None)),
        check_vma=False,
    )(x1.reshape(16 * 16 * ts, w), x2.reshape(16 * 16 * ts, w))
    r1, r2 = jax.shard_map(
        lambda a, b: (wo_ref_fn(a), wo_ref_fn(b)),
        mesh=cpu_mesh_16,
        in_specs=(P("ep", None), P("ep", None)),
        out_specs=(P("ep", None), P("ep", None)),
        check_vma=False,
    )(x1.reshape(16 * 16 * ts, w), x2.reshape(16 * 16 * ts, w))
    assert int(np.sum(np.asarray(y1).view(np.uint16) != np.asarray(r1).view(np.uint16))) == 0
    assert int(np.sum(np.asarray(y2).view(np.uint16) != np.asarray(r2).view(np.uint16))) == 0

    qkv_fn = make_ulysses_tokens_to_qkv_2rep(
        FLIPPED_GRAY_ORDER,
        "ep",
        q_w,
        kv_w,
        fp8_wire=False,
        weight_in_mesh_order=True,
        cube3d_16=True,
        mesh_to_phys_chip=LIVE_P9A_M2P,
        interpret=interp,
    )
    qkv_ref_fn = make_ulysses_tokens_to_qkv_2rep(
        FLIPPED_GRAY_ORDER, "ep", q_w, kv_w, fp8_wire=False, weight_in_mesh_order=True
    )
    q1 = jnp.asarray(rng.standard_normal((16, ts, 16 * bw)).astype(np.float32), dtype=jnp.bfloat16)
    q2 = jnp.asarray(rng.standard_normal((16, ts, 16 * bw)).astype(np.float32), dtype=jnp.bfloat16)
    o1, o2 = jax.shard_map(
        lambda a, b: (qkv_fn(a), qkv_fn(b)),
        mesh=cpu_mesh_16,
        in_specs=(P("ep", None), P("ep", None)),
        out_specs=(P("ep", None), P("ep", None)),
        check_vma=False,
    )(q1.reshape(16 * ts, 16 * bw), q2.reshape(16 * ts, 16 * bw))
    rq1, rq2 = jax.shard_map(
        lambda a, b: (qkv_ref_fn(a), qkv_ref_fn(b)),
        mesh=cpu_mesh_16,
        in_specs=(P("ep", None), P("ep", None)),
        out_specs=(P("ep", None), P("ep", None)),
        check_vma=False,
    )(q1.reshape(16 * ts, 16 * bw), q2.reshape(16 * ts, 16 * bw))
    assert int(np.sum(np.asarray(o1).view(np.uint16) != np.asarray(rq1).view(np.uint16))) == 0
    assert int(np.sum(np.asarray(o2).view(np.uint16) != np.asarray(rq2).view(np.uint16))) == 0


@pytest.mark.parametrize("total_t", [1024, 1536, 2048, 9216, 17408, 25600, 33792])
@pytest.mark.parametrize("weight_in_mesh_order", [True, False])
def test_tpu7x_mlir_export_wo(tpu_mesh_16, total_t, weight_in_mesh_order):
    sharding_ep = NamedSharding(tpu_mesh_16, P("ep", None))
    local_fn = make_ulysses_heads_to_tokens(
        LIVE_ORDER,
        "ep",
        fp8_wire=False,
        weight_in_mesh_order=weight_in_mesh_order,
        cube3d_16=True,
        mesh_to_phys_chip=LIVE_P9A_M2P,
    )

    def _run(x):
        return jax.shard_map(
            local_fn,
            mesh=tpu_mesh_16,
            in_specs=P("ep", None),
            out_specs=P("ep", None),
            check_vma=False,
        )(x)

    with use_abstract_mesh(tpu_mesh_16):
        exp = export.export(jax.jit(_run), platforms=("tpu",))(
            jax.ShapeDtypeStruct((16 * total_t, 512), jnp.bfloat16, sharding=sharding_ep)
        )
    mlir = exp.mlir_module()
    assert f"ulysses_cube3d_wo_t{total_t}_w512_" in mlir


@pytest.mark.parametrize("total_t", [1024, 1536, 2048, 9216, 17408, 25600, 33792])
@pytest.mark.parametrize("order_t", [LIVE_ORDER, FLIPPED_GRAY_ORDER])
def test_tpu7x_mlir_export_qkv_2rep(tpu_mesh_16, total_t, order_t):
    sharding_ep = NamedSharding(tpu_mesh_16, P("ep", None))
    ts = total_t // 16
    local_fn = make_ulysses_tokens_to_qkv_2rep(
        order_t,
        "ep",
        512,
        128,
        fp8_wire=False,
        weight_in_mesh_order=True,
        cube3d_16=True,
        mesh_to_phys_chip=LIVE_P9A_M2P,
    )

    def _run(x):
        return jax.shard_map(
            local_fn,
            mesh=tpu_mesh_16,
            in_specs=P("ep", None),
            out_specs=P("ep", None),
            check_vma=False,
        )(x)

    with use_abstract_mesh(tpu_mesh_16):
        exp = export.export(jax.jit(_run), platforms=("tpu",))(
            jax.ShapeDtypeStruct(
                (16 * ts, 16 * 640), jnp.bfloat16, sharding=sharding_ep
            )
        )
    mlir = exp.mlir_module()
    assert f"ulysses_cube3d_qkv_t{total_t}_q512_kv128_" in mlir


def test_default_off_fp8_precedence_and_unaligned_fallback(tpu_mesh_16):
    sharding_ep = NamedSharding(tpu_mesh_16, P("ep", None))

    # 1. Default OFF (cube3d_16=False) emits zero ulysses_cube3d_ ops
    off_wo = make_ulysses_heads_to_tokens(LIVE_ORDER, "ep", fp8_wire=False)
    off_qkv = make_ulysses_tokens_to_qkv_2rep(LIVE_ORDER, "ep", 512, 128, fp8_wire=False)
    # 2. fp8_wire=True takes explicit precedence over cube3d_16=True
    fp8_wo = make_ulysses_heads_to_tokens(
        LIVE_ORDER, "ep", fp8_wire=True, cube3d_16=True, mesh_to_phys_chip=LIVE_P9A_M2P
    )
    # 3. Unaligned T=144 (ts=9) falls back cleanly to XLA all_to_all
    unaligned_wo = make_ulysses_heads_to_tokens(
        LIVE_ORDER, "ep", fp8_wire=False, cube3d_16=True, mesh_to_phys_chip=LIVE_P9A_M2P
    )

    for fn, shape in [
        (off_wo, (16 * 9216, 512)),
        (off_qkv, (16 * 576, 16 * 640)),
        (fp8_wo, (16 * 9216, 512)),
        (unaligned_wo, (16 * 144, 512)),
    ]:
        with use_abstract_mesh(tpu_mesh_16):
            exp = export.export(
                jax.jit(
                    lambda x, _f=fn: jax.shard_map(
                        _f,
                        mesh=tpu_mesh_16,
                        in_specs=P("ep", None),
                        out_specs=P("ep", None),
                        check_vma=False,
                    )(x)
                ),
                platforms=("tpu",),
            )(jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=sharding_ep))
        mlir = exp.mlir_module()
        assert "ulysses_cube3d_wo_" not in mlir
        assert "ulysses_cube3d_qkv_" not in mlir
        assert "partition_id" not in mlir

    # 4. Two-arg zero-ICI own_is_k_1d path (int32, used by ErgoSPUlyssesQKVA2A)
    #    emits zero partition_id ops across both BF16 and FP8 XLA QKV.
    sharding_1d = NamedSharding(tpu_mesh_16, P("ep"))
    for fp8_w in (False, True):
        qkv_xla = make_ulysses_tokens_to_qkv_2rep(
            FLIPPED_GRAY_ORDER, "ep", 512, 128, fp8_wire=fp8_w
        )
        with use_abstract_mesh(tpu_mesh_16):
            mlir_2arg = export.export(
                jax.jit(
                    lambda x, fl, _f=qkv_xla: jax.shard_map(
                        _f,
                        mesh=tpu_mesh_16,
                        in_specs=(P("ep", None), P("ep")),
                        out_specs=P("ep", None),
                        check_vma=False,
                    )(x, fl)
                ),
                platforms=("tpu",),
            )(
                jax.ShapeDtypeStruct((16 * 576, 16 * 640), jnp.bfloat16, sharding=sharding_ep),
                jax.ShapeDtypeStruct((16,), jnp.int32, sharding=sharding_1d),
            ).mlir_module()
        assert "partition_id" not in mlir_2arg
        assert "ulysses_cube3d_qkv_" not in mlir_2arg


def test_xla_qkv_2arg_own_is_k_bit_exact_vs_1arg(cpu_mesh_16):
    """Pre-allocated own_is_k_1d (int32 or bool, 0-ICI) matches 1-arg fallback bit-for-bit."""
    rng = np.random.default_rng(777)
    ts, q_w, kv_w = 16, 128, 128
    x = jnp.asarray(
        rng.standard_normal((16, ts, 16 * (q_w + kv_w))).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    for flag_dtype in (jnp.int32, jnp.bool_):
        own_is_k = jnp.asarray(
            [1 if (o % 2 == 0) else 0 for o in FLIPPED_GRAY_ORDER], dtype=flag_dtype
        )
        for fp8_w in (False, True):
            fn = make_ulysses_tokens_to_qkv_2rep(
                FLIPPED_GRAY_ORDER, "ep", q_w, kv_w, fp8_wire=fp8_w, weight_in_mesh_order=True
            )
            y1 = jax.shard_map(
                fn, mesh=cpu_mesh_16, in_specs=P("ep", None), out_specs=P("ep", None), check_vma=False
            )(x.reshape(16 * ts, 16 * (q_w + kv_w)))
            y2 = jax.shard_map(
                fn,
                mesh=cpu_mesh_16,
                in_specs=(P("ep", None), P("ep")),
                out_specs=P("ep", None),
                check_vma=False,
            )(x.reshape(16 * ts, 16 * (q_w + kv_w)), own_is_k)
            np.testing.assert_array_equal(
                np.asarray(y1).view(np.uint16), np.asarray(y2).view(np.uint16)
            )


def _assert_fp8_parity(got: np.ndarray, ref: np.ndarray, *, min_cos: float = 0.999, max_rel_l2: float = 0.035):
    g = np.asarray(got, dtype=np.float32)
    r = np.asarray(ref, dtype=np.float32)
    assert np.all(np.isfinite(g)), "FP8 wire output contains non-finite values"
    dot = float(np.sum(g * r))
    gn = float(np.linalg.norm(g))
    rn = float(np.linalg.norm(r))
    cos = dot / max(gn * rn, 1e-12)
    rel_l2 = float(np.linalg.norm(g - r)) / max(rn, 1e-12)
    assert cos >= min_cos, f"cos={cos:.6f} < {min_cos}"
    assert rel_l2 <= max_rel_l2, f"rel_l2={rel_l2:.6f} > {max_rel_l2}"


def _decode_mosaic_mlir(hlo_mlir: str) -> list[str]:
    ctx = jax_mlir.make_ir_context()
    tpu_dialect.register_dialect(ctx)
    ctx.allow_unregistered_dialects = True
    decoded: list[str] = []
    for raw in re.findall(r'backend_config = "([^"]+)"', hlo_mlir):
        dec = re.sub(r"\\([0-9A-Fa-f]{2})", lambda m: chr(int(m.group(1), 16)), raw)
        if "custom_call_config" not in dec:
            continue
        cfg = json.loads(dec)["custom_call_config"]
        if "body" not in cfg:
            continue
        with ctx:
            decoded.append(str(ir.Module.parse(base64.b64decode(cfg["body"]))))
    return decoded


def _max_phys_vregs(mosaic_mlir: str) -> tuple[int, int]:
    raw_vecs = re.findall(
        r"vector<((?:\d+x)+)(f32|bf16|f8E\w+|i\d+|ui\d+)>", mosaic_mlir
    )
    vregs: list[int] = []
    for dims_s, dt in raw_vecs:
        dims = [int(d) for d in dims_s.rstrip("x").split("x")]
        bw = (
            32
            if dt in ("f32", "i32", "ui32")
            else (16 if dt in ("bf16", "i16", "ui16") else 8)
        )
        if len(dims) == 1:
            vregs.append(math.ceil(dims[0] / 128))
        else:
            lead = math.prod(dims[:-2]) if len(dims) > 2 else 1
            sub_tile = 8 * (32 // bw)
            vregs.append(
                lead * math.ceil(dims[-2] / sub_tile) * math.ceil(dims[-1] / 128)
            )
    return max(vregs, default=0), sum(1 for v in vregs if v > 32)


def test_cube3d_fp8_wire_env_modes(monkeypatch):
    monkeypatch.delenv("ERGO_ULYSSES_CUBE3D_FP8_WIRE", raising=False)
    assert ulysses_cube3d_fp8_wire_mode() == "off"
    assert not ulysses_cube3d_fp8_wire_enabled(is_qkv=False)
    assert not ulysses_cube3d_fp8_wire_enabled(is_qkv=True)

    for off_val in ("0", "false", "off", "no"):
        monkeypatch.setenv("ERGO_ULYSSES_CUBE3D_FP8_WIRE", off_val)
        assert ulysses_cube3d_fp8_wire_mode() == "off"
        assert not ulysses_cube3d_fp8_wire_enabled(is_qkv=False)
        assert not ulysses_cube3d_fp8_wire_enabled(is_qkv=True)

    monkeypatch.setenv("ERGO_ULYSSES_CUBE3D_FP8_WIRE", "wo")
    assert ulysses_cube3d_fp8_wire_mode() == "wo"
    assert ulysses_cube3d_fp8_wire_enabled(is_qkv=False)
    assert not ulysses_cube3d_fp8_wire_enabled(is_qkv=True)

    for all_val in ("1", "true", "yes", "all"):
        monkeypatch.setenv("ERGO_ULYSSES_CUBE3D_FP8_WIRE", all_val)
        assert ulysses_cube3d_fp8_wire_mode() == "all"
        assert ulysses_cube3d_fp8_wire_enabled(is_qkv=False)
        assert ulysses_cube3d_fp8_wire_enabled(is_qkv=True)

    monkeypatch.setenv("ERGO_ULYSSES_CUBE3D_FP8_WIRE", "invalid_mode")
    with pytest.raises(ValueError, match="Invalid ERGO_ULYSSES_CUBE3D_FP8_WIRE"):
        ulysses_cube3d_fp8_wire_mode()


def test_fp8_wire_block_rows_t1024_fallback_and_precedence(tpu_mesh_16):
    # Guardrail #3: 8-bit TPU7x tile-32 alignment enforces ts >= 128 and br % 32 == 0.
    assert pick_ulysses_cube3d_block_rows(64, 512, is_qkv=False, fp8_wire=True) is None
    assert pick_ulysses_cube3d_block_rows(96, 512, is_qkv=False, fp8_wire=True) is None
    assert pick_ulysses_cube3d_block_rows(128, 512, is_qkv=False, fp8_wire=True) == 32
    for ts in (576, 1088, 1600, 2112):
        assert pick_ulysses_cube3d_block_rows(ts, 512, is_qkv=False, fp8_wire=True) == 64
        assert (
            pick_ulysses_cube3d_block_rows(ts, 640, is_qkv=True, kv_w=128, fp8_wire=True)
            == 64
        )
    assert (
        pick_ulysses_cube3d_block_rows(64, 640, is_qkv=True, kv_w=128, fp8_wire=True)
        is None
    )
    assert (
        pick_ulysses_cube3d_block_rows(128, 640, is_qkv=True, kv_w=128, fp8_wire=True)
        == 32
    )
    assert not supports_ulysses_cube3d_wo_16(1024, 512, jnp.bfloat16, 16, fp8_wire=True)
    assert supports_ulysses_cube3d_wo_16(2048, 512, jnp.bfloat16, 16, fp8_wire=True)
    assert not supports_ulysses_cube3d_qkv_16(64, 512, 128, jnp.bfloat16, 16, fp8_wire=True)
    assert supports_ulysses_cube3d_qkv_16(128, 512, 128, jnp.bfloat16, 16, fp8_wire=True)

    sharding_ep = NamedSharding(tpu_mesh_16, P("ep", None))

    def _export(fn, shape):
        with use_abstract_mesh(tpu_mesh_16):
            return export.export(
                jax.jit(
                    lambda x: jax.shard_map(
                        fn,
                        mesh=tpu_mesh_16,
                        in_specs=P("ep", None),
                        out_specs=P("ep", None),
                        check_vma=False,
                    )(x)
                ),
                platforms=("tpu",),
            )(jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=sharding_ep)).mlir_module()

    # Guardrail #1: cube3d_fp8_wire=True takes precedence EVEN when legacy fp8_wire=True!
    wo_fp8_fn = make_ulysses_heads_to_tokens(
        LIVE_ORDER,
        "ep",
        fp8_wire=True,
        weight_in_mesh_order=True,
        cube3d_16=True,
        cube3d_fp8_wire=True,
        mesh_to_phys_chip=LIVE_P9A_M2P,
    )
    qkv_fp8_fn = make_ulysses_tokens_to_qkv_2rep(
        LIVE_ORDER,
        "ep",
        512,
        128,
        fp8_wire=True,
        weight_in_mesh_order=True,
        cube3d_16=True,
        cube3d_fp8_wire=True,
        mesh_to_phys_chip=LIVE_P9A_M2P,
    )
    assert "ulysses_cube3d_wo_fp8_t25600_w512_br64" in _export(wo_fp8_fn, (16 * 25600, 512))
    assert "ulysses_cube3d_qkv_fp8_t25600_q512_kv128_br64" in _export(
        qkv_fp8_fn, (16 * 1600, 16 * 640)
    )
    assert "ulysses_cube3d_wo_fp8_t2048_w512_br32" in _export(wo_fp8_fn, (16 * 2048, 512))
    assert "ulysses_cube3d_qkv_fp8_t2048_q512_kv128_br32" in _export(
        qkv_fp8_fn, (16 * 128, 16 * 640)
    )
    # T=1024 (ts=64) cleanly falls back to hardened 0-ULP BF16 Cube3D (br=16)!
    mlir_wo_1024 = _export(wo_fp8_fn, (16 * 1024, 512))
    assert "ulysses_cube3d_wo_t1024_w512_br16" in mlir_wo_1024
    assert "ulysses_cube3d_wo_fp8_" not in mlir_wo_1024
    mlir_qkv_1024 = _export(qkv_fp8_fn, (16 * 64, 16 * 640))
    assert "ulysses_cube3d_qkv_t1024_q512_kv128_br16" in mlir_qkv_1024
    assert "ulysses_cube3d_qkv_fp8_" not in mlir_qkv_1024


@pytest.mark.parametrize(
    "order_t,m2p,weight_in_mesh_order,width,ts,br",
    [
        # Multi-head with 50x-80x inter-head skew across >2 full %3 wraps (n_blocks=8)
        (IDENTITY_ORDER, None, True, 256, 64, 8),
        (LIVE_ORDER, LIVE_P9A_M2P, True, 512, 64, 8),
        (LIVE_ORDER, LIVE_P9A_M2P, False, 512, 64, 8),
        (LIVE_ORDER, REVERSED_M2P, False, 256, 72, 8),  # n_blocks = 9
        # Exercises r_step=32 VPU sub-tiling loop (br=64 > 32, n_blocks=2)
        (LIVE_ORDER, LIVE_P9A_M2P, True, 512, 128, 64),
        # Short-pipeline edge cases (n_blocks = 1, 2, 3)
        (LIVE_ORDER, LIVE_P9A_M2P, True, 256, 8, 8),
        (LIVE_ORDER, LIVE_P9A_M2P, False, 256, 16, 8),
        (LIVE_ORDER, LIVE_P9A_M2P, True, 256, 24, 8),
    ],
)
def test_wo_cube3d_fp8_16_race_free_parity(
    cpu_mesh_16, order_t, m2p, weight_in_mesh_order, width, ts, br
):
    rng = np.random.default_rng(500 + ts + width + (1 if weight_in_mesh_order else 0))
    n_heads = width // 128
    raw = rng.standard_normal((16, 16 * ts, n_heads, 128)).astype(np.float32)
    # Inject 50x-80x inter-head outlier skew to prove per-128-head E8M0 scale isolation.
    head_scales = np.array([1.0, 50.0, 0.25, 80.0][:n_heads], dtype=np.float32)
    raw *= head_scales[None, None, :, None]
    x = jnp.asarray(raw.reshape(16, 16 * ts, width), dtype=jnp.bfloat16)
    interp = pltpu.InterpretParams(detect_races=True)

    ref_fn = make_ulysses_heads_to_tokens(
        order_t,
        "ep",
        fp8_wire=False,
        fast_permute=False,
        weight_in_mesh_order=weight_in_mesh_order,
    )
    ref = jax.shard_map(
        ref_fn, mesh=cpu_mesh_16, in_specs=P("ep", None), out_specs=P("ep", None), check_vma=False
    )(x.reshape(16 * 16 * ts, width)).reshape(16, ts, 16 * width)

    got = jax.shard_map(
        lambda blk: ulysses_cube3d_heads_to_tokens_16(
            blk,
            order=order_t,
            axis_name="ep",
            mesh_to_phys_chip=m2p,
            weight_in_mesh_order=weight_in_mesh_order,
            fp8_wire=True,
            block_rows=br,
            interpret=interp,
        ),
        mesh=cpu_mesh_16,
        in_specs=P("ep", None),
        out_specs=P("ep", None),
        check_vma=False,
    )(x.reshape(16 * 16 * ts, width)).reshape(16, ts, 16 * width)

    _assert_fp8_parity(got, ref)
    # Check each individual head slice too so a small-magnitude head cannot hide behind a 80x head!
    g_h = np.asarray(got, dtype=np.float32).reshape(16, ts, 16, n_heads, 128)
    r_h = np.asarray(ref, dtype=np.float32).reshape(16, ts, 16, n_heads, 128)
    for h in range(n_heads):
        _assert_fp8_parity(g_h[:, :, :, h, :], r_h[:, :, :, h, :])


@pytest.mark.parametrize(
    "order_t,m2p,weight_in_mesh_order,q_w,kv_w,ts,br",
    [
        # Live Ergo head geometry (q=512, kv=128) across live & flipped Gray pairs
        (LIVE_ORDER, LIVE_P9A_M2P, True, 512, 128, 64, 8),
        (FLIPPED_GRAY_ORDER, LIVE_P9A_M2P, True, 512, 128, 64, 8),
        (FLIPPED_GRAY_ORDER, LIVE_P9A_M2P, False, 256, 128, 64, 8),
        (FLIPPED_GRAY_ORDER, REVERSED_M2P, True, 256, 128, 72, 8),  # n_blocks = 9
        # r_step=32 VPU sub-tiling loop (br=64 > 32)
        (FLIPPED_GRAY_ORDER, LIVE_P9A_M2P, True, 512, 128, 128, 64),
        # Short-pipeline edge cases (n_blocks = 1, 2, 3)
        (FLIPPED_GRAY_ORDER, LIVE_P9A_M2P, True, 256, 128, 8, 8),
        (FLIPPED_GRAY_ORDER, LIVE_P9A_M2P, False, 256, 128, 16, 8),
        (LIVE_ORDER, LIVE_P9A_M2P, True, 256, 128, 24, 8),
    ],
)
def test_qkv_2rep_cube3d_fp8_16_race_free_parity(
    cpu_mesh_16, order_t, m2p, weight_in_mesh_order, q_w, kv_w, ts, br
):
    rng = np.random.default_rng(700 + ts + q_w + (1 if weight_in_mesh_order else 0))
    bw = q_w + kv_w
    n_heads = bw // 128
    raw = rng.standard_normal((16, ts, 16, n_heads, 128)).astype(np.float32)
    # 50x-80x skew across Q and K/V heads to prove independent E8M0 scales survive KV partner exchange.
    head_scales = np.array([1.0, 60.0, 0.2, 80.0, 15.0][:n_heads], dtype=np.float32)
    raw *= head_scales[None, None, None, :, None]
    x = jnp.asarray(raw.reshape(16, ts, 16 * bw), dtype=jnp.bfloat16)
    interp = pltpu.InterpretParams(detect_races=True)

    ref_fn = make_ulysses_tokens_to_qkv_2rep(
        order_t,
        "ep",
        q_w,
        kv_w,
        fp8_wire=False,
        weight_in_mesh_order=weight_in_mesh_order,
        fast_permute=False,
    )
    ref = jax.shard_map(
        ref_fn, mesh=cpu_mesh_16, in_specs=P("ep", None), out_specs=P("ep", None), check_vma=False
    )(x.reshape(16 * ts, 16 * bw)).reshape(16, 16 * ts, q_w + 2 * kv_w)

    got = jax.shard_map(
        lambda blk: ulysses_cube3d_tokens_to_qkv_2rep_16(
            blk,
            order=order_t,
            axis_name="ep",
            q_per_rank=q_w,
            kv_per_rank=kv_w,
            mesh_to_phys_chip=m2p,
            weight_in_mesh_order=weight_in_mesh_order,
            fp8_wire=True,
            block_rows=br,
            interpret=interp,
        ),
        mesh=cpu_mesh_16,
        in_specs=P("ep", None),
        out_specs=P("ep", None),
        check_vma=False,
    )(x.reshape(16 * ts, 16 * bw)).reshape(16, 16 * ts, q_w + 2 * kv_w)

    # Verify Q, K, and V slices independently (including each Q head separately).
    g_np = np.asarray(got, dtype=np.float32)
    r_np = np.asarray(ref, dtype=np.float32)
    for h in range(q_w // 128):
        _assert_fp8_parity(
            g_np[:, :, h * 128 : (h + 1) * 128],
            r_np[:, :, h * 128 : (h + 1) * 128],
        )
    _assert_fp8_parity(g_np[:, :, q_w : q_w + kv_w], r_np[:, :, q_w : q_w + kv_w])
    _assert_fp8_parity(g_np[:, :, q_w + kv_w :], r_np[:, :, q_w + kv_w :])


def test_fp8_back_to_back_invocations_and_wrapper_dispatch(cpu_mesh_16):
    rng = np.random.default_rng(909)
    # ts=128 uses production br=32 (4 blocks, 8-bit tile-32 aligned) via wrapper auto-selection!
    ts, q_w, kv_w, w = 128, 128, 128, 128
    bw = q_w + kv_w
    interp = pltpu.InterpretParams(detect_races=True)

    wo_fn = make_ulysses_heads_to_tokens(
        LIVE_ORDER,
        "ep",
        fp8_wire=True,
        weight_in_mesh_order=True,
        cube3d_16=True,
        cube3d_fp8_wire=True,
        mesh_to_phys_chip=LIVE_P9A_M2P,
        interpret=interp,
    )
    wo_ref_fn = make_ulysses_heads_to_tokens(
        LIVE_ORDER, "ep", fp8_wire=False, weight_in_mesh_order=True
    )
    x1 = jnp.asarray(rng.standard_normal((16, 16 * ts, w)).astype(np.float32), dtype=jnp.bfloat16)
    x2 = jnp.asarray(rng.standard_normal((16, 16 * ts, w)).astype(np.float32), dtype=jnp.bfloat16)
    y1, y2 = jax.shard_map(
        lambda a, b: (wo_fn(a), wo_fn(b)),
        mesh=cpu_mesh_16,
        in_specs=(P("ep", None), P("ep", None)),
        out_specs=(P("ep", None), P("ep", None)),
        check_vma=False,
    )(x1.reshape(16 * 16 * ts, w), x2.reshape(16 * 16 * ts, w))
    r1, r2 = jax.shard_map(
        lambda a, b: (wo_ref_fn(a), wo_ref_fn(b)),
        mesh=cpu_mesh_16,
        in_specs=(P("ep", None), P("ep", None)),
        out_specs=(P("ep", None), P("ep", None)),
        check_vma=False,
    )(x1.reshape(16 * 16 * ts, w), x2.reshape(16 * 16 * ts, w))
    _assert_fp8_parity(y1, r1)
    _assert_fp8_parity(y2, r2)

    qkv_fn = make_ulysses_tokens_to_qkv_2rep(
        FLIPPED_GRAY_ORDER,
        "ep",
        q_w,
        kv_w,
        fp8_wire=True,
        weight_in_mesh_order=True,
        cube3d_16=True,
        cube3d_fp8_wire=True,
        mesh_to_phys_chip=LIVE_P9A_M2P,
        interpret=interp,
    )
    qkv_ref_fn = make_ulysses_tokens_to_qkv_2rep(
        FLIPPED_GRAY_ORDER, "ep", q_w, kv_w, fp8_wire=False, weight_in_mesh_order=True
    )
    q1 = jnp.asarray(rng.standard_normal((16, ts, 16 * bw)).astype(np.float32), dtype=jnp.bfloat16)
    q2 = jnp.asarray(rng.standard_normal((16, ts, 16 * bw)).astype(np.float32), dtype=jnp.bfloat16)
    o1, o2 = jax.shard_map(
        lambda a, b: (qkv_fn(a), qkv_fn(b)),
        mesh=cpu_mesh_16,
        in_specs=(P("ep", None), P("ep", None)),
        out_specs=(P("ep", None), P("ep", None)),
        check_vma=False,
    )(q1.reshape(16 * ts, 16 * bw), q2.reshape(16 * ts, 16 * bw))
    rq1, rq2 = jax.shard_map(
        lambda a, b: (qkv_ref_fn(a), qkv_ref_fn(b)),
        mesh=cpu_mesh_16,
        in_specs=(P("ep", None), P("ep", None)),
        out_specs=(P("ep", None), P("ep", None)),
        check_vma=False,
    )(q1.reshape(16 * ts, 16 * bw), q2.reshape(16 * ts, 16 * bw))
    _assert_fp8_parity(o1, rq1)
    _assert_fp8_parity(o2, rq2)


@pytest.mark.parametrize(
    "kind,total_t,fp8_wire,max_enq,max_vregs",
    [
        ("wo", 25600, False, 40, 10),
        ("qkv", 25600, False, 105, 12),
        ("wo", 25600, True, 44, 8),
        ("qkv", 25600, True, 46, 8),
        ("wo", 2048, True, 44, 8),
        ("qkv", 2048, True, 46, 8),
        ("wo", 33792, True, 44, 8),
        ("qkv", 33792, True, 46, 8),
    ],
)
def test_tpu7x_mosaic_mlir_hardened_and_coalesced(
    tpu_mesh_16, kind, total_t, fp8_wire, max_enq, max_vregs
):
    sharding_ep = NamedSharding(tpu_mesh_16, P("ep", None))
    ts = total_t // 16
    if kind == "wo":
        local_fn = make_ulysses_heads_to_tokens(
            LIVE_ORDER,
            "ep",
            fp8_wire=fp8_wire,
            weight_in_mesh_order=True,
            cube3d_16=True,
            cube3d_fp8_wire=fp8_wire,
            mesh_to_phys_chip=LIVE_P9A_M2P,
        )
        shape = (16 * total_t, 512)
        expected_tag = (
            f"ulysses_cube3d_wo_fp8_t{total_t}_w512_"
            if fp8_wire
            else f"ulysses_cube3d_wo_t{total_t}_w512_"
        )
    else:
        local_fn = make_ulysses_tokens_to_qkv_2rep(
            FLIPPED_GRAY_ORDER,
            "ep",
            512,
            128,
            fp8_wire=fp8_wire,
            weight_in_mesh_order=True,
            cube3d_16=True,
            cube3d_fp8_wire=fp8_wire,
            mesh_to_phys_chip=LIVE_P9A_M2P,
        )
        shape = (16 * ts, 16 * 640)
        expected_tag = (
            f"ulysses_cube3d_qkv_fp8_t{total_t}_q512_kv128_"
            if fp8_wire
            else f"ulysses_cube3d_qkv_t{total_t}_q512_kv128_"
        )

    with use_abstract_mesh(tpu_mesh_16):
        exp = export.export(
            jax.jit(
                lambda x: jax.shard_map(
                    local_fn,
                    mesh=tpu_mesh_16,
                    in_specs=P("ep", None),
                    out_specs=P("ep", None),
                    check_vma=False,
                )(x)
            ),
            platforms=("tpu",),
        )(jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=sharding_ep))
    hlo_mlir = exp.mlir_module()
    assert expected_tag in hlo_mlir
    assert "collective_id" not in hlo_mlir
    assert "partition_id" not in hlo_mlir

    decoded = _decode_mosaic_mlir(hlo_mlir)
    assert len(decoded) == 1
    mosaic_txt = decoded[0]
    assert "sem_barrier" not in mosaic_txt
    enq_count = mosaic_txt.count("tpu.enqueue_dma")
    assert enq_count <= max_enq, f"enq_count={enq_count} > {max_enq}"
    max_v, over_32 = _max_phys_vregs(mosaic_txt)
    assert max_v <= max_vregs, f"max_v={max_v} > {max_vregs}"
    assert over_32 == 0
    if fp8_wire:
        # Guardrail #3: no sub-tile-32 8-bit VMEM allocations/slices (e.g. x8x or x16x)
        assert not re.search(r"memref<[^>]*x(?:8|16)x\d+x(?:f8E4M3FN|i8|ui8)", mosaic_txt)
