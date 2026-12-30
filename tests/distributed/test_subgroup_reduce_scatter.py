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
"""CPU unit tests for 2-stage subgroup RS (P1.3b) and joint shared RS (P1.1b)."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.distributed import subgroup_reduce_scatter as srs
from vllm_torchtpu.layers.adapter import routing_moe

_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_RAN_CPU_BY_N: dict[int, subprocess.CompletedProcess[str]] = {}


def _spawn_cpu_pytest(n: int, target: str) -> subprocess.CompletedProcess[str]:
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}={n}"]),
        _VLLM_CPU_CHILD="1",
    )
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=short", target],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def _require_cpu_devices(
    n: int, request: pytest.FixtureRequest
) -> list[jax.Device] | None:
    devs = jax.devices("cpu")
    if len(devs) == n:
        return devs
    if os.environ.get("_VLLM_CPU_CHILD") == "1":
        return None
    if request.config.option.keyword or len(request.session.items) <= 4:
        proc = _spawn_cpu_pytest(n, f"{__file__}::{request.node.name}")
    else:
        proc = _RAN_CPU_BY_N.get(n)
        if proc is None:
            proc = _spawn_cpu_pytest(n, __file__)
            _RAN_CPU_BY_N[n] = proc
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-5000:]
    return None


@pytest.mark.parametrize(
    "groups",
    [srs.TP8_RS_FACTOR_4X2, srs.TP8_RS_FACTOR_2X4],
    ids=["4x2", "2x4"],
)
@pytest.mark.parametrize("num_tokens", [8, 64])
def test_two_stage_reduce_scatter_tp8_exact_rank_order(
    groups, num_tokens: int, request: pytest.FixtureRequest
) -> None:
    devs = _require_cpu_devices(8, request)
    if devs is None:
        return
    mesh = Mesh(np.array(devs), ("ep",))
    hidden = 16
    # Exact integers in f32/bf16 to catch any rank permutation.
    partials = np.arange(8 * num_tokens * hidden, dtype=np.float32).reshape(
        8, num_tokens, hidden
    )
    # Place distinct per-rank [M, H] tensors across P("ep", None) as global [8*M, H].
    global_in = jnp.asarray(partials.reshape(8 * num_tokens, hidden))
    fn = jax.jit(
        jax.shard_map(
            lambda x: srs.two_stage_reduce_scatter_jax(x, "ep", 8, groups=groups),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
    )
    got = np.asarray(fn(global_in))
    want = partials.sum(axis=0)
    assert got.shape == want.shape
    assert np.array_equal(got, want)

    # Confirm StableHLO lowers to 2 dense/TC reduce_scatter ops and 0 all_reduce ops.
    hlo = fn.lower(global_in).as_text()
    assert hlo.count("stablehlo.reduce_scatter") == 2
    assert hlo.count('_xla_compute_type = "dense"') >= 2
    assert "all_reduce" not in hlo
    assert "all-reduce" not in hlo


@pytest.mark.parametrize("n", [16, 32])
@pytest.mark.parametrize("num_tokens", [16, 32])
def test_two_stage_reduce_scatter_general_exact_rank_order(
    n: int,
    num_tokens: int,
    request: pytest.FixtureRequest,
) -> None:
    devs = _require_cpu_devices(n, request)
    if devs is None:
        return
    if num_tokens % n != 0:
        num_tokens = n
    mesh = Mesh(np.array(devs), ("ep",))
    hidden = 8
    partials = np.arange(n * num_tokens * hidden, dtype=np.float32).reshape(
        n, num_tokens, hidden
    )
    global_in = jnp.asarray(partials.reshape(n * num_tokens, hidden))
    fn = jax.jit(
        jax.shard_map(
            lambda x: srs.two_stage_reduce_scatter_jax(x, "ep", n),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
    )
    got = np.asarray(fn(global_in))
    want = partials.sum(axis=0)
    assert got.shape == want.shape
    assert np.array_equal(got, want)
    hlo = fn.lower(global_in).as_text()
    assert hlo.count("stablehlo.reduce_scatter") == 2
    assert hlo.count('_xla_compute_type = "dense"') >= 2
    assert "all_reduce" not in hlo
    assert "all-reduce" not in hlo


def test_verify_sgrs_pair_topology() -> None:
    # Canonical 8ch (2x2x2), 16ch (2x2x4), and 32ch (2x4x4) with host pairs adjacent.
    canon_8 = [
        (0, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (0, 1, 1),
        (1, 0, 0),
        (1, 1, 0),
        (1, 0, 1),
        (1, 1, 1),
    ]
    assert srs.verify_sgrs_pair_topology(canon_8)[0] is True

    # Non-monotonic host-paired 16-device orders (y=0 vs y=1 intra-host pairs).
    # On 2x2x4, host pairs differ by 2 in device_id: (0,2), (1,3), (4,6), (5,7), ...
    def _c16(dev_id: int) -> tuple[int, int, int]:
        return (dev_id // 8, (dev_id % 4) // 2, (dev_id // 4) % 2 * 2 + dev_id % 2)

    order_222 = [4, 6, 5, 7, 12, 14, 13, 15, 0, 2, 1, 3, 8, 10, 9, 11]
    assert srs.verify_sgrs_pair_topology([_c16(i) for i in order_222])[0] is True
    order_222_b = [8, 10, 9, 11, 12, 14, 13, 15, 0, 2, 1, 3, 4, 6, 5, 7]
    assert srs.verify_sgrs_pair_topology([_c16(i) for i in order_222_b])[0] is True

    # Canonical 32ch (2x4x4) with pairs along the size-2 axis (x=0 vs x=1):
    # Stage 1 runs across two contiguous 4x4 yz-planes.
    canon_32 = [(x, y, z) for y in range(4) for z in range(4) for x in (0, 1)]
    assert srs.verify_sgrs_pair_topology(canon_32)[0] is True

    # Non-planar Stage 1 (pairs split a size-4 axis into {0,2} vs {1,3}) rejects.
    split_32 = [
        (x, y, z)
        for x in range(2)
        for y_base in (0, 2)
        for z in range(4)
        for y in (y_base, y_base + 1)
    ]
    assert srs.verify_sgrs_pair_topology(split_32)[0] is False

    # Reject non-constant Stage 1 plane (pair flipped) and non-1-hop pair.
    flipped = list(canon_8)
    flipped[0], flipped[1] = flipped[1], flipped[0]
    assert srs.verify_sgrs_pair_topology(flipped)[0] is False
    bad_hop = list(canon_8)
    bad_hop[1] = (1, 1, 1)
    assert srs.verify_sgrs_pair_topology(bad_hop)[0] is False


def test_two_stage_reduce_scatter_guards() -> None:
    x = jnp.zeros((8, 4), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="num_devices in"):
        srs.two_stage_reduce_scatter_jax(x, "ep", 4)
    with pytest.raises(ValueError, match="divisible by 8"):
        srs.two_stage_reduce_scatter_jax(jnp.zeros((10, 4)), "ep", 8)
    with pytest.raises(ValueError, match="Expected 2D"):
        srs.two_stage_reduce_scatter_jax(jnp.zeros((8, 4, 2)), "ep", 8)


@pytest.mark.parametrize("hidden", [24, 8192])
def test_three_color_reduce_scatter_tp8_exact_rank_order(
    hidden: int, request: pytest.FixtureRequest
) -> None:
    devs = _require_cpu_devices(8, request)
    if devs is None:
        return
    mesh = Mesh(np.array(devs), ("ep",))
    num_tokens = 16
    rng = np.random.default_rng(0)
    partials = rng.standard_normal((8, num_tokens, hidden)).astype(np.float32)
    global_in = jnp.asarray(partials.reshape(8 * num_tokens, hidden))
    fn = jax.jit(
        jax.shard_map(
            lambda x: srs.three_color_reduce_scatter_jax(x, "ep", 8),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
    )
    got = np.asarray(fn(global_in))
    want = partials.sum(axis=0)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    hlo = fn.lower(global_in).as_text()
    assert hlo.count("stablehlo.reduce_scatter") == 9
    assert hlo.count('_xla_compute_type = "dense"') >= 9
    assert "all_reduce" not in hlo
    assert "all-reduce" not in hlo


def test_three_color_reduce_scatter_tp8_int_exact(
    request: pytest.FixtureRequest,
) -> None:
    devs = _require_cpu_devices(8, request)
    if devs is None:
        return
    mesh = Mesh(np.array(devs), ("ep",))
    partials = np.arange(8 * 16 * 24, dtype=np.float32).reshape(8, 16, 24)
    global_in = jnp.asarray(partials.reshape(8 * 16, 24))
    fn = jax.jit(
        jax.shard_map(
            lambda x: srs.three_color_reduce_scatter_jax(x, "ep", 8),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
    )
    got = np.asarray(fn(global_in))
    assert np.array_equal(got, partials.sum(axis=0))


def test_verify_3color_cube_topology() -> None:
    canon_8 = [
        (0, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (0, 1, 1),
        (1, 0, 0),
        (1, 1, 0),
        (1, 0, 1),
        (1, 1, 1),
    ]
    assert srs.verify_3color_cube_topology(canon_8)[0] is True
    # Permuting axes preserves bijective 3-axis XOR structure.
    permuted = [(z, x, y) for (x, y, z) in canon_8]
    assert srs.verify_3color_cube_topology(permuted)[0] is True
    # Swapping two non-adjacent devices breaks 1-hop axis constancy.
    broken = list(canon_8)
    broken[0], broken[1] = broken[1], broken[0]
    assert srs.verify_3color_cube_topology(broken)[0] is False
    assert srs.verify_3color_cube_topology(canon_8[:4])[0] is False


@pytest.mark.parametrize("n", [8, 16, 32])
@pytest.mark.parametrize("qfmt", ["int8_g128", "fp8_g128"])
@pytest.mark.parametrize("compute_type", ["dense", "auto"])
def test_quantized_all_to_all_rs_accuracy(
    n: int, qfmt: str, compute_type: str, request: pytest.FixtureRequest
) -> None:
    devs = _require_cpu_devices(n, request)
    if devs is None:
        return
    mesh = Mesh(np.array(devs), ("ep",))
    num_tokens = 2 * n
    hidden = 256
    rng = np.random.default_rng(42)
    partials = rng.standard_normal((n, num_tokens, hidden)).astype(np.float32)
    # Inject a zero row and a large-outlier channel in separate 128-groups.
    partials[:, 0, :] = 0.0
    partials[0, 1, 0] = 50.0
    global_in = jnp.asarray(
        partials.reshape(n * num_tokens, hidden), dtype=jnp.bfloat16
    )
    fn = jax.jit(
        jax.shard_map(
            lambda x: srs.quantized_all_to_all_rs_jax(
                x, "ep", n, qfmt=qfmt, compute_type=compute_type
            ),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
    )
    got = np.asarray(fn(global_in), dtype=np.float32)
    want = (
        np.asarray(global_in, dtype=np.float32)
        .reshape(n, num_tokens, hidden)
        .sum(axis=0)
    )
    assert got.shape == (num_tokens, hidden)
    assert fn(global_in).dtype == jnp.bfloat16
    assert np.all(np.isfinite(got))
    assert np.all(got[0] == 0.0)
    cos = float(
        np.dot(got.ravel(), want.ravel())
        / (np.linalg.norm(got.ravel()) * np.linalg.norm(want.ravel()))
    )
    rel_rmse = float(np.linalg.norm(got - want) / np.linalg.norm(want))
    if qfmt == "int8_g128":
        assert cos > 0.9999, f"cos={cos}"
        assert rel_rmse < 0.015, f"rel_rmse={rel_rmse}"
    else:
        assert cos > 0.997, f"cos={cos}"
        assert rel_rmse < 0.07, f"rel_rmse={rel_rmse}"
    hlo = fn.lower(global_in).as_text()
    assert hlo.count("stablehlo.all_to_all") == 1
    assert "all_reduce" not in hlo
    assert "all-reduce" not in hlo
    if compute_type == "dense":
        assert '_xla_compute_type = "dense"' in hlo
    else:
        assert '_xla_compute_type = "dense"' not in hlo


@pytest.mark.parametrize(
    "n,hidden",
    [
        (8, 256),
        (8, 512),
        (8, 8192),
        (16, 256),
        (16, 512),
        (32, 256),
        (32, 512),
    ],
)
def test_quantized_all_to_all_rs_pallas_interpret_parity(
    n: int, hidden: int, request: pytest.FixtureRequest
) -> None:
    devs = _require_cpu_devices(n, request)
    if devs is None:
        return
    mesh = Mesh(np.array(devs), ("ep",))
    # Ensure per-rank m_loc = num_tokens // n is >= 8 (and 16 for N=32) so both
    # Pallas kernels run their tiled path rather than the small-shape fallback.
    num_tokens = 1024 if hidden == 8192 else (16 * n)
    rng = np.random.default_rng(7)
    partials = rng.standard_normal((n, num_tokens, hidden)).astype(np.float32)
    partials[:, 0, :] = 0.0
    partials[0, 1, 0] = 50.0
    partials[1, 2, 129] = -75.0
    global_in = jnp.asarray(
        partials.reshape(n * num_tokens, hidden), dtype=jnp.bfloat16
    )

    pallas_fn = jax.jit(
        jax.shard_map(
            lambda x: srs.quantized_all_to_all_rs_pallas_jax(
                x, "ep", n, compute_type="dense", interpret=True
            ),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
    )
    m_loc = num_tokens // n
    ref_fn = jax.jit(
        jax.shard_map(
            lambda x: srs.unpack_dequant_sum_int8_e8m0_lane_ref(
                jax.lax.all_to_all(
                    srs.quant_pack_int8_e8m0_lane_ref(x).reshape(
                        n, m_loc, hidden + 128
                    ),
                    axis_name="ep",
                    split_axis=0,
                    concat_axis=0,
                    tiled=True,
                ).reshape(num_tokens, hidden + 128),
                n,
                out_dtype=x.dtype,
            ),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
    )
    got_arr = pallas_fn(global_in)
    ref_arr = ref_fn(global_in)
    got = np.asarray(got_arr, dtype=np.float32)
    ref = np.asarray(ref_arr, dtype=np.float32)
    want = (
        np.asarray(global_in, dtype=np.float32)
        .reshape(n, num_tokens, hidden)
        .sum(axis=0)
    )
    assert got_arr.dtype == jnp.bfloat16
    assert got.shape == (num_tokens, hidden)
    assert np.all(np.isfinite(got))
    assert np.all(got[0] == 0.0)
    np.testing.assert_array_equal(got, ref)
    cos = float(
        np.dot(got.ravel(), want.ravel())
        / (np.linalg.norm(got.ravel()) * np.linalg.norm(want.ravel()))
    )
    rel_rmse = float(np.linalg.norm(got - want) / np.linalg.norm(want))
    assert cos > 0.999, f"cos={cos}"
    assert rel_rmse < 0.02, f"rel_rmse={rel_rmse}"
    hlo = pallas_fn.lower(global_in).as_text()
    assert hlo.count("stablehlo.all_to_all") == 1
    assert '_xla_compute_type = "dense"' in hlo
    assert "all_reduce" not in hlo
    assert "all-reduce" not in hlo


def test_build_subgroup_op_wraps_shard_map_with_real_annotations(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    from torch.tpu import pallas

    devs = _require_cpu_devices(8, request)
    if devs is None:
        return
    mesh = Mesh(np.array(devs), ("ep",))
    captured: dict = {}

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        captured["name"] = name
        captured["fn"] = fn
        captured["in_specs"] = input_partition_specs
        captured["out_specs"] = output_partition_specs
        return SimpleNamespace(
            fn=fn,
            register_fake=lambda f: captured.__setitem__("fake", f),
        )

    monkeypatch.setattr(pallas, "jax_op", fake_jax_op)
    monkeypatch.setattr(srs, "_OP_CACHE", {})

    op = srs.build_subgroup_reduce_scatter_op(mesh, "ep")
    assert op is not None
    # Annotations must be real classes (no `from __future__ import annotations`).
    assert captured["fn"].__annotations__["x"] is jax.Array
    assert captured["fn"].__annotations__["return"] is jax.Array
    assert captured["in_specs"] == (P("ep", None),)
    assert captured["out_specs"] == (P("ep", None),)

    partials = np.arange(8 * 8 * 4, dtype=np.float32).reshape(8, 8, 4)
    got = np.asarray(captured["fn"](jnp.asarray(partials.reshape(64, 4))))
    assert np.array_equal(got, partials.sum(axis=0))


def test_qwen3_5_tp_reduce_scatter_dim0_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from vllm_torchtpu.models.vllm import qwen3_5_patch

    calls: list[tuple[str, tuple[int, ...]]] = []
    monkeypatch.setattr(
        qwen3_5_patch,
        "tensor_model_parallel_reduce_scatter",
        lambda x, dim: calls.append(("stock", tuple(x.shape))) or x[: x.shape[0] // 8],
    )
    monkeypatch.setattr(
        qwen3_5_patch,
        "_subgroup_rs_op",
        lambda x: calls.append(("subgroup", tuple(x.shape))) or x[: x.shape[0] // 8],
    )
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_attn_op", None)
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_moe_op", None)
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_prequant_op", None)
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_prefill_cond_op", None)
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_divisor", 8)
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_min_tokens", 0)
    qwen3_5_patch._tp_reduce_scatter_dim0(torch.zeros((16, 4)))
    qwen3_5_patch._tp_reduce_scatter_dim0(torch.zeros((4, 4)))
    qwen3_5_patch._tp_reduce_scatter_dim0(torch.zeros((9, 4)))
    monkeypatch.setattr(qwen3_5_patch, "_subgroup_rs_op", None)
    qwen3_5_patch._tp_reduce_scatter_dim0(torch.zeros((16, 4)))
    assert calls == [
        ("subgroup", (16, 4)),
        ("stock", (4, 4)),
        ("stock", (9, 4)),
        ("stock", (16, 4)),
    ]
    calls.clear()
    qwen3_5_patch.set_subgroup_rs_op(
        lambda x: calls.append(("subgroup16", tuple(x.shape))) or x[: x.shape[0] // 16],
        divisor=16,
    )
    try:
        qwen3_5_patch._tp_reduce_scatter_dim0(torch.zeros((32, 4)))
        qwen3_5_patch._tp_reduce_scatter_dim0(torch.zeros((16, 4)))
        qwen3_5_patch._tp_reduce_scatter_dim0(torch.zeros((24, 4)))
    finally:
        qwen3_5_patch.set_subgroup_rs_op(None)
    assert calls == [
        ("subgroup16", (32, 4)),
        ("subgroup16", (16, 4)),
        ("stock", (24, 4)),
    ]
    calls.clear()
    qwen3_5_patch.set_subgroup_rs_op(
        lambda x: calls.append(("a2a", tuple(x.shape))) or x[: x.shape[0] // 8],
        divisor=8,
        min_tokens=1024,
    )
    try:
        qwen3_5_patch._tp_reduce_scatter_dim0(torch.zeros((512, 4)))
        qwen3_5_patch._tp_reduce_scatter_dim0(torch.zeros((1024, 4)))
    finally:
        qwen3_5_patch.set_subgroup_rs_op(None)
    assert calls == [
        ("stock", (512, 4)),
        ("a2a", (1024, 4)),
    ]


def test_prebuild_routing_moe_shared_rs_defaults_off_and_refuses_bad_configs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(
            dp_size=1,
            is_sequence_parallel=False,
            pcp_size=1,
            skip_final_all_reduce=False,
        )
    )
    assert routing_moe.envs.TPU_MOE_RS_SHARED_FUSE is False
    assert routing_moe.prebuild_routing_moe_shared_rs(layer, "silu") is None

    monkeypatch.setattr(routing_moe.envs, "TPU_MOE_RS_SHARED_FUSE", True)
    monkeypatch.setattr(routing_moe.envs, "TPU_USE_ROUTING_MOE", False)
    with pytest.raises(ValueError, match="TPU_USE_ROUTING_MOE=1"):
        routing_moe.prebuild_routing_moe_shared_rs(layer, "silu")

    monkeypatch.setattr(routing_moe.envs, "TPU_USE_ROUTING_MOE", True)
    monkeypatch.setattr(routing_moe.envs, "TPU_ROUTING_MOE_UNREDUCED", True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        routing_moe.prebuild_routing_moe_shared_rs(layer, "silu")

    monkeypatch.setattr(routing_moe.envs, "TPU_ROUTING_MOE_UNREDUCED", False)
    monkeypatch.setattr(
        routing_moe,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            additional_config={},
            parallel_config=SimpleNamespace(
                data_parallel_size=1,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                tensor_parallel_size=8,
            ),
        ),
    )
    with pytest.raises(ValueError, match="tpu_moe_remote_scatter=true"):
        routing_moe.prebuild_routing_moe_shared_rs(layer, "silu")

    monkeypatch.setattr(
        routing_moe,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            additional_config={"tpu_moe_remote_scatter": True},
            parallel_config=SimpleNamespace(
                data_parallel_size=1,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                tensor_parallel_size=4,
            ),
        ),
    )
    monkeypatch.setattr(
        routing_moe,
        "build_ep_mesh",
        lambda: SimpleNamespace(shape={routing_moe.EP_AXIS_NAME: 4}),
    )
    monkeypatch.setattr(routing_moe, "ep_rank_order", lambda: (0, 1, 2, 3))
    with pytest.raises(ValueError, match="identity TP=EP=8"):
        routing_moe.prebuild_routing_moe_shared_rs(layer, "silu")


def test_moe_runner_unwraps_shared_experts_layer_and_checks_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu.layers.adapter.custom_ops import moe_runner as mr

    calls: list[str] = []

    class _FakeSharedLayer:
        def __init__(self, reduce_results: bool) -> None:
            self.down_proj = SimpleNamespace(reduce_results=reduce_results)

        def __call__(self, x):
            calls.append("shared_layer")
            return x

    class _FakeSharedWrapper:
        def __init__(self, layer) -> None:
            self._layer = layer

        def forward(self, *_a, **_kw):
            raise AssertionError("wrapper.forward must not be called")

    monkeypatch.setattr(mr, "routing_moe_shared_rs_supported", lambda _q: True)
    monkeypatch.setattr(
        mr.moe_routing,
        "route",
        lambda *_a, **_kw: (
            calls.append("route") or (torch.ones(8, 2), torch.zeros(8, 2))
        ),
    )
    monkeypatch.setattr(
        mr,
        "routing_moe_shared_rs",
        lambda _q, _r, x, _w, _i, s: (calls.append("joint") or (x + s)),
    )
    monkeypatch.setattr(
        mr.MoERunner, "forward", lambda self, *a, **kw: calls.append("super") or a[0]
    )

    runner = object.__new__(mr.VllmMoERunner)
    object.__setattr__(
        runner,
        "_shared_experts",
        _FakeSharedWrapper(_FakeSharedLayer(reduce_results=False)),
    )
    object.__setattr__(runner, "gate", None)
    object.__setattr__(
        runner, "moe_config", SimpleNamespace(skip_final_all_reduce=False)
    )
    object.__setattr__(
        runner,
        "routed_experts",
        SimpleNamespace(
            routed_scaling_factor=1.0,
            quant_method=SimpleNamespace(_tpu_topk_weights_float32=False),
        ),
    )
    object.__setattr__(runner, "routed_scaling_factor", 1.0)

    x = torch.ones((8, 4))
    out = runner.forward(x, torch.zeros((8, 8)))
    assert calls == ["shared_layer", "route", "joint"]
    assert torch.equal(out, x * 2)

    # Non-unit runner routed_scaling_factor falls back cleanly.
    calls.clear()
    object.__setattr__(runner, "routed_scaling_factor", 2.5)
    runner.forward(x, torch.zeros((8, 8)))
    assert calls == ["super"]

    # reduce_results=True falls back cleanly.
    calls.clear()
    object.__setattr__(runner, "routed_scaling_factor", 1.0)
    object.__setattr__(
        runner,
        "_shared_experts",
        _FakeSharedWrapper(_FakeSharedLayer(reduce_results=True)),
    )
    runner.forward(x, torch.zeros((8, 8)))
    assert calls == ["super"]
