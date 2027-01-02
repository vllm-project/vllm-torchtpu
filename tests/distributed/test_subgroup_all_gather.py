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
"""CPU unit tests for 16-device 2-stage z->xy 2D subgroup all-gather."""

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

from vllm_torchtpu.distributed import subgroup_all_gather as sag


def _c16(dev_id: int) -> tuple[int, int, int]:
    # Physical 2x2x4 coords matching dev_id = z * 4 + y * 2 + x.
    return (dev_id % 2, (dev_id % 4) // 2, dev_id // 4)


def test_make_ag2d_plan_canonical_and_non_monotonic() -> None:
    canon = [_c16(i) for i in range(16)]
    plan, _ = sag.make_ag2d_plan(canon)
    assert plan is not None
    assert plan.inv_z_order is None
    assert plan.z_groups == (
        (0, 4, 8, 12),
        (1, 5, 9, 13),
        (2, 6, 10, 14),
        (3, 7, 11, 15),
    )
    assert plan.xy_groups == (
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (8, 9, 10, 11),
        (12, 13, 14, 15),
    )

    order_a = [4, 6, 5, 7, 12, 14, 13, 15, 0, 2, 1, 3, 8, 10, 9, 11]
    plan_a, _ = sag.make_ag2d_plan([_c16(i) for i in order_a])
    assert plan_a is not None
    assert plan_a.z_groups[0] == (8, 0, 12, 4)  # z = 0, 1, 2, 3
    assert plan_a.inv_z_order == (1, 3, 0, 2)

    order_b = [8, 10, 9, 11, 12, 14, 13, 15, 0, 2, 1, 3, 4, 6, 5, 7]
    plan_b, _ = sag.make_ag2d_plan([_c16(i) for i in order_b])
    assert plan_b is not None
    assert plan_b.z_groups[0] == (8, 12, 0, 4)

    # Reject wrong device count, mixed z in quad, and mismatched 2x2 order.
    assert sag.make_ag2d_plan(canon[:8])[0] is None
    bad_z = list(canon)
    bad_z[0], bad_z[4] = bad_z[4], bad_z[0]
    assert sag.make_ag2d_plan(bad_z)[0] is None
    bad_order = list(canon)
    bad_order[4], bad_order[5] = bad_order[5], bad_order[4]
    assert sag.make_ag2d_plan(bad_order)[0] is None


_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_RAN_CPU_16: subprocess.CompletedProcess[str] | None = None


def _require_cpu_16(request: pytest.FixtureRequest) -> list[jax.Device] | None:
    global _RAN_CPU_16
    devs = jax.devices("cpu")
    if len(devs) == 16:
        return devs
    if os.environ.get("_VLLM_CPU_CHILD") == "1":
        raise RuntimeError(f"Expected 16 CPU devices in child, got {len(devs)}")
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}=16"]),
        _VLLM_CPU_CHILD="1",
    )
    if request.config.option.keyword or len(request.session.items) <= 4:
        target = f"{__file__}::{request.node.name}"
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=short", target],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
    else:
        if _RAN_CPU_16 is None:
            _RAN_CPU_16 = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", __file__],
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
        proc = _RAN_CPU_16
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-5000:]
    return None


@pytest.mark.parametrize(
    "dev_order",
    [
        list(range(16)),
        [4, 6, 5, 7, 12, 14, 13, 15, 0, 2, 1, 3, 8, 10, 9, 11],
        [8, 10, 9, 11, 12, 14, 13, 15, 0, 2, 1, 3, 4, 6, 5, 7],
    ],
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.int8])
def test_two_stage_all_gather_2d_exact_rank_order(
    dev_order: list[int],
    dtype: jnp.dtype,
    request: pytest.FixtureRequest,
) -> None:
    devs = _require_cpu_16(request)
    if devs is None:
        return
    plan, _ = sag.make_ag2d_plan([_c16(i) for i in dev_order])
    assert plan is not None
    mesh = Mesh(np.array(devs), ("ep",))
    m_loc, k = 8, 16
    raw = (np.arange(16 * m_loc * k) % 101 - 50).reshape(16 * m_loc, k)
    global_in = jnp.asarray(raw, dtype=dtype)
    fn = jax.jit(
        jax.shard_map(
            lambda x: sag.two_stage_all_gather_2d_jax(x, "ep", plan),
            mesh=mesh,
            in_specs=(P("ep", None),),
            out_specs=P("ep", None),
            check_vma=False,
        )
    )
    got = np.asarray(fn(global_in))
    want = np.tile(np.asarray(global_in), (16, 1))
    assert got.shape == want.shape
    assert np.array_equal(got, want)
    hlo = fn.lower(global_in).as_text()
    assert hlo.count("stablehlo.all_gather") == 2
    assert hlo.count('_xla_compute_type = "dense"') >= 2
    assert "all_reduce" not in hlo
    if plan.inv_z_order is None:
        assert "stablehlo.transpose" not in hlo


def test_tp_all_gather_dim0_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, tuple[int, ...]]] = []

    def _stock_ag(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        calls.append(("stock", tuple(x.shape)))
        return x.repeat(16, 1)

    group = SimpleNamespace(world_size=16, all_gather=_stock_ag)
    other_group = SimpleNamespace(world_size=4, all_gather=_stock_ag)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    sag.set_subgroup_ag_op(
        lambda x: calls.append(("ag2d", tuple(x.shape))) or x.repeat(16, 1),
        factor=16,
        min_local_tokens=64,
        min_gathered_bytes=16 * 1024 * 1024,
    )
    try:
        # bf16[512, 8192] gathered = 128 MiB -> ag2d
        sag.tp_all_gather_dim0(torch.zeros((512, 8192), dtype=torch.bfloat16), group)
        # router bf16[512, 512] gathered = 8 MiB < 16 MiB -> stock
        sag.tp_all_gather_dim0(torch.zeros((512, 512), dtype=torch.bfloat16), group)
        # int8[512, 8320] gathered = 65 MiB -> ag2d
        sag.tp_all_gather_dim0(torch.zeros((512, 8320), dtype=torch.int8), group)
        # below min_local_tokens (32 < 64) -> stock
        sag.tp_all_gather_dim0(torch.zeros((32, 8192), dtype=torch.bfloat16), group)
        # wrong group world_size (4 != 16) -> stock
        sag.tp_all_gather_dim0(
            torch.zeros((512, 8192), dtype=torch.bfloat16), other_group
        )
    finally:
        sag.set_subgroup_ag_op(None)
    assert calls == [
        ("ag2d", (512, 8192)),
        ("stock", (512, 512)),
        ("ag2d", (512, 8320)),
        ("stock", (32, 8192)),
        ("stock", (512, 8192)),
    ]


def test_maybe_subgroup_all_gather_dim0_torch_compile_dynamic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under dynamic torch.compile, keep token guards symbolic and skip aux."""
    from torch._dynamo.testing import CompileCounterWithBackend

    from vllm_torchtpu.compilation import shape_variants

    def _fake_op(x: torch.Tensor) -> torch.Tensor:
        return x.repeat(16, 1) + 1.0

    group = SimpleNamespace(
        world_size=16,
        all_gather=lambda x, dim=0: x.repeat(16, 1),
    )
    sag.set_subgroup_ag_op(
        _fake_op,
        factor=16,
        min_local_tokens=64,
        min_gathered_bytes=16 * 1024 * 1024,
    )
    try:
        # 1) Auxiliary compile (can_branch_on_token_count=False) must keep
        # a single dynamic frame and never route to _subgroup_ag_op.
        monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: False)
        aux_counter = CompileCounterWithBackend("eager")
        compiled_aux = torch.compile(
            lambda x: sag.tp_all_gather_dim0(x, group),
            backend=aux_counter,
            dynamic=True,
            fullgraph=True,
        )
        out_aux1 = compiled_aux(torch.zeros((512, 8192), dtype=torch.bfloat16))
        out_aux2 = compiled_aux(torch.zeros((640, 8192), dtype=torch.bfloat16))
        assert out_aux1.shape == (16 * 512, 8192)
        assert out_aux2.shape == (16 * 640, 8192)
        assert bool((out_aux1 == 0).all())
        assert bool((out_aux2 == 0).all())
        assert aux_counter.frame_count == 1

        # 2) Main model compile (can_branch_on_token_count=True) compiles once
        # across dynamic token counts above threshold without concretizing.
        monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)
        main_counter = CompileCounterWithBackend("eager")
        compiled_main = torch.compile(
            lambda x: sag.tp_all_gather_dim0(x, group),
            backend=main_counter,
            dynamic=True,
            fullgraph=True,
        )
        out_big = compiled_main(torch.zeros((512, 8192), dtype=torch.bfloat16))
        out_big2 = compiled_main(torch.zeros((640, 8192), dtype=torch.bfloat16))
        assert out_big.shape == (16 * 512, 8192)
        assert out_big2.shape == (16 * 640, 8192)
        assert bool((out_big == 1).all())
        assert bool((out_big2 == 1).all())
        assert main_counter.frame_count == 1

        out_small = compiled_main(torch.zeros((32, 8192), dtype=torch.bfloat16))
        assert out_small.shape == (16 * 32, 8192)
        assert bool((out_small == 0).all())
    finally:
        sag.set_subgroup_ag_op(None)


def test_build_subgroup_all_gather_op_cache_and_rank_agreement(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    devs = _require_cpu_16(request)
    if devs is None:
        return
    from torch.tpu import pallas

    from vllm_torchtpu.distributed import hier_reduce_scatter as hrs
    from vllm_torchtpu.distributed import pallas_all_gather_3d as pag

    monkeypatch.setattr(sag, "_OP_CACHE", {})
    created: list[str] = []

    def _fake_jax_op(name, fn, **kwargs):
        obj = type(
            "FakeOp", (), {"name": name, "register_fake": lambda self, f: None}
        )()
        created.append(name)
        return obj

    monkeypatch.setattr(pallas, "jax_op", _fake_jax_op)
    mesh = Mesh(np.array(devs), ("ep",))
    coords_a = [_c16(i) for i in range(16)]
    order_b = [4, 6, 5, 7, 12, 14, 13, 15, 0, 2, 1, 3, 8, 10, 9, 11]
    coords_b = [_c16(i) for i in order_b]

    monkeypatch.setattr(
        pag, "resolve_mesh_device_coords", lambda _d: (coords_a, "stub_a")
    )
    op1 = sag.build_subgroup_all_gather_op(mesh, "ep")
    assert op1 is sag.build_subgroup_all_gather_op(mesh, "ep")
    assert len(created) == 1

    monkeypatch.setattr(
        pag, "resolve_mesh_device_coords", lambda _d: (coords_b, "stub_b")
    )
    op2 = sag.build_subgroup_all_gather_op(mesh, "ep")
    assert op2 is not op1
    assert len(created) == 2
    assert created[0] != created[1]

    monkeypatch.setattr(hrs, "agreed_refusal_reason", lambda _r: "ranks disagree")
    assert sag.build_subgroup_all_gather_op(mesh, "ep") is None
