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
"""CPU & TPU-export unit tests for fused 3D open-line Pallas all-reduce."""

import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax import export
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.distributed import pallas_all_gather_3d as pag
from vllm_torchtpu.distributed import pallas_all_reduce_3d as par
from vllm_torchtpu.distributed import pallas_reduce_scatter_3d as prs
from vllm_torchtpu.distributed import tpu_communicator as comm


def _coords(n: int, extents: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    ex, ey, ez = extents
    return [(i % ex, (i // ex) % ey, i // (ex * ey)) for i in range(n)]


_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"


def _require_cpu_devices(
    n: int, request: pytest.FixtureRequest
) -> list[jax.Device] | None:
    devs = jax.devices("cpu")
    if len(devs) == n:
        return devs
    if os.environ.get("_VLLM_CPU_CHILD") == "1":
        raise RuntimeError(f"Expected {n} CPU devices in child, got {len(devs)}")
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
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            f"{__file__}::{request.node.name}",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-5000:]
    return None


@pytest.mark.parametrize(
    "n,extents,m_total,h",
    [
        (8, (2, 2, 2), 512, 1536),
        (8, (2, 2, 2), 512, 8192),
        (16, (2, 2, 4), 512, 3072),
        (16, (2, 2, 4), 512, 8192),
        (32, (2, 4, 4), 512, 8192),
    ],
)
def test_pallas_3d_all_reduce_tpu_export(
    n: int,
    extents: tuple[int, int, int],
    m_total: int,
    h: int,
    request: pytest.FixtureRequest,
) -> None:
    devs = _require_cpu_devices(n, request)
    if devs is None:
        return
    coords = _coords(n, extents)
    rs_plan, reason_rs = prs.make_rs3d_plan(coords)
    assert rs_plan is not None, reason_rs
    mesh = Mesh(np.array(devs), ("ep",))
    sharded = jax.shard_map(
        lambda x: par.pallas_3d_all_reduce_jax(x, "ep", rs_plan),
        mesh=mesh,
        in_specs=(P(None, None),),
        out_specs=P(None, None),
        check_vma=False,
    )
    exp = export.export(jax.jit(sharded), platforms=("tpu",))(
        jax.ShapeDtypeStruct((m_total, h), jnp.bfloat16)
    )
    assert exp.out_avals[0].shape == (m_total, h)
    assert f"pallas_3d_ar_bf16_n{n}" in exp.mlir_module()


def test_pallas_3d_all_reduce_unaligned_fallback(
    request: pytest.FixtureRequest,
) -> None:
    devs = _require_cpu_devices(8, request)
    if devs is None:
        return
    coords = _coords(8, (2, 2, 2))
    rs_plan, _ = prs.make_rs3d_plan(coords)
    assert rs_plan is not None
    mesh = Mesh(np.array(devs), ("ep",))
    partials = np.arange(8 * 16 * 64, dtype=np.float32).reshape(8, 16, 64)
    sharded = jax.shard_map(
        lambda x: par.pallas_3d_all_reduce_jax(x, "ep", rs_plan),
        mesh=mesh,
        in_specs=(P("ep", None),),
        out_specs=P(None, None),
        check_vma=False,
    )
    # Leading dim 128 on 8 devices -> m_loc=16, h=64 (not % 128) -> lax.psum.
    got = np.asarray(jax.jit(sharded)(jnp.asarray(partials.reshape(128, 64))))
    assert np.allclose(got, partials.sum(axis=0))


def test_build_pallas_3d_all_reduce_op_contract(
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
        op = SimpleNamespace(
            name=name,
            fn=fn,
            register_fake=lambda f: captured.__setitem__("fake", f),
        )
        return op

    monkeypatch.setattr(pallas, "jax_op", fake_jax_op)
    monkeypatch.setattr(par, "_AR_OP_CACHE", {})
    monkeypatch.setattr(
        pag,
        "resolve_mesh_device_coords",
        lambda _devs: (_coords(8, (2, 2, 2)), "mock"),
    )

    op = par.build_pallas_3d_all_reduce_op(mesh, "ep")
    assert op is not None
    assert captured["name"] == "pallas::pallas_3d_ar_bf16_tp8"
    assert captured["in_specs"] == (P(None, None),)
    assert captured["out_specs"] == (P(None, None),)
    assert captured["fn"].__annotations__["x"] is jax.Array
    assert captured["fn"].__annotations__["return"] is jax.Array
    fake_out = captured["fake"](torch.empty((512, 8192), dtype=torch.bfloat16))
    assert fake_out.shape == (512, 8192)
    assert fake_out.dtype == torch.bfloat16


def test_pallas_3d_all_reduce_collective_id_no_collision() -> None:
    ag_ids = {
        pag._COLLECTIVE_ID,
        pag._COLLECTIVE_ID_BF16,
        pag._COLLECTIVE_ID_DC_S8,
        pag._COLLECTIVE_ID_DC_BF16,
    }
    rs_ids = {prs._COLLECTIVE_ID}
    assert par._COLLECTIVE_ID == 24
    assert par._COLLECTIVE_ID not in ag_ids | rs_ids


def test_set_pallas_3d_ar_op_rejects_collapsed_range() -> None:
    try:
        with pytest.raises(ValueError, match="TPU_PALLAS_3D_AR_MIN_TOKENS"):
            comm.set_pallas_3d_ar_op(
                lambda x: x, (0, 1, 2, 3, 4, 5, 6, 7), min_tokens=512, max_tokens=512
            )
    finally:
        comm.set_pallas_3d_ar_op(None)


def test_tpu_communicator_pallas_3d_ar_dispatch_and_destroy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def init(instance, *args, **kwargs):
        instance.use_all2all = False
        instance.ranks = list(range(8))

    monkeypatch.setattr(comm.DeviceCommunicatorBase, "__init__", init)
    base_ar = Mock(side_effect=lambda x: x + 1)
    monkeypatch.setattr(comm.DeviceCommunicatorBase, "all_reduce", base_ar)
    monkeypatch.setattr(comm, "_model_all_reduce", None)

    c = comm.TpuDeviceCommunicator()
    ar_calls: list[tuple[int, ...]] = []
    comm.set_pallas_3d_ar_op(
        lambda x: (ar_calls.append(tuple(x.shape)), x * 2)[1],
        tuple(range(8)),
        min_tokens=257,
        max_tokens=512,
    )
    try:
        # Eligible: 2D bfloat16, H % 128 == 0, 257 <= M <= 512, M % 64 == 0.
        x_ok = torch.ones((512, 256), dtype=torch.bfloat16)
        out_ok = c.all_reduce(x_ok)
        assert torch.equal(out_ok, x_ok * 2)
        assert ar_calls == [(512, 256)]
        base_ar.assert_not_called()

        # Out-of-bounds M, wrong dtype, wrong H alignment -> stock all_reduce.
        for x_bad in (
            torch.ones((256, 256), dtype=torch.bfloat16),
            torch.ones((512, 256), dtype=torch.float32),
            torch.ones((512, 192), dtype=torch.bfloat16),
            torch.ones((300, 256), dtype=torch.bfloat16),
        ):
            _ = c.all_reduce(x_bad)
        assert ar_calls == [(512, 256)]
        assert base_ar.call_count == 4

        # destroy() clears _pallas_3d_ar_op.
        monkeypatch.setattr(comm.DeviceCommunicatorBase, "destroy", lambda self: None)
        c.destroy()
        _ = c.all_reduce(x_ok)
        assert base_ar.call_count == 5
    finally:
        comm.set_pallas_3d_ar_op(None)
