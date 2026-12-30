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
"""Unit tests for single-mesh Gray packed A2A (bidirectional 1-hop ppermute)."""

import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P


def _import_dcp_comm(monkeypatch: pytest.MonkeyPatch):
    if "vllm_torchtpu.compilation.shape_variants" not in sys.modules:
        sv = types.ModuleType("vllm_torchtpu.compilation.shape_variants")
        sv.can_branch_on_token_count = lambda: True  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm_torchtpu.compilation.shape_variants", sv)
    from vllm_torchtpu.distributed import dcp_comm

    return dcp_comm


def _run_in_cpu_child(nodeid_filter: str, num_devices: int) -> None:
    env = os.environ.copy()
    existing_xla = env.get("XLA_FLAGS", "").strip()
    device_flag = f"--xla_force_host_platform_device_count={num_devices}"
    env["XLA_FLAGS"] = f"{existing_xla} {device_flag}".strip()
    env["JAX_PLATFORMS"] = "cpu"
    env["_DCP_GRAY_PACKED_A2A_CHILD"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", __file__, "-k", nodeid_filter],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"CPU child ({num_devices} devices) failed:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_gray_packed_a2a_default_off_and_cache_key() -> None:
    from vllm_torchtpu import envs

    assert envs.TPU_DCP_GRAY_PACKED_A2A is False
    assert envs.TPU_DCP_Q_AG_DIM0 is False
    src = (
        Path(__file__).resolve().parents[2]
        / "src/vllm_torchtpu/platforms/tpu_platform.py"
    )
    text = src.read_text()
    assert '"TPU_DCP_GRAY_PACKED_A2A"' in text
    assert '"TPU_DCP_Q_AG_DIM0"' in text


@pytest.mark.parametrize(
    "dcp_size,gray_order",
    [
        (4, (0, 1, 3, 2)),
        (8, (0, 1, 2, 3, 7, 6, 5, 4)),
    ],
)
def test_gray_packed_a2a_single_mesh_ppermute_parity(
    monkeypatch: pytest.MonkeyPatch,
    dcp_size: int,
    gray_order: tuple[int, ...],
) -> None:
    devs = jax.devices("cpu")
    if len(devs) < dcp_size:
        assert not os.environ.get("_DCP_GRAY_PACKED_A2A_CHILD"), (
            f"expected >= {dcp_size} CPU devices, got {len(devs)}"
        )
        _run_in_cpu_child(
            f"test_gray_packed_a2a_single_mesh_ppermute_parity[{dcp_size}-",
            dcp_size,
        )
        return

    dcp_comm = _import_dcp_comm(monkeypatch)
    mesh = Mesh(np.array(devs[:dcp_size]).reshape(1, dcp_size), ("dcp_lane", "dcp"))
    rng = np.random.default_rng(7)
    t_tok, h_tot, d_dim = 16, dcp_size * 4, 128
    out_rank = jnp.asarray(
        rng.standard_normal((dcp_size, t_tok, h_tot, d_dim)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    lse_rank = jnp.asarray(
        rng.standard_normal((dcp_size, t_tok, h_tot)).astype(np.float32),
        dtype=jnp.float32,
    )
    go = np.array(gray_order, dtype=np.int32)
    out_gray = out_rank.reshape(dcp_size, t_tok, dcp_size, 4, d_dim)[
        :, :, go, :, :
    ].reshape(dcp_size, t_tok, h_tot, d_dim)
    lse_gray = lse_rank.reshape(dcp_size, t_tok, dcp_size, 4)[:, :, go, :].reshape(
        dcp_size, t_tok, h_tot
    )

    sh_out = NamedSharding(mesh, P(("dcp_lane", "dcp"), None, None))
    sh_lse = NamedSharding(mesh, P(("dcp_lane", "dcp"), None))
    out_r = jax.device_put(out_rank.reshape(dcp_size * t_tok, h_tot, d_dim), sh_out)
    lse_r = jax.device_put(lse_rank.reshape(dcp_size * t_tok, h_tot), sh_lse)
    out_g = jax.device_put(out_gray.reshape(dcp_size * t_tok, h_tot, d_dim), sh_out)
    lse_g = jax.device_put(lse_gray.reshape(dcp_size * t_tok, h_tot), sh_lse)

    fn_ref = jax.jit(
        jax.shard_map(
            lambda o, lse_t: dcp_comm._gray_packed_a2a_merge_local(
                o, lse_t, dcp_axis="dcp", gray_order=None
            ),
            mesh=mesh,
            in_specs=(
                P(("dcp_lane", "dcp"), None, None),
                P(("dcp_lane", "dcp"), None),
            ),
            out_specs=(
                P(("dcp_lane", "dcp"), None, None),
                P(("dcp_lane", "dcp"), None),
            ),
            check_vma=False,
        )
    )
    fn_gray = jax.jit(
        jax.shard_map(
            lambda o, lse_t, g=gray_order: dcp_comm._gray_packed_a2a_merge_local(
                o, lse_t, dcp_axis="dcp", gray_order=g
            ),
            mesh=mesh,
            in_specs=(
                P(("dcp_lane", "dcp"), None, None),
                P(("dcp_lane", "dcp"), None),
            ),
            out_specs=(
                P(("dcp_lane", "dcp"), None, None),
                P(("dcp_lane", "dcp"), None),
            ),
            check_vma=False,
        )
    )
    ref_o, ref_l = fn_ref(out_r, lse_r)
    got_o, got_l = fn_gray(out_g, lse_g)
    assert np.array_equal(
        np.asarray(ref_o.view(jnp.uint16)), np.asarray(got_o.view(jnp.uint16))
    )
    assert float(jnp.max(jnp.abs(ref_l - got_l))) <= 1e-6
    hlo = fn_gray.lower(out_g, lse_g).as_text()
    assert "collective_permute" in hlo
    assert "all_to_all" not in hlo


def test_prebuild_gray_packed_a2a_op_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dcp_comm = _import_dcp_comm(monkeypatch)
    monkeypatch.setattr(dcp_comm, "_GRAY_PACKED_A2A_OP_CACHE", {})

    # Unsupported world size returns None.
    assert dcp_comm.prebuild_gray_packed_a2a_op(SimpleNamespace(world_size=2)) is None

    # Missing 3D device.coords raises RuntimeError.
    bad_mesh = SimpleNamespace(
        devices=np.array([SimpleNamespace(coords=None) for _ in range(4)], dtype=object)
    )
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.dcp.get_or_create_dcp_mesh", lambda: bad_mesh
    )
    with pytest.raises(RuntimeError, match="device.coords"):
        dcp_comm.prebuild_gray_packed_a2a_op(
            SimpleNamespace(world_size=4, ranks=(0, 1, 2, 3))
        )

    # Non-uniform lane orders across DCP lanes skip cleanly.
    non_uniform_coords = [
        (0, 0, 0),
        (0, 1, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 2, 0),
        (1, 2, 0),
        (0, 3, 0),
        (1, 3, 0),
    ]
    non_uniform_mesh = SimpleNamespace(
        devices=np.array(
            [SimpleNamespace(coords=c) for c in non_uniform_coords], dtype=object
        )
    )
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.dcp.get_or_create_dcp_mesh", lambda: non_uniform_mesh
    )
    assert (
        dcp_comm.prebuild_gray_packed_a2a_op(
            SimpleNamespace(world_size=4, ranks=(0, 1, 2, 3))
        )
        is None
    )

    # Uniform 2x2 plane builds and caches the jax_op.
    uniform_coords = [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0)]
    uniform_mesh = Mesh(
        np.array(jax.devices("cpu") * 4)[:4].reshape(1, 4), ("dcp_lane", "dcp")
    )
    fake_devices = np.array(
        [SimpleNamespace(coords=c) for c in uniform_coords], dtype=object
    )
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.dcp.get_or_create_dcp_mesh",
        lambda: SimpleNamespace(
            devices=fake_devices, axis_names=uniform_mesh.axis_names
        ),
    )
    built_ops: list[tuple[str, tuple[int, ...]]] = []

    def _fake_build(mesh, dcp_size, lane_axis, dcp_axis, ranks, gray_order):
        built_ops.append((f"{lane_axis}/{dcp_axis}", gray_order))
        return lambda o, lse_t: (
            o[:, : o.shape[1] // dcp_size],
            lse_t[:, : lse_t.shape[1] // dcp_size],
        )

    monkeypatch.setattr(dcp_comm, "_build_gray_packed_a2a_op", _fake_build)
    op = dcp_comm.prebuild_gray_packed_a2a_op(
        SimpleNamespace(world_size=4, ranks=(0, 1, 2, 3))
    )
    assert op is not None
    assert built_ops == [("dcp_lane/dcp", (0, 1, 3, 2))]

    # Both fallback paths (T > max_tokens and unsupported dtype) route through
    # fallback_group and forward rs_dtype, weight_in_out_dtype, and rank_tensor.
    fb_calls: list[tuple[object, torch.dtype | None, bool, torch.Tensor | None]] = []

    def _fake_ag_rs(
        out,
        lse,
        grp,
        return_lse=False,
        rs_dtype=None,
        weight_in_out_dtype=False,
        rank_tensor=None,
    ):
        fb_calls.append((grp, rs_dtype, weight_in_out_dtype, rank_tensor))
        return out[:, :2], lse[:, :2]

    monkeypatch.setattr(dcp_comm, "cp_lse_ag_out_rs", _fake_ag_rs)
    dcp_grp = SimpleNamespace(world_size=4, rank_in_group=1)
    gray_grp = SimpleNamespace(world_size=4, rank_in_group=2)
    rank_t = torch.tensor([2], dtype=torch.int32)
    out_big = torch.ones((260, 8, 16), dtype=torch.bfloat16)
    lse_big = torch.zeros((260, 8), dtype=torch.float32)
    res_o, res_l = dcp_comm.cp_lse_gray_packed_a2a(
        out_big,
        lse_big,
        dcp_grp,
        prebuilt_op=op,
        rs_dtype=torch.bfloat16,
        weight_in_out_dtype=True,
        fallback_group=gray_grp,
        rank_tensor=rank_t,
    )
    assert res_o.shape == (260, 2, 16)
    assert res_l.shape == (260, 2)
    assert fb_calls == [(gray_grp, torch.bfloat16, True, rank_t)]

    fb_calls.clear()
    out_f32 = torch.ones((16, 8, 16), dtype=torch.float32)
    lse_bf16 = torch.zeros((16, 8), dtype=torch.bfloat16)
    dcp_comm.cp_lse_gray_packed_a2a(
        out_f32,
        lse_bf16,
        dcp_grp,
        prebuilt_op=op,
        rs_dtype=torch.bfloat16,
        weight_in_out_dtype=True,
        fallback_group=gray_grp,
        rank_tensor=rank_t,
    )
    assert fb_calls == [(gray_grp, torch.bfloat16, True, rank_t)]
