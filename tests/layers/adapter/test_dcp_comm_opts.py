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
"""Unit tests for opt-in packed all_to_all GQA DCP merge."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from vllm.compilation import backends as vllm_compilation_backends
from vllm.config import (
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_torchtpu.additional_config_flags import (
    DCP_COMM_PACKED_A2A_KEY,
    additional_config_bool,
)
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed import dcp_comm
from vllm_torchtpu.kernels.experimental.batched_rpa.configs import AttentionScope
from vllm_torchtpu.layers.adapter import attention, cp_attention
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_CHILD_TIMEOUT_S = 180


class _FakeDcpGroup:
    def __init__(
        self,
        world_size: int,
        rank: int,
        outputs: list[torch.Tensor],
        lses: list[torch.Tensor],
        ranks: tuple[int, ...] | None = None,
    ) -> None:
        self.world_size = world_size
        self.rank_in_group = rank
        self.ranks = (
            tuple(range(world_size)) if ranks is None else tuple(int(r) for r in ranks)
        )
        self._outputs = outputs
        self._lses = lses
        self.rs_dtypes: list[torch.dtype] = []

    def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        assert dim == 0
        return torch.stack([t.to(torch.float32) for t in self._lses], dim=0)

    def reduce_scatter(self, x: torch.Tensor, dim: int = 1) -> torch.Tensor:
        self.rs_dtypes.append(x.dtype)
        heads = x.shape[dim] // self.world_size
        start = self.rank_in_group * heads
        total = torch.zeros_like(x, dtype=torch.float32)
        for r in range(self.world_size):
            g = _FakeDcpGroup(self.world_size, r, self._outputs, self._lses)
            w, _ = dcp_comm.weight_by_lse(self._outputs[r], self._lses[r], g)
            total = total + w.to(x.dtype).to(torch.float32)
        return total[:, start : start + heads].to(x.dtype)


def _spawn_cpu_4dev(mode: str, *extra: str) -> None:
    """Run multi-device JAX checks in a clean 4-device CPU subprocess."""
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}=4"]),
    )
    proc = subprocess.run(
        [sys.executable, __file__, mode, *extra],
        env=env,
        capture_output=True,
        text=True,
        timeout=_CHILD_TIMEOUT_S,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]


def _run_shard_map_parity_suite(lane_size: int, dcp_size: int) -> None:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    world = lane_size * dcp_size
    mesh = Mesh(
        np.array(jax.devices()[:world]).reshape(lane_size, dcp_size),
        ("lane", "dcp"),
    )
    ps_o = P(("lane", "dcp"), None, None)
    ps_l = P(("lane", "dcp"), None)
    fn = jax.jit(
        jax.shard_map(
            lambda out, lse_t: dcp_comm._packed_a2a_merge_local(
                out, lse_t, dcp_axis="dcp"
            ),
            mesh=mesh,
            in_specs=(ps_o, ps_l),
            out_specs=(ps_o, ps_l),
            check_vma=False,
        )
    )

    h_local = 4
    for d_dim in (128, 256):
        h_tot = h_local * dcp_size
        t_lens = (1, 3, 16, 32, 64, 192, 256, 512) if d_dim == 128 else (1, 64, 256)
        for lse_dtype in (torch.bfloat16, torch.float32):
            for t_len in t_lens:
                gen = torch.Generator().manual_seed(
                    99 + lane_size * 10 + dcp_size + d_dim + t_len
                )
                # Distinct partials per (lane, dcp) rank so cross-lane leakage fails.
                outs_all = torch.randn(
                    (world, t_len, h_tot, d_dim), generator=gen, dtype=torch.bfloat16
                )
                lses_all = torch.randn(
                    (world, t_len, h_tot), generator=gen, dtype=lse_dtype
                )
                # Exercise zero-weight NaN partial safety + extreme LSE shift:
                # - token 0: rank 0 of each lane has -inf LSE and NaN output
                # - token 1 (when t_len > 1): all ranks have -inf LSE and NaN output
                for lane in range(lane_size):
                    outs_all[lane * dcp_size, 0] = float("nan")
                    lses_all[lane * dcp_size, 0] = float("-inf")
                    if dcp_size > 1:
                        lses_all[lane * dcp_size + 1, 0] += 200.0
                    if t_len > 1:
                        for r in range(dcp_size):
                            outs_all[lane * dcp_size + r, 1] = float("nan")
                            lses_all[lane * dcp_size + r, 1] = float("-inf")

                j_outs = jnp.asarray(
                    outs_all.reshape(world * t_len, h_tot, d_dim).float().numpy()
                ).astype(jnp.bfloat16)
                j_lses = jnp.asarray(
                    lses_all.reshape(world * t_len, h_tot).float().numpy()
                ).astype(jnp.bfloat16 if lse_dtype == torch.bfloat16 else jnp.float32)

                # Verify 8-row alignment padding (including lse_rows > 8 at t_len=512,
                # d_dim=128) and the 3D packed tensor shape in the lowered HLO.
                rows = h_local * t_len
                o_rows = (rows + 7) // 8 * 8
                lse_words = 1 if lse_dtype == torch.bfloat16 else 2
                lse_rows = ((rows * lse_words + d_dim - 1) // d_dim + 7) // 8 * 8
                if (lane_size, dcp_size) == (2, 2) and (
                    (d_dim == 256 and t_len in (1, 64))
                    or (d_dim == 128 and t_len in (3, 512))
                ):
                    hlo = fn.lower(j_outs, j_lses).as_text()
                    assert f"tensor<{dcp_size}x{o_rows + lse_rows}x{d_dim}xbf16>" in hlo
                    assert f"x{t_len * h_local * d_dim}xbf16" not in hlo

                got_o, got_l = fn(j_outs, j_lses)
                got_o = torch.from_numpy(np.asarray(got_o.astype(jnp.float32))).reshape(
                    world, t_len, h_local, d_dim
                )
                got_l = torch.from_numpy(np.asarray(got_l)).reshape(
                    world, t_len, h_local
                )

                for lane in range(lane_size):
                    lane_o = [outs_all[lane * dcp_size + r] for r in range(dcp_size)]
                    lane_l = [lses_all[lane * dcp_size + r] for r in range(dcp_size)]
                    for r in range(dcp_size):
                        g_ref = _FakeDcpGroup(dcp_size, r, lane_o, lane_l)
                        out_ref, lse_ref = dcp_comm.cp_lse_ag_out_rs(
                            lane_o[r], lane_l[r], g_ref, return_lse=True, rs_dtype=None
                        )
                        idx = lane * dcp_size + r
                        mask = torch.ones((t_len,), dtype=torch.bool)
                        if t_len > 1:
                            assert torch.all(got_o[idx, 1] == 0)
                            assert torch.all(torch.isneginf(got_l[idx, 1]))
                            mask[1] = False
                        torch.testing.assert_close(
                            got_l[idx, mask], lse_ref[mask], rtol=1e-5, atol=1e-5
                        )
                        diff = (got_o[idx, mask] - out_ref[mask].float()).abs()
                        assert torch.isfinite(got_o[idx, mask]).all()
                        assert diff.max().item() < 0.03


def _run_prebuild_cache_keying_case() -> None:
    import jax
    import numpy as np
    from jax.sharding import Mesh

    from vllm_torchtpu.distributed import dcp

    assert dcp_comm.prebuild_packed_a2a_op(None) is None
    assert dcp_comm.prebuild_packed_a2a_op(_FakeDcpGroup(1, 0, [], [])) is None

    devices = np.array(jax.devices()[:4])
    mesh_cp2_a = Mesh(
        devices.reshape(2, 2), (dcp.DCP_LANE_AXIS_NAME, dcp.DCP_AXIS_NAME)
    )
    mesh_cp2_b = Mesh(
        devices[::-1].reshape(2, 2), (dcp.DCP_LANE_AXIS_NAME, dcp.DCP_AXIS_NAME)
    )
    mesh_cp4 = Mesh(devices.reshape(1, 4), (dcp.DCP_LANE_AXIS_NAME, dcp.DCP_AXIS_NAME))

    dcp_comm._PACKED_A2A_OP_CACHE.clear()
    current_mesh = mesh_cp2_a
    original_get_mesh = dcp.get_or_create_dcp_mesh
    dcp.get_or_create_dcp_mesh = lambda: current_mesh
    try:
        g01 = _FakeDcpGroup(2, 0, [], [], ranks=(0, 1))
        op01 = dcp_comm.prebuild_packed_a2a_op(g01)
        assert op01 is not None
        assert dcp_comm.prebuild_packed_a2a_op(g01) is op01

        # Distinct ranks key must not reuse op01.
        g23 = _FakeDcpGroup(2, 0, [], [], ranks=(2, 3))
        op23 = dcp_comm.prebuild_packed_a2a_op(g23)
        assert op23 is not None and op23 is not op01

        # Distinct mesh object must not reuse op01.
        current_mesh = mesh_cp2_b
        op01_b = dcp_comm.prebuild_packed_a2a_op(g01)
        assert op01_b is not None and op01_b is not op01

        # Distinct dcp_size must not reuse op01.
        current_mesh = mesh_cp4
        g_cp4 = _FakeDcpGroup(4, 0, [], [], ranks=(0, 1, 2, 3))
        op_cp4 = dcp_comm.prebuild_packed_a2a_op(g_cp4)
        assert op_cp4 is not None and op_cp4 is not op01

        # Invoke real prebuilt ops under FakeTensorMode with a symbolic token
        # dimension to exercise registered fake shapes and dtypes.
        from torch._dynamo.source import LocalSource
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import (
            DimDynamic,
            ShapeEnv,
            StatelessSymbolicContext,
        )

        shape_env = ShapeEnv()
        mode = FakeTensorMode(shape_env=shape_env)
        for op, dcp_size, h_tot in ((op01, 2, 8), (op_cp4, 4, 24)):
            for lse_dtype in (torch.float32, torch.bfloat16):
                real_out = torch.empty((16, h_tot, 256), dtype=torch.bfloat16)
                with mode:
                    out_fake = mode.from_tensor(
                        real_out,
                        symbolic_context=StatelessSymbolicContext(
                            dynamic_sizes=[
                                DimDynamic.DYNAMIC,
                                DimDynamic.STATIC,
                                DimDynamic.STATIC,
                            ]
                        ),
                        source=LocalSource(f"out_cp{dcp_size}_{lse_dtype}"),
                    )
                    sym_t = out_fake.shape[0]
                    assert isinstance(sym_t, torch.SymInt)
                    lse_fake = torch.empty((sym_t, h_tot), dtype=lse_dtype)
                    merged_out, merged_lse = op(out_fake, lse_fake)
                    assert merged_out.shape == (sym_t, h_tot // dcp_size, 256)
                    assert merged_lse.shape == (sym_t, h_tot // dcp_size)
                    assert merged_out.dtype == out_fake.dtype
                    assert merged_lse.dtype == torch.float32
    finally:
        dcp.get_or_create_dcp_mesh = original_get_mesh


@pytest.mark.parametrize("lane_size,dcp_size", [(2, 2), (1, 4)])
def test_packed_a2a_jax_shard_map_matches_reference(
    lane_size: int, dcp_size: int
) -> None:
    _spawn_cpu_4dev("parity", str(lane_size), str(dcp_size))


def test_packed_a2a_prebuild_cache_keying() -> None:
    _spawn_cpu_4dev("prebuild_keying")


def _assert_fallback_forwarding(
    monkeypatch,
    out: torch.Tensor,
    lse_t: torch.Tensor,
    group: _FakeDcpGroup,
    *,
    prebuilt_op,
    max_tokens: int,
    alt_rs_dtype: torch.dtype,
) -> None:
    seen_out_dtypes: list[torch.dtype | None] = []
    real_weight = dcp_comm.weight_by_lse

    def _spy_weight(*args, **kwargs):
        # _FakeDcpGroup.reduce_scatter creates temporary groups to recompute
        # the reference sum; record only cp_lse_ag_out_rs's call on `group`.
        if len(args) >= 3 and args[2] is group:
            seen_out_dtypes.append(kwargs.get("out_dtype"))
        return real_weight(*args, **kwargs)

    monkeypatch.setattr(dcp_comm, "weight_by_lse", _spy_weight)
    start_idx = len(group.rs_dtypes)
    dcp_comm.cp_lse_packed_a2a(
        out, lse_t, group, prebuilt_op=prebuilt_op, max_tokens=max_tokens
    )
    dcp_comm.cp_lse_packed_a2a(
        out,
        lse_t,
        group,
        prebuilt_op=prebuilt_op,
        max_tokens=max_tokens,
        rs_dtype=alt_rs_dtype,
    )
    dcp_comm.cp_lse_packed_a2a(
        out,
        lse_t,
        group,
        prebuilt_op=prebuilt_op,
        max_tokens=max_tokens,
        rs_dtype=out.dtype,
        weight_in_out_dtype=False,
    )
    dcp_comm.cp_lse_packed_a2a(
        out,
        lse_t,
        group,
        prebuilt_op=prebuilt_op,
        max_tokens=max_tokens,
        rs_dtype=out.dtype,
        weight_in_out_dtype=True,
    )
    assert group.rs_dtypes[start_idx:] == [
        torch.float32,
        alt_rs_dtype,
        out.dtype,
        out.dtype,
    ]
    assert seen_out_dtypes == [None, None, None, out.dtype]


def test_packed_a2a_no_lazy_forward_registration(monkeypatch) -> None:
    from vllm_torchtpu.distributed import dcp

    group = _FakeDcpGroup(2, 0, [], [], ranks=(0, 1))
    monkeypatch.setattr(
        dcp,
        "get_or_create_dcp_mesh",
        lambda: (_ for _ in ()).throw(AssertionError("lazy mesh lookup")),
    )
    monkeypatch.setattr(
        dcp_comm,
        "_build_packed_a2a_op",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("lazy op build")),
    )
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def stub_op(
        out: torch.Tensor, lse_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append((tuple(out.shape), tuple(lse_t.shape)))
        return out[:, :4], lse_t[:, :4]

    out, lse = dcp_comm.cp_lse_packed_a2a(
        torch.zeros(8, 8, 256, dtype=torch.bfloat16),
        torch.zeros(8, 8, dtype=torch.float32),
        group,
        prebuilt_op=stub_op,
    )
    assert calls == [((8, 8, 256), (8, 8))]
    assert out.shape == (8, 4, 256)
    assert lse.shape == (8, 4)

    # Missing prebuilt_op falls back cleanly, defaulting to float32 and
    # forwarding explicit rs_dtype and weight_in_out_dtype.
    g_fb = _FakeDcpGroup(
        2,
        0,
        [torch.zeros(4, 8, 256, dtype=torch.bfloat16)] * 2,
        [torch.zeros(4, 8)] * 2,
    )
    _assert_fallback_forwarding(
        monkeypatch,
        torch.zeros(4, 8, 256, dtype=torch.bfloat16),
        torch.zeros(4, 8, dtype=torch.float32),
        g_fb,
        prebuilt_op=None,
        max_tokens=512,
        alt_rs_dtype=torch.float16,
    )


def test_packed_a2a_dynamic_token_branching_and_shape_variants(monkeypatch) -> None:
    captured_graphs: list[torch.fx.GraphModule] = []

    def _capture_backend(gm, _example_inputs):
        captured_graphs.append(gm)
        return gm

    def _make_group() -> _FakeDcpGroup:
        return _FakeDcpGroup(
            2,
            0,
            [torch.zeros(1, 8, 256, dtype=torch.bfloat16)] * 2,
            [torch.zeros(1, 8, dtype=torch.float32)] * 2,
        )

    @torch.library.custom_op("test_dcp_comm::packed_stub", mutates_args=())
    def _packed_stub(
        out: torch.Tensor, lse_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return out[:, :4].clone(), lse_t[:, :4].clone()

    @_packed_stub.register_fake
    def _(out: torch.Tensor, lse_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty(
                (out.shape[0], 4, out.shape[2]), dtype=out.dtype, device=out.device
            ),
            torch.empty((lse_t.shape[0], 4), dtype=torch.float32, device=lse_t.device),
        )

    def _fn_with_group(
        out: torch.Tensor, lse_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = _FakeDcpGroup(2, 0, [out, out], [lse_t, lse_t])
        return dcp_comm.cp_lse_packed_a2a(
            out, lse_t, g, prebuilt_op=_packed_stub, max_tokens=512
        )

    # 1. Outside warmup (auxiliary compile): falls back with zero token guards.
    captured_graphs.clear()
    compiled_aux = torch.compile(_fn_with_group, backend=_capture_backend, dynamic=True)
    o64 = torch.zeros(64, 8, 256, dtype=torch.bfloat16)
    l64 = torch.zeros(64, 8, dtype=torch.float32)
    compiled_aux(o64, l64)
    assert len(captured_graphs) == 1
    aux_env = shape_variants.trace_shape_env(captured_graphs[0])
    assert shape_variants.unsupported_reason(aux_env, 64) is None
    assert shape_variants.unsupported_reason(aux_env, 8192) is None
    assert "test_dcp_comm.packed_stub" not in captured_graphs[0].code

    # 2. Inside backbone warmup, small bucket (64) selects packed_stub and
    #    leaves large buckets (1024, 8192) refused for retrace.
    with shape_variants.warmup():
        captured_graphs.clear()
        compiled_small = torch.compile(
            _fn_with_group, backend=_capture_backend, dynamic=True
        )
        compiled_small(o64, l64)
        assert len(captured_graphs) == 1
        small_gm = captured_graphs[0]
        small_env = shape_variants.trace_shape_env(small_gm)
        assert "test_dcp_comm.packed_stub" in small_gm.code
        assert shape_variants.unsupported_reason(small_env, 64) is None
        assert shape_variants.unsupported_reason(small_env, 512) is None
        assert shape_variants.unsupported_reason(small_env, 1024) is not None
        assert shape_variants.unsupported_reason(small_env, 8192) is not None

        # 3. Retrace on large bucket (1024) selects fallback and serves 8192.
        captured_graphs.clear()
        compiled_large = torch.compile(
            _fn_with_group, backend=_capture_backend, dynamic=True
        )
        o1024 = torch.zeros(1024, 8, 256, dtype=torch.bfloat16)
        l1024 = torch.zeros(1024, 8, dtype=torch.float32)
        compiled_large(o1024, l1024)
        assert len(captured_graphs) == 1
        large_gm = captured_graphs[0]
        large_env = shape_variants.trace_shape_env(large_gm)
        assert "test_dcp_comm.packed_stub" not in large_gm.code
        assert shape_variants.unsupported_reason(large_env, 1024) is None
        assert shape_variants.unsupported_reason(large_env, 8192) is None
        assert shape_variants.unsupported_reason(large_env, 64) is not None

    # 4. Eagerly, max_tokens still gates dispatch cleanly, defaulting to
    #    float32 and forwarding explicit rs_dtype and weight_in_out_dtype.
    g_fb = _make_group()
    _assert_fallback_forwarding(
        monkeypatch,
        torch.zeros(4, 8, 256, dtype=torch.bfloat16),
        torch.zeros(4, 8, dtype=torch.float32),
        g_fb,
        prebuilt_op=lambda _out, _lse: (_ for _ in ()).throw(
            AssertionError("should fallback")
        ),
        max_tokens=2,
        alt_rs_dtype=torch.float16,
    )


def test_packed_a2a_unsupported_dtype_falls_back_to_ag_out_rs(monkeypatch) -> None:
    g_fb = _FakeDcpGroup(
        2,
        0,
        [torch.zeros(1, 8, 256, dtype=torch.float16)] * 2,
        [torch.zeros(1, 8, dtype=torch.float32)] * 2,
    )
    _assert_fallback_forwarding(
        monkeypatch,
        torch.ones(4, 8, 256, dtype=torch.float16),
        torch.zeros(4, 8, dtype=torch.float32),
        g_fb,
        prebuilt_op=lambda _out, _lse: (_ for _ in ()).throw(
            AssertionError("should fallback")
        ),
        max_tokens=512,
        alt_rs_dtype=torch.bfloat16,
    )


def _make_forward_with_dcp_harness(
    monkeypatch,
    packed_stub,
    *,
    forbid_reduce_scatter: bool = False,
    lse_dtype: torch.dtype | None = None,
):
    def _build_kernel(_name, fn):
        scope = fn.keywords["attention_scope"]

        def _kernel(_cache, q, *_args):
            val = 1.0 if scope == AttentionScope.CACHE_ONLY else 3.0
            resolved_lse_dtype = q.dtype if lse_dtype is None else lse_dtype
            return torch.full_like(q, val), torch.zeros(
                q.shape[:2], dtype=resolved_lse_dtype, device=q.device
            )

        return _kernel

    if forbid_reduce_scatter:

        def _reduce_scatter(*_args, **_kwargs):
            raise AssertionError("backbone small decode should not call reduce_scatter")
    else:

        def _reduce_scatter(tensor, dim):
            return (2 * tensor).chunk(2, dim)[0]

    group = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        ranks=(0, 1),
        all_gather=lambda tensor, dim: torch.cat([tensor, tensor], dim=dim),
        reduce_scatter=_reduce_scatter,
    )
    monkeypatch.setattr(cp_attention, "get_dcp_group", lambda: group)
    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", _build_kernel)
    monkeypatch.setattr(cp_attention, "synchronize_tensors", lambda *a, **k: None)

    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)
    metadata = SimpleNamespace(
        seq_lens=torch.tensor([2, 3, 4], dtype=torch.int32),
        block_tables=torch.zeros(3, 2, dtype=torch.int32),
        query_start_loc=torch.arange(4, dtype=torch.int32),
        request_distribution=torch.tensor([3, 3, 3], dtype=torch.int32),
    )

    def _run_forward(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return cp_attention.forward_with_dcp(
            layer=layer,
            query=q,
            key=k,
            value=k,
            kv_cache=torch.empty(1),
            attn_metadata=metadata,
            sliding_window=None,
            sm_scale=0.0625,
            logits_soft_cap=None,
            kv_cache_quantized_dtype=None,
            dcp_world_size=2,
            dcp_rank=0,
            dcp_comm_packed_a2a=True,
            packed_a2a_op=packed_stub,
        )

    return _run_forward


def test_non_backbone_model_tag_falls_back_without_token_guards(monkeypatch) -> None:
    captured_graphs: list[torch.fx.GraphModule] = []

    def _capture_backend(gm, _example_inputs):
        captured_graphs.append(gm)
        return gm

    @torch.library.custom_op("test_dcp_comm::non_backbone_stub", mutates_args=())
    def _packed_stub(
        out: torch.Tensor, lse_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return out[:, :4].clone(), torch.zeros(
            (lse_t.shape[0], 4), dtype=torch.float32, device=lse_t.device
        )

    @_packed_stub.register_fake
    def _(out: torch.Tensor, lse_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty(
                (out.shape[0], 4, out.shape[2]), dtype=out.dtype, device=out.device
            ),
            torch.empty((lse_t.shape[0], 4), dtype=torch.float32, device=lse_t.device),
        )

    _run_forward = _make_forward_with_dcp_harness(monkeypatch, _packed_stub)

    # Eagerly under non-backbone tag: must fall back and never invoke packed_stub.
    q_small = torch.ones(64, 4, 256, dtype=torch.bfloat16)
    k_small = torch.ones(64, 1, 256, dtype=torch.bfloat16)
    with vllm_compilation_backends.set_model_tag("eagle_head"):
        out = _run_forward(q_small, k_small)
    torch.testing.assert_close(
        out, torch.full_like(q_small, 5 / 3), rtol=1e-2, atol=1e-2
    )

    # Compiled inside warmup() under non-backbone tag: must trace fallback with
    # zero token-count guards (serving both 64 and 8192 tokens).
    torch._dynamo.mark_dynamic(q_small, 0)
    torch._dynamo.mark_dynamic(k_small, 0)
    with (
        shape_variants.warmup(),
        vllm_compilation_backends.set_model_tag("eagle_head"),
    ):
        captured_graphs.clear()
        compiled_draft = torch.compile(_run_forward, backend=_capture_backend)
        compiled_draft(q_small, k_small)
        assert len(captured_graphs) == 1
        draft_gm = captured_graphs[0]
        draft_env = shape_variants.trace_shape_env(draft_gm)
        assert "test_dcp_comm.non_backbone_stub" not in draft_gm.code
        assert shape_variants.unsupported_reason(draft_env, 64) is None
        assert shape_variants.unsupported_reason(draft_env, 8192) is None


@pytest.mark.parametrize("lse_dtype", [torch.bfloat16, torch.float32])
def test_backbone_model_tag_invokes_packed_a2a_in_forward_with_dcp(
    monkeypatch,
    lse_dtype: torch.dtype,
) -> None:
    captured_graphs: list[torch.fx.GraphModule] = []
    stub_calls: list[
        tuple[tuple[int, ...], torch.dtype, tuple[int, ...], torch.dtype]
    ] = []

    def _capture_backend(gm, _example_inputs):
        captured_graphs.append(gm)
        return gm

    op_name = f"test_dcp_comm::backbone_stub_{str(lse_dtype).split('.')[-1]}"

    @torch.library.custom_op(op_name, mutates_args=())
    def _packed_stub(
        out: torch.Tensor, lse_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stub_calls.append(
            (tuple(out.shape), out.dtype, tuple(lse_t.shape), lse_t.dtype)
        )
        # Return value 5.0 with LSE 0.0 so merging with NEW_TOKENS (val 3.0, LSE 0.0)
        # yields exact (5.0 + 3.0) / 2 = 4.0, distinct from the ag_out_rs result.
        return torch.full_like(out[:, :4], 5.0), torch.zeros(
            (lse_t.shape[0], 4), dtype=torch.float32, device=lse_t.device
        )

    @_packed_stub.register_fake
    def _(out: torch.Tensor, lse_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty(
                (out.shape[0], 4, out.shape[2]), dtype=out.dtype, device=out.device
            ),
            torch.empty((lse_t.shape[0], 4), dtype=torch.float32, device=lse_t.device),
        )

    _run_forward = _make_forward_with_dcp_harness(
        monkeypatch, _packed_stub, forbid_reduce_scatter=True, lse_dtype=lse_dtype
    )

    # 1. Eagerly under default model_tag == "backbone": invokes packed_a2a_op.
    assert vllm_compilation_backends.model_tag == "backbone"
    q_small = torch.ones(64, 4, 256, dtype=torch.bfloat16)
    k_small = torch.ones(64, 1, 256, dtype=torch.bfloat16)
    stub_calls.clear()
    out_eager = _run_forward(q_small, k_small)
    assert stub_calls == [((64, 8, 256), torch.bfloat16, (64, 8), lse_dtype)]
    torch.testing.assert_close(
        out_eager, torch.full_like(q_small, 4.0), rtol=1e-2, atol=1e-2
    )

    # 2. Compiled inside warmup() under default model_tag == "backbone":
    #    selects backbone_stub and splits at 512 tokens.
    torch._dynamo.mark_dynamic(q_small, 0)
    torch._dynamo.mark_dynamic(k_small, 0)
    expected_op_target = f"test_dcp_comm.backbone_stub_{str(lse_dtype).split('.')[-1]}"
    with shape_variants.warmup():
        captured_graphs.clear()
        stub_calls.clear()
        compiled_backbone = torch.compile(_run_forward, backend=_capture_backend)
        out_compiled = compiled_backbone(q_small, k_small)
        assert len(captured_graphs) == 1
        gm = captured_graphs[0]
        env = shape_variants.trace_shape_env(gm)
        assert expected_op_target in gm.code
        assert shape_variants.unsupported_reason(env, 64) is None
        assert shape_variants.unsupported_reason(env, 512) is None
        assert shape_variants.unsupported_reason(env, 513) is not None
        assert shape_variants.unsupported_reason(env, 1024) is not None
        assert stub_calls == [((64, 8, 256), torch.bfloat16, (64, 8), lse_dtype)]
        torch.testing.assert_close(
            out_compiled, torch.full_like(q_small, 4.0), rtol=1e-2, atol=1e-2
        )


@pytest.mark.parametrize("enabled", [False, True])
def test_pallas_backend_impl_default_off_and_explicit_threading(
    monkeypatch, enabled: bool
) -> None:
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        additional_config={DCP_COMM_PACKED_A2A_KEY: enabled} if enabled else {},
    )
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])

    prebuild_calls: list[object] = []
    fake_prebuilt = object()
    monkeypatch.setattr(
        attention,
        "prebuild_packed_a2a_op",
        lambda group: prebuild_calls.append(group) or fake_prebuilt,
    )
    group = SimpleNamespace(world_size=2, rank_in_group=0, ranks=(0, 1))
    monkeypatch.setattr(attention, "_get_dcp_group", lambda: group)
    monkeypatch.setattr(
        attention, "_build_dcp_kernels", lambda **_kw: (object(), object())
    )

    with set_current_vllm_config(config):
        impl = attention.PallasAttentionBackendImpl(
            num_heads=8,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
        )
    assert impl.dcp_comm_packed_a2a is enabled
    assert impl.dcp_packed_a2a_op is None

    wrapper_cfg = SimpleNamespace(
        model_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=2,
        ),
    )
    layer = SimpleNamespace(_k_scale_float=0.5, _v_scale_float=0.25)
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=wrapper_cfg):
        impl.initialize_kernel(cast(attention.AttentionLayer, layer))

    if enabled:
        assert prebuild_calls == [group]
        assert impl.dcp_packed_a2a_op is fake_prebuilt
    else:
        assert prebuild_calls == []
        assert impl.dcp_packed_a2a_op is None

    forward_kwargs: list[dict[str, object]] = []
    monkeypatch.setattr(
        attention,
        "_forward_with_dcp",
        lambda **kw: forward_kwargs.append(kw) or torch.empty(1),
    )
    impl._run_dcp_forward(
        cast(attention.AttentionLayer, layer),
        torch.empty(1),
        torch.empty(1),
        torch.empty(1),
        torch.empty(1),
        cast(attention.AttentionMetadata, SimpleNamespace()),
    )
    assert len(forward_kwargs) == 1
    assert forward_kwargs[0]["dcp_comm_packed_a2a"] is enabled
    assert forward_kwargs[0]["packed_a2a_op"] is (fake_prebuilt if enabled else None)


def test_additional_config_flag_validation_and_compile_hash() -> None:
    assert DCP_COMM_PACKED_A2A_KEY not in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    assert additional_config_bool(None, DCP_COMM_PACKED_A2A_KEY) is False

    for bad_value in ("true", "1", 1, None):
        cfg = cast(
            VllmConfig,
            SimpleNamespace(
                additional_config={DCP_COMM_PACKED_A2A_KEY: bad_value},
                cache_config=SimpleNamespace(cache_dtype="auto"),
            ),
        )
        with pytest.raises(ValueError, match=DCP_COMM_PACKED_A2A_KEY):
            TpuPlatform.check_and_update_config(cfg)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "parity":
        _run_shard_map_parity_suite(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "prebuild_keying":
        _run_prebuild_cache_keying_case()
    else:
        raise ValueError(f"Unknown test mode: {mode}")
