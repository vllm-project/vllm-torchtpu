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
"""combine_rs keeps the compiled region's placeholder lists
(tests/utils/placeholder_signature.py): the fused combine reduce-scatter op
must take the MoE layer's buffers in the order the served shared-in-combine op
followed by the qrs row reduce-scatter does, or the warmup cannot hand the
small buckets' executables to the trace that fuses (ShapeSpecializationError
at startup)."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

pytest.importorskip("torch_tpu")
jax = pytest.importorskip("jax")

from jax.sharding import Mesh  # noqa: E402

from tests.utils.placeholder_signature import assert_same_placeholders  # noqa: E402
from vllm_torchtpu.models.minimax_m3.experimental import (  # noqa: E402
    plan as model_plan,
)

N, H, E, TOPK, KS = 8, 6144, 16, 4, 384
ACT = "swigluoai_uninterleave"


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


class _Group:
    ranks = list(range(N))
    world_size = N


class _Experts(torch.nn.Module):
    def __init__(self):
        super().__init__()

        def param(*shape, dtype=torch.bfloat16):
            return torch.nn.Parameter(
                torch.empty(*shape, dtype=dtype, device="meta"), requires_grad=False
            )

        self.w13 = param(E, H, 2 * KS)
        self.w2 = param(E, KS, H)
        self.w13_scale = param(E, 1, 2 * KS, dtype=torch.float32)
        self.w2_scale = param(E, 1, H, dtype=torch.float32)
        self.shared_w = param(KS, H, dtype=torch.float8_e4m3fn)
        self.shared_scale = param(H, dtype=torch.float32)
        self.register_buffer(
            "experts_start", torch.empty((), dtype=torch.int32, device="meta")
        )

    def forward(self, x, x_scale, weights, ids, act, reduce_scatter):
        from vllm_torchtpu.layers.adapter import fused_moe as fm

        return fm.fused_moe_gmm_shared(
            hidden_states=x,
            w1=self.w13,
            w2=self.w2,
            w1_scale=self.w13_scale,
            w2_scale=self.w2_scale,
            topk_weights=weights,
            topk_ids=ids,
            experts_start=self.experts_start,
            shared_act=act,
            shared_w=self.shared_w,
            shared_scale=self.shared_scale,
            topk=TOPK,
            activation=ACT,
            reduce_scatter=reduce_scatter,
            hidden_scale=x_scale * 2,
        )


def test_fused_op_keeps_placeholders(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from vllm_torchtpu.distributed import pallas_all_reduce as par
    from vllm_torchtpu.kernels.collectives import qar_reduce_scatter as qrs
    from vllm_torchtpu.layers.adapter import fused_moe as fm
    from vllm_torchtpu.models.minimax_m3.experimental import model

    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    monkeypatch.setattr(model, "get_tp_group", lambda: _Group())
    model_plan.pin_value("sp_qrs", True, monkeypatch)
    monkeypatch.setattr(fm, "_fused_moe_shared_rs_cache", {})
    # A tpu7x-shaped layout table (id = 2 * chip + core): only its values are
    # read when the op is built.
    tab = np.zeros((6, N), np.int32)
    tab[qrs.OWNER] = np.arange(N)
    rec = par._Armed(
        ranks=tuple(range(N)),
        op=None,
        rank=torch.zeros((1, 1), dtype=torch.int32, device="meta"),
        rank_ordered=True,
        rs_op=par._make_rs_op(mesh, 4096),
        qrs_tab=tab,
        qrs_min_rows=4096,
        mesh=mesh,
    )
    monkeypatch.setattr(par, "_ARMED", rec)
    monkeypatch.setenv("ONEHOT_MOE_PERMUTE_THRESHOLD", "2048")
    # Both ops are built outside the trace, as process_weights_after_loading
    # and arm_combine_rs build them.
    fm.prebuild_fused_moe_shared_kernel(topk=TOPK, activation=ACT, use_ep=True)
    fm.prebuild_fused_moe_shared_rs_kernel(rec, parts=4, topk=TOPK, activation=ACT)
    layer = _Experts()

    def served(x, x_scale, weights, ids, act):
        return model._reduce_scatter_rows(layer(x, x_scale, weights, ids, act, None))

    def fused(x, x_scale, weights, ids, act):
        return layer(x, x_scale, weights, ids, act, rec)

    def make_args(t):
        return (
            torch.empty((t, H), dtype=torch.float8_e4m3fn, device="meta"),
            torch.empty((t, 1), dtype=torch.float32, device="meta"),
            torch.empty((t, TOPK), dtype=torch.float32, device="meta"),
            torch.empty((t, TOPK), dtype=torch.int32, device="meta"),
            torch.empty((t, KS), dtype=torch.bfloat16, device="meta"),
        )

    assert_same_placeholders(
        {"served": served, "fused": fused}, make_args, num_tokens=(4096, 8192)
    )


def test_per_rank_scalar_under_replicated_spec():
    """The fused op passes experts_start (a 0-d value that differs per rank)
    with spec P(): each device's shard_map body must read its own buffer."""
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    devs = jax.devices()[:N]
    mesh = Mesh(np.array(devs), ("x",))
    rep = NamedSharding(mesh, P())
    start = jax.make_array_from_single_device_arrays(
        (), rep, [jax.device_put(np.int32(16 * i), d) for i, d in enumerate(devs)]
    )
    x = jax.device_put(np.zeros(N, np.int32), NamedSharding(mesh, P("x")))

    def body(s, x):
        return s.reshape(1) + x

    f = jax.shard_map(
        body, mesh=mesh, in_specs=(P(), P("x")), out_specs=P("x"), check_vma=False
    )
    got = jax.jit(lambda s, x: f(jax.device_put(s, rep), x))(start, x)
    np.testing.assert_array_equal(np.asarray(got), 16 * np.arange(N))
