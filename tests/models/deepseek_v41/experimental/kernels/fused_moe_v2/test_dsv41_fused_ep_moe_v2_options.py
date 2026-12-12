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
"""The serving layer's per-setup options (`layer.configure`) on CPU.

The layer is called with shape-only operands and a stand-in mesh, and the
kernel builder is replaced by a probe that records its arguments and stops:
everything that decides the build runs on the host before it.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from vllm_torchtpu.models.deepseek_v41.experimental.kernels.fused_moe_v2 import (
    AXIS,
    WeightFormat,
    fused_ep_moe_v2,
    layer,
)

_OPTION = "MOE_FUSED_EP_V2_PLAN_KERNEL"


class _Built(Exception):
    pass


@pytest.fixture
def built(monkeypatch):
    """The keyword arguments of the kernel build `fused_ep_moe_v2` asks for."""
    monkeypatch.setitem(layer._OPTIONS, _OPTION, layer._OPTIONS[_OPTION])
    seen = {}

    def probe(**kwargs):
        seen.update(kwargs)
        raise _Built

    monkeypatch.setattr(layer, "build_fused_ep_moe_kernel", probe)
    return seen


def _call(*, e_total=64, sharded_plan=True, tokens=256, hidden=1024, inter=512):
    """One FP4 block-512 layer on an eight-way mesh, topk 6, up to the build."""
    s = jax.ShapeDtypeStruct
    mesh = SimpleNamespace(axis_names=(AXIS,), shape={AXIS: 8})
    operands = (
        s((tokens, hidden), jnp.bfloat16),
        s((e_total, hidden, 2 * inter), jnp.float4_e2m1fn),
        s((e_total, inter, hidden), jnp.float4_e2m1fn),
        s((e_total, hidden // 512, 2 * inter), jnp.float32),
        s((e_total, inter // 512, hidden), jnp.float32),
        s((tokens, e_total), jnp.float32),
    )
    with pytest.raises(_Built):
        fused_ep_moe_v2(
            *operands,
            topk=6,
            renormalize=True,
            mesh=mesh,
            capacity=128,
            weight_format=WeightFormat.FP4,
            rhs_qb=512,
            sharded_plan=sharded_plan,
        )


def test_configure_rejects_an_unknown_option(monkeypatch):
    monkeypatch.setitem(layer._OPTIONS, _OPTION, layer._OPTIONS[_OPTION])
    with pytest.raises(ValueError, match="unknown options"):
        layer.configure(NO_SUCH_OPTION=True)
    assert layer._OPTIONS[_OPTION] is False


def test_configure_sets_the_plan_kernel_option(monkeypatch):
    monkeypatch.setitem(layer._OPTIONS, _OPTION, False)
    layer.configure(**{_OPTION: True})
    assert layer._OPTIONS[_OPTION] is True


def test_plan_kernel_builds_with_packed_tables_when_on(built):
    layer.configure(**{_OPTION: True})
    _call()
    assert built["packed_tables"] is True


def test_plan_kernel_off_keeps_the_xla_plan(built):
    layer.configure(**{_OPTION: False})
    _call()
    assert "packed_tables" not in built


@pytest.mark.parametrize(
    "case",
    [
        # The plan kernel stands in for the sharded plan only.
        dict(sharded_plan=False),
        # It is built for whole sublanes of local experts per shard.
        dict(e_total=32),
    ],
    ids=["replicated-plan", "unsupported-shape"],
)
def test_plan_kernel_on_falls_back_where_it_does_not_apply(built, case):
    layer.configure(**{_OPTION: True})
    _call(**case)
    assert "packed_tables" not in built
