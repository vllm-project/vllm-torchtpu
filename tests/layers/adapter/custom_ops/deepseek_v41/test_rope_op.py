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
"""FakeTensor, mesh-cache, and forwarding tests for DSv4.1 KV/Q RoPE op."""

from collections.abc import Iterator
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import AbstractMesh, Mesh
from jax.sharding import PartitionSpec as P
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch_tpu._internal import pallas

from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41 import (
    get_kv_rope_op,
    rope_op,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)


@pytest.fixture(autouse=True)
def _reset_kv_rope_op_cache() -> Iterator[None]:
    rope_op._kv_rope_op_cache.clear()  # noqa: SLF001 -- isolate mesh-scoped cache
    yield
    rope_op._kv_rope_op_cache.clear()  # noqa: SLF001 -- isolate mesh-scoped cache


def _capture_jax_op_registrations(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, object]]:
    recorded: list[dict[str, object]] = []
    real_jax_op = pallas.jax_op

    def _spy_jax_op(*args: object, **kwargs: object):
        recorded.append({"name": args[0], **kwargs})
        return real_jax_op(*args, **kwargs)

    monkeypatch.setattr(pallas, "jax_op", _spy_jax_op)
    return recorded


def test_should_cache_and_trace_kv_rope_custom_op_across_mesh_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _capture_jax_op_registrations(monkeypatch)
    single_mesh = Mesh(np.array([jax.devices()[0]]), ("data",))
    with set_vllm_model_wrapper_context(mesh=single_mesh):
        op_single = get_kv_rope_op()
        assert get_kv_rope_op() is op_single
        assert len(recorded) == 1
        assert recorded[-1]["mesh"] is None
        assert recorded[-1]["input_partition_specs"] is None

        torch.compiler.reset()
        counter = CompileCounterWithBackend("aot_eager")
        # Call get_kv_rope_op() inside the compiled region on a warm cache hit
        # to guarantee Dynamo tracing never hits PartitionSpec() construction.
        compiled = torch.compile(
            lambda x, cs: get_kv_rope_op()(x, cs), backend=counter, fullgraph=True
        )
        with FakeTensorMode():
            out_2d = compiled(
                torch.empty((4, 512), dtype=torch.bfloat16),
                torch.empty((4, 64), dtype=torch.float32),
            )
            assert out_2d.shape == (4, 512)
            assert out_2d.dtype == torch.bfloat16
            out_3d = op_single(
                torch.empty((4, 4, 128), dtype=torch.bfloat16),
                torch.empty((4, 64), dtype=torch.float32),
            )
            assert out_3d.shape == (4, 4, 128)
            assert out_3d.dtype == torch.bfloat16
        assert counter.frame_count == 1

    multi_mesh = AbstractMesh((2, 4), ("data", "model"))
    swapped_mesh = AbstractMesh((4, 2), ("data", "model"))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    with set_vllm_model_wrapper_context(mesh=cast(Any, multi_mesh)):
        op_multi = get_kv_rope_op()
        assert get_kv_rope_op() is op_multi
        assert op_multi is not op_single
        assert recorded[-1]["mesh"] is multi_mesh
        assert recorded[-1]["input_partition_specs"] == (P(), P())
        with FakeTensorMode():
            out_m = op_multi(
                torch.empty((2, 512), dtype=torch.bfloat16),
                torch.empty((2, 64), dtype=torch.float32),
            )
            assert out_m.shape == (2, 512)

    with set_vllm_model_wrapper_context(mesh=cast(Any, swapped_mesh)):
        op_swapped = get_kv_rope_op()
        assert op_swapped is not op_multi
        assert [reg["name"] for reg in recorded] == [
            "pallas::dsv41_kv_rope",
            "pallas::dsv41_kv_rope_mesh_data2_model4",
            "pallas::dsv41_kv_rope_mesh_data4_model2",
        ]


def test_should_forward_kv_rope_arguments_to_jax_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[jax.Array, jax.Array]] = []
    sentinel = jnp.full((3, 128), 5.0, dtype=jnp.bfloat16)

    def _spy_rope(inputs: jax.Array, cos_sin: jax.Array) -> jax.Array:
        calls.append((inputs, cos_sin))
        return sentinel

    monkeypatch.setattr(rope_op, "rope", _spy_rope)
    inputs = jnp.zeros((3, 128), dtype=jnp.bfloat16)
    cos_sin = jnp.ones((3, 64), dtype=jnp.float32)

    out = rope_op._kv_rope_jax(inputs, cos_sin)  # noqa: SLF001 -- test internal JAX bridge wrapper directly

    assert out is sentinel
    assert calls == [(inputs, cos_sin)]
