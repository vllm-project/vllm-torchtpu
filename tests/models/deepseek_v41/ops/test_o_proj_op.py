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
"""FakeTensor, mesh-cache, and forwarding tests for DSv4.1 o-projection op."""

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

from vllm_torchtpu.models.deepseek_v41.ops import (
    get_o_proj_op,
    o_proj_op,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)


@pytest.fixture(autouse=True)
def _reset_o_proj_op_cache() -> Iterator[None]:
    o_proj_op._o_proj_op_cache.clear()  # noqa: SLF001 -- isolate mesh-scoped cache
    yield
    o_proj_op._o_proj_op_cache.clear()  # noqa: SLF001 -- isolate mesh-scoped cache


def test_should_cache_and_trace_o_proj_custom_op_across_mesh_modes(
    jax_op_registrations: list[dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = jax_op_registrations
    head_dim = 512
    o_lora_rank = 128
    expected_shape = (8 * head_dim, o_lora_rank)

    single_mesh = Mesh(np.array([jax.devices()[0]]), ("data",))
    with set_vllm_model_wrapper_context(mesh=single_mesh):
        op_single = get_o_proj_op(head_dim)
        assert get_o_proj_op(head_dim) is op_single
        assert len(recorded) == 1
        assert recorded[-1]["name"] == f"pallas::dsv41_reverse_rope_wo_a_d{head_dim}"
        assert recorded[-1]["mesh"] is None
        assert recorded[-1]["input_partition_specs"] is None

        torch.compiler.reset()
        counter = CompileCounterWithBackend("aot_eager")
        # Verify a warm cache hit traces cleanly under fullgraph=True.
        compiled = torch.compile(
            lambda x, cs, w, s: get_o_proj_op(head_dim)(x, cs, w, s),
            backend=counter,
            fullgraph=True,
        )
        with FakeTensorMode():
            out = compiled(
                torch.empty((4, 8, head_dim), dtype=torch.bfloat16),
                torch.empty((4, 64), dtype=torch.float32),
                torch.empty(expected_shape, dtype=torch.float8_e4m3fn),
                torch.empty((o_lora_rank,), dtype=torch.float32),
            )
            assert out.shape == (4, o_lora_rank)
            assert out.dtype == torch.bfloat16
        assert counter.frame_count == 1

    mesh_2x4 = AbstractMesh((2, 4), ("data", "model"))
    mesh_4x2 = AbstractMesh((4, 2), ("data", "model"))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    with set_vllm_model_wrapper_context(mesh=cast(Any, mesh_2x4)):
        op_2x4 = get_o_proj_op(head_dim)
        assert get_o_proj_op(head_dim) is op_2x4
        assert op_2x4 is not op_single
        assert recorded[-1]["mesh"] is mesh_2x4
        assert recorded[-1]["input_partition_specs"] == (
            P(None, "model", None),
            P(),
            P(),
            P(),
        )
    with set_vllm_model_wrapper_context(mesh=cast(Any, mesh_4x2)):
        op_4x2 = get_o_proj_op(head_dim)
        assert op_4x2 is not op_2x4
        assert [reg["name"] for reg in recorded] == [
            f"pallas::dsv41_reverse_rope_wo_a_d{head_dim}",
            f"pallas::dsv41_reverse_rope_wo_a_d{head_dim}_mesh_data2_model4",
            f"pallas::dsv41_reverse_rope_wo_a_d{head_dim}_mesh_data4_model2",
        ]


def test_should_forward_o_proj_arguments_to_jax_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    sentinel = jnp.full((2, 128), 3.0, dtype=jnp.bfloat16)

    def _spy_o_proj(
        x: jax.Array,
        cos_sin: jax.Array,
        wo_a: jax.Array,
        wo_a_scale: jax.Array,
        *,
        head_dim: int,
        inverse: bool,
        quantize_activations: bool,
    ) -> jax.Array:
        calls.append(
            {
                "x": x,
                "cos_sin": cos_sin,
                "wo_a": wo_a,
                "wo_a_scale": wo_a_scale,
                "head_dim": head_dim,
                "inverse": inverse,
                "quantize_activations": quantize_activations,
            }
        )
        return sentinel

    monkeypatch.setattr(o_proj_op, "fused_reverse_rope_wo_a_projection", _spy_o_proj)
    x = jnp.zeros((2, 8, 512), dtype=jnp.bfloat16)
    cos_sin = jnp.ones((2, 64), dtype=jnp.float32)
    wo_a = jnp.zeros((4096, 128), dtype=jnp.float8_e4m3fn)
    wo_a_scale = jnp.ones((1, 128), dtype=jnp.float32)

    out = o_proj_op._reverse_rope_wo_a_jax(  # noqa: SLF001 -- test internal JAX bridge wrapper directly
        x, cos_sin, wo_a, wo_a_scale, head_dim=512
    )

    assert out is sentinel
    assert len(calls) == 1
    assert calls[0]["x"] is x
    assert calls[0]["cos_sin"] is cos_sin
    assert calls[0]["wo_a"] is wo_a
    assert cast(jax.Array, calls[0]["wo_a_scale"]).shape == (128,)
    assert calls[0]["head_dim"] == 512
    assert calls[0]["inverse"] is True
    assert calls[0]["quantize_activations"] is True
