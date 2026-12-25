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
"""FakeTensor, mesh-cache, forwarding, and TPU tests for DSv4.1 mHC op."""

from collections.abc import Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import AbstractMesh, Mesh
from jax.sharding import PartitionSpec as P
from torch._dynamo import mark_dynamic
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.experimental.deepseek_v41.mhc import mhc_post
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41 import (
    get_mhc_post_op,
    mhc_op,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)


@pytest.fixture(autouse=True)
def _reset_mhc_post_op_cache() -> Iterator[None]:
    mhc_op._mhc_post_op_cache.clear()  # noqa: SLF001 -- isolate mesh-scoped cache
    yield
    mhc_op._mhc_post_op_cache.clear()  # noqa: SLF001 -- isolate mesh-scoped cache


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


def test_should_cache_and_trace_mhc_post_custom_op_across_mesh_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_registrations = _capture_jax_op_registrations(monkeypatch)

    single_mesh = Mesh(np.array([jax.devices()[0]]), ("data",))
    with set_vllm_model_wrapper_context(mesh=single_mesh):
        op_single = get_mhc_post_op()
        assert get_mhc_post_op() is op_single
        assert len(recorded_registrations) == 1
        assert recorded_registrations[-1]["mesh"] is None
        assert recorded_registrations[-1]["input_partition_specs"] is None
        assert list(op_single._init_fn.donate_argnums) == []  # noqa: SLF001 -- verify jax_op donate config

        torch.compiler.reset()
        counter = CompileCounterWithBackend("aot_eager")

        def _run_post(
            x: torch.Tensor,
            residual: torch.Tensor,
            post_mix: torch.Tensor,
            comb_mix: torch.Tensor,
        ) -> torch.Tensor:
            return op_single(x, residual, post_mix, comb_mix)

        compiled = torch.compile(_run_post, backend=counter, fullgraph=True)
        with FakeTensorMode():
            for _ in range(2):
                x = torch.empty((6, 128), dtype=torch.bfloat16)
                residual = torch.empty((4, 6, 128), dtype=torch.bfloat16).transpose(
                    0, 1
                )
                post_mix = torch.empty((6, 4, 1), dtype=torch.float32)
                comb_mix = torch.empty((6, 4, 4), dtype=torch.float32)
                out = compiled(x, residual, post_mix, comb_mix)
                assert out.shape == (6, 4, 128)
                assert out.dtype == torch.bfloat16
                assert out.is_contiguous()
                assert out is not residual
        assert counter.frame_count == 1

        dyn_counter = CompileCounterWithBackend("aot_eager")
        dyn_compiled = torch.compile(
            _run_post, backend=dyn_counter, fullgraph=True, dynamic=True
        )
        with FakeTensorMode():
            for num_tokens in (4, 6):
                x = torch.empty((num_tokens, 128), dtype=torch.bfloat16)
                residual = torch.empty((num_tokens, 4, 128), dtype=torch.bfloat16)
                post_mix = torch.empty((num_tokens, 4, 1), dtype=torch.float32)
                comb_mix = torch.empty((num_tokens, 4, 4), dtype=torch.float32)
                for tensor in (x, residual, post_mix, comb_mix):
                    mark_dynamic(tensor, 0)
                out_dyn = dyn_compiled(x, residual, post_mix, comb_mix)
                assert out_dyn.shape == (num_tokens, 4, 128)
                assert out_dyn.dtype == torch.bfloat16
        assert dyn_counter.frame_count == 1

    multi_mesh = AbstractMesh((2,), ("data",))
    with set_vllm_model_wrapper_context(mesh=multi_mesh):
        op_multi = get_mhc_post_op()
        assert get_mhc_post_op() is op_multi
        assert op_multi is not op_single
        assert recorded_registrations[-1]["mesh"] is multi_mesh
        assert recorded_registrations[-1]["input_partition_specs"] == (
            P(),
            P(),
            P(),
            P(),
        )
        assert list(op_multi._init_fn.donate_argnums) == []  # noqa: SLF001 -- verify jax_op donate config
        with FakeTensorMode():
            out_multi = op_multi(
                torch.empty((4, 128), dtype=torch.bfloat16),
                torch.empty((4, 4, 128), dtype=torch.bfloat16),
                torch.empty((4, 4, 1), dtype=torch.float32),
                torch.empty((4, 4, 4), dtype=torch.float32),
            )
            assert out_multi.shape == (4, 4, 128)
            assert out_multi.dtype == torch.bfloat16


def test_should_key_mhc_post_op_cache_by_per_axis_mesh_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_registrations = _capture_jax_op_registrations(monkeypatch)
    mesh_2x4 = AbstractMesh((2, 4), ("data", "model"))
    mesh_4x2 = AbstractMesh((4, 2), ("data", "model"))

    with set_vllm_model_wrapper_context(mesh=mesh_2x4):
        op_2x4 = get_mhc_post_op()
        assert get_mhc_post_op() is op_2x4
    with set_vllm_model_wrapper_context(mesh=mesh_4x2):
        op_4x2 = get_mhc_post_op()
        assert get_mhc_post_op() is op_4x2

    assert op_2x4 is not op_4x2
    assert [reg["name"] for reg in recorded_registrations] == [
        "pallas::dsv41_mhc_post_mesh_data2_model4",
        "pallas::dsv41_mhc_post_mesh_data4_model2",
    ]


def test_should_forward_mhc_post_arguments_to_jax_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[jax.Array, jax.Array, jax.Array, jax.Array]] = []
    sentinel = jnp.full((3, 2, 16), 7.0, dtype=jnp.bfloat16)

    def _spy_mhc_post(
        x: jax.Array,
        residual: jax.Array,
        post_layer_mix: jax.Array,
        comb_res_mix: jax.Array,
    ) -> jax.Array:
        calls.append((x, residual, post_layer_mix, comb_res_mix))
        return sentinel

    monkeypatch.setattr(mhc_op, "mhc_post", _spy_mhc_post)
    x = jnp.zeros((3, 16), dtype=jnp.bfloat16)
    residual = jnp.zeros((3, 2, 16), dtype=jnp.bfloat16)
    post_mix = jnp.ones((3, 2, 1), dtype=jnp.float32)
    comb_mix = jnp.ones((3, 2, 2), dtype=jnp.float32)

    out = mhc_op._mhc_post_jax(x, residual, post_mix, comb_mix)  # noqa: SLF001 -- test internal JAX bridge wrapper directly

    assert out is sentinel
    assert calls == [(x, residual, post_mix, comb_mix)]


@pytest.mark.tpu_test
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_tpu_should_execute_mhc_post_custom_op_under_tpu_compile(
    compiled: bool,
) -> None:
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU hardware backend")

    rng = np.random.default_rng(606)
    x_np = rng.standard_normal((48, 2560)).astype(np.float32)
    res_np = rng.standard_normal((48, 4, 2560)).astype(np.float32)
    post_np = rng.uniform(0.2, 1.5, size=(48, 4, 1)).astype(np.float32)
    comb_np = rng.uniform(0.1, 0.8, size=(48, 4, 4)).astype(np.float32)

    device = torch.device("tpu")
    single_mesh = Mesh(np.array([jax.devices()[0]]), ("data",))
    with set_vllm_model_wrapper_context(mesh=single_mesh):
        op = get_mhc_post_op()
        if compiled:
            torch.compiler.reset()
            fn = torch.compile(
                lambda a, b, c, d: op(a, b, c, d), backend="tpu", fullgraph=True
            )
        else:
            fn = op
        out_tpu = fn(
            torch.from_numpy(x_np).to(device=device, dtype=torch.bfloat16),
            torch.from_numpy(res_np).to(device=device, dtype=torch.bfloat16),
            torch.from_numpy(post_np).to(device=device, dtype=torch.float32),
            torch.from_numpy(comb_np).to(device=device, dtype=torch.float32),
        )
        torch.accelerator.synchronize()
        actual = out_tpu.cpu().float().numpy()

    expected = np.asarray(
        mhc_post(
            jnp.asarray(x_np, dtype=jnp.bfloat16),
            jnp.asarray(res_np, dtype=jnp.bfloat16),
            jnp.asarray(post_np, dtype=jnp.float32),
            jnp.asarray(comb_np, dtype=jnp.float32),
        ),
        dtype=np.float32,
    )
    np.testing.assert_array_equal(actual, expected)
