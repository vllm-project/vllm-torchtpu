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
"""CPU unit tests for PCP RPA backend dispatch and zero-import ring isolation."""

import ast
import importlib
import sys
import typing
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa import (
    wrapper as pcp_wrapper,
)

_REPO_SRC = Path(__file__).resolve().parents[4] / "src" / "vllm_torchtpu"
_STAGE_PLAN_MOD = "vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.stage_plan"
_SPLASH_KERNEL_MOD = (
    "vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.splash_kernel"
)


def _cpu_pcp_mesh() -> jax.sharding.Mesh:
    """Build a real 1-device CPU mesh with a pcp axis for real shard_map tests."""
    return jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("pcp",))


def _bind_tpu_info_for_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide real TPU v7x lane geometry so prepare_inputs runs on CPU hosts."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)


def _make_dispatch_inputs() -> tuple[jax.Array, ...]:
    """Build valid 1-rank PCP inputs matching sharded_pcp_ragged_paged_attention."""
    kv_cache = jnp.zeros((2, 4, 1, 2, 128), dtype=jnp.bfloat16)
    q = jnp.zeros((4, 2, 128), dtype=jnp.bfloat16)
    k = jnp.zeros((4, 1, 128), dtype=jnp.bfloat16)
    v = jnp.zeros_like(k)
    kv_lens = jnp.asarray([4], dtype=jnp.int32)
    page_indices = jnp.asarray([0, 1], dtype=jnp.int32)
    cu_q_lens = jnp.asarray([0, 4], dtype=jnp.int32)
    distribution = jnp.asarray([0, 0, 1], dtype=jnp.int32)
    return kv_cache, q, k, v, kv_lens, page_indices, cu_q_lens, distribution


def test_wrapper_dispatches_default_ring_splash_opt_in_and_rejects_invalid_impl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real shard_map wrapper dispatch for ring, splash, and guards."""
    _bind_tpu_info_for_cpu(monkeypatch)
    ring_leaf_calls: list[int] = []
    splash_leaf_calls: list[dict[str, object]] = []

    def _spy_ring_leaf(
        q_streaming: jax.Array,
        _packed_kv: jax.Array,
        attention_kv_cache: jax.Array,
        *_args: object,
        **_kwargs: object,
    ) -> tuple[jax.Array, jax.Array]:
        """Record real 3-slot ring leaf invocation inside real shard_map."""
        ring_leaf_calls.append(1)
        return jnp.zeros_like(q_streaming), attention_kv_cache

    monkeypatch.setattr(
        pcp_wrapper,
        "pcp_streaming_attention_page_groups_packed_local_from_metadata",
        _spy_ring_leaf,
    )

    kv_cache, q, k, v, kv_lens, page_indices, cu_q_lens, dist = _make_dispatch_inputs()
    mesh = _cpu_pcp_mesh()

    # Pure wrapper defaults to ring even when VLLM_TPU_PCP_RPA_IMPL=splash.
    monkeypatch.setenv("VLLM_TPU_PCP_RPA_IMPL", "splash")
    out_ring, cache_ring = pcp_wrapper.sharded_pcp_ragged_paged_attention(
        mesh=mesh,
        q=q,
        k=k,
        v=v,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=dist,
        attention_sink=None,
        sm_scale=0.125,
        cp_kv_cache_interleave_size=2,
    )
    assert out_ring.shape == q.shape
    assert cache_ring.shape == kv_cache.shape
    assert ring_leaf_calls == [1]

    # Opt-in splash routes into splash_kernel.run_pcp_splash_local (case-insensitive).
    pcp_splash_kernel = importlib.import_module(_SPLASH_KERNEL_MOD)

    def _spy_splash_entry(
        unpacked: object,
        _metadata: object,
        config: object,
    ) -> tuple[jax.Array, jax.Array]:
        """Record Splash local entrypoint config inside real shard_map."""
        typed_unpacked = typing.cast("tuple[jax.Array, ...]", unpacked)
        typed_config = typing.cast("tuple[object, ...]", config)
        splash_leaf_calls.append(
            {
                "sm_scale": typed_config[2],
                "k_scale": typed_config[4],
                "v_scale": typed_config[5],
            }
        )
        return jnp.zeros_like(typed_unpacked[0]), typed_unpacked[3]

    monkeypatch.setattr(pcp_splash_kernel, "run_pcp_splash_local", _spy_splash_entry)
    out_splash, cache_splash = pcp_wrapper.sharded_pcp_ragged_paged_attention(
        mesh=mesh,
        q=q,
        k=k,
        v=v,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=dist,
        attention_sink=None,
        sm_scale=0.125,
        k_scale=0.5,
        v_scale=0.25,
        cp_kv_cache_interleave_size=2,
        impl="SPLASH",
    )
    assert out_splash.shape == q.shape
    assert cache_splash.shape == kv_cache.shape
    assert splash_leaf_calls == [{"sm_scale": 0.125, "k_scale": 0.5, "v_scale": 0.25}]

    with pytest.raises(ValueError, match="Unsupported PCP RPA impl"):
        pcp_wrapper.sharded_pcp_ragged_paged_attention(
            mesh=mesh,
            q=q,
            k=k,
            v=v,
            kv_cache=kv_cache,
            kv_lens=kv_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=dist,
            attention_sink=None,
            sm_scale=0.125,
            cp_kv_cache_interleave_size=2,
            impl="bogus",
        )

    for bad_kwargs in ({"q_block_size": 64}, {"q_compute_size": 64}):
        with pytest.raises(ValueError, match=r"q_block_size|q_compute_size"):
            pcp_wrapper.sharded_pcp_ragged_paged_attention(
                mesh=mesh,
                q=q,
                k=k,
                v=v,
                kv_cache=kv_cache,
                kv_lens=kv_lens,
                page_indices=page_indices,
                cu_q_lens=cu_q_lens,
                distribution=dist,
                attention_sink=None,
                sm_scale=0.125,
                cp_kv_cache_interleave_size=2,
                impl="splash",
                **bad_kwargs,
            )


def test_default_ring_path_does_not_import_splash_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify neither module-level imports nor default ring dispatch load Splash."""
    checked_files = (
        _REPO_SRC / "kernels/experimental/pcp_streaming_rpa/__init__.py",
        _REPO_SRC / "kernels/experimental/pcp_streaming_rpa/wrapper.py",
        _REPO_SRC / "kernels/experimental/pcp_streaming_rpa/vllm_adapter.py",
        _REPO_SRC / "layers/adapter/attention.py",
    )
    forbidden = ("stage_plan", "splash_kernel")
    for file_path in checked_files:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(tok in alias.name for tok in forbidden), (
                        f"Eager Splash import in {file_path}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                module_name = node.module or ""
                imported = [alias.name for alias in node.names]
                assert not any(tok in module_name for tok in forbidden), (
                    f"Eager Splash import in {file_path}: {module_name}"
                )
                assert not any(name in forbidden for name in imported), (
                    f"Eager Splash import in {file_path}: {imported}"
                )

    monkeypatch.delitem(sys.modules, _STAGE_PLAN_MOD, raising=False)
    monkeypatch.delitem(sys.modules, _SPLASH_KERNEL_MOD, raising=False)
    _bind_tpu_info_for_cpu(monkeypatch)
    leaf_calls: list[int] = []

    def _spy_ring_leaf(
        q_streaming: jax.Array,
        _packed_kv: jax.Array,
        attention_kv_cache: jax.Array,
        *_args: object,
        **_kwargs: object,
    ) -> tuple[jax.Array, jax.Array]:
        """Record real ring leaf call on default omitted impl."""
        leaf_calls.append(1)
        return jnp.zeros_like(q_streaming), attention_kv_cache

    monkeypatch.setattr(
        pcp_wrapper,
        "pcp_streaming_attention_page_groups_packed_local_from_metadata",
        _spy_ring_leaf,
    )
    kv_cache, q, k, v, kv_lens, page_indices, cu_q_lens, dist = _make_dispatch_inputs()
    pcp_wrapper.sharded_pcp_ragged_paged_attention(
        mesh=_cpu_pcp_mesh(),
        q=q,
        k=k,
        v=v,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=dist,
        attention_sink=None,
        sm_scale=0.125,
        cp_kv_cache_interleave_size=2,
    )
    assert leaf_calls == [1]
    assert _STAGE_PLAN_MOD not in sys.modules
    assert _SPLASH_KERNEL_MOD not in sys.modules
