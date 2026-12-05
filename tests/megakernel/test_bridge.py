# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The bridge overrides torch_tpu and JAX only when installed, and the private
torch_tpu and JAX APIs the bridge, the export cache and the runner rely on
are still there, so a torch_tpu or JAX upgrade that changes them fails here."""

import ast
import inspect

import jax
import numpy as np
import pytest
import torch
from jax._src.interpreters import mlir
from jax._src.pallas import core as pallas_core
from jax.sharding import PartitionSpec as P
from torch_tpu._internal.pallas import pallas as pallas_impl

from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op
from vllm_torchtpu.megakernel import bridge, export_cache

pytestmark = pytest.mark.cpu_test


def test_importing_the_bridge_assigns_no_attribute():
    tree = ast.parse(inspect.getsource(bridge))
    for node in tree.body:
        targets = getattr(node, "targets", None) or [getattr(node, "target", None)]
        for target in targets:
            assert not isinstance(target, ast.Attribute), (
                f"bridge.py:{node.lineno} assigns {ast.unparse(target)} at import"
            )


def test_install_is_idempotent(monkeypatch):
    monkeypatch.setattr(pallas_impl, "jax_placeholder", bridge._STOCK_JAX_PLACEHOLDER)
    monkeypatch.setattr(
        mlir, "wrap_with_memory_kind", bridge._STOCK_WRAP_WITH_MEMORY_KIND
    )
    for _ in range(2):
        bridge.install()
        assert pallas_impl.jax_placeholder is bridge._jax_placeholder
        assert mlir.wrap_with_memory_kind is bridge._wrap_with_memory_kind


def _parameters(fn) -> list[str]:
    return list(inspect.signature(fn).parameters)


def test_the_overridden_functions_keep_their_signatures():
    stock_placeholder = bridge._STOCK_JAX_PLACEHOLDER
    assert _parameters(stock_placeholder) == ["tensor", "mesh", "partition_spec"]
    assert _parameters(bridge._STOCK_WRAP_WITH_MEMORY_KIND) == [
        "ctx",
        "x",
        "memory_kind",
        "aval_out",
    ]


def test_the_private_module_apis_exist():
    assert _parameters(pallas_impl._get_kernel_invocation_key) == [
        "trace_key",
        "input_args",
        "input_kwargs",
        "static_argnums",
    ]
    assert _parameters(pallas_impl._normalize_output_partition_specs) == [
        "output_specs",
        "num_outputs",
    ]
    assert callable(pallas_impl.torch_placeholder)
    assert callable(pallas_impl.tpu_torch_pallas.call_custom_kernel)
    assert callable(pallas_impl.tpu_torch_pallas.register_custom_kernel)
    assert callable(torch.tpu._clear_cache)
    assert pallas_core._pallas_tracing_env is not None
    assert callable(pallas_core.current_grid_env)


def test_the_jax_callable_takes_the_export_cache():
    """The op's ``JaxCallable`` has the attributes ``FastOp`` and the export
    cache read, and its class can be swapped for the cached subclass."""
    devices = [
        pallas_impl._PallasDevice(id=i, process_index=i, device_kind="TPU v7")
        for i in range(2)
    ]
    mesh = jax.sharding.Mesh(np.array(devices), ("tp",))
    configured = []

    def fn(a: jax.Array) -> tuple[jax.Array]:
        return (a,)

    sharded_jax_op(
        "test_bridge::identity",
        fn,
        mesh=mesh,
        input_partition_specs=(P("tp"),),
        output_partition_specs=(P("tp"),),
        configure_callable=configured.append,
    )
    (op,) = configured
    for name in (
        "name",
        "mesh",
        "trace_key",
        "static_argnums",
        "donate_argnums",
        "input_partition_specs",
        "output_partition_specs",
        "exported",
        "kernel_key_to_mlir_fingerprint",
        "output_shapes",
        "_donate_argnums_set",
        "_normalize_invocation_args",
    ):
        assert hasattr(op, name), f"JaxCallable lost {name}"
    stock = type(op)
    op.__class__ = export_cache._cached_class(stock)
    assert isinstance(op, stock) and type(op).__call__ is not stock.__call__
