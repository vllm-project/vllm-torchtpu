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
"""CPU unit tests for TpuCompilerAdaptor compile-only MLIR lowering."""

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.fx as fx


def _load_compile_only_helpers():
    tpu_compiler_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "vllm_torchtpu"
        / "compilation"
        / "tpu_compiler.py"
    )
    source = tpu_compiler_path.read_text()
    start = source.index("@dataclasses.dataclass\nclass CompileOnlyMlirArtifact:")
    end = source.index("\n\n_tpu_backend = TpuBackend()")
    import contextlib
    import dataclasses

    ns: dict = {
        "contextlib": contextlib,
        "dataclasses": dataclasses,
        "torch": torch,
        "fx": fx,
    }
    ns["Callable"] = __import__("typing").Callable
    ns["Any"] = __import__("typing").Any
    exec(compile(source[start:end], str(tpu_compiler_path), "exec"), ns)
    return ns["CompileOnlyMlirArtifact"], ns["_make_compile_only_stub"]


def test_compile_only_stub_matches_output_meta() -> None:
    _, make_stub = _load_compile_only_helpers()

    def fn(x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x + 1,)

    gm = fx.symbolic_trace(fn)
    out_node = next(n for n in gm.graph.nodes if n.op == "output")
    add_node = out_node.args[0][0]
    add_node.meta["val"] = torch.empty((4, 8), dtype=torch.bfloat16, device="meta")

    stub = make_stub(gm)
    res = stub(torch.empty((4, 8), dtype=torch.bfloat16, device="meta"))
    assert isinstance(res, tuple) and len(res) == 1
    assert res[0].shape == (4, 8)
    assert res[0].dtype == torch.bfloat16
    assert res[0].device.type == "meta"


def test_compile_only_stub_preserves_shape_env_and_dynamic_buckets() -> None:
    """Regression test: _make_compile_only_stub must never specialize SymInts."""
    _, make_stub = _load_compile_only_helpers()

    captured: dict = {}

    def backend(gm: fx.GraphModule, example_inputs: list) -> object:
        # Capture ShapeEnv state before building the compile-only stub.
        ph_val = next(
            n.meta.get("example_value", n.meta.get("val"))
            for n in gm.graph.nodes
            if n.op == "placeholder"
            and isinstance(n.meta.get("example_value", n.meta.get("val")), torch.Tensor)
        )
        shape_env = ph_val.fake_mode.shape_env
        guards_before = [str(g.expr) for g in shape_env.guards]
        ranges_before = {
            k: (v.lower, v.upper) for k, v in shape_env.var_to_range.items()
        }

        stub = make_stub(gm)

        guards_after = [str(g.expr) for g in shape_env.guards]
        ranges_after = {
            k: (v.lower, v.upper) for k, v in shape_env.var_to_range.items()
        }
        captured["guards_before"] = guards_before
        captured["guards_after"] = guards_after
        captured["ranges_before"] = ranges_before
        captured["ranges_after"] = ranges_after
        captured["stub"] = stub
        return stub

    def model(x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(-1).expand(-1, 8) + 1

    torch._dynamo.reset()
    compiled = torch.compile(model, backend=backend)
    x16 = torch.zeros(16, dtype=torch.bfloat16)
    torch._dynamo.mark_dynamic(x16, 0)
    out16 = compiled(x16)
    assert out16.shape == (16, 8)

    # ShapeEnv must not have acquired any equality guard (e.g. s0 == 16).
    assert captured["guards_after"] == captured["guards_before"]
    assert captured["ranges_after"] == captured["ranges_before"]

    # Calling the stub directly on other bucket sizes resolves the new shape.
    stub = captured["stub"]
    res32 = stub(32, torch.zeros(32, dtype=torch.bfloat16))
    assert res32[0].shape == (32, 8)
    res256 = stub(256, torch.zeros(256, dtype=torch.bfloat16))
    assert res256[0].shape == (256, 8)
    torch._dynamo.reset()


def test_graph_fingerprint_matches_across_fake_and_real_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FakeTensorMode and real-tensor tracing must produce identical fingerprints."""
    import importlib

    import torch._dynamo.variables.builder as _dynamo_builder
    from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily
    from torch.fx.passes.split_module import split_module

    # Stub vllm_torchtpu.distributed.utils when running in a CPU-only venv without vllm.
    if "vllm_torchtpu.distributed.utils" not in sys.modules:
        stub_utils = types.ModuleType("vllm_torchtpu.distributed.utils")
        stub_utils._canonicalize_process_group_name = lambda _raw, idx: f"pg_{idx}"  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm_torchtpu.distributed.utils", stub_utils)
    gf_mod = importlib.import_module("vllm_torchtpu.compilation.graph_fingerprint")
    _graph_fingerprint = gf_mod._graph_fingerprint

    class _LinearBias(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(8, 8))
            self.register_buffer("b", torch.zeros(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.w + self.b

    fps: list[str | None] = []

    def backend(gm: fx.GraphModule, example_inputs: list) -> object:
        split = split_module(gm, gm, lambda _n: 0)
        fps.append(_graph_fingerprint(split.submod_0))
        return gm.forward

    torch._dynamo.reset()
    m_real = _LinearBias()
    x_real = torch.zeros(16, 8)
    torch._dynamo.mark_dynamic(x_real, 0)
    torch.compile(m_real, backend=backend)(x_real)

    orig_wrap = _dynamo_builder._wrap_to_fake_tensor_and_record_impl

    def _wrap(*args, **kwargs):
        with unset_fake_temporarily():
            return orig_wrap(*args, **kwargs)

    torch._dynamo.reset()
    _dynamo_builder._wrap_to_fake_tensor_and_record_impl = _wrap  # type: ignore[assignment]
    try:
        with FakeTensorMode(allow_non_fake_inputs=True):
            m_fake = _LinearBias()
            x_fake = torch.zeros(16, 8)
            torch._dynamo.mark_dynamic(x_fake, 0)
            torch.compile(m_fake, backend=backend)(x_fake)
    finally:
        _dynamo_builder._wrap_to_fake_tensor_and_record_impl = orig_wrap  # type: ignore[assignment]
        torch._dynamo.reset()

    assert len(fps) == 2
    assert fps[0] is not None
    assert fps[0] == fps[1]


def test_compile_only_artifact_fields() -> None:
    artifact_cls, _ = _load_compile_only_helpers()
    art = artifact_cls(mlir_text="module {}", target_chip="v6e-8")
    assert art.mlir_text == "module {}"
    assert art.target_chip == "v6e-8"


def test_fx_to_mlir_mock_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the torch_tpu._internal.export.fx_to_mlir contract used by Change 2."""
    called = {}

    def fake_fx_to_mlir(graph, example_inputs, build_mlir_module=True):
        called["graph"] = graph
        called["inputs"] = example_inputs
        called["build_mlir_module"] = build_mlir_module
        return SimpleNamespace(
            module="ok",
            serialize_text=lambda: "module @main {}",
        )

    torch_tpu_mod = types.ModuleType("torch_tpu")
    internal_mod = types.ModuleType("torch_tpu._internal")
    export_mod = types.ModuleType("torch_tpu._internal.export")
    export_mod.fx_to_mlir = fake_fx_to_mlir  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_tpu", torch_tpu_mod)
    monkeypatch.setitem(sys.modules, "torch_tpu._internal", internal_mod)
    monkeypatch.setitem(sys.modules, "torch_tpu._internal.export", export_mod)

    from vllm_torchtpu.compilation.cpu_aot_compiler import export_fx_to_mlir_text

    gm = fx.symbolic_trace(lambda x: (x,))
    out = export_fx_to_mlir_text(gm, [torch.zeros(2, 2)])
    assert called["build_mlir_module"] is True
    assert out == "module @main {}"


def test_compile_only_env_vars_ignored_and_xla_flags_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU precompile env vars and host device-count XLA_FLAGS do not perturb hash."""
    import os
    import re

    tpu_compiler_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "vllm_torchtpu"
        / "compilation"
        / "tpu_compiler.py"
    )
    source = tpu_compiler_path.read_text()
    for name in (
        "VLLM_TPU_COMPILE_ONLY",
        "VLLM_TPU_TARGET_CHIP",
        "VLLM_TPU_COMPILE_ONLY_MEMORY_BYTES",
        "VLLM_TPU_COMPILE_ONLY_SKIP_MLIR",
        "TPU_TOPOLOGY",
        "TPU_CHIPS_PER_HOST_BOUNDS",
        "TORCH_TPU_INTERNAL_XLA_OPTIONS",
        "XLA_FLAGS",
        "JAX_PLATFORMS",
    ):
        assert f'"{name}"' in source

    start = source.index("def _normalized_native_compile_env(")
    end = source.index("\n\ndef compute_tpu_compilation_hash(")
    ns: dict = {
        "os": os,
        "re": re,
        "_NATIVE_TPU_COMPILE_ENV_VARS": ("LIBTPU_INIT_ARGS", "XLA_FLAGS"),
    }
    exec(compile(source[start:end], str(tpu_compiler_path), "exec"), ns)
    norm_fn = ns["_normalized_native_compile_env"]

    monkeypatch.delenv("XLA_FLAGS", raising=False)
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--foo=1")
    tpu_native = norm_fn()

    monkeypatch.setenv("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
    cpu_native = norm_fn()
    assert cpu_native == tpu_native

    monkeypatch.setenv(
        "XLA_FLAGS", "--xla_dump_hlo=1 --xla_force_host_platform_device_count=8"
    )
    assert norm_fn()["XLA_FLAGS"] == "--xla_dump_hlo=1"


def test_compile_only_rank_to_device_id_matches_tpu7x(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TPU7x compile-only mode uses Ironwood PCI device ordering for EP parity."""
    from vllm_torchtpu.distributed.mesh_utils import _compile_only_rank_to_device_id

    monkeypatch.delenv("VLLM_TPU_DEVICE_ORDER", raising=False)
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "tpu7x")
    assert tuple(_compile_only_rank_to_device_id(r) for r in range(8)) == (
        0,
        1,
        4,
        5,
        6,
        7,
        2,
        3,
    )

    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v6e-8")
    assert tuple(_compile_only_rank_to_device_id(r) for r in range(8)) == tuple(
        range(8)
    )

    monkeypatch.setenv("VLLM_TPU_DEVICE_ORDER", "7,6,5,4,3,2,1,0")
    assert tuple(_compile_only_rank_to_device_id(r) for r in range(8)) == (
        7,
        6,
        5,
        4,
        3,
        2,
        1,
        0,
    )
