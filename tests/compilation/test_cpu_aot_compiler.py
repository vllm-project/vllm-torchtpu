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
"""Unit tests for zero-torch_tpu-change CPU AOT compilation utilities."""

from __future__ import annotations

import dataclasses
import pickle
import sys
import types
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
import torch.fx as fx

from vllm_torchtpu.compilation import cpu_aot_compiler


def _encode_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def test_target_tpu_device_spec():
    assert cpu_aot_compiler.target_tpu_device_spec("tpu7x") == ("TPU7x", 1)
    assert cpu_aot_compiler.target_tpu_device_spec("tpu7x-8") == ("TPU7x", 1)
    assert cpu_aot_compiler.target_tpu_device_spec("v7x-8") == ("TPU7x", 1)
    assert cpu_aot_compiler.target_tpu_device_spec("v6e-8") == ("TPU v6e", 1)
    assert cpu_aot_compiler.target_tpu_device_spec("v5p-8") == ("TPU v5p", 2)
    assert cpu_aot_compiler.target_tpu_device_spec("v5e-4") == ("TPU v5e", 1)
    assert cpu_aot_compiler.target_tpu_device_spec("v4-8") == ("TPU v4", 2)
    assert cpu_aot_compiler.target_tpu_cores_per_chip("tpu7x-8") == 2
    assert cpu_aot_compiler.target_tpu_cores_per_chip("v6e-8") == 1


def test_resolve_topology_spec():
    topo, bounds = cpu_aot_compiler.resolve_topology_spec(
        accelerator_type="tpu7x",
        topology_env="2x2x1",
        chips_per_host_bounds_env="2,2,1",
        world_size=8,
    )
    assert topo == "tpu7x:2x2x1"
    assert bounds == (2, 2, 1)

    topo2, bounds2 = cpu_aot_compiler.resolve_topology_spec(
        accelerator_type="v6e-4",
        topology_env="",
        chips_per_host_bounds_env="",
        world_size=4,
    )
    assert topo2 == "v6e:2x2"
    assert bounds2 == (2, 2)


def test_strip_ifrt_header_roundtrip():
    raw_pjrt = b"\x01\x02\x03PJRT_EXECUTABLE_PAYLOAD"
    meta = b"\x0a\x09pjrt_ifrt\x12\x04test"
    ifrt_blob = _encode_varint(len(meta)) + meta + raw_pjrt
    assert cpu_aot_compiler.strip_ifrt_header(ifrt_blob) == raw_pjrt

    # Multi-byte varint (> 127 bytes metadata)
    big_meta = b"pjrt_ifrt" + b"X" * 300
    big_blob = _encode_varint(len(big_meta)) + big_meta + raw_pjrt
    assert cpu_aot_compiler.strip_ifrt_header(big_blob) == raw_pjrt


def test_strip_ifrt_header_errors():
    with pytest.raises(ValueError, match="Empty"):
        cpu_aot_compiler.strip_ifrt_header(b"")
    with pytest.raises(ValueError, match="pjrt_ifrt"):
        cpu_aot_compiler.strip_ifrt_header(_encode_varint(4) + b"nope" + b"rest")
    with pytest.raises(ValueError, match="Truncated IFRT"):
        cpu_aot_compiler.strip_ifrt_header(_encode_varint(50) + b"pjrt_ifrt")


@dataclasses.dataclass
class _DummyHandle:
    key: str
    entry: object
    fingerprint: str


def test_load_handle_without_pjrt_intercepts_unpickle_compiled_executable(tmp_path):
    """CPU peer replay must validate handles without calling PJRT."""
    mod_name = "torch_tpu._internal.compile.torch_tpu_compiled_executable"
    fake_mod = types.ModuleType(mod_name)
    called = []

    def _boom(*args):
        called.append(args)
        raise AssertionError("PJRT _unpickle_compiled_executable must not be called")

    _boom.__module__ = mod_name
    _boom.__name__ = "_unpickle_compiled_executable"
    _boom.__qualname__ = "_unpickle_compiled_executable"
    fake_mod._unpickle_compiled_executable = _boom  # type: ignore[attr-defined]

    class _FakeArtifact:
        def __reduce__(self):
            return (_boom, (b"RAW_PJRT_BYTES", None, False, [], [0]))

    parent_mods = {
        "torch_tpu": types.ModuleType("torch_tpu"),
        "torch_tpu._internal": types.ModuleType("torch_tpu._internal"),
        "torch_tpu._internal.compile": types.ModuleType("torch_tpu._internal.compile"),
        mod_name: fake_mod,
    }
    with mock.patch.dict(sys.modules, parent_mods):
        handle = _DummyHandle(
            key="submod_0_16",
            entry=_FakeArtifact(),
            fingerprint="abc123",
        )
        p = tmp_path / "artifact.pkl"
        with open(p, "wb") as f:
            pickle.dump(handle, f)

        loaded = cpu_aot_compiler.load_handle_without_pjrt(str(p))

    assert not called
    assert isinstance(loaded, _DummyHandle)
    assert loaded.key == "submod_0_16"
    assert loaded.fingerprint == "abc123"
    assert loaded.entry == {"_cpu_aot_stub": True, "pjrt_bytes": len(b"RAW_PJRT_BYTES")}


def test_parse_internal_xla_options_env(monkeypatch):
    monkeypatch.setenv(
        "TORCH_TPU_INTERNAL_XLA_OPTIONS",
        "xla_tpu_enable_deduplicated_calls=DISABLED xla_optimization_level=O2",
    )
    assert cpu_aot_compiler._parse_internal_xla_options_env() == {
        "xla_tpu_enable_deduplicated_calls": "DISABLED",
        "xla_optimization_level": "O2",
    }


def test_make_compile_only_pallas_device():
    mod_name = "torch_tpu._internal.pallas._mock_device"
    fake_mod = types.ModuleType(mod_name)

    @dataclasses.dataclass
    class _FakePallasDevice:
        id: int
        process_index: int
        device_kind: str
        num_cores: int

    fake_mod._PallasDevice = _FakePallasDevice  # type: ignore[attr-defined]
    parent_mods = {
        "torch_tpu": types.ModuleType("torch_tpu"),
        "torch_tpu._internal": types.ModuleType("torch_tpu._internal"),
        "torch_tpu._internal.pallas": types.ModuleType("torch_tpu._internal.pallas"),
        mod_name: fake_mod,
    }
    with mock.patch.dict(sys.modules, parent_mods):
        dev = cpu_aot_compiler.make_compile_only_pallas_device(
            device_id=4, process_index=2, accelerator_type="tpu7x-8"
        )
    assert dev == _FakePallasDevice(
        id=4, process_index=2, device_kind="TPU7x", num_cores=1
    )


def test_install_compile_only_tpu_backend_stub():
    mod_name = "torch_tpu._internal.compile._backend"
    fake_mod = types.ModuleType(mod_name)

    class _FakeTpuBackend:
        def __call__(self, gm, example_inputs, **kw):
            raise AssertionError("original TpuBackend.__call__ must be replaced")

    fake_mod.TpuBackend = _FakeTpuBackend  # type: ignore[attr-defined]
    parent_mods = {
        "torch_tpu": types.ModuleType("torch_tpu"),
        "torch_tpu._internal": types.ModuleType("torch_tpu._internal"),
        "torch_tpu._internal.compile": types.ModuleType("torch_tpu._internal.compile"),
        mod_name: fake_mod,
    }
    with mock.patch.dict(sys.modules, parent_mods):
        cpu_aot_compiler.install_compile_only_tpu_backend_stub(lambda gm: ("stub", gm))
        gm = fx.symbolic_trace(lambda x: x)
        assert _FakeTpuBackend()(gm, []) == ("stub", gm)


def test_export_fx_to_mlir_text():
    mod_name = "torch_tpu._internal.export"
    fake_mod = types.ModuleType(mod_name)
    called: dict[str, object] = {}

    def _fake_fx_to_mlir(graph, example_inputs, build_mlir_module=True):
        called["build_mlir_module"] = build_mlir_module
        called["num_inputs"] = len(example_inputs)
        return SimpleNamespace(module="ok", serialize_text=lambda: "module @main {}")

    fake_mod.fx_to_mlir = _fake_fx_to_mlir  # type: ignore[attr-defined]
    parent_mods = {
        "torch_tpu": types.ModuleType("torch_tpu"),
        "torch_tpu._internal": types.ModuleType("torch_tpu._internal"),
        mod_name: fake_mod,
    }
    gm = fx.symbolic_trace(lambda x: (x,))
    with mock.patch.dict(sys.modules, parent_mods):
        text = cpu_aot_compiler.export_fx_to_mlir_text(gm, [torch.zeros(2, 2)])
    assert called == {"build_mlir_module": True, "num_inputs": 1}
    assert text == "module @main {}"


def test_compute_replica_groups_from_mesh():
    g1 = cpu_aot_compiler._compute_replica_groups_from_mesh([("d", 8)], ["d"])
    assert g1.dtype == np.int64
    assert g1.tolist() == [[0, 1, 2, 3, 4, 5, 6, 7]]

    g2 = cpu_aot_compiler._compute_replica_groups_from_mesh(
        [("dp", 2), ("tp", 4)], ["tp"]
    )
    assert g2.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]

    g3 = cpu_aot_compiler._compute_replica_groups_from_mesh(
        [("dp", 2), ("tp", 4)], ["dp"]
    )
    assert g3.tolist() == [[0, 4], [1, 5], [2, 6], [3, 7]]


def test_parse_sdy_mesh_axes():
    s = 'sdy.mesh @mesh = <["dp"=2, "tp"=4]> {stablehlo.mesh = ...}'
    assert cpu_aot_compiler._parse_sdy_mesh_axes(s) == [("dp", 2), ("tp", 4)]
