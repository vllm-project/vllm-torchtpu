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
"""CPU unit tests for optional Tokamax kernel dispatch."""

from __future__ import annotations

import dataclasses
import enum
import sys
import types
from typing import Any

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.kernels import tokamax_bridge


class KVLayout(enum.Enum):
    HEAD_ALONG_SUBLANE = "head_along_sublane"
    SEQ_ALONG_LANE = "seq_along_lane"


class _FakeTokamaxKVLayout(enum.Enum):
    HEAD_ALONG_SUBLANE = "head_along_sublane"
    SEQ_ALONG_LANE = "seq_along_lane"


@dataclasses.dataclass(frozen=True)
class BlockSizes:
    bq_sz: int
    bq_c_sz: int
    bkv_sz: int
    batch_size: int


class _FakeArray:
    def __init__(self, shape: tuple[int, ...], dtype: str = "bfloat16") -> None:
        self.shape = shape
        self.dtype = dtype


def _install_fake_tokamax_rpa(
    monkeypatch: pytest.MonkeyPatch,
    recorded: dict[str, Any],
) -> None:
    """Register fake `tokamax._src.ops.batched_rpa.kernel.{configs,wrapper}` modules."""

    class BlockSizes:
        def __init__(
            self,
            *,
            bq_sz: int,
            bq_c_sz: int,
            bkv_sz: int,
            batch_size: int,
        ) -> None:
            self.bq_sz = bq_sz
            self.bq_c_sz = bq_c_sz
            self.bkv_sz = bkv_sz
            self.batch_size = batch_size

        def __eq__(self, other: object) -> bool:
            return (
                isinstance(other, BlockSizes)
                and (self.bq_sz, self.bq_c_sz, self.bkv_sz, self.batch_size)
                == (other.bq_sz, other.bq_c_sz, other.bkv_sz, other.batch_size)
            )

    def get_kv_cache_shape(
        total_num_pages: int,
        page_size: int,
        actual_num_kv_heads: int,
        actual_head_dim: int,
        kv_dtype: Any,
        kv_layout: Any = None,
    ) -> tuple[int, ...]:
        recorded["shape_call"] = {
            "total_num_pages": total_num_pages,
            "page_size": page_size,
            "actual_num_kv_heads": actual_num_kv_heads,
            "actual_head_dim": actual_head_dim,
            "kv_dtype": kv_dtype,
            "kv_layout": kv_layout,
        }
        return (total_num_pages, actual_num_kv_heads, actual_head_dim, 2, page_size)

    def ragged_paged_attention(
        queries: Any,
        keys: Any,
        values: Any,
        kv_cache: Any,
        kv_lens: Any,
        page_indices: Any,
        cu_q_lens: Any,
        distribution: Any,
        *,
        sm_scale: float = 1.0,
        k_scale: float | None = None,
        v_scale: float | None = None,
        kv_layout: Any = None,
        prefill_block_sizes: Any = None,
        vmem_limit_bytes: int | None = None,
        prepared_inputs: Any = None,
        return_raw_output: bool = False,
    ) -> tuple[Any, Any]:
        recorded["rpa_call"] = {
            "sm_scale": sm_scale,
            "k_scale": k_scale,
            "v_scale": v_scale,
            "kv_layout": kv_layout,
            "prefill_block_sizes": prefill_block_sizes,
            "vmem_limit_bytes": vmem_limit_bytes,
            "prepared_inputs": prepared_inputs,
            "return_raw_output": return_raw_output,
        }
        return "tokamax_out", kv_cache

    configs_mod = types.ModuleType("tokamax._src.ops.batched_rpa.kernel.configs")
    setattr(configs_mod, "KVLayout", _FakeTokamaxKVLayout)
    setattr(configs_mod, "BlockSizes", BlockSizes)
    wrapper_mod = types.ModuleType("tokamax._src.ops.batched_rpa.kernel.wrapper")
    setattr(wrapper_mod, "get_kv_cache_shape", get_kv_cache_shape)
    setattr(wrapper_mod, "ragged_paged_attention", ragged_paged_attention)

    for name in (
        "tokamax",
        "tokamax._src",
        "tokamax._src.ops",
        "tokamax._src.ops.batched_rpa",
        "tokamax._src.ops.batched_rpa.kernel",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(
        sys.modules, "tokamax._src.ops.batched_rpa.kernel.configs", configs_mod
    )
    monkeypatch.setitem(
        sys.modules, "tokamax._src.ops.batched_rpa.kernel.wrapper", wrapper_mod
    )
    monkeypatch.setattr(tokamax_bridge, "_install_pltpu_compat", lambda: None)
    tokamax_bridge._import_tokamax_rpa.cache_clear()


@pytest.fixture(autouse=True)
def _reset_caches():
    tokamax_bridge._import_tokamax_rpa.cache_clear()
    tokamax_bridge._import_tokamax_gdn.cache_clear()
    yield
    tokamax_bridge._import_tokamax_rpa.cache_clear()
    tokamax_bridge._import_tokamax_gdn.cache_clear()


def test_batched_rpa_impl_env_choices(monkeypatch):
    monkeypatch.delenv("TPU_BATCHED_RPA_IMPL", raising=False)
    assert envs.TPU_BATCHED_RPA_IMPL == "default"
    monkeypatch.setenv("TPU_BATCHED_RPA_IMPL", "tokamax")
    assert envs.TPU_BATCHED_RPA_IMPL == "tokamax"
    monkeypatch.setenv("TPU_BATCHED_RPA_IMPL", "invalid_backend")
    with pytest.raises(ValueError, match="TPU_BATCHED_RPA_IMPL"):
        _ = envs.TPU_BATCHED_RPA_IMPL


def test_batched_rpa_impl_propagated_on_platform():
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    assert "TPU_BATCHED_RPA_IMPL" in TpuPlatform.additional_env_vars


def test_tokamax_rpa_missing_package_raises_clear_error(monkeypatch):
    monkeypatch.setattr(tokamax_bridge, "_install_pltpu_compat", lambda: None)

    def _raise_missing(name: str) -> Any:
        raise ModuleNotFoundError(f"No module named '{name}'")

    monkeypatch.setattr(tokamax_bridge.importlib, "import_module", _raise_missing)
    with pytest.raises(ImportError, match="TPU_BATCHED_RPA_IMPL=tokamax"):
        tokamax_bridge.tokamax_get_kv_cache_shape(1, 256, 2, 128, "fp8")


def test_tokamax_get_kv_cache_shape_converts_enum_and_filters_kwargs(monkeypatch):
    recorded: dict[str, Any] = {}
    _install_fake_tokamax_rpa(monkeypatch, recorded)

    shape = tokamax_bridge.tokamax_get_kv_cache_shape(
        total_num_pages=4,
        page_size=256,
        actual_num_kv_heads=2,
        actual_head_dim=128,
        kv_dtype="float8_e4m3fn",
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        chip_version="tpu7x",  # Unsupported by fake signature -> dropped cleanly.
    )

    assert shape == (4, 2, 128, 2, 256)
    assert recorded["shape_call"]["kv_layout"] is _FakeTokamaxKVLayout.SEQ_ALONG_LANE
    assert "chip_version" not in recorded["shape_call"]


def test_tokamax_rpa_forwards_prepared_inputs_and_applies_heuristics(monkeypatch):
    recorded: dict[str, Any] = {}
    _install_fake_tokamax_rpa(monkeypatch, recorded)
    q = _FakeArray((32, 16, 256))
    k = _FakeArray((32, 2, 256))
    v = _FakeArray((32, 2, 256))
    kv_cache = _FakeArray((8, 2, 256, 2, 256), dtype="float8_e4m3fn")
    prepared = ("q_packed", "kv_packed")

    out, new_kv = tokamax_bridge.tokamax_ragged_paged_attention(
        q,
        k,
        v,
        kv_cache,
        "kv_lens",
        "page_indices",
        "cu_q_lens",
        "distribution",
        sm_scale=0.0625,
        k_scale=1.0,
        v_scale=1.0,
        kv_layout=KVLayout.SEQ_ALONG_LANE,
        vmem_limit_bytes=16 * 1024 * 1024,
        prepared_inputs=prepared,
        return_raw_output=True,
        unused_kwarg="ignored",
    )

    assert out == "tokamax_out"
    assert new_kv is kv_cache
    call = recorded["rpa_call"]
    assert call["prepared_inputs"] == prepared
    assert call["return_raw_output"] is True
    assert call["kv_layout"] is _FakeTokamaxKVLayout.SEQ_ALONG_LANE
    assert call["vmem_limit_bytes"] == tokamax_bridge._MIN_TOKAMAX_RPA_VMEM_BYTES
    assert call["prefill_block_sizes"].bq_sz == 256
    assert call["prefill_block_sizes"].batch_size == 2
    assert call["prefill_block_sizes"].bkv_sz == 512

    custom_bs = BlockSizes(bq_sz=64, bq_c_sz=32, bkv_sz=256, batch_size=1)
    tokamax_bridge.tokamax_ragged_paged_attention(
        q,
        k,
        v,
        kv_cache,
        "kv_lens",
        "page_indices",
        "cu_q_lens",
        "distribution",
        prefill_block_sizes=custom_bs,
    )
    assert recorded["rpa_call"]["prefill_block_sizes"].bq_sz == 64
    assert recorded["rpa_call"]["prefill_block_sizes"].bkv_sz == 256


def test_resolve_batched_rpa_helpers(monkeypatch):
    from vllm_torchtpu.layers.core import attention_interface

    monkeypatch.setenv("TPU_BATCHED_RPA_IMPL", "default")
    assert (
        attention_interface.resolve_batched_rpa_fn()
        is attention_interface.ragged_paged_attention_batched
    )
    assert (
        attention_interface.resolve_batched_rpa_kv_cache_shape_fn()
        is attention_interface.rpa_batched.get_kv_cache_shape
    )

    monkeypatch.setenv("TPU_BATCHED_RPA_IMPL", "tokamax")
    assert (
        attention_interface.resolve_batched_rpa_fn()
        is tokamax_bridge.tokamax_ragged_paged_attention
    )
    assert (
        attention_interface.resolve_batched_rpa_kv_cache_shape_fn()
        is tokamax_bridge.tokamax_get_kv_cache_shape
    )


def _install_fake_tokamax_gdn(
    monkeypatch: pytest.MonkeyPatch,
    recorded: dict[str, Any],
) -> None:
    """Register fake `tokamax._src.ops.causal_conv1d_gated_delta_rule` modules."""

    def fused_conv1d_gdn(
        qkv: Any,
        b: Any,
        a: Any,
        states: Any,
        conv_weight: Any,
        conv_bias: Any,
        a_log: Any,
        dt_bias: Any,
        query_start_loc: Any,
        state_indices: Any,
        distribution: Any,
        seq_lens: Any,
        read_state_indices: Any = None,
        read_offsets: Any = None,
        ckpt_indices: Any = None,
        *,
        n_kq: int = 16,
        n_v: int = 32,
        recurrent_dtype: Any = None,
    ) -> tuple[Any, Any]:
        recorded["gdn_call"] = {
            "read_state_indices": read_state_indices,
            "read_offsets": read_offsets,
            "ckpt_indices": ckpt_indices,
            "n_kq": n_kq,
            "n_v": n_v,
            "recurrent_dtype": recurrent_dtype,
        }
        return states, "tokamax_gdn_out"

    config_mod = types.ModuleType(
        "tokamax._src.ops.causal_conv1d_gated_delta_rule.config"
    )
    wrapper_mod = types.ModuleType(
        "tokamax._src.ops.causal_conv1d_gated_delta_rule.wrapper"
    )
    setattr(wrapper_mod, "fused_conv1d_gdn", fused_conv1d_gdn)

    for name in (
        "tokamax",
        "tokamax._src",
        "tokamax._src.ops",
        "tokamax._src.ops.causal_conv1d_gated_delta_rule",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(
        sys.modules,
        "tokamax._src.ops.causal_conv1d_gated_delta_rule.config",
        config_mod,
    )
    monkeypatch.setitem(
        sys.modules,
        "tokamax._src.ops.causal_conv1d_gated_delta_rule.wrapper",
        wrapper_mod,
    )
    monkeypatch.setattr(tokamax_bridge, "_install_pltpu_compat", lambda: None)
    tokamax_bridge._import_tokamax_gdn.cache_clear()


def test_gdn_impl_env_choices(monkeypatch):
    monkeypatch.delenv("TPU_GDN_IMPL", raising=False)
    assert envs.TPU_GDN_IMPL == "default"
    monkeypatch.setenv("TPU_GDN_IMPL", "tokamax")
    assert envs.TPU_GDN_IMPL == "tokamax"
    monkeypatch.setenv("TPU_GDN_IMPL", "invalid_backend")
    with pytest.raises(ValueError, match="TPU_GDN_IMPL"):
        _ = envs.TPU_GDN_IMPL


def test_gdn_impl_propagated_on_platform():
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    assert "TPU_GDN_IMPL" in TpuPlatform.additional_env_vars


def test_tokamax_gdn_missing_package_raises_clear_error(monkeypatch):
    monkeypatch.setattr(tokamax_bridge, "_install_pltpu_compat", lambda: None)

    def _raise_missing(name: str) -> Any:
        raise ModuleNotFoundError(f"No module named '{name}'")

    monkeypatch.setattr(tokamax_bridge.importlib, "import_module", _raise_missing)
    qkv = _FakeArray((32, 6144))
    with pytest.raises(ImportError, match="TPU_GDN_IMPL=tokamax"):
        tokamax_bridge.tokamax_fused_conv1d_gdn(
            qkv, None, None, None, None, None, None, None, None, None, None, None
        )


def test_tokamax_gdn_forwards_read_offsets_and_ckpt_indices_by_keyword(monkeypatch):
    recorded: dict[str, Any] = {}
    _install_fake_tokamax_gdn(monkeypatch, recorded)
    qkv = _FakeArray((64, 6144))
    states = ("conv_state", "rec_state")

    new_states, out = tokamax_bridge.tokamax_fused_conv1d_gdn(
        qkv,
        "b",
        "a",
        states,
        "conv_w",
        "conv_b",
        "a_log",
        "dt_bias",
        "query_start_loc",
        "state_indices",
        "distribution",
        "seq_lens",
        "read_offsets_val",
        "ckpt_indices_val",
        n_kq=16,
        n_v=32,
        recurrent_dtype="float32",
        unsupported_kwarg="dropped",
    )

    assert new_states is states
    assert out == "tokamax_gdn_out"
    call = recorded["gdn_call"]
    assert call["read_state_indices"] is None
    assert call["read_offsets"] == "read_offsets_val"
    assert call["ckpt_indices"] == "ckpt_indices_val"
    assert call["n_kq"] == 16
    assert call["n_v"] == 32
    assert call["recurrent_dtype"] == "float32"


def test_resolve_gdn_fn(monkeypatch):
    from vllm_torchtpu.layers.core import gdn_attention

    monkeypatch.setenv("TPU_GDN_IMPL", "default")
    assert (
        gdn_attention.resolve_gdn_fn()
        is gdn_attention.gdn_v3_wrapper.fused_conv1d_gdn
    )
    monkeypatch.setenv("TPU_GDN_IMPL", "tokamax")
    assert gdn_attention.resolve_gdn_fn() is tokamax_bridge.tokamax_fused_conv1d_gdn
