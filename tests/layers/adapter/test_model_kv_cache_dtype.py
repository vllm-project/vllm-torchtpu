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
"""A model directory registers a --kv-cache-dtype for its architectures."""

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import pytest
import torch
import vllm.config.cache as vllm_cache
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from tests.kernels.experimental.batched_rpa.batched_rpa_test_utils import (
    trace_ragged_paged_attention,
)
from vllm_torchtpu import dtype_utils, kv_cache_dtypes
from vllm_torchtpu.kernels.experimental.batched_rpa.configs import KVLayout
from vllm_torchtpu.layers.adapter import attention
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms import tpu_block_size_utils
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

register = kv_cache_dtypes.register_model_kv_cache_dtype


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    monkeypatch.setattr(kv_cache_dtypes, "_REGISTERED", {})
    # vLLM's --kv-cache-dtype registry, which the merge step extends.
    monkeypatch.setattr(vllm_cache, "KV_CACHE_DTYPES", list(vllm_cache.KV_CACHE_DTYPES))
    monkeypatch.setattr(vllm_cache, "_KV_CACHE_DTYPE_HANDLERS", {})
    monkeypatch.setattr(
        vllm_cache,
        "STR_DTYPE_TO_TORCH_DTYPE",
        dict(vllm_cache.STR_DTYPE_TO_TORCH_DTYPE),
    )
    saved = dict(dtype_utils.TPU_STR_DTYPE_TO_TORCH_DTYPE)
    yield
    dtype_utils.TPU_STR_DTYPE_TO_TORCH_DTYPE.clear()
    dtype_utils.TPU_STR_DTYPE_TO_TORCH_DTYPE.update(saved)


def _config(cache_dtype, *architectures):
    return SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        model_config=SimpleNamespace(
            architectures=list(architectures), dtype=torch.bfloat16
        ),
    )


class _PastKVCacheDtypeCheck(Exception):
    pass


def _check_and_update_config(vllm_config):
    """Runs `check_and_update_config` up to the step after the KV cache dtype
    check; reaching that step means the check passed."""
    with (
        patch(
            "vllm_torchtpu.platforms.tpu_platform._validate_phased_profiling_config",
            side_effect=_PastKVCacheDtypeCheck,
        ),
        pytest.raises(_PastKVCacheDtypeCheck),
    ):
        TpuPlatform.check_and_update_config(vllm_config)


def test_unregistered_dtype_is_unsupported():
    assert "int4_x" not in dtype_utils.TPU_STR_DTYPE_TO_TORCH_DTYPE
    assert not vllm_cache.is_known_kv_cache_dtype("int4_x")
    # Built-in names do not go through the check.
    _check_and_update_config(_config("fp8", "ArchB"))


def test_registered_dtype_only_for_its_architectures():
    register("int4_x", "float8_e4m3fn", "ArchA")
    _check_and_update_config(_config("int4_x", "ArchA"))
    with pytest.raises(ValueError, match="not supported for architectures"):
        TpuPlatform.check_and_update_config(_config("int4_x", "ArchB"))
    # dtype_utils is loaded, so the storage dtype is there at once.
    assert attention.TPU_STR_DTYPE_TO_TORCH_DTYPE["int4_x"] is torch.float8_e4m3fn
    with pytest.raises(ValueError, match="already stores"):
        register("int4_x", "uint8", "ArchB")


def test_registration_needs_an_architecture():
    with pytest.raises(ValueError, match="names no architecture"):
        register("int4_x", "float8_e4m3fn")
    assert not kv_cache_dtypes.is_registered("int4_x")


def test_registering_again_adds_architectures():
    register("int4_x", "float8_e4m3fn", "ArchA")
    register("int4_x", "float8_e4m3fn", "ArchB")
    assert kv_cache_dtypes.supported("int4_x", ["ArchA"])
    assert kv_cache_dtypes.supported("int4_x", ["ArchB"])
    assert not kv_cache_dtypes.supported("int4_x", ["ArchC"])
    _check_and_update_config(_config("int4_x", "ArchA"))
    _check_and_update_config(_config("int4_x", "ArchB"))


def test_unlisted_name_is_registered_with_vllm():
    register("int4_x", "float8_e4m3fn", "ArchA")
    assert vllm_cache.is_known_kv_cache_dtype("int4_x")
    assert vllm_cache.CacheConfig(cache_dtype="int4_x").cache_dtype == "int4_x"
    handler = vllm_cache.get_kv_cache_dtype_handler("int4_x")
    assert handler.torch_dtype() is torch.float8_e4m3fn
    # A name vLLM lists keeps vLLM's own handling.
    register("int4_per_token_head", "float8_e4m3fn", "ArchA")
    assert vllm_cache.get_kv_cache_dtype_handler("int4_per_token_head") is None


@pytest.mark.parametrize("name", ["fp8", "int8", "bfloat16", "auto"])
def test_builtin_name_is_rejected(name):
    with pytest.raises(ValueError, match="is built in"):
        register(name, "float8_e4m3fn", "ArchA")
    assert not kv_cache_dtypes.is_registered(name)


@pytest.mark.parametrize("storage_dtype", ["float8_e4m3", "nn", "Tensor"])
def test_storage_dtype_must_be_a_torch_dtype(storage_dtype):
    with pytest.raises(ValueError, match="is not a torch.dtype"):
        register("int4_x", storage_dtype, "ArchA")
    assert not kv_cache_dtypes.is_registered("int4_x")
    assert "int4_x" not in dtype_utils.TPU_STR_DTYPE_TO_TORCH_DTYPE


@pytest.mark.parametrize("name", ["", "Int4_X", " int4_x", "int4_x\n"])
def test_non_normalized_name_is_rejected(name):
    with pytest.raises(ValueError, match="lowercase"):
        register(name, "float8_e4m3fn", "ArchA")


def test_fp8_follows_the_storage_dtype():
    register("int4_x", "float8_e4m3fn", "ArchA")
    register("int8_x", "int8", "ArchA")
    assert attention._is_fp8_kv_cache_dtype("int4_x")
    assert not attention._is_fp8_kv_cache_dtype("int8_x")
    for name in ("fp8", "fp8_e4m3", "fp8_e5m2"):
        assert attention._is_fp8_kv_cache_dtype(name)
    for name in ("auto", "bfloat16", "fp8_ds_mla", "int8"):
        assert not attention._is_fp8_kv_cache_dtype(name)


def test_layer_with_registered_name_quantizes_kv():
    register("int4_x", "float8_e4m3fn", "ArchA")
    # CPU CI does not always register torch's TPU device type.
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        layer = attention.PallasAttentionBackendImpl(
            num_heads=4,
            head_size=128,
            scale=1.0,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="int4_x",
        )
    assert layer.kv_cache_quantized_dtype is torch.float8_e4m3fn


def _cpu_vllm_config():
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    config.cache_config.kv_cache_layout = "LBNHC"
    return config


def _kernel_dtypes(impl, layer, cache_name):
    """Runs a batched RPA layer's forward on bf16 K/V (a bf16 model) with a
    cache in ``--kv-cache-dtype cache_name``'s dtype, and returns the jax
    dtypes of the keys, values and cache its kernel receives."""
    tokens, head_size = 4, 128
    seen = []

    def fake_kernel(kv_cache, query, key, value, *_args):
        seen.extend((key.dtype, value.dtype, kv_cache.dtype))
        return torch.zeros_like(query)

    kv_cache = torch.zeros(
        attention.PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
            2, 128, 1, head_size, cache_name
        ),
        dtype=attention._resolve_kv_cache_dtype(cache_name),
    )
    metadata = AttentionMetadata(
        input_positions=torch.arange(tokens, dtype=torch.int32),
        block_tables=torch.zeros(2, dtype=torch.int32),
        seq_lens=torch.tensor([tokens], dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
    )
    kv = torch.ones(tokens, head_size, dtype=torch.bfloat16)
    with (
        patch.object(impl, "_build_rpa_kernel", return_value=fake_kernel),
        patch.object(attention, "synchronize_tensors", lambda *a, **k: None),
        set_vllm_model_wrapper_context(mesh=SimpleNamespace()),
    ):
        impl.forward(
            layer=layer,
            query=torch.ones(tokens, 4 * head_size, dtype=torch.bfloat16),
            key=kv,
            value=kv.clone(),
            kv_cache=kv_cache,
            attn_metadata=metadata,
        )
    to_jax = attention.pallas_impl.TORCH_TO_JAX_DTYPE_MAP
    return tuple(jnp.dtype(to_jax[dtype]) for dtype in seen)


def _batched_kernel_dtypes(name):
    """`_kernel_dtypes` for a layer and a cache of ``--kv-cache-dtype name``."""
    with set_current_vllm_config(_cpu_vllm_config()):
        impl = attention.PallasBatchedRPAAttentionBackendImpl(
            num_heads=4,
            head_size=128,
            scale=1.0,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=name,
        )
        layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
        return _kernel_dtypes(impl, layer, name)


@pytest.mark.parametrize(
    "name", ["bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2", "registered_fp8"]
)
def test_batched_kernel_accepts_the_kv_the_layer_writes(name):
    """The layer quantizes K/V to an fp8 cache's dtype, a registered fp8
    storage dtype included, and writes bf16 K/V to a bf16 cache: the
    kernel's K/V dtype check accepts each."""
    register("registered_fp8", "float8_e5m2", "ArchA")
    k_dtype, v_dtype, cache_dtype = _batched_kernel_dtypes(name)
    assert k_dtype == v_dtype == cache_dtype
    trace_ragged_paged_attention(
        k_dtype, v_dtype, cache_dtype, KVLayout.HEAD_ALONG_SUBLANE
    )


def test_batched_kernel_refuses_unquantized_kv_for_a_registered_dtype():
    """The layer quantizes only to an fp8 storage dtype, so with another one
    that is not the model dtype its K/V reach the kernel unconverted. The
    kernel refuses them when traced, naming both dtypes, instead of failing
    in the TPU compiler."""
    register("int8_x", "int8", "ArchA")
    dtypes = _batched_kernel_dtypes("int8_x")
    assert [dtype.name for dtype in dtypes] == ["bfloat16", "bfloat16", "int8"]
    with pytest.raises(
        ValueError,
        match=r"keys \(bfloat16\) and values \(bfloat16\) must have the KV "
        r"cache's dtype \(int8\)",
    ):
        trace_ragged_paged_attention(*dtypes, KVLayout.HEAD_ALONG_SUBLANE)


def test_batched_kernel_refuses_unquantized_kv_of_a_skipped_layer():
    """vLLM gives a layer in --kv-cache-dtype-skip-layers the dtype auto, so
    the layer leaves its K/V in bf16, while the TPU runner allocates every
    attention layer's cache in the --kv-cache-dtype dtype. With fp8 the
    kernel refuses the skipped layer's K/V when traced, naming both dtypes."""
    config = _cpu_vllm_config()
    config.cache_config.cache_dtype = "fp8"
    config.cache_config.kv_cache_dtype_skip_layers = ["0"]
    with set_current_vllm_config(config):
        skipped, kept = [
            Attention(
                4,
                128,
                1.0,
                num_kv_heads=1,
                cache_config=config.cache_config,
                prefix=f"model.layers.{index}.self_attn.attn",
                attn_backend=attention.PallasBatchedRPAAttentionBackend,
            )
            for index in (0, 1)
        ]
        assert (skipped.kv_cache_dtype, kept.kv_cache_dtype) == ("auto", "fp8")
        skipped_dtypes = _kernel_dtypes(skipped.impl, skipped, "fp8")
        kept_dtypes = _kernel_dtypes(kept.impl, kept, "fp8")
    assert [dtype.name for dtype in kept_dtypes] == ["float8_e4m3fn"] * 3
    trace_ragged_paged_attention(*kept_dtypes, KVLayout.HEAD_ALONG_SUBLANE)
    assert [dtype.name for dtype in skipped_dtypes] == [
        "bfloat16",
        "bfloat16",
        "float8_e4m3fn",
    ]
    with pytest.raises(
        ValueError,
        match=r"keys \(bfloat16\) and values \(bfloat16\) must have the KV "
        r"cache's dtype \(float8_e4m3fn\)",
    ):
        trace_ragged_paged_attention(*skipped_dtypes, KVLayout.HEAD_ALONG_SUBLANE)


def test_block_sizing_resolves_registered_name():
    register("int4_x", "float8_e4m3fn", "ArchA")
    resolved = tpu_block_size_utils._resolve_tpu_cache_dtype(_config("int4_x"))
    assert resolved is torch.float8_e4m3fn


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )


def test_registry_imports_no_framework():
    res = _run(
        "import sys\n"
        "for n in ('torch', 'torch_tpu', 'jax', 'jaxlib', 'vllm', 'numpy'):\n"
        "    sys.modules[n] = None\n"
        "from vllm_torchtpu import kv_cache_dtypes\n"
        "kv_cache_dtypes.register_model_kv_cache_dtype("
        "'int4_x', 'float8_e4m3fn', 'ArchA')\n"
    )
    assert res.returncode == 0, res.stderr


def test_name_registered_before_import_is_merged_at_import():
    # Without vLLM loaded first, so vllm.config.cache imports this module
    # while it is itself still importing.
    res = _run(
        "import sys\n"
        "from vllm_torchtpu import kv_cache_dtypes\n"
        "kv_cache_dtypes.register_model_kv_cache_dtype("
        "'int4_x', 'float8_e4m3fn', 'ArchA')\n"
        "assert 'vllm_torchtpu.dtype_utils' not in sys.modules\n"
        "import torch\n"
        "from vllm_torchtpu.layers.adapter import attention\n"
        "assert attention.TPU_STR_DTYPE_TO_TORCH_DTYPE['int4_x'] is "
        "torch.float8_e4m3fn\n"
    )
    assert res.returncode == 0, res.stderr


def test_name_registered_at_plugin_load_reaches_vllm():
    # Plugin load imports the attention layers before it runs register().
    res = _run(
        "import vllm_torchtpu.layers\n"
        "from vllm.config.cache import CacheConfig\n"
        "from vllm_torchtpu import kv_cache_dtypes\n"
        "kv_cache_dtypes.register_model_kv_cache_dtype("
        "'int4_x', 'float8_e4m3fn', 'ArchA')\n"
        "assert CacheConfig(cache_dtype='int4_x').cache_dtype == 'int4_x'\n"
    )
    assert res.returncode == 0, res.stderr
