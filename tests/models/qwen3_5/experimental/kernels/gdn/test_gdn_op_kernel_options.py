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
"""The shared GDN layer's ops on the Qwen3.8 GDN kernel copy: the GDN decode
paths of a config reach the copy's kernel as its keywords through the shared
features `decode_switches.gdn_kernel_features` returns, and two-slot
checkpoints as `two_slot_ckpts`, baked into each op and into the pooled op's
key; two-slot checkpoints are refused for heads the copy cannot run them with
(`wrapper.two_slot_ckpts_fit`)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from model_features_test_utils import turn_on
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from tests.layers.adapter.test_gdn_attention_op import (
    _mesh,
    _qwen35_397b_gdn_attn,
    _vllm_config,
)
from vllm_torchtpu.core.kv_cache_compat import get_mamba_num_speculative_blocks
from vllm_torchtpu.models.qwen3_5.experimental import decode_switches
from vllm_torchtpu.models.qwen3_5.experimental.kernels.gdn import wrapper
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)

COPY = wrapper.__name__

# Decode path name -> kernel keyword of the pooled GDN op.
_POOLED_GDN_PATHS = {
    "gdn_window_tile": "window_tile",
    "gdn_packed": "packed_tokens",
    "gdn_single_launch": "single_launch",
    "gdn_paired_heads": "paired_heads",
}


def _decode_fast_paths(enabled=None, off=""):
    """additional_config with the tpu_decode_fast_paths section, ``off`` (a
    path name) in its off list; None leaves the section out."""
    if enabled is None:
        return {}
    return {"tpu_decode_fast_paths": {"enabled": enabled, "off": [off] if off else []}}


def _turn_on_paths(monkeypatch, enabled=None, off="", **features):
    """The copy, `features` and the GDN kernel features of the decode paths
    that `_decode_fast_paths(enabled, off)` turns on."""
    config = SimpleNamespace(additional_config=_decode_fast_paths(enabled, off))
    turn_on(
        monkeypatch,
        gdn_kernel_module=COPY,
        **decode_switches.gdn_kernel_features(config),
        **features,
    )


@pytest.fixture
def cpu_vllm_config_context():
    # CPU tensors and mocked kernels, as in tests/layers/adapter's GDN op tests.
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield config


def _qwen38_gdn_attn(prefix: str, *, tp_size: int = 1):
    attn = _qwen35_397b_gdn_attn(prefix, tp_size=tp_size)
    attn.num_k_heads = 4
    attn.num_v_heads = 32
    return attn


def test_the_copy_lists_the_decode_path_keywords_as_its_options():
    """The options the shared GDN layer lets the features pass the copy
    (`wrapper.FUSED_CONV1D_GDN_OPTIONS`) are the decode paths' keywords, each
    a static argument of its fused_conv1d_gdn."""
    keywords = {
        keyword
        for paths in decode_switches.GDN_KEYWORDS.values()
        for keyword in paths.values()
    }
    assert set(wrapper.FUSED_CONV1D_GDN_OPTIONS) == keywords
    assert keywords <= set(wrapper.FUSED_CONV1D_GDN_STATIC_ARGNAMES)


@pytest.mark.parametrize(
    ("fast", "off"),
    [(None, ""), (False, ""), (True, ""), *((True, p) for p in _POOLED_GDN_PATHS)],
)
def test_pooled_op_bakes_in_the_decode_paths(
    fast, off, cpu_vllm_config_context, monkeypatch
):
    """The decode paths that are on reach the pooled kernel call as its
    keywords; the others stay at the kernel's default (off)."""
    _turn_on_paths(monkeypatch, fast, off)
    attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
    captured = {}

    def fake_jax_op(_name, wrapped_fn, **_kwargs):
        captured["wrapped_fn"] = wrapped_fn
        return MagicMock()

    with (
        set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.pallas.jax_op",
            side_effect=fake_jax_op,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
            "gdn_attention_pooled_core_tpu",
        ) as mock_core,
    ):
        attn._build_pooled_gdn_op()
        captured["wrapped_fn"](*([MagicMock()] * 12))

    assert mock_core.call_args.kwargs["kernel_module"] == COPY
    options = dict(mock_core.call_args.kwargs["kernel_options"])
    for path, keyword in _POOLED_GDN_PATHS.items():
        assert options.get(keyword, False) is (fast is True and path != off)


def test_pooled_op_keys_on_the_decode_paths(cpu_vllm_config_context, monkeypatch):
    """Layers built under other decode paths get another op: each bakes in
    its own kernel variant. All paths off, all on, then each one off alone
    get an op each; all on again reuses its op."""
    attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
    settings = [
        (False, ""),
        (True, ""),
        *((True, path) for path in _POOLED_GDN_PATHS),
        (True, ""),
    ]
    with (
        set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.pallas.jax_op",
            side_effect=lambda *args, **kwargs: MagicMock(),
        ) as mock_jax_op,
    ):
        for fast, off in settings:
            _turn_on_paths(monkeypatch, fast, off)
            attn._build_pooled_gdn_op()

    assert mock_jax_op.call_count == len(settings) - 1


@pytest.mark.parametrize(
    ("setting", "num_spec", "two_slot"),
    [(True, 3, True), (True, 2, True), (True, 1, False), (False, 3, False)],
)
def test_pooled_op_passes_two_slot_ckpts(
    setting, num_spec, two_slot, monkeypatch, cpu_vllm_config_context
):
    turn_on(monkeypatch, gdn_kernel_module=COPY, gdn_two_slot_ckpts=setting)
    attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
    attn.num_spec = num_spec
    captured = {}

    def fake_jax_op(_name, wrapped_fn, **_kwargs):
        captured["wrapped_fn"] = wrapped_fn
        return MagicMock()

    with (
        set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.pallas.jax_op",
            side_effect=fake_jax_op,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op."
            "gdn_attention_pooled_core_tpu",
        ) as mock_core,
    ):
        attn._build_pooled_gdn_op()
        captured["wrapped_fn"](*([MagicMock()] * 12))

    options = dict(mock_core.call_args.kwargs["kernel_options"])
    assert options.get("two_slot_ckpts", False) is two_slot


@pytest.mark.parametrize(
    ("num_k_heads", "num_v_heads", "head_k_dim", "tp_size", "match"),
    [
        # Qwen3.5-397B at TP8: 2 key and 8 value heads per rank give a qkv
        # width of 1536, which does not fill whole vector registers.
        (16, 64, 128, 8, "qkv width 1536"),
        # A qkv width of 18432 (18 x 1024), but more value heads than a
        # lane row holds b and a values for.
        (4, 136, 128, 1, "4 key and 136 value heads"),
        # A qkv width of 2048, but key heads narrower than a lane row.
        (8, 8, 64, 1, "heads of 64 / 128 per rank"),
    ],
)
def test_two_slot_ckpts_refuse_heads_the_kernel_cannot_run(
    num_k_heads, num_v_heads, head_k_dim, tp_size, match, monkeypatch
):
    turn_on(monkeypatch, gdn_kernel_module=COPY, gdn_two_slot_ckpts=True)
    attn = _qwen35_397b_gdn_attn(
        "language_model.model.layers.0.linear_attn", tp_size=tp_size
    )
    attn.num_k_heads = num_k_heads
    attn.num_v_heads = num_v_heads
    attn.head_k_dim = head_k_dim
    attn.num_spec = 3
    attn.get_state_dtype = lambda: (torch.float32, torch.float32)
    vllm_config = _vllm_config(tp_size=tp_size)
    vllm_config.num_speculative_tokens = 3

    with pytest.raises(ValueError, match=match):
        attn.get_kv_cache_config(vllm_config)


def test_two_slot_ckpts_run_at_the_served_heads(monkeypatch):
    """One TP4 core of Qwen3.8 (4 key / 32 value heads of 128) declares one
    speculative block."""
    turn_on(monkeypatch, gdn_kernel_module=COPY, gdn_two_slot_ckpts=True)
    attn = _qwen38_gdn_attn("language_model.model.layers.0.linear_attn")
    attn.num_spec = 3
    attn.get_state_dtype = lambda: (torch.float32, torch.float32)
    vllm_config = _vllm_config()
    vllm_config.num_speculative_tokens = 3

    assert get_mamba_num_speculative_blocks(attn.get_kv_cache_config(vllm_config)) == 1


@pytest.mark.parametrize("fast", [False, True])
def test_dense_op_bakes_in_the_window_tile_path(
    fast, cpu_vllm_config_context, monkeypatch
):
    _turn_on_paths(monkeypatch, fast)
    attn = _qwen35_397b_gdn_attn("language_model.model.layers.0.linear_attn")
    with (
        set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()),
        patch(
            "vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op.pallas.jax_op",
        ) as mock_jax_op,
    ):
        attn._build_gdn_op()

    wrapped_fn = mock_jax_op.call_args.args[1]
    expected = (("window_tile", True),) if fast else ()
    assert wrapped_fn.keywords["kernel_options"] == expected
