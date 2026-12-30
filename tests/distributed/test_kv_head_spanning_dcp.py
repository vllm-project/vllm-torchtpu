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
"""GQA DCP up to the TP size for registered architectures."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
from vllm.config import (
    DeviceConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.model import ModelConfig
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_torchtpu import patch_registry
from vllm_torchtpu.distributed import dcp
from vllm_torchtpu.platforms.dcp_validation import (
    DcpStaticSupportValidator,
    admissible_dcp_sizes,
)


def _parallel(tp: int, dcp_size: int) -> ParallelConfig:
    return ParallelConfig(
        tensor_parallel_size=tp, decode_context_parallel_size=dcp_size
    )


def _model(arch: str, heads: int = 32, kv_heads: int = 4) -> SimpleNamespace:
    # The ModelConfig fields vLLM's verify_with_parallel_config reads.
    return SimpleNamespace(
        architectures=[arch],
        use_mla=False,
        model_arch_config=SimpleNamespace(
            total_num_attention_heads=heads, total_num_kv_heads=kv_heads
        ),
        get_total_num_kv_heads=lambda: kv_heads,
        verify_eplb_config=lambda parallel_config: None,
        multimodal_config=None,
    )


@pytest.fixture(autouse=True)
def patched(monkeypatch):
    # Undo the installed wrapper and the registry after each test.
    monkeypatch.setattr(
        ModelConfig,
        "verify_with_parallel_config",
        ModelConfig.verify_with_parallel_config,
    )
    monkeypatch.setattr(dcp, "_KV_HEAD_SPANNING_DCP_ARCHITECTURES", set())
    dcp._patch_vllm_gqa_dcp_limit()
    wrapper = ModelConfig.verify_with_parallel_config
    dcp._patch_vllm_gqa_dcp_limit()  # the marker makes it install once
    assert ModelConfig.verify_with_parallel_config is wrapper
    dcp.register_kv_head_spanning_dcp_architectures("ArchA")


def test_patch_carries_its_marker() -> None:
    assert ModelConfig.verify_with_parallel_config._tpu_gqa_dcp_limit_patch


def test_patch_is_registered_at_plugin_load() -> None:
    plugin_load = [
        p.target for p in patch_registry.PATCHES if "plugin_load" in p.stages
    ]
    assert "vllm_torchtpu.distributed.dcp:_patch_vllm_gqa_dcp_limit" in plugin_load


def test_registered_architecture_spans_kv_heads() -> None:
    # TP 8 over 4 KV heads caps vLLM's GQA DCP at 2; ArchA may use 8.
    ModelConfig.verify_with_parallel_config(_model("ArchA"), _parallel(8, 8))
    ModelConfig.verify_with_parallel_config(_model("ArchA"), _parallel(8, 4))


def test_unregistered_architecture_keeps_vllm_check() -> None:
    with pytest.raises(ValueError, match="exceeds the maximum"):
        ModelConfig.verify_with_parallel_config(_model("ArchB"), _parallel(8, 8))


def test_tp_equal_to_kv_heads() -> None:
    # TP 4 over 4 KV heads caps vLLM's GQA DCP at 1.
    ModelConfig.verify_with_parallel_config(_model("ArchA"), _parallel(4, 4))
    with pytest.raises(ValueError, match="greater than the model's total number"):
        ModelConfig.verify_with_parallel_config(_model("ArchB"), _parallel(4, 4))


def test_registered_dcp_groups_hold_whole_kv_heads() -> None:
    # TP 12 over 4 KV heads: 3 replicas per KV head, so DCP 4 would split the
    # replicas of one KV head across groups.
    model = _model("ArchA", heads=48, kv_heads=4)
    with pytest.raises(ValueError, match="multiple of"):
        ModelConfig.verify_with_parallel_config(model, _parallel(12, 4))
    ModelConfig.verify_with_parallel_config(model, _parallel(12, 6))


@pytest.mark.parametrize(
    ("arch", "tp", "dcp_size", "spans"),
    [
        ("ArchA", 8, 8, True),  # cap 2: the group holds 4 KV heads
        ("ArchA", 8, 2, False),  # within one KV head's replicas
        ("ArchB", 8, 8, False),  # not registered
    ],
)
def test_dcp_group_spans_kv_heads(arch, tp, dcp_size, spans) -> None:
    config = SimpleNamespace(
        model_config=_model(arch), parallel_config=_parallel(tp, dcp_size)
    )
    assert dcp.dcp_group_spans_kv_heads(config) is spans


def _dcp_config(arch: str, tp: int, dcp_size: int, heads: int, kv_heads: int):
    # The config fields the platform's DCP admission reads.
    return SimpleNamespace(
        model_config=_model(arch, heads, kv_heads),
        parallel_config=_parallel(tp, dcp_size),
    )


@pytest.mark.parametrize(
    "tp,kv_heads,dcp_size,q_heads",
    [
        # Qwen3.5-397B's shape (2 KV heads) at TP8 and DCP8, which the
        # platform's DCP admission refuses for an unregistered architecture.
        (8, 2, 8, 32),
        (16, 2, 16, 32),
        # 3 TP replicas per KV head: a group of 6 holds 2 whole heads.
        (12, 4, 6, 48),
        # TP equal to the KV heads: every rank holds its own head.
        (4, 4, 4, 32),
    ],
)
def test_registered_architecture_may_span_kv_heads(tp, kv_heads, dcp_size, q_heads):
    """A registered architecture runs a DCP group wider than a KV head's TP
    replicas with its own kernel, so the platform's DCP admission leaves to
    this module every such layout its check admits. The same layout is still
    refused for an architecture that is not registered."""
    ModelConfig.verify_with_parallel_config(
        _model("ArchA", q_heads, kv_heads), _parallel(tp, dcp_size)
    )
    spanning = _dcp_config("ArchA", tp, dcp_size, q_heads, kv_heads)
    assert dcp.dcp_group_spans_kv_heads(spanning)
    config = DcpStaticSupportValidator.validate_platform_config(spanning)
    assert config.dcp_size == dcp_size
    assert dcp_size not in admissible_dcp_sizes(tp, kv_heads)
    with pytest.raises(ValueError, match="must share one KV head"):
        DcpStaticSupportValidator.validate_platform_config(
            _dcp_config("ArchB", tp, dcp_size, q_heads, kv_heads)
        )


@pytest.mark.parametrize(
    "tp,kv_heads,dcp_size,q_heads",
    [
        # Within one KV head's TP replicas, yet across two heads' ranks.
        (6, 2, 2, 12),
        (12, 4, 2, 48),
        (12, 2, 4, 48),
    ],
)
def test_registered_architecture_keeps_the_head_rule_within_a_heads_replicas(
    tp, kv_heads, dcp_size, q_heads
):
    """A DCP group no wider than a KV head's TP replicas runs the stock
    kernels even for a registered architecture, and vLLM's check admits it,
    so the platform's head rule still refuses one that holds two heads."""
    ModelConfig.verify_with_parallel_config(
        _model("ArchA", q_heads, kv_heads), _parallel(tp, dcp_size)
    )
    config = _dcp_config("ArchA", tp, dcp_size, q_heads, kv_heads)
    assert not dcp.dcp_group_spans_kv_heads(config)
    with pytest.raises(ValueError, match="register_kv_head_spanning_dcp_architectures"):
        DcpStaticSupportValidator.validate_platform_config(config)


def _initialize_stock_dcp_kernel(monkeypatch, arch: str, dcp_size: int) -> list:
    """Run `PallasAttentionBackendImpl.initialize_kernel` down its DCP branch
    with the process group and the kernel builder stubbed; returns the builder
    calls."""
    from vllm_torchtpu.layers.adapter import attention
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    built: list = []
    monkeypatch.setattr(
        attention,
        "_get_dcp_group",
        lambda: SimpleNamespace(world_size=dcp_size, rank_in_group=0),
    )
    monkeypatch.setattr(
        attention,
        "_build_dcp_kernels",
        lambda **kwargs: built.append(kwargs) or (None, None),
    )
    # CPU CI has no TPU device type; the constructor only needs a current
    # config with a resolved KV cache layout.
    cpu_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(cpu_config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(cpu_config):
        impl = attention.PallasAttentionBackendImpl(
            num_heads=8,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
        )
    config = SimpleNamespace(
        model_config=_model(arch), parallel_config=_parallel(8, dcp_size)
    )
    with set_vllm_model_wrapper_context(mesh=None, vllm_config=config):
        impl.initialize_kernel(SimpleNamespace())
    return built


def test_stock_dcp_kernel_rejects_a_group_spanning_kv_heads(monkeypatch) -> None:
    with pytest.raises(NotImplementedError, match="spans KV heads"):
        _initialize_stock_dcp_kernel(monkeypatch, "ArchA", 8)


@pytest.mark.parametrize(("arch", "dcp_size"), [("ArchA", 2), ("ArchB", 8)])
def test_stock_dcp_kernel_builds_within_kv_head_replicas(
    monkeypatch, arch, dcp_size
) -> None:
    assert len(_initialize_stock_dcp_kernel(monkeypatch, arch, dcp_size)) == 1


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )


def test_framework_free_registry_reaches_dcp() -> None:
    # A model directory's import-free register() fills dcp_architectures at
    # plugin load; the EngineCore's DCP check (dcp) reads the same set.
    res = _run(
        "from vllm_torchtpu.distributed import dcp_architectures\n"
        "dcp_architectures.register('ArchB')\n"
        "from vllm_torchtpu.distributed import dcp\n"
        "assert 'ArchB' in dcp._KV_HEAD_SPANNING_DCP_ARCHITECTURES\n"
    )
    assert res.returncode == 0, res.stderr


def test_framework_free_registry_imports_no_framework() -> None:
    res = _run(
        "import sys\n"
        "for n in ('torch', 'torch_tpu', 'jax', 'jaxlib', 'vllm', 'numpy'):\n"
        "    sys.modules[n] = None\n"
        "from vllm_torchtpu.distributed import dcp_architectures\n"
        "dcp_architectures.register('ArchB')\n"
    )
    assert res.returncode == 0, res.stderr
