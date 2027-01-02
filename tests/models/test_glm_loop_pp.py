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
"""GLM Loop PP4 admission and configuration validation tests.

Folded PP4 forward parity, ping-pong interleaving, and explicit GKV slot
tests live in ``tests/models/glm_loop/test_prefill_pp4_v2.py``.
Decode DCP/ephemeral-GKV tests live in ``tests/models/glm_loop/test_decode_dcp_v2.py``.
"""

from types import SimpleNamespace

import pytest

from scripts.glm54_bench.prepare import build_config
from vllm_torchtpu.models.glm_loop.config import GlmLoopTextConfig
from vllm_torchtpu.models.glm_loop.entry import TPUGlmLoopConfig
from vllm_torchtpu.models.glm_loop.layout import expand_glm_loop_config


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "4,4,8,2")
    monkeypatch.setenv("TPU_PP_HANDOFF_DEPTH", "2")
    monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", "0")
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
    monkeypatch.setenv("TPU_MOE_SEQUENCE_PARALLEL", "0")
    hf = GlmLoopTextConfig(**build_config())
    expand_glm_loop_config(hf)
    return SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(hf_text_config=hf),
        load_config=SimpleNamespace(load_format="dummy"),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=4,
            tensor_parallel_size=1,
            data_parallel_size=2,
            data_parallel_size_local=2,
            enable_expert_parallel=True,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            nnodes=1,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=1024,
            enable_chunked_prefill=True,
            async_scheduling=False,
        ),
        speculative_config=None,
        kv_transfer_config=None,
    )


def test_folded_pp4_and_unrestricted_single_stage(config) -> None:
    TPUGlmLoopConfig.verify_and_update_config(config)
    config.parallel_config.pipeline_parallel_size = 1
    config.speculative_config = SimpleNamespace(method="mtp")
    config.load_config.load_format = "auto"
    TPUGlmLoopConfig.verify_and_update_config(config)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("parallel_config.pipeline_parallel_size", 2),
        ("parallel_config.data_parallel_size", 4),
        ("parallel_config.data_parallel_size_local", 1),
        ("parallel_config.tensor_parallel_size", 2),
        ("parallel_config.enable_expert_parallel", False),
        ("parallel_config.decode_context_parallel_size", 2),
        ("parallel_config.prefill_context_parallel_size", 2),
        ("parallel_config.nnodes", 2),
        ("model_config.hf_text_config.loop_cycles", 3),
        ("model_config.hf_text_config.index_topk_pattern", "F" * 18),
        ("model_config.hf_text_config.num_hidden_layers", 12),
        ("model_config.hf_text_config.index_topk", 1024),
        ("model_config.hf_text_config.loop_swa_window", 256),
        ("load_config.load_format", "auto"),
        ("scheduler_config.async_scheduling", True),
        ("scheduler_config.enable_chunked_prefill", False),
        ("scheduler_config.max_num_batched_tokens", 2048),
        ("speculative_config", SimpleNamespace(method="mtp")),
        ("kv_transfer_config", object()),
    ],
)
def test_refuse_other_pipelines(config, key: str, value: object) -> None:
    *path, field = key.split(".")
    target = config
    for part in path:
        target = getattr(target, part)
    setattr(target, field, value)
    with pytest.raises(NotImplementedError, match="GLM Loop"):
        TPUGlmLoopConfig.verify_and_update_config(config)


@pytest.mark.parametrize(
    "name,value",
    [("TPU_PP_HANDOFF_DEPTH", "3"), ("VLLM_PP_LAYER_PARTITION", "4,5,5,4")],
)
def test_refuse_invalid_handoff(config, name, value, monkeypatch):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        TPUGlmLoopConfig.verify_and_update_config(config)


@pytest.mark.parametrize(
    "name", ["TPU_PRECOMPILE_PEER_REPLAY", "TPU_PARALLEL_PRECOMPILE"]
)
def test_refuse_out_of_order_precompile(
    config, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, "1")
    with pytest.raises(NotImplementedError, match="matching forward order"):
        TPUGlmLoopConfig.verify_and_update_config(config)


def test_full_pp4(config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "26,28,28,24")
    hf = GlmLoopTextConfig(**build_config(full=True))
    expand_glm_loop_config(hf)
    config.model_config.hf_text_config = hf
    config.load_config.load_format = "auto"
    config.parallel_config.data_parallel_size = 4
    TPUGlmLoopConfig.verify_and_update_config(config)
    pattern = hf.index_topk_pattern
    for i in (0, 26, 82):
        hf.index_topk_pattern = pattern[:i] + "S" + pattern[i + 1 :]
        with pytest.raises(NotImplementedError, match="full indexers"):
            TPUGlmLoopConfig.verify_and_update_config(config)
