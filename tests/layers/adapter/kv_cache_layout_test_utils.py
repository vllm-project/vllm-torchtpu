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
"""A current vLLM config with the KV cache layout resolved as the runner
resolves it, shared by the layout and kernel page tests
(test_kv_cache_layout_wiring.py and test_raiden_pd_kernel_page.py)."""

import contextlib


@contextlib.contextmanager
def kv_layout_vllm_config(monkeypatch, layout, configure=None):
    """Yield a CPU ``VllmConfig`` on the batched-RPA backend
    (``--attention-backend CUSTOM``) whose KV cache layout is resolved from
    ``VLLM_KV_CACHE_LAYOUT=layout`` (unset for None), as the current config.

    ``configure(config)``, if given, edits the config after the layout is
    resolved and before it becomes current. vLLM's environment cache is off
    inside the block, and ``monkeypatch`` is undone after it, with whatever
    the caller patched before entering.
    """
    from vllm import envs as vllm_envs
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.config.attention import AttentionConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

    was_cached = vllm_envs._is_envs_cache_enabled()
    vllm_envs.disable_envs_cache()
    try:
        if layout is None:
            monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        else:
            monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", layout)
        config = VllmConfig(
            device_config=DeviceConfig(device="cpu"),
            attention_config=AttentionConfig(backend=AttentionBackendEnum.CUSTOM),
        )
        resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
        if configure is not None:
            configure(config)
        with set_current_vllm_config(config):
            yield config
    finally:
        monkeypatch.undo()
        if was_cached:
            vllm_envs.enable_envs_cache()
