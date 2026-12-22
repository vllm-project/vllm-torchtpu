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
"""Unit tests for MiniMax M3 model hooks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_torchtpu.models.minimax_m3.hooks import _verify_dcp


class TestMinimaxDcpPrefixMatchUnit:
    @pytest.mark.parametrize(
        ("connector_name", "expected_pmu"),
        [
            (None, 128),
            ("TPURaidenOffloadingConnector", 128),
            ("TPURaidenConnector", None),
            ("TPUMultiConnector", None),
        ],
    )
    def test_verify_dcp_prefix_match_unit_respects_pd_connectors(
        self, connector_name, expected_pmu
    ):
        vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8,
                decode_context_parallel_size=4,
                cp_kv_cache_interleave_size=128,
            ),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(num_key_value_heads=4)
            ),
            cache_config=SimpleNamespace(
                enable_prefix_caching=True,
                prefix_match_unit=None,
            ),
            kv_transfer_config=(
                None
                if connector_name is None
                else SimpleNamespace(kv_connector=connector_name)
            ),
            speculative_config=None,
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        )
        _verify_dcp(vllm_config, block_size=128)
        assert vllm_config.cache_config.prefix_match_unit == expected_pmu

    @pytest.mark.parametrize(
        ("connector_name", "extra", "expected_pmu"),
        [
            ("TPURaidenConnector", {}, 128),
            (
                "TPUMultiConnector",
                {
                    "connectors": [
                        {"kv_connector": "TPURaidenConnector"},
                        {"kv_connector": "TPURaidenOffloadingConnector"},
                    ]
                },
                128,
            ),
            (
                "TPUMultiConnector",
                {
                    "connectors": [
                        {"kv_connector": "NixlConnector"},
                        {"kv_connector": "TPURaidenOffloadingConnector"},
                    ]
                },
                None,
            ),
            ("NixlConnector", {}, None),
        ],
    )
    def test_verify_dcp_prefix_match_unit_opts_in_pd_connectors(
        self, monkeypatch, connector_name, extra, expected_pmu
    ):
        monkeypatch.setenv("TPU_DCP_PD_FINE_PREFIX", "1")
        vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8,
                decode_context_parallel_size=8,
                cp_kv_cache_interleave_size=128,
            ),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(num_key_value_heads=4)
            ),
            cache_config=SimpleNamespace(
                enable_prefix_caching=True,
                prefix_match_unit=None,
            ),
            kv_transfer_config=SimpleNamespace(
                kv_connector=connector_name,
                kv_connector_extra_config=extra,
            ),
            speculative_config=None,
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        )
        _verify_dcp(vllm_config, block_size=128)
        assert vllm_config.cache_config.prefix_match_unit == expected_pmu
