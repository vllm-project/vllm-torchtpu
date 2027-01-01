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
"""Parsing of boolean `--additional-config` switches."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from vllm_torchtpu.additional_config_flags import (
    ATTN_BATCHED_RPA_KEY,
    DENSE_SEQUENCE_PARALLEL_KEY,
    DENSE_SP_HIER_RS_KEY,
    DP_VOCAB_EMBED_ROWS_KEY,
    EMIT_PLACEMENT_KEY,
    FUSED_GATED_MLP_FP8_KEY,
    FUSED_RMSNORM_FP8_KEY,
    LM_HEAD_HIDDEN_MAJOR_KEY,
    MOE_PACKED_DISPATCH_KEY,
    MOE_REMOTE_SCATTER_KEY,
    NEWREQ_BLKARR_KEY,
    PCP_ATTN_KV_PAGES_KEY,
    ROUTING_MOE_GMM_VMEM_FRACTION_KEY,
    additional_config_bool,
    dense_sp_hier_rs_mode,
    pcp_attn_kv_pages,
    routing_moe_gmm_vmem_fraction,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

BOOL_KEYS = [
    DENSE_SEQUENCE_PARALLEL_KEY,
    FUSED_RMSNORM_FP8_KEY,
    MOE_PACKED_DISPATCH_KEY,
    MOE_REMOTE_SCATTER_KEY,
    ATTN_BATCHED_RPA_KEY,
    FUSED_GATED_MLP_FP8_KEY,
    EMIT_PLACEMENT_KEY,
    NEWREQ_BLKARR_KEY,
    LM_HEAD_HIDDEN_MAJOR_KEY,
    DP_VOCAB_EMBED_ROWS_KEY,
]


def _config(**additional_config: object) -> VllmConfig:
    return cast("VllmConfig", SimpleNamespace(additional_config=additional_config))


@pytest.mark.parametrize("key", BOOL_KEYS)
@pytest.mark.parametrize(
    "vllm_config",
    [
        None,
        cast("VllmConfig", SimpleNamespace(additional_config=None)),
        _config(),
    ],
    ids=["no_vllm_config", "none_additional_config", "unset"],
)
def test_additional_config_bool_defaults_false(
    key: str, vllm_config: VllmConfig | None
) -> None:
    assert additional_config_bool(vllm_config, key) is False


@pytest.mark.parametrize("key", BOOL_KEYS)
@pytest.mark.parametrize("value", [False, True])
def test_additional_config_bool_accepts_bool(key: str, value: bool) -> None:
    assert additional_config_bool(_config(**{key: value}), key) is value


@pytest.mark.parametrize("key", BOOL_KEYS)
@pytest.mark.parametrize("value", ["true", "false", 1, None])
def test_additional_config_bool_rejects_non_bool(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        additional_config_bool(_config(**{key: value}), key)


@pytest.mark.parametrize(
    "vllm_config",
    [
        None,
        cast("VllmConfig", SimpleNamespace(additional_config=None)),
        _config(),
        _config(**{ROUTING_MOE_GMM_VMEM_FRACTION_KEY: None}),
    ],
    ids=["no_vllm_config", "none_additional_config", "unset", "null"],
)
def test_routing_moe_gmm_vmem_fraction_reads_none_when_unset(
    vllm_config: VllmConfig | None,
) -> None:
    assert routing_moe_gmm_vmem_fraction(vllm_config) is None


@pytest.mark.parametrize("value, expected", [(0.6, 0.6), (1, 1.0), (1.0, 1.0)])
def test_routing_moe_gmm_vmem_fraction_accepts_values_in_range(
    value: object, expected: float
) -> None:
    config = _config(**{ROUTING_MOE_GMM_VMEM_FRACTION_KEY: value})
    assert routing_moe_gmm_vmem_fraction(config) == expected


@pytest.mark.parametrize(
    "value", [0, -0.1, 1.2, float("nan"), float("inf"), "0.8", True]
)
def test_routing_moe_gmm_vmem_fraction_rejects_anything_else(value: object) -> None:
    """A budget of 0 or below has no room, one above 1 overshoots the limit it is
    a fraction of, nan and inf can't scale a byte count, and a string or a bool
    is a typo."""
    config = _config(**{ROUTING_MOE_GMM_VMEM_FRACTION_KEY: value})
    with pytest.raises(ValueError, match=ROUTING_MOE_GMM_VMEM_FRACTION_KEY):
        routing_moe_gmm_vmem_fraction(config)


@pytest.mark.parametrize(
    "vllm_config",
    [
        None,
        cast("VllmConfig", SimpleNamespace(additional_config=None)),
        _config(),
    ],
    ids=["no_vllm_config", "none_additional_config", "unset"],
)
def test_dense_sp_hier_rs_mode_defaults_off(vllm_config: VllmConfig | None) -> None:
    assert dense_sp_hier_rs_mode(vllm_config) == "off"


@pytest.mark.parametrize("value", ["int4", 1, True, None])
def test_dense_sp_hier_rs_mode_rejects_invalid(value: object) -> None:
    cfg = _config(**{DENSE_SEQUENCE_PARALLEL_KEY: True, DENSE_SP_HIER_RS_KEY: value})
    with pytest.raises(ValueError, match=DENSE_SP_HIER_RS_KEY):
        dense_sp_hier_rs_mode(cfg)


@pytest.mark.parametrize("mode", ["bf16", "fp8"])
def test_dense_sp_hier_rs_mode_requires_dense_sp(mode: str) -> None:
    with pytest.raises(ValueError, match=DENSE_SEQUENCE_PARALLEL_KEY):
        dense_sp_hier_rs_mode(_config(**{DENSE_SP_HIER_RS_KEY: mode}))
    cfg = _config(**{DENSE_SEQUENCE_PARALLEL_KEY: True, DENSE_SP_HIER_RS_KEY: mode})
    assert dense_sp_hier_rs_mode(cfg) == mode


@pytest.mark.parametrize(
    "vllm_config",
    [
        None,
        cast("VllmConfig", SimpleNamespace(additional_config=None)),
        _config(),
    ],
    ids=["no_vllm_config", "none_additional_config", "unset"],
)
def test_pcp_attn_kv_pages_defaults_to_auto(vllm_config: VllmConfig | None) -> None:
    assert pcp_attn_kv_pages(vllm_config) == "auto"


@pytest.mark.parametrize("value", ["auto", 1, 2, 4])
def test_pcp_attn_kv_pages_accepts_auto_and_positive_counts(value: object) -> None:
    assert pcp_attn_kv_pages(_config(**{PCP_ATTN_KV_PAGES_KEY: value})) == value


@pytest.mark.parametrize("value", [0, -1, "2", "AUTO", 2.0, True, None])
def test_pcp_attn_kv_pages_rejects_anything_else(value: object) -> None:
    """Zero pages hold no KV, a string count or a float is a typo, and True
    would otherwise read as one page."""
    config = _config(**{PCP_ATTN_KV_PAGES_KEY: value})
    with pytest.raises(ValueError, match=PCP_ATTN_KV_PAGES_KEY):
        pcp_attn_kv_pages(config)
