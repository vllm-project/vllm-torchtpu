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
"""The MiniMax config hook fills the Raiden connector's host-store tuning keys
from the served reference's env flags and always-on values."""

import dataclasses
from types import SimpleNamespace

import pytest
from vllm.config import KVTransferConfig

from vllm_torchtpu.models.minimax_m3.experimental import hooks, settings
from vllm_torchtpu.offload.raiden_store import HostStoreTuning

_ENV_NAMES = (
    "TPU_RAIDEN_FLUSH_REAL_REUSE",
    "TPU_RAIDEN_LRU_REFRESH",
    "TPU_RAIDEN_STAGED_RESCUE",
    "TPU_RAIDEN_STAGED_RESCUE_SPLIT",
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_MIB",
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS",
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB",
    "VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH",
)

# The Raiden env flags of the served KV-offload commands (c32/c48/c64, the
# full-best jobs and the r5c2 line).
_C32_C48 = {
    "TPU_RAIDEN_FLUSH_REAL_REUSE": "1",
    "TPU_RAIDEN_LRU_REFRESH": "2",
    "TPU_RAIDEN_STAGED_RESCUE": "1",
    "TPU_RAIDEN_STAGED_RESCUE_SPLIT": "1",
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_LOAD_RUNS": "12",
    "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_STORE_MIB": "16",
    "VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH": "1",
}
_C64 = {
    "TPU_RAIDEN_LRU_REFRESH": "2",
    "TPU_RAIDEN_STAGED_RESCUE": "1",
    "TPU_RAIDEN_STAGED_RESCUE_SPLIT": "1",
}
_C48_R5C2 = {**_C32_C48, "TPU_RAIDEN_LRU_REFRESH": "1"}

# What the reference ran with under those envs (its defaults: load MiB 128,
# store MiB 64, load runs 0; host-order DMA and scan factor 3 always on).
_REF_C32_C48 = HostStoreTuning(
    host_order_dma=True,
    contiguous_alloc_scan_factor=3,
    max_inflight_load_mib=128,
    max_inflight_store_mib=16,
    max_inflight_load_runs=12,
    lru_refresh=2,
    touch_on_finish=True,
    flush_real_reuse=True,
    staged_rescue=True,
    staged_rescue_split=True,
)
_REF_C64 = HostStoreTuning(
    host_order_dma=True,
    contiguous_alloc_scan_factor=3,
    max_inflight_load_mib=128,
    max_inflight_store_mib=64,
    lru_refresh=2,
    staged_rescue=True,
    staged_rescue_split=True,
)
_REF_C48_R5C2 = HostStoreTuning(
    **{**vars(_REF_C32_C48), "lru_refresh": 1}  # type: ignore[arg-type]
)

# The extra config the recipe renders for c32 (unchanged by this hook's port).
_SERVED_EXTRA = {
    "cpu_bytes_to_use": 601295421440,
    "skip_draft_kv": True,
    "staging_blocks": 128,
    "store_policy": {
        "mode": "write_back",
        "window_blocks": 2048,
        "granularity": "block",
        "hold_all_chunks": True,
    },
}


@pytest.fixture
def env(monkeypatch):
    def set_env(values):
        for name in _ENV_NAMES:
            monkeypatch.delitem(settings.ACTIVE, name, raising=False)
        for name, value in values.items():
            monkeypatch.setitem(settings.ACTIVE, name, value)

    return set_env


def _config(kv_tc):
    return SimpleNamespace(kv_transfer_config=kv_tc)


def _raiden(extra):
    return KVTransferConfig(
        kv_connector="TPURaidenOffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra,
    )


@pytest.mark.parametrize(
    "envs,want",
    [(_C32_C48, _REF_C32_C48), (_C64, _REF_C64), (_C48_R5C2, _REF_C48_R5C2)],
    ids=["c32-c48", "c64", "c48-r5c2"],
)
def test_served_envs_give_the_reference_values(env, envs, want):
    env(envs)
    config = _config(_raiden(dict(_SERVED_EXTRA)))
    hooks._raiden_host_store_defaults(config)
    extra = config.kv_transfer_config.kv_connector_extra_config
    assert HostStoreTuning.from_extra_config(extra) == want
    # The recipe's own keys are untouched.
    assert {k: extra[k] for k in _SERVED_EXTRA} == _SERVED_EXTRA


def test_explicit_keys_win(env):
    env(_C32_C48)
    config = _config(_raiden({"cpu_bytes_to_use": 1, "lru_refresh": 0}))
    hooks._raiden_host_store_defaults(config)
    extra = config.kv_transfer_config.kv_connector_extra_config
    assert extra["lru_refresh"] == 0
    assert extra["flush_real_reuse"] is True


def test_multi_connector_child(env):
    env(_C64)
    child = {"kv_connector": "TPURaidenOffloadingConnector"}
    config = _config(
        SimpleNamespace(
            kv_connector="MultiConnector",
            kv_connector_extra_config={"connectors": [child]},
        )
    )
    hooks._raiden_host_store_defaults(config)
    # No staging rows in the child's extra config: no staged-rescue keys.
    assert HostStoreTuning.from_extra_config(
        child["kv_connector_extra_config"]
    ) == dataclasses.replace(_REF_C64, staged_rescue=False, staged_rescue_split=False)


def test_other_connectors_untouched(env):
    env(_C32_C48)
    config = _config(
        SimpleNamespace(
            kv_connector="OffloadingConnector", kv_connector_extra_config={}
        )
    )
    hooks._raiden_host_store_defaults(config)
    assert config.kv_transfer_config.kv_connector_extra_config == {}
    hooks._raiden_host_store_defaults(_config(None))  # no connector: no-op


@pytest.mark.parametrize("staging", [None, 0, "0"])
def test_staged_rescue_needs_staging_rows(env, staging):
    """The r5 line: staged-rescue flags on, no staging rows. The connector
    rejects staged_rescue without staging_blocks, so the hook leaves both
    staged-rescue keys out and fills the rest."""
    env(_C48_R5C2)
    extra = {k: v for k, v in _SERVED_EXTRA.items() if k != "staging_blocks"}
    if staging is not None:
        extra["staging_blocks"] = staging
    config = _config(_raiden(extra))
    hooks._raiden_host_store_defaults(config)
    extra = config.kv_transfer_config.kv_connector_extra_config
    assert "staged_rescue" not in extra and "staged_rescue_split" not in extra
    assert HostStoreTuning.from_extra_config(extra) == dataclasses.replace(
        _REF_C48_R5C2, staged_rescue=False, staged_rescue_split=False
    )
