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
"""kv_rank_partitions picks a scheduler that installs the partitioned pool."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.platforms import tpu_platform

PAW = "vllm_torchtpu.core.prefix_aware_scheduler"


def _config(parts, cls=None, async_scheduling=True):
    return SimpleNamespace(
        additional_config={"kv_rank_partitions": parts} if parts else {},
        scheduler_config=SimpleNamespace(
            scheduler_cls=cls, async_scheduling=async_scheduling
        ),
    )


@pytest.mark.parametrize(
    "async_scheduling,expected",
    [(True, f"{PAW}.PrefixAwareScheduler"), (False, f"{PAW}.SyncPrefixAwareScheduler")],
)
def test_default_scheduler_becomes_prefix_aware(async_scheduling, expected):
    config = _config(8, async_scheduling=async_scheduling)
    tpu_platform._configure_request_owned_scheduler(config)
    assert config.scheduler_config.scheduler_cls == expected


@pytest.mark.parametrize("parts", [0, 1])
def test_no_partitions_leaves_the_scheduler_alone(parts):
    config = _config(parts)
    tpu_platform._configure_request_owned_scheduler(config)
    assert config.scheduler_config.scheduler_cls is None


@pytest.mark.parametrize(
    "cls",
    [
        f"{PAW}.PrefixAwareScheduler",
        "vllm_torchtpu.core.prefill_spacing_scheduler.SyncPrefillSpacingScheduler",
    ],
)
def test_prefix_aware_family_is_kept(cls):
    config = _config(8, cls=cls)
    tpu_platform._configure_request_owned_scheduler(config)
    assert config.scheduler_config.scheduler_cls == cls


def test_other_scheduler_is_rejected():
    config = _config(8, cls="vllm.v1.core.sched.async_scheduler.AsyncScheduler")
    with pytest.raises(ValueError, match="prefix-aware scheduler"):
        tpu_platform._configure_request_owned_scheduler(config)


def _page_config(max_model_len, max_num_seqs=64, dcp=1, parts=0):
    return SimpleNamespace(
        additional_config={"kv_rank_partitions": parts} if parts else {},
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=dcp
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        model_config=SimpleNamespace(max_model_len=max_model_len),
    )


@pytest.mark.parametrize(
    "max_model_len,dcp,parts,expected",
    [
        (1 << 20, 8, 0, 32),  # TP/DCP 8 decode: 128k per rank
        (1 << 20, 1, 0, 256),  # DCP 1 without partitions: over the MSA page
        (1 << 20, 1, 8, 64),  # request-owned: a rank's table holds <= 10 requests
        (1 << 19, 1, 8, 32),
        # 1M decode at DCP 1, 64 seqs, TP 16: the guard sized by all 64
        # requests raised the 128-token MSA page to 256; a rank's table holds
        # <= 64 // 16 + 2 = 6 requests, so the page stays 128.
        (1 << 20, 1, 16, 32),
    ],
)
def test_min_page_size_uses_the_per_rank_request_cap(
    monkeypatch, max_model_len, dcp, parts, expected
):
    from vllm_torchtpu.layers.adapter import attention

    monkeypatch.setattr(attention, "page_table_entry_bytes", lambda _: 2)
    config = _page_config(max_model_len, dcp=dcp, parts=parts)
    assert attention.get_tpu_min_page_size(config) == expected


@pytest.mark.parametrize("entry_bytes,off,on", [(2, 256, 32), (4, 512, 64)])
def test_min_page_size_1m_64_seqs_16_partitions(monkeypatch, entry_bytes, off, on):
    from vllm_torchtpu.core import partitioned_block_pool
    from vllm_torchtpu.layers.adapter import attention

    monkeypatch.setattr(attention, "page_table_entry_bytes", lambda _: entry_bytes)
    plain = _page_config(1 << 20, max_num_seqs=64)
    owned = _page_config(1 << 20, max_num_seqs=64, parts=16)
    assert partitioned_block_pool.max_requests_per_partition(64, 16) == 6
    # Off: the global max_num_seqs, as before (1M tokens over the SMEM pages
    # of 64 requests' page tables).
    assert attention.get_tpu_min_page_size(plain) == off
    assert off == 1 << (-(-(1 << 20) // ((1 << 19) // 64 // entry_bytes)) - 1).bit_length()
    assert attention.get_tpu_min_page_size(owned) == on <= 128
    # kv_rank_partitions 1 is off.
    one = _page_config(1 << 20, max_num_seqs=64, parts=1)
    assert attention.get_tpu_min_page_size(one) == off
    for backend in (attention.PallasAttentionBackend, attention.PallasMLAttentionBackend):
        assert backend.get_min_page_size(plain) == off
        assert backend.get_min_page_size(owned) == on
