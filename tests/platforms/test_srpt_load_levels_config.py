# SPDX-License-Identifier: Apache-2.0
"""Platform settings for SrptPrefillScheduler's load levels."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.core import dp_load_budget
from vllm_torchtpu.core.experimental.srpt_prefill_scheduler import (
    PACE_INTERVAL,
    SCHEDULER_CLS,
)
from vllm_torchtpu.platforms import tpu_platform


def _config(
    cls=SCHEDULER_CLS, mnbt=2048, dp=8, ep=True, seqs=64, chunked=True, interval=1
):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=dp,
            data_parallel_size_local=dp,
            enable_expert_parallel=ep,
        ),
        scheduler_config=SimpleNamespace(
            scheduler_cls=cls,
            max_num_batched_tokens=mnbt,
            max_num_scheduled_tokens=mnbt,
            max_num_encoder_input_tokens=mnbt,
            encoder_cache_size=mnbt,
            max_num_seqs=seqs,
            enable_chunked_prefill=chunked,
            prefill_schedule_interval=interval,
        ),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=5, max_num_new_slots_for_drafting=0
        ),
    )


def test_load_levels_get_the_base_budget():
    config = _config()
    tpu_platform._configure_srpt_load_levels(config)
    sc = config.scheduler_config
    assert sc.max_num_batched_tokens == dp_load_budget.BASE_TOKENS
    assert sc.max_num_scheduled_tokens == dp_load_budget.BASE_TOKENS
    assert sc.encoder_cache_size == dp_load_budget.BASE_TOKENS


def test_smaller_budget_is_kept():
    config = _config(mnbt=512)
    tpu_platform._configure_srpt_load_levels(config)
    assert config.scheduler_config.max_num_batched_tokens == 512


def test_base_budget_fits_every_request_decoding():
    config = _config(seqs=256)
    tpu_platform._configure_srpt_load_levels(config)
    assert config.scheduler_config.max_num_batched_tokens == 1536


@pytest.mark.parametrize(
    "kwargs",
    [{"cls": "x.Y"}, {"cls": None}, {"dp": 1}, {"ep": False}, {"chunked": False}],
)
def test_untouched_without_load_levels(kwargs):
    config = _config(**kwargs)
    tpu_platform._configure_srpt_load_levels(config)
    assert config.scheduler_config.max_num_batched_tokens == 2048
    assert config.scheduler_config.prefill_schedule_interval == 1


def test_untouched_with_load_budget_off(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_SRPT_LOAD_BUDGET", "0")
    config = _config()
    tpu_platform._configure_srpt_load_levels(config)
    assert config.scheduler_config.max_num_batched_tokens == 2048


def test_pacing_sets_the_prefill_cadence():
    config = _config()
    tpu_platform._configure_srpt_load_levels(config)
    assert config.scheduler_config.prefill_schedule_interval == PACE_INTERVAL


def test_given_prefill_cadence_is_kept():
    config = _config(interval=4)
    tpu_platform._configure_srpt_load_levels(config)
    assert config.scheduler_config.prefill_schedule_interval == 4


def test_no_cadence_with_pacing_off(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_SRPT_PACE_TOKENS", "0")
    config = _config()
    tpu_platform._configure_srpt_load_levels(config)
    assert config.scheduler_config.prefill_schedule_interval == 1
    assert config.scheduler_config.max_num_batched_tokens == dp_load_budget.BASE_TOKENS
