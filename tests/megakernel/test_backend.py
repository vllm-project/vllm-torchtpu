# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The megakernel backend: a model architecture selects its program family,
which takes the loader options and declares the capabilities; aggregate
engines only."""

import pytest

from vllm_torchtpu.megakernel import backend
from vllm_torchtpu.megakernel.config import MegakernelEngineConfig

from .megakernel_fakes import ARCHITECTURE, FAMILY, register, vllm_config

pytestmark = pytest.mark.cpu_test


LIBTPU_FLAG = "--xla_mosaic_unsafe_allow_multicore_remote_dma=true"


@pytest.fixture(autouse=True)
def _fake_family(monkeypatch):
    register(monkeypatch)
    monkeypatch.setenv("LIBTPU_INIT_ARGS", LIBTPU_FLAG)


def test_the_load_format_selects_the_backend():
    config = vllm_config()
    assert backend.selected(config)
    assert backend.family(config) is FAMILY
    assert not backend.selected(vllm_config(load_format="auto"))
    assert backend.capabilities(vllm_config(load_format="auto")) is None


@pytest.mark.parametrize("kv_role", ["kv_producer", "kv_consumer", "kv_both"])
def test_a_kv_transfer_config_is_refused(kv_role):
    with pytest.raises(NotImplementedError, match="aggregate engines only"):
        backend.selected(vllm_config(kv_role=kv_role))


def test_an_architecture_without_a_family_is_refused():
    with pytest.raises(ValueError, match="no megakernel program"):
        backend.selected(vllm_config(architectures=("LlamaForCausalLM",)))


def test_loader_options_are_the_familys_own():
    config = vllm_config(extra={"load_format": "auto", "fake_option": 3})
    assert backend.loader_options(config) == {"load_format": "auto", "fake_option": 3}
    with pytest.raises(ValueError, match="not \\['other'\\]"):
        backend.selected(vllm_config(extra={"other": 3}))
    with pytest.raises(ValueError, match="as a dict"):
        backend.selected(vllm_config(extra="/pre"))


def test_the_engine_config_carries_the_architecture_and_options():
    config = MegakernelEngineConfig.from_vllm_config(
        vllm_config(
            extra={"fake_option": 1},
            speculative={"method": "dspark", "model": "/draft"},
        )
    )
    assert config.architecture == ARCHITECTURE
    assert config.tensor_parallel_size == 8 and config.enable_expert_parallel
    assert config.speculative_method == "dspark"
    assert config.num_speculative_tokens == 3
    assert config.loader_options == {"fake_option": 1}


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"pipeline_parallel_size": 2}, "--pipeline-parallel-size 1"),
        ({"data_parallel_size": 2}, "--data-parallel-size 1"),
        ({"speculative": {"method": "eagle3"}}, "drafts with dspark"),
    ],
)
def test_capabilities_refuse_what_no_program_serves(overrides, error):
    assert backend.capabilities(vllm_config()).speculation == "dspark"
    with pytest.raises(NotImplementedError, match=error):
        backend.capabilities(vllm_config(**overrides))


def test_a_per_batch_size_draft_schedule_is_refused():
    config = vllm_config(speculative={"method": "dspark"})
    config.speculative_config.num_speculative_tokens_per_batch_size = ((1, 8, 3),)
    with pytest.raises(NotImplementedError, match="per_batch_size"):
        backend.capabilities(config)


@pytest.mark.parametrize(
    ("libtpu_args", "ok"),
    [
        (LIBTPU_FLAG, True),
        (f"--xla_tpu_dvfs_p_state=7 {LIBTPU_FLAG}", True),
        ("", False),
        (LIBTPU_FLAG.replace("true", "false"), False),
        (f"{LIBTPU_FLAG} {LIBTPU_FLAG.replace('true', 'false')}", False),
    ],
)
def test_the_familys_libtpu_flags_are_checked(monkeypatch, libtpu_args, ok):
    monkeypatch.setattr(FAMILY, "libtpu_flags", (LIBTPU_FLAG,))
    monkeypatch.setenv("LIBTPU_INIT_ARGS", libtpu_args)
    if ok:
        assert backend.capabilities(vllm_config()) is not None
        return
    with pytest.raises(ValueError, match="LIBTPU_INIT_ARGS to include"):
        backend.capabilities(vllm_config())
