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
"""Tests for the Qwen3.5 config hook (models/qwen3_5/hooks.py)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from vllm.model_executor.models.config import (
    MODELS_CONFIG_MAP,
    Qwen3_5ForConditionalGenerationConfig,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from tests.models.qwen3_5 import validation_entries as entries
from vllm_torchtpu import envs
from vllm_torchtpu.models.qwen3_5 import settings
from vllm_torchtpu.models.qwen3_5.hooks import TPUQwen35MoeConfig
from vllm_torchtpu.models.vllm import register_models

QWEN35 = "Qwen3_5MoeForConditionalGeneration"


@pytest.fixture
def restore_config_map():
    saved = dict(MODELS_CONFIG_MAP)
    yield
    MODELS_CONFIG_MAP.clear()
    MODELS_CONFIG_MAP.update(saved)


def test_hook_is_registered_for_qwen3_5_only(restore_config_map):
    register_models()
    assert frozenset({QWEN35}) == settings.ARCHITECTURES
    assert MODELS_CONFIG_MAP[QWEN35] is TPUQwen35MoeConfig
    # vLLM's own Qwen3.5 hook stays in charge of the sibling architectures.
    for sibling in (
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
    ):
        assert not issubclass(MODELS_CONFIG_MAP[sibling], TPUQwen35MoeConfig)


def test_hook_extends_vllms_qwen3_5_hook():
    assert issubclass(TPUQwen35MoeConfig, Qwen3_5ForConditionalGenerationConfig)


# Qwen3.5-397B-A17B's text config.
HIDDEN, EXPERTS, LAYERS = 4096, 512, 60


def _vllm_config(
    arch: str = QWEN35,
    *,
    kv_role: str | None = None,
    kv_cache_memory_bytes: int | None = None,
    tp: int = 1,
    dp: int = 1,
    dcp: int = 1,
    pcp: int = 1,
    pp: int = 1,
    ep: bool = False,
    max_num_seqs: int = 8,
    attention_backend: str | None = None,
    block_size: int | None = None,
    additional: dict | None = None,
) -> SimpleNamespace:
    """A Qwen3.5-397B-A17B engine config as the hook sees it; by default one
    engine without KV transfer or any parallelism, on the default attention
    backend and without --block-size."""
    text = SimpleNamespace(
        hidden_size=HIDDEN,
        num_experts=EXPERTS,
        num_hidden_layers=LAYERS,
        mamba_ssm_dtype="float32",
        rope_parameters={"mrope_section": [11, 11, 10], "rope_theta": 1e7},
    )
    model_config = SimpleNamespace(
        architecture=arch,
        architectures=[arch],
        hf_text_config=text,
        config_updated=False,
        is_hybrid=False,
        convert_type="none",
    )
    return SimpleNamespace(
        model_config=model_config,
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=kv_cache_memory_bytes,
            prefix_match_unit=None,
            prefix_cache_retention_interval=0,
            mamba_ssm_cache_dtype="auto",
            # vLLM's CacheConfig: the default block size unless --block-size.
            block_size=16 if block_size is None else block_size,
            user_specified_block_size=block_size is not None,
        ),
        attention_config=SimpleNamespace(
            backend=(
                None
                if attention_backend is None
                else AttentionBackendEnum[attention_backend]
            )
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs, scheduler_cls=None),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=pcp,
            pipeline_parallel_size=pp,
            enable_expert_parallel=ep,
        ),
        kv_transfer_config=(
            None if kv_role is None else SimpleNamespace(kv_role=kv_role)
        ),
        load_config=SimpleNamespace(load_format="auto"),
        additional_config={} if additional is None else additional,
    )


@pytest.fixture(autouse=True)
def _tpu7x_host(monkeypatch):
    """Every test runs as on a TPU7x host, where the validation entries' legs
    run, so a default that applied only on that device would show here too.
    tpu_info caches its chip lookups, so they are cleared around each test."""
    from vllm_torchtpu import tpu_info

    def clear_chip_lookups():
        for value in vars(tpu_info).values():
            if hasattr(value, "cache_clear"):
                value.cache_clear()

    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "tpu7x-8")
    clear_chip_lookups()
    yield
    clear_chip_lookups()


def _set_moe_env(monkeypatch, env: dict) -> None:
    """Sets the fused EP MoE variables as ``env`` has them (unset if absent),
    so code under test reads them through envs.py's own readers.

    envs.py reads these names lazily, so monkeypatch.setattr on one of them in
    another test restores a plain module attribute holding the value it read,
    and that attribute hides the reader from every later test in the process.
    Such an attribute is dropped for this test."""
    for name in ("USE_MOE_FUSED_EP_KERNEL", "MOE_FUSED_EP_KERNEL_IMPL"):
        if name in vars(envs):
            monkeypatch.delattr(envs, name)
        if name in env:
            monkeypatch.setenv(name, str(env[name]))
        else:
            monkeypatch.delenv(name, raising=False)


def _run_hook(cfg) -> SimpleNamespace:
    TPUQwen35MoeConfig.verify_and_update_config(cfg)
    return cfg


def test_the_hook_sets_no_kv_cache_size(monkeypatch):
    """The record tree's hook set a KV cache size on its TP8 + DCP4 decode
    legs (expert parallelism, fused EP MoE v3, TPU7x); this one sets none, so
    such a leg sizes its KV cache by --gpu-memory-utilization unless it passes
    --kv-cache-memory-bytes, as the entries' decode legs do. This hook reads
    neither fused EP variable: they are set as on those legs, where the old
    size applied, only so that a size keyed on them again would show here."""
    _set_moe_env(
        monkeypatch, {"USE_MOE_FUSED_EP_KERNEL": "1", "MOE_FUSED_EP_KERNEL_IMPL": "v3"}
    )
    cfg = _run_hook(_vllm_config(kv_role="kv_consumer", tp=8, dcp=4, ep=True))
    assert cfg.cache_config.kv_cache_memory_bytes is None


# Main's nightly Qwen3.5-397B-A17B configs (models/qwen3_5/README.md): C1, a
# TP1 x DP8 engine with expert parallelism, and C3's TP1 x PCP8 prefill and
# TP1 x DP8 decode legs.
NIGHTLY_CONFIGS = {
    "c1-interleaved": dict(kv_role=None, tp=1, dp=8, dcp=1, ep=True, max_num_seqs=64),
    "c3-prefill": dict(
        kv_role="kv_producer", tp=1, pcp=8, dcp=1, ep=True, max_num_seqs=8
    ),
    "c3-decode": dict(
        kv_role="kv_consumer", tp=1, dp=8, dcp=1, ep=True, max_num_seqs=32
    ),
}


@pytest.mark.parametrize("name", sorted(NIGHTLY_CONFIGS))
def test_mains_nightly_configs_keep_mains_defaults(name):
    cfg = _run_hook(_vllm_config(**NIGHTLY_CONFIGS[name]))
    assert cfg.cache_config.kv_cache_memory_bytes is None
    assert cfg.cache_config.prefix_match_unit is None


def test_prefill_leg_keeps_mains_unset_prefix_match_unit():
    """The hook sets no prefix_match_unit on a prefill (kv_producer) leg, so
    the leg keeps main's GDN internal prefill checkpoints (checked on the
    validation entries' prefill legs below)."""
    cfg = _run_hook(_measured_prefill_leg())
    assert cfg.cache_config.prefix_match_unit is None


@pytest.mark.parametrize("kv_role", ["kv_consumer", None, "kv_both"])
def test_other_roles_keep_the_default_prefix_match_unit(kv_role):
    cfg = _run_hook(_vllm_config(kv_role=kv_role))
    assert cfg.cache_config.prefix_match_unit is None


def test_retention_interval_and_scheduler_are_not_touched():
    cfg = _vllm_config(kv_role="kv_producer")
    cfg.cache_config.prefix_cache_retention_interval = 1280
    _run_hook(cfg)
    assert cfg.cache_config.prefix_cache_retention_interval == 1280
    assert cfg.scheduler_config.scheduler_cls is None


def test_vllms_qwen3_5_check_still_runs():
    cfg = _run_hook(_vllm_config())
    assert cfg.cache_config.mamba_ssm_cache_dtype == "float32"


def test_unknown_setting_fails_at_engine_start():
    with pytest.raises(ValueError, match="Unknown Qwen3.5 setting"):
        _run_hook(_vllm_config(additional={"qwen3_5": {"typo": True}}))


def _snapshot(obj):
    if isinstance(obj, SimpleNamespace):
        return {k: _snapshot(v) for k, v in vars(obj).items()}
    if isinstance(obj, dict):
        return {k: _snapshot(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_snapshot(v) for v in obj]
    return obj


# The Qwen3.5 siblings vLLM itself registers: the closest architectures our
# registration could capture by mistake. Each maps to the hook class vLLM
# registers for it in vllm.model_executor.models.config.MODELS_CONFIG_MAP (the
# same classes in vLLM 0.33 and 0.34).
UPSTREAM_HOOKS = {
    "Qwen3_5ForConditionalGeneration": "Qwen3_5ForConditionalGenerationConfig",
    "Qwen3_5ForCausalLM": "Qwen3_5ForCausalLMConfig",
    "Qwen3_5MoeForCausalLM": "Qwen3_5ForCausalLMConfig",
}
OTHER_ARCHS = tuple(UPSTREAM_HOOKS)


@pytest.mark.parametrize("arch", OTHER_ARCHS)
@pytest.mark.parametrize("kv_role", ["kv_consumer", "kv_producer", None])
def test_other_models_resolve_exactly_as_on_main(restore_config_map, arch, kv_role):
    """Expected: the sibling's own vLLM hook class, taken from
    vllm.model_executor.models.config, applied to a fresh config (plus the
    flag vLLM's dispatch sets). Actual: vLLM's dispatch
    (VllmConfig.try_verify_and_update_config) after register_models(). A model
    that is not ours must come out identical, field for field."""
    from vllm.config import VllmConfig
    from vllm.model_executor.models import config as vllm_model_configs

    expected = _vllm_config(arch, kv_role=kv_role)
    upstream = getattr(vllm_model_configs, UPSTREAM_HOOKS[arch])
    assert not issubclass(upstream, TPUQwen35MoeConfig)
    upstream.verify_and_update_config(expected)
    expected.model_config.config_updated = True

    register_models()
    actual = _vllm_config(arch, kv_role=kv_role)
    VllmConfig.try_verify_and_update_config(actual)
    assert _snapshot(actual) == _snapshot(expected)


def test_our_model_resolves_through_the_hook(restore_config_map):
    """vLLM's dispatch runs our hook for the Qwen3.5 architecture: only our
    hook parses the qwen3_5 section, so an unknown setting fails there."""
    from vllm.config import VllmConfig

    register_models()
    cfg = _measured_prefill_leg(additional={"qwen3_5": {"typo": True}})
    with pytest.raises(ValueError, match="Unknown Qwen3.5 setting"):
        VllmConfig.try_verify_and_update_config(cfg)


def _measured_prefill_leg(**overrides) -> SimpleNamespace:
    """The validation entries' prefill leg as the hook sees it: kv_producer,
    PP8 x TP1, the CUSTOM backend and --block-size 2304."""
    leg = dict(
        kv_role="kv_producer",
        tp=1,
        dcp=1,
        pcp=1,
        pp=8,
        max_num_seqs=32,
        attention_backend="CUSTOM",
        block_size=2304,
    )
    leg.update(overrides)
    return _vllm_config(**leg)


POINTS = entries.POINTS


def _flag(args: list[str], name: str, default: str | None) -> str | None:
    return args[args.index(name) + 1] if name in args else default


def _leg_config(leg: dict) -> SimpleNamespace:
    """The hook's view of one validation-entry leg, from its serve arguments."""
    args = leg["serve_args"]
    transfer = _flag(args, "--kv-transfer-config", None)
    explicit = _flag(args, "--kv-cache-memory-bytes", None)
    cfg = _vllm_config(
        kv_role=None if transfer is None else json.loads(transfer)["kv_role"],
        kv_cache_memory_bytes=None if explicit is None else int(explicit),
        tp=int(_flag(args, "--tensor-parallel-size", "1")),
        dp=int(_flag(args, "--data-parallel-size", "1")),
        dcp=int(_flag(args, "--decode-context-parallel-size", "1")),
        pcp=int(_flag(args, "--prefill-context-parallel-size", "1")),
        pp=int(_flag(args, "--pipeline-parallel-size", "1")),
        ep="--enable-expert-parallel" in args,
        max_num_seqs=int(_flag(args, "--max-num-seqs", None)),
        attention_backend=_flag(args, "--attention-backend", None),
        block_size=int(_flag(args, "--block-size", None)),
    )
    cfg.cache_config.mamba_cache_mode = _flag(args, "--mamba-cache-mode", "none")
    cfg.cache_config.mamba_block_size = int(_flag(args, "--block-size", None))
    return cfg


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_measured_prefill_legs_keep_the_gdn_prefill_checkpoint(path, monkeypatch):
    """The hook leaves each entry's prefill leg on main's unset
    prefix_match_unit, so the leg keeps main's GDN internal prefill
    checkpoints. A unit finer than the leg's logical Mamba block would turn
    them off (gdn_pool_layout.prefill_checkpoint_enabled)."""
    from vllm_torchtpu.gdn_pool_layout import prefill_checkpoint_enabled

    leg = entries.point(path)["legs"]["prefill"]
    for name, value in leg["env"].items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("TPU_GDN_PREFILL_CHECKPOINT", raising=False)
    cfg = _leg_config(leg)
    assert cfg.cache_config.mamba_cache_mode == "align"
    assert cfg.cache_config.prefix_match_unit is None
    assert prefill_checkpoint_enabled(cfg)
    _run_hook(cfg)
    assert cfg.cache_config.prefix_match_unit is None
    assert prefill_checkpoint_enabled(cfg)


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_validation_points_keep_their_defaults(path):
    """Every point leg keeps main's unset prefix_match_unit. The KV cache size
    stays what each leg passes: every decode leg its --kv-cache-memory-bytes
    (39.5e9 B at p01, the recorded 42,509,364,992 B on the TP8 legs), every
    prefill leg none (its --gpu-memory-utilization)."""
    legs = entries.point(path)["legs"]
    prefill = _run_hook(_leg_config(legs["prefill"]))
    decode = _run_hook(_leg_config(legs["decode"]))
    assert prefill.kv_transfer_config.kv_role == "kv_producer"
    assert prefill.cache_config.prefix_match_unit is None
    assert prefill.cache_config.kv_cache_memory_bytes is None
    assert decode.kv_transfer_config.kv_role == "kv_consumer"
    assert decode.cache_config.prefix_match_unit is None
    explicit = _flag(legs["decode"]["serve_args"], "--kv-cache-memory-bytes", None)
    assert explicit is not None
    assert decode.cache_config.kv_cache_memory_bytes == int(explicit)
    point = path.name.split("-")[0]
    assert decode.cache_config.kv_cache_memory_bytes == RECORDED_DECODE_KV_BYTES[point]


# The KV cache size each point's decode leg ran with, as its record run logged
# it: p01's DP4 x TP2 leg passed 39.5e9 B; every TP8 + DCP4 leg took
# 42,509,364,992 B from the record tree's config hook (fused EP MoE v3 and the
# 68-slot copies table: 33.5e9 B + (12 x 60 - 4) x 3 x 4096 x 1024 B), which
# its serve_args now pass.
RECORDED_DECODE_KV_BYTES = {
    "p01": 39_500_000_000,
    "p05": 42_509_364_992,
    "p08": 42_509_364_992,
    "p10": 42_509_364_992,
    "p12": 42_509_364_992,
}
