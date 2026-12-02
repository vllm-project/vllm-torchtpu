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
from jax.experimental.pallas import tpu as pltpu
from vllm.model_executor.models.config import (
    MODELS_CONFIG_MAP,
    Qwen3_5ForConditionalGenerationConfig,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from tests.models.qwen3_5 import validation_entries as entries
from vllm_torchtpu import tpu_info
from vllm_torchtpu.models.qwen3_5 import hooks, settings
from vllm_torchtpu.models.qwen3_5.hooks import TPUQwen35MoeConfig
from vllm_torchtpu.models.vllm import register_models

# The real lookup, before the autouse fixture replaces it.
_REAL_CHIP_FAMILY = hooks._chip_family
TPU7X = pltpu.ChipVersion.TPU_7X.value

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


# Qwen3.5-397B-A17B's text config: the shape the hook checks.
HIDDEN, EXPERTS, LAYERS = 4096, 512, 60


def _vllm_config(
    arch: str = QWEN35,
    *,
    kv_role: str | None = None,
    kv_cache_memory_bytes: int | None = None,
    prefix_match_unit: int | None = None,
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
            prefix_match_unit=prefix_match_unit,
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
def _tpu7x(monkeypatch):
    """The defaults were measured on TPU7x; tests of another device override."""
    monkeypatch.setattr(hooks, "_chip_family", lambda: TPU7X)


def _run_hook(cfg) -> SimpleNamespace:
    TPUQwen35MoeConfig.verify_and_update_config(cfg)
    return cfg


# Main's nightly Qwen3.5-397B-A17B configs (models/qwen3_5/README.md): C1, a
# TP1 x DP8 engine with expert parallelism, and C3's TP1 x PCP8 prefill and
# TP1 x DP8 decode legs. None of them was measured with the default.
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


def test_kv_producer_gets_a_128_token_prefix_match_unit():
    cfg = _run_hook(_measured_prefill_leg())
    assert cfg.cache_config.prefix_match_unit == 128


class _InfoLines:
    """Stands in for the hook's logger and keeps each INFO line, formatted."""

    def __init__(self):
        self.lines: list[str] = []

    def info(self, msg, *args):
        self.lines.append(msg % args)


def test_the_applied_unit_is_logged(monkeypatch):
    log = _InfoLines()
    monkeypatch.setattr(hooks, "logger", log)
    _run_hook(_measured_prefill_leg())
    applied = [line for line in log.lines if "set to 128" in line]
    assert len(applied) == 1
    assert "GDN internal prefill checkpoints are off" in applied[0]


def test_an_explicit_unit_logs_nothing(monkeypatch):
    log = _InfoLines()
    monkeypatch.setattr(hooks, "logger", log)
    _run_hook(_measured_prefill_leg(prefix_match_unit=256))
    assert not log.lines


@pytest.mark.parametrize("kv_role", ["kv_consumer", None, "kv_both"])
def test_other_roles_keep_the_default_prefix_match_unit(kv_role):
    cfg = _run_hook(_vllm_config(kv_role=kv_role))
    assert cfg.cache_config.prefix_match_unit is None


@pytest.mark.parametrize("unit", [1, 64, 256])
def test_explicit_prefix_match_unit_is_kept(unit):
    # On the measured prefill leg, where the hook would otherwise set 128.
    cfg = _run_hook(_measured_prefill_leg(prefix_match_unit=unit))
    assert cfg.cache_config.prefix_match_unit == unit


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
    that is not ours must come out identical, field for field; a registration
    that captured the sibling would apply the Qwen3.5 defaults (the 128-token
    unit on the kv_producer case)."""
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
    from vllm.config import VllmConfig

    register_models()
    cfg = _measured_prefill_leg()
    VllmConfig.try_verify_and_update_config(cfg)
    assert cfg.cache_config.prefix_match_unit == 128


@pytest.mark.parametrize(
    "value, family",
    [
        ("tpu7x-8", TPU7X),
        ("v7x-16", TPU7X),
        ("v6e-8", "v6e"),
        ("v5litepod-4", "v5e"),
        ("tpu-unknown-8", None),
        ("", None),
        (None, None),
    ],
)
def test_chip_family_reads_the_accelerator_type(accelerator_type, value, family):
    """tpu_info resolves the chip, and an unknown one stays unknown (no TPU7x
    default), so it never gets the calibrated default."""
    accelerator_type(value)
    assert _REAL_CHIP_FAMILY() == family


def test_the_chip_lookup_is_read_once(accelerator_type, monkeypatch):
    calls = []
    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: calls.append(1) or "tpu7x-8")
    tpu_info.find_chip_version.cache_clear()
    assert [_REAL_CHIP_FAMILY() for _ in range(3)] == [TPU7X] * 3
    assert len(calls) == 1


# The 128-token prefix match unit applies only where it was measured: the
# validation entries' prefill legs (kv_producer, PP8, no PCP or DCP) of
# Qwen3.5-397B-A17B on TPU7x. Any other engine keeps main's unset unit, so the
# platform resolves the hash block size from the KV cache groups (whole
# scheduler blocks on main's PCP disagg integration runs).


def _measured_prefill_leg(**overrides) -> SimpleNamespace:
    leg = dict(
        kv_role="kv_producer",
        tp=1,
        dcp=1,
        pcp=1,
        pp=8,
        max_num_seqs=32,
        attention_backend="CUSTOM",
        block_size=2176,
    )
    leg.update(overrides)
    return _vllm_config(**leg)


@pytest.mark.parametrize("pcp", [2, 4, 8])
def test_pcp_prefill_leg_keeps_mains_prefix_match_unit(pcp):
    cfg = _run_hook(_measured_prefill_leg(pcp=pcp, pp=1))
    assert cfg.cache_config.prefix_match_unit is None


@pytest.mark.parametrize("dcp", [2, 4])
def test_dcp_prefill_leg_keeps_mains_prefix_match_unit(dcp):
    cfg = _run_hook(_measured_prefill_leg(dcp=dcp))
    assert cfg.cache_config.prefix_match_unit is None


@pytest.mark.parametrize(
    "field, value",
    [("num_experts", 256), ("hidden_size", 2048), ("num_hidden_layers", 40)],
)
def test_other_checkpoint_prefill_leg_keeps_mains_prefix_match_unit(field, value):
    cfg = _measured_prefill_leg()
    setattr(cfg.model_config.hf_text_config, field, value)
    assert _run_hook(cfg).cache_config.prefix_match_unit is None


@pytest.mark.parametrize("field", ["num_experts", "hidden_size", "num_hidden_layers"])
def test_a_text_config_without_a_shape_field_fails_at_engine_start(field):
    """The hook reads the shape fields directly: a text config that lacks one
    (an upstream rename) fails at engine start instead of silently keeping
    main's defaults on the calibrated checkpoint."""
    cfg = _measured_prefill_leg()
    delattr(cfg.model_config.hf_text_config, field)
    with pytest.raises(AttributeError, match=field):
        _run_hook(cfg)


@pytest.mark.parametrize("chip", ["v6e", "v5e", "v5p", "7", None])
def test_other_device_prefill_leg_keeps_mains_prefix_match_unit(monkeypatch, chip):
    monkeypatch.setattr(hooks, "_chip_family", lambda: chip)
    assert _run_hook(_measured_prefill_leg()).cache_config.prefix_match_unit is None


def test_explicit_unit_on_a_pcp_prefill_leg_is_kept():
    cfg = _run_hook(_measured_prefill_leg(pcp=4, pp=1, prefix_match_unit=256))
    assert cfg.cache_config.prefix_match_unit == 256


# vLLM refuses a prefix_match_unit that does not divide the leg's KV cache
# block size, at engine start. The platform derives the block after the hook:
# the GDN state fit, or a larger --block-size, rounded up to the attention
# backend's kernel block sizes (128 and 256 tokens on CUSTOM, none on the
# default backend).


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("block_size", [None, 2176, 5000])
def test_custom_backend_prefill_leg_gets_the_unit_at_any_tp(tp, block_size):
    cfg = _measured_prefill_leg(tp=tp, pp=8 // tp, block_size=block_size)
    assert _run_hook(cfg).cache_config.prefix_match_unit == 128


@pytest.mark.parametrize("backend", [None, "FLASH_ATTN"])
@pytest.mark.parametrize(
    "tp, block_size, unit",
    [
        (1, None, 128),
        (2, None, 128),
        (1, 2176, 128),
        (2, 2304, 128),
        (4, None, None),
        (8, None, None),
        (4, 2176, None),
        (1, 5000, None),
    ],
)
def test_default_backend_prefill_leg_gets_the_unit_only_where_its_block_fits(
    monkeypatch, backend, tp, block_size, unit
):
    log = _InfoLines()
    monkeypatch.setattr(hooks, "logger", log)
    cfg = _measured_prefill_leg(
        tp=tp, pp=8 // tp, attention_backend=backend, block_size=block_size
    )
    assert _run_hook(cfg).cache_config.prefix_match_unit == unit
    if unit is None:
        (line,) = log.lines
        assert "left unset" in line
        assert f"tp={tp}" in line
        assert f"--block-size {block_size or 'unset'}" in line


def test_another_backend_prefill_leg_keeps_mains_prefix_match_unit():
    other = next(
        b.name for b in AttentionBackendEnum if b.name not in ("CUSTOM", "FLASH_ATTN")
    )
    cfg = _measured_prefill_leg(attention_backend=other)
    assert _run_hook(cfg).cache_config.prefix_match_unit is None


# Qwen3.5-397B-A17B's attention and GDN geometry (its config.json).
GEOMETRY = dict(
    num_key_value_heads=2,
    head_dim=256,
    linear_num_key_heads=16,
    linear_num_value_heads=64,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
)


def _platform_block_size(tp, attention_backend, block_size, ssm_dtype) -> int:
    """The KV cache block size the TPU platform derives for a Qwen3.5-397B-A17B
    prefill leg (tpu_block_size_utils), with the real attention backends and
    vLLM's Qwen3.5 state shapes: fp8 KV cache, one MTP token, no PCP or DCP."""
    from unittest.mock import MagicMock, patch

    import torch
    from vllm.config import CacheConfig, ModelConfig, VllmConfig
    from vllm.model_executor.models import ModelRegistry
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_torchtpu.layers.adapter import attention
    from vllm_torchtpu.platforms.tpu_block_size_utils import (
        _derive_tpu_block_slot_config,
    )

    cfg = MagicMock(spec=VllmConfig)
    model = cfg.model_config = MagicMock(spec=ModelConfig)
    model.dtype = torch.bfloat16
    model.is_hybrid = True
    model.architecture = QWEN35
    model.max_model_len = 262144
    model.hf_text_config = SimpleNamespace(**GEOMETRY)
    model.get_num_kv_heads.side_effect = lambda parallel: max(
        1, GEOMETRY["num_key_value_heads"] // parallel.tensor_parallel_size
    )
    model.get_head_size.return_value = GEOMETRY["head_dim"]
    cache = cfg.cache_config = MagicMock(spec=CacheConfig)
    cache.block_size = 16 if block_size is None else block_size
    cache.user_specified_block_size = block_size is not None
    cache.cache_dtype = "fp8"
    cache.mamba_cache_dtype = "auto"
    cache.mamba_ssm_cache_dtype = ssm_dtype
    cache.mamba_cache_mode = "align"
    cache.get_resolved_kv_cache_layout.return_value = KVCacheLayout.LBNHC
    parallel = cfg.parallel_config = MagicMock()
    parallel.tensor_parallel_size = tp
    parallel.prefill_context_parallel_size = 1
    parallel.decode_context_parallel_size = 1
    parallel.pipeline_parallel_size = max(1, 8 // tp)
    cfg.scheduler_config = SimpleNamespace(max_num_seqs=32)
    cfg.speculative_config = SimpleNamespace(num_speculative_tokens=1)
    backend = (
        attention.PallasBatchedRPAAttentionBackend
        if attention_backend == "CUSTOM"
        else attention.PallasAttentionBackend
    )
    model_cls, _ = ModelRegistry.resolve_model_cls([QWEN35], model_config=model)
    with (
        patch(
            "vllm.model_executor.models.ModelRegistry.resolve_model_cls",
            return_value=(model_cls, QWEN35),
        ),
        patch.object(attention, "get_current_vllm_config", return_value=cfg),
    ):
        derivation = _derive_tpu_block_slot_config(
            cfg, backend, input_block_size=cache.block_size
        )
    return int(derivation["final_block_size"])


# The default backend's unrounded TP4 and TP8 blocks, as the hook's docstring
# gives them (float32 SSM state is the checkpoint's own, via vLLM's Qwen3.5
# hook).
UNROUNDED = {"float32": {4: 1088, 8: 544}, "bfloat16": {4: 576, 8: 288}}


@pytest.mark.parametrize("ssm_dtype", sorted(UNROUNDED))
def test_the_unit_is_set_only_where_the_platform_block_is_a_multiple_of_128(
    ssm_dtype,
):
    """Wherever the hook sets the unit, the block the platform then derives is
    a multiple of 128, so vLLM accepts the unit; the default backend's TP4 and
    TP8 blocks are not, and there the hook leaves it unset."""
    set_on, unset_misfits = set(), {}
    for backend in ("CUSTOM", None):
        for tp in (1, 2, 4, 8):
            for block_size in (None, 2176, 5000):
                leg = _measured_prefill_leg(
                    tp=tp, pp=8 // tp, attention_backend=backend, block_size=block_size
                )
                block = _platform_block_size(tp, backend, block_size, ssm_dtype)
                if _run_hook(leg).cache_config.prefix_match_unit == 128:
                    assert block % 128 == 0, (backend, tp, block_size, block)
                    set_on.add((backend, tp))
                elif block % 128:
                    unset_misfits[(backend, tp, block_size)] = block
    # Not vacuous: every CUSTOM leg and the default backend's TP1 and TP2 legs
    # get the unit, and the misfits the hook avoids are the unrounded fits.
    assert {("CUSTOM", tp) for tp in (1, 2, 4, 8)} | {(None, 1), (None, 2)} <= set_on
    for tp, block in UNROUNDED[ssm_dtype].items():
        assert unset_misfits[(None, tp, None)] == block


@pytest.fixture
def restore_pcp_patch_targets():
    """Undoes main's PCP block-size patch after the test. The patch rebinds
    functions and methods in these vLLM namespaces for the whole process."""
    import sys

    from vllm.v1.core import (
        kv_cache_coordinator,
        kv_cache_manager,
        kv_cache_planning,
        kv_cache_utils,
    )
    from vllm.v1.engine import core as engine_core
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    namespaces = [
        kv_cache_coordinator,
        kv_cache_manager,
        kv_cache_planning,
        kv_cache_utils,
        engine_core,
        engine_core.EngineCoreProc,
        FullAttentionSpec,
    ]
    if "vllm.v1.kv_offload.base" in sys.modules:
        namespaces.append(sys.modules["vllm.v1.kv_offload.base"])
    saved = [(ns, dict(vars(ns))) for ns in namespaces]
    yield
    for ns, before in saved:
        for name in set(vars(ns)) - set(before):
            delattr(ns, name)
        for name, value in before.items():
            if vars(ns).get(name) is not value:
                setattr(ns, name, value)


@pytest.mark.parametrize(
    "shape",
    [
        {},
        # Qwen3.5-35B-A3B, the checkpoint main's PCP disagg integration runs use.
        {"num_experts": 256, "hidden_size": 2048, "num_hidden_layers": 40},
    ],
    ids=["397b", "35b"],
)
@pytest.mark.usefixtures("restore_pcp_patch_targets")
def test_pcp4_prefill_leg_hashes_in_whole_scheduler_blocks(shape):
    """Main's PCP4 disagg integration check: after the hook, the platform's PCP
    block-size resolution gives hash_block_size == scheduler_block_size on a
    Qwen3.5 prefill leg (768-token groups at PCP4 resolve to 3072 and 3072)."""
    import torch
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_torchtpu import _patch_vllm_hybrid_pcp_block_sizes

    cfg = _measured_prefill_leg(pcp=4, pp=1)
    for field, value in shape.items():
        setattr(cfg.model_config.hf_text_config, field, value)
    _run_hook(cfg)
    cfg.cache_config.block_size = 768
    cfg.cache_config.enable_prefix_caching = True
    cfg.cache_config.num_gpu_blocks_override = None
    cfg.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.LBNHC
    cfg.attention_config = SimpleNamespace(hisparse_config=None)

    _patch_vllm_hybrid_pcp_block_sizes()
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

    attention = FullAttentionSpec(
        block_size=768, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    gdn = MambaSpec(
        block_size=768,
        shapes=((3, 8192),),
        dtypes=(torch.bfloat16,),
        mamba_cache_mode="align",
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["attn"], attention),
            KVCacheGroupSpec(["gdn"], gdn),
        ],
    )
    assert resolve_kv_cache_block_sizes(kv_cache_config, cfg) == (3072, 3072)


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
def test_measured_prefill_legs_run_without_the_gdn_prefill_checkpoint(
    path, monkeypatch
):
    """The 128-token unit is finer than a measured prefill leg's logical Mamba
    block (the pool can only raise the leg's --block-size, to the GDN state
    fit), so on these legs it turns off main's GDN internal prefill
    checkpoints, which the compile-cache key hashes. The same leg with the
    unit unset, as main leaves it, keeps them."""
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
    assert cfg.cache_config.prefix_match_unit == 128
    assert not prefill_checkpoint_enabled(cfg)


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_validation_points_keep_their_defaults(path):
    """Every point's prefill leg gets the 128-token unit; every decode leg
    keeps the default unit. The KV cache size stays what each leg passes:
    every decode leg its --kv-cache-memory-bytes (39.5e9 B at p01, the
    recorded 42,509,364,992 B on the TP8 legs), every prefill leg none (its
    --gpu-memory-utilization)."""
    legs = entries.point(path)["legs"]
    prefill = _run_hook(_leg_config(legs["prefill"]))
    decode = _run_hook(_leg_config(legs["decode"]))
    assert prefill.kv_transfer_config.kv_role == "kv_producer"
    assert prefill.cache_config.prefix_match_unit == 128
    assert prefill.cache_config.kv_cache_memory_bytes is None
    assert decode.kv_transfer_config.kv_role == "kv_consumer"
    assert decode.cache_config.prefix_match_unit is None
    explicit = _flag(legs["decode"]["serve_args"], "--kv-cache-memory-bytes", None)
    assert explicit is not None
    assert decode.cache_config.kv_cache_memory_bytes == int(explicit)
