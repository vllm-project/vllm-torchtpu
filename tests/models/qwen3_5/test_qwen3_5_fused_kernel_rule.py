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
"""The Qwen3.5 rule for the fused kernels (``hooks.is_fused_kernel_leg`` and
each kernel's setting): unset, a kernel runs exactly on the validation
entries' legs; the setting turns it on or off anywhere."""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from vllm_torchtpu import tpu_info
from vllm_torchtpu.models.qwen3_5 import hooks

QWEN35 = "Qwen3_5MoeForConditionalGeneration"
# Qwen3.5-397B-A17B's text config (the checkpoint the kernels ran on) and
# Qwen3.5-35B-A3B's (main's CI model).
SHAPE_397B = {"num_experts": 512, "hidden_size": 4096, "num_hidden_layers": 60}
SHAPE_35B = {"num_experts": 256, "hidden_size": 2048, "num_hidden_layers": 40}


def _engine(
    *,
    arch=QWEN35,
    shape=None,
    kv_role=None,
    tp=1,
    dp=1,
    pcp=1,
    dcp=1,
    pp=1,
    lora=False,
    section=None,
):
    """An engine config as the rule reads it; by default the 397B as one
    engine without KV transfer or parallelism."""
    model_config = SimpleNamespace(
        architecture=arch,
        architectures=[arch],
        hf_text_config=SimpleNamespace(**(SHAPE_397B if shape is None else shape)),
    )
    return SimpleNamespace(
        model_config=model_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
            pipeline_parallel_size=pp,
        ),
        kv_transfer_config=None
        if kv_role is None
        else SimpleNamespace(kv_role=kv_role),
        lora_config=SimpleNamespace(max_loras=1) if lora else None,
        additional_config={} if section is None else {"qwen3_5": section},
    )


@pytest.fixture(autouse=True)
def _tpu7x(monkeypatch):
    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: "tpu7x-8")


LEGS = {
    # The validation entries' legs.
    "entry prefill PP8 x TP1": (dict(kv_role="kv_producer", pp=8), True),
    "entry decode DP4 x TP2": (dict(kv_role="kv_consumer", tp=2, dp=4), True),
    "entry decode TP8 + DCP4": (dict(kv_role="kv_consumer", tp=8, dcp=4), True),
    # Main's nightly C1 (TP1 x DP8 + EP, not disaggregated) and C3 (1P1D:
    # prefill PCP8, decode TP1 x DP8).
    "C1": (dict(dp=8), False),
    "C3 prefill PCP8": (dict(kv_role="kv_producer", pcp=8), False),
    "C3 decode TP1 x DP8": (dict(kv_role="kv_consumer", dp=8), False),
    # Other layouts of the 397B.
    "prefill TP2": (dict(kv_role="kv_producer", tp=2), False),
    "prefill DCP2": (dict(kv_role="kv_producer", dcp=2), False),
    "decode TP4": (dict(kv_role="kv_consumer", tp=4), False),
    "decode TP8 without DCP": (dict(kv_role="kv_consumer", tp=8), False),
    "decode TP2 + DCP2": (dict(kv_role="kv_consumer", tp=2, dcp=2), False),
    "decode TP8 + DCP4 + PCP2": (
        dict(kv_role="kv_consumer", tp=8, dcp=4, pcp=2),
        False,
    ),
    "kv_both TP1": (dict(kv_role="kv_both"), False),
}


@pytest.mark.parametrize("leg", LEGS, ids=str)
def test_the_rule_holds_on_the_validation_entries_legs_only(leg):
    kwargs, expected = LEGS[leg]
    assert hooks.is_fused_kernel_leg(_engine(**kwargs)) is expected


@pytest.mark.parametrize(
    "shape, chip",
    [
        (SHAPE_35B, "tpu7x-8"),
        ({**SHAPE_397B, "num_experts": 256}, "tpu7x-8"),
        (None, "v6e-8"),
    ],
    ids=["35b", "other-shape", "v6e"],
)
def test_the_rule_needs_the_397b_on_tpu7x(monkeypatch, shape, chip):
    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: chip)
    assert not hooks.is_fused_kernel_leg(
        _engine(shape=shape, kv_role="kv_producer", pp=8)
    )


@pytest.mark.parametrize(
    "accelerator_type, on",
    [
        ("tpu7x-8", True),
        ("v7x", True),
        ("v6e-8", False),
        ("v5litepod-4", False),
        ("tpu-unknown-8", False),
        ("", False),
        (None, False),
    ],
)
def test_the_rule_reads_the_chip_from_the_accelerator_type(
    monkeypatch, accelerator_type, on
):
    """The device is the chip tpu_info names for the accelerator type. An
    unset or unrecognized type is not TPU7x (no TPU7x fallback), so the
    397B at an entry's layout keeps the kernels off there."""
    monkeypatch.setattr(tpu_info, "get_tpu_type", lambda: accelerator_type)
    assert hooks.is_fused_kernel_leg(_engine(kv_role="kv_producer", pp=8)) is on


def test_the_rule_needs_a_qwen3_5_architecture():
    assert not hooks.is_fused_kernel_leg(
        _engine(arch="Qwen3NextForCausalLM", kv_role="kv_producer", pp=8)
    )


def test_main_ci_model_never_queries_the_device(monkeypatch):
    """The checkpoint shape is checked before the device, so a 35B engine,
    even at an entry's layout, never reads the accelerator type."""
    chip = Mock(return_value="tpu7x-8")
    monkeypatch.setattr(tpu_info, "get_tpu_type", chip)
    assert not hooks.is_fused_kernel_leg(
        _engine(shape=SHAPE_35B, kv_role="kv_producer", pp=8)
    )
    chip.assert_not_called()


@pytest.mark.parametrize(
    "setting, leg, on",
    [
        (None, "entry decode TP8 + DCP4", True),
        (None, "C1", False),
        (False, "entry decode TP8 + DCP4", False),
        (True, "C1", True),
        (True, "decode TP4", True),
    ],
)
@pytest.mark.parametrize("name", ["fused_qk_norm_rope", "fused_gdn_norm_quant"])
def test_the_setting_overrides_the_rule(name, setting, leg, on):
    section = {} if setting is None else {name: setting}
    engine = _engine(**LEGS[leg][0], section=section)
    assert getattr(hooks, name)(engine) is on


def test_lora_keeps_the_gdn_kernel_off_by_default():
    """The fused GDN gated norm hands out_proj FP8 rows, which a LoRA adapter
    cannot read, so an engine with LoRA keeps RMSNormGated + out_proj; the
    q/k norm + rope is unaffected."""
    leg = LEGS["entry decode TP8 + DCP4"][0]
    assert hooks.fused_gdn_norm_quant(_engine(**leg))
    assert not hooks.fused_gdn_norm_quant(_engine(**leg, lora=True))
    assert not hooks.fused_gdn_norm_quant(
        _engine(**leg, lora=True, section={"fused_gdn_norm_quant": False})
    )
    assert hooks.fused_qk_norm_rope(_engine(**leg, lora=True))


def test_the_gdn_setting_is_refused_with_lora():
    engine = _engine(lora=True, section={"fused_gdn_norm_quant": True})
    with pytest.raises(ValueError, match="LoRA"):
        hooks.fused_gdn_norm_quant(engine)


def test_the_setting_turns_the_kernel_on_for_the_35b():
    engine = _engine(shape=SHAPE_35B, section={"fused_qk_norm_rope": True})
    assert hooks.fused_qk_norm_rope(engine)
    assert not hooks.fused_qk_norm_rope(_engine(shape=SHAPE_35B))


def test_the_setting_is_refused_on_another_model():
    with pytest.raises(ValueError, match="not Qwen3.5"):
        hooks.fused_qk_norm_rope(
            _engine(arch="Qwen3NextForCausalLM", section={"fused_qk_norm_rope": True})
        )


VALIDATION = pathlib.Path(hooks.__file__).parent / "validation"
POINTS = sorted(VALIDATION.glob("p[0-9][0-9]-*.yaml"))


def _arg(args, flag, default):
    return int(args[args.index(flag) + 1]) if flag in args else default


def test_validation_points_are_present():
    assert [p.name.split("-")[0] for p in POINTS] == ["p01", "p08"]


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_every_entry_leg_runs_the_fused_kernels_by_default(path):
    """Each point entry's prefill and decode legs, read from the entry (the
    gate entries reuse them), are legs the rule holds on, so both fused
    kernels keep running there. The checkpoint is the launcher's ``$MODEL``,
    which the entries do not name."""
    with path.open() as f:
        legs = yaml.safe_load(f)["legs"]
    for leg in legs.values():
        args = leg["serve_args"]
        kv = json.loads(args[args.index("--kv-transfer-config") + 1])
        engine = _engine(
            kv_role=kv["kv_role"],
            tp=_arg(args, "--tensor-parallel-size", 1),
            dp=_arg(args, "--data-parallel-size", 1),
            pcp=_arg(args, "--prefill-context-parallel-size", 1),
            dcp=_arg(args, "--decode-context-parallel-size", 1),
            pp=_arg(args, "--pipeline-parallel-size", 1),
        )
        assert hooks.is_fused_kernel_leg(engine), leg
