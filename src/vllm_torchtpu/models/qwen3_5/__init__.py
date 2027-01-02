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
"""Qwen3.5 MoE model folder (see README.md).

Listed in `models.MODEL_DIRECTORIES` for `shared_features()`, which turns on
this folder's copy of the fused Conv1D-GDN v3 kernel (`kernels/gdn`) for the
Qwen3.5 MoE configurations the copy was validated on, and the Qwen3.8-2.4T
decode paths of `experimental/` for the ``qwen3.8-2.4t-decode`` model plan
profile. The model itself is still registered by
`models/vllm.register_models()`. Plugin load imports this package in every
process, so it imports only the standard library.
"""

import dataclasses
from typing import Any

_ARCHITECTURES = frozenset(
    {"Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration"}
)

# The GDN v3 wrapper module of the copy (`gdn_attention.gdn_kernel_wrapper`
# imports it by this name).
GDN_KERNEL_COPY = "vllm_torchtpu.models.qwen3_5.kernels.gdn.wrapper"

# The text config fields that tell the validated checkpoints apart: the hidden
# size and the GDN geometry. The GDN geometry alone does not: Qwen3.5-122B-A10B
# has Qwen3.5-397B-A17B's (16, 64, 128, 128, 4), with hidden size 3072.
_GATE_FIELDS = (
    "hidden_size",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_conv_kernel_dim",
)

# The checkpoints the copy was validated on, by `_GATE_FIELDS`, with the
# tensor-parallel sizes that ran. A configuration runs the copy only when its
# architecture, these fields and its tensor-parallel size match an entry here;
# every other configuration keeps kernels/gdn/v3. A checkpoint or TP size is
# added in the change that validates it on the copy.
GDN_KERNEL_COPY_CONFIGS: dict[tuple[Any, ...], frozenset[int]] = {
    # Qwen3.5-397B-A17B: the PP8 x TP1 prefill, DP4 x TP2 decode and
    # TP8 + DCP4 decode legs of its prefill/decode-disaggregated serving.
    (4096, 16, 64, 128, 128, 4): frozenset({1, 2, 8}),
    # Qwen3.5-35B-A3B at TP4, as upstream CI's prefix-cache correctness
    # step serves it.
    (2048, 16, 32, 128, 128, 4): frozenset({4}),
}

# The model plan: ``--additional-config '{"model_plan": {"profile":
# "qwen3.8-2.4t-decode"}}'``. Its optional ``"off"`` list names features of
# `DECODE_PROFILE_FEATURES`, or `MODEL_ALL_REDUCE`, that the profile leaves off.
PLAN_KEY = "model_plan"
DECODE_PROFILE = "qwen3.8-2.4t-decode"


@dataclasses.dataclass(frozen=True)
class ModelPlan:
    """``additional_config["model_plan"]``."""

    # The profile's name; `DECODE_PROFILE` is the only one.
    profile: str = ""
    # Names of the profile's features to leave at their defaults.
    off: list = dataclasses.field(default_factory=list)


# The text config of the one checkpoint the decode profile serves,
# Qwen3.8-2.4T (tests/megakernel/data/advisor/hf_configs/qwen3.8-2.4t.json),
# which loads as Qwen3_5MoeForCausalLM.
QWEN3_8_2_4T: dict[str, int] = {
    "hidden_size": 8192,
    "num_hidden_layers": 92,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 128,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
}

_EXPERIMENTAL = "vllm_torchtpu.models.qwen3_5.experimental"

# The shared features the decode profile turns on, each naming the
# `experimental/` module (or the value) that serves it.
DECODE_PROFILE_FEATURES: dict[str, Any] = {
    "moe_exchange_module": f"{_EXPERIMENTAL}.ops.exchange",
    "moe_router_topk_module": f"{_EXPERIMENTAL}.ops.router_topk",
    "gdn_kernel_module": f"{_EXPERIMENTAL}.kernels.gdn.wrapper",
    "gdn_two_slot_ckpts": True,
    "batched_rpa_kernel_module": f"{_EXPERIMENTAL}.kernels.batched_rpa",
    "batched_rpa_kv_page_runs": True,
}

# The profile's feature that model hooks serve rather than a shared feature:
# the hierarchical TP4 all-reduce as the TP all-reduce
# (`experimental/ops/tp4_all_reduce.Tp4AllReduceHooks`). The ``"off"`` list
# names it like the shared features.
MODEL_ALL_REDUCE = "model_all_reduce"
_PROFILE_NAMES = frozenset({*DECODE_PROFILE_FEATURES, MODEL_ALL_REDUCE})

# Profile features that run only on the module another feature names: a
# feature stays on only while that feature is on.
_NEEDS = {
    "gdn_two_slot_ckpts": "gdn_kernel_module",
    "batched_rpa_kv_page_runs": "batched_rpa_kernel_module",
}


def register() -> None:
    """Registers the decode profile's runner setup and model hooks for the
    Qwen3.5 MoE architectures; the model itself is still registered by
    models/vllm.register_models()."""
    # The registry imports no framework at load (runner/model_adapters.py).
    from vllm_torchtpu.runner.model_adapters import register_model_adapter

    register_model_adapter(sorted(_ARCHITECTURES), _model_hooks, setup=_runner_setup)


def _model_hooks(runner: Any) -> Any:
    """Under the decode profile with `MODEL_ALL_REDUCE` on, the model hooks
    that give the TP4 all-reduce; else None: the runner keeps its own inputs,
    cache and hooks."""
    if MODEL_ALL_REDUCE not in decode_profile(runner.vllm_config):
        return None
    from vllm_torchtpu.models.qwen3_5.experimental.ops import tp4_all_reduce

    return tp4_all_reduce.Tp4AllReduceHooks()


def _runner_setup(vllm_config: Any) -> None:
    """At the start of each runner's ``__init__``: under the decode profile,
    the setup of `experimental/hooks.py` (the decode switches and the compile
    cache key); a warning for each decode switch section given while no
    feature that reads it (`DECODE_PROFILE_FEATURES`) is on."""
    profile = decode_profile(vllm_config)
    if profile.isdisjoint(DECODE_PROFILE_FEATURES):
        _warn_unread_sections(vllm_config)
    if not profile:
        return
    from vllm_torchtpu.models.qwen3_5.experimental import hooks

    hooks.setup(vllm_config)


def _warn_unread_sections(vllm_config: Any) -> None:
    """Warns once for each decode switch section (`tpu_decode_fast_paths`,
    `tpu_moe_exchange`) that ``vllm_config`` gives: the caller's profile has
    no feature on that reads them (the TP4 all-reduce reads neither)."""
    additional = vllm_config.additional_config
    if not isinstance(additional, dict):
        return
    from vllm_torchtpu.models.qwen3_5.experimental import decode_switches

    given = [
        section
        for section in (decode_switches.SECTION, decode_switches.EXCHANGE)
        if section in additional
    ]
    if not given:
        return
    from vllm_torchtpu.logger import init_logger

    logger = init_logger(__name__)
    for section in given:
        logger.warning_once(
            "additional_config.%s has no effect: no feature of the %r model "
            'plan profile that reads it is on ("%s": {"profile": "%s"}, '
            'without listing them all in "off").',
            section,
            DECODE_PROFILE,
            PLAN_KEY,
            DECODE_PROFILE,
        )


def decode_profile(vllm_config: Any) -> frozenset[str]:
    """The names of the profile's features (`DECODE_PROFILE_FEATURES` and
    `MODEL_ALL_REDUCE`) that ``additional_config["model_plan"]`` turns on,
    minus its ``"off"`` list; empty without a model plan.

    Raises ValueError for a model plan `config_section.parse` refuses as a
    `ModelPlan`, another profile than ``"qwen3.8-2.4t-decode"``, an ``"off"``
    list with an unknown feature name or one that leaves a feature on without
    the feature it needs (`_NEEDS`), and for the profile on a checkpoint other
    than Qwen3.8-2.4T (`QWEN3_8_2_4T`).
    """
    additional = vllm_config.additional_config
    raw = additional.get(PLAN_KEY) if isinstance(additional, dict) else None
    if raw is None:
        return frozenset()
    from vllm_torchtpu import config_section

    plan = config_section.parse(ModelPlan, PLAN_KEY, raw)
    if plan.profile != DECODE_PROFILE:
        raise ValueError(
            f"Unknown Qwen3.5 MoE profile {plan.profile!r} in "
            f"additional_config.{PLAN_KEY}; known: [{DECODE_PROFILE!r}]"
        )
    text_config = vllm_config.model_config.hf_text_config
    geometry = {name: getattr(text_config, name, None) for name in QWEN3_8_2_4T}
    if geometry != QWEN3_8_2_4T:
        raise ValueError(
            f"Profile {DECODE_PROFILE!r} serves only Qwen3.8-2.4T "
            f"({QWEN3_8_2_4T}); this checkpoint's text config has {geometry}. "
            f"Remove additional_config.{PLAN_KEY}."
        )
    off = plan.off
    unknown = [
        name for name in off if not isinstance(name, str) or name not in _PROFILE_NAMES
    ]
    if unknown:
        raise ValueError(
            f"additional_config.{PLAN_KEY}.off names unknown feature(s) "
            f"{unknown}; valid: {sorted(_PROFILE_NAMES)}"
        )
    for name, needed in _NEEDS.items():
        if name not in off and needed in off:
            raise ValueError(
                f"additional_config.{PLAN_KEY}.off turns {needed} off but leaves "
                f"{name} on, which needs it; add {name} to the list"
            )
    return _PROFILE_NAMES - frozenset(off)


def decode_profile_features(vllm_config: Any) -> dict[str, Any]:
    """The `DECODE_PROFILE_FEATURES` that the decode profile turns on
    (`decode_profile`); ``{}`` without a model plan. ``moe_exchange_module``
    only with the exchange's section, ``additional_config["tpu_moe_exchange"]``,
    which arms the exchange (its layers then ask the runner for the padding
    mask themselves, `padding_mask_needed`); ``moe_router_topk_module`` only
    while the decode path ``router_softmax_topk`` is on. With the GDN copy on, also the
    GDN kernel options of the decode paths that
    ``additional_config["tpu_decode_fast_paths"]`` turns on
    (`experimental/decode_switches.gdn_kernel_features`).

    Raises ValueError where `decode_profile` does, and for a malformed
    ``tpu_decode_fast_paths`` or ``tpu_moe_exchange`` section.
    """
    on = decode_profile(vllm_config)
    features = {
        name: value for name, value in DECODE_PROFILE_FEATURES.items() if name in on
    }
    if not features:
        return features
    # Deferred: only the profile reads the decode switch table, which imports
    # no framework.
    from vllm_torchtpu.models.qwen3_5.experimental import decode_switches

    switches = decode_switches.get(vllm_config)
    exchange = decode_switches.exchange_options(vllm_config)
    if exchange is None:
        features.pop("moe_exchange_module", None)
    if not switches.path("router_softmax_topk"):
        features.pop("moe_router_topk_module", None)
    if "gdn_kernel_module" in features:
        features.update(decode_switches.gdn_kernel_features(vllm_config))
    return features


def shared_features(vllm_config: Any) -> dict[str, Any]:
    """The GDN kernel copy for a validated Qwen3.5 MoE configuration, and the
    decode profile's features (`decode_profile_features`) when the config
    names it, else nothing (`vllm_torchtpu.model_features`).

    Reads only fields that every process of a server sees the same: the
    architectures, the text config's hidden size, GDN geometry and the other
    `QWEN3_8_2_4T` fields, the tensor-parallel size, and the model plan and
    the decode switch sections in ``additional_config``.
    """
    model_config = vllm_config.model_config
    if _ARCHITECTURES.isdisjoint(model_config.architectures):
        return {}
    # Read before the lookup, so a config without a text or parallel config
    # raises instead of keeping kernels/gdn/v3. Only the text config's fields
    # may be missing: a checkpoint can leave them out.
    text_config = model_config.hf_text_config
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    key = tuple(getattr(text_config, name, None) for name in _GATE_FIELDS)
    tp_sizes = GDN_KERNEL_COPY_CONFIGS.get(key)
    features: dict[str, Any] = {}
    if tp_sizes is not None and tp_size in tp_sizes:
        features["gdn_kernel_module"] = GDN_KERNEL_COPY
    # Last, so the profile's GDN kernel wins over an entry above.
    features.update(decode_profile_features(vllm_config))
    return features
