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
"""Startup guards: a spec's declared fields (chips, TP sizes, collective
domain, parallelism, features, required server settings) against the runner's
config, before `create`. Config and local device facts only: no collective."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vllm_torchtpu import _OFFLOADING_CONNECTORS
from vllm_torchtpu.additional_config_flags import moe_routing_counts_dir
from vllm_torchtpu.additional_config_sections import MOE_ROUTING_COUNTS_DIR_KEY
from vllm_torchtpu.distributed.kv_transfer.connector_names import (
    kv_connector_names as _connector_names,
)
from vllm_torchtpu.megakernel.adapter.backbone import find_backbone
from vllm_torchtpu.megakernel.adapter.plugin import RunnerProtocol, RunnerView
from vllm_torchtpu.megakernel.core.runtime.contract import (
    DOMAIN_TP,
    PARALLELISM_UNSUPPORTED,
    REQUIRES_KEYS,
    REQUIRES_UNMET,
    UNSUPPORTED_TP_SIZE,
    UNSUPPORTED_TPU_CHIP,
    EligibilityResult,
)
from vllm_torchtpu.runner.model_adapters import ModelHooks, model_hooks


def _without_vllm(exc: ModuleNotFoundError) -> bool:
    return (exc.name or "").partition(".")[0] == "vllm"


def _ep_group_size() -> int:
    """vLLM's expert-parallel group size (`ep_mesh.get_ep_group`; 1 when EP is
    off, or without vLLM, as in a CPU test of a plugin)."""
    try:
        from vllm_torchtpu.distributed.ep_mesh import get_ep_group
    except ModuleNotFoundError as exc:
        if not _without_vllm(exc):
            raise
        return 1
    group = get_ep_group()
    return group.world_size if group is not None else 1


def _dp_size(parallel_config: Any) -> int:
    """The data-parallel size by the runner's rule (`utils.get_dp_size`; 1
    without vLLM, which runs no data-parallel engines then)."""
    try:
        from vllm_torchtpu.utils import get_dp_size
    except ModuleNotFoundError as exc:
        if not _without_vllm(exc):
            raise
        return 1
    return get_dp_size(parallel_config)


def kv_connector_names(kv_transfer_config: Any) -> tuple[str, ...]:
    """The KV connector names in effect: the configured connector, or the
    children of a `MultiConnector` / `TPUMultiConnector` (the multi-connector
    itself when it lists none). Empty without a config or a connector name."""
    if kv_transfer_config is None:
        return ()
    if names := _connector_names(kv_transfer_config):
        return tuple(names)
    name = kv_transfer_config.kv_connector
    return (name,) if name else ()


def _aux_hidden_layers(backbone: Any) -> Any:
    return getattr(backbone, "aux_hidden_state_layers", ()) if backbone else ()


def _runner_backbone(runner: RunnerProtocol) -> Any:
    try:
        return find_backbone(runner.model)
    except ValueError:
        return None


def _decline(code: str, detail: str) -> EligibilityResult:
    return EligibilityResult(False, code, f"Megakernel {detail}; skipping.")


_PARALLELISM_DETAIL = {
    "dp": "agrees across the TP group only: data_parallel_size > 1 is unsupported",
    "ep_wider_than_tp": (
        "agrees across the TP group only: an EP group wider than TP is unsupported"
    ),
    "dp_lockstep": "does not support EP-DP lockstep",
    "pp": "requires a single-stage pipeline (PP=1)",
    "dcp": "does not support decode context parallelism (DCP)",
    "pcp": "does not support prefill context parallelism (PCP)",
    "ep_in_tp": "does not support expert parallelism inside the TP group",
}


def detect_parallelism(runner: RunnerProtocol, tp_size: int) -> list[str]:
    """The parallelism kinds (beyond "tp") the runner uses, in check order.
    Reads config and group sizes only: no collective."""
    p_cfg = runner.vllm_config.parallel_config
    dp = _dp_size(p_cfg)
    ep = p_cfg.enable_expert_parallel
    # Only expert parallelism runs MoE collectives over vLLM's EP group.
    ep_wide = ep and _ep_group_size() > max(1, tp_size)
    pp_multi = not (runner._pp_is_first and runner._pp_is_last)
    dcp = p_cfg.decode_context_parallel_size > 1
    pcp = runner._pcp_enabled or p_cfg.prefill_context_parallel_size > 1
    ep_in_tp = ep and not ep_wide
    flags = (
        ("dp", dp > 1),
        ("ep_wider_than_tp", ep_wide),
        ("dp_lockstep", runner._dp_lockstep_enabled()),
        ("pp", pp_multi),
        ("dcp", dcp),
        ("pcp", pcp),
        ("ep_in_tp", ep_in_tp),
    )
    return [kind for kind, on in flags if on]


# `requires` keys checked at bind instead of before `create`: vLLM can still
# change them after `load_model` (`update_block_size_for_backend` runs after
# it returns).
BIND_REQUIRES = frozenset({"block_size"})


def _requires_value(runner: RunnerProtocol, key: str) -> str:
    """The server's value for a `requires` key, as a lowercase string."""
    section, _, attr = REQUIRES_KEYS[key].partition(".")
    value = getattr(getattr(runner.vllm_config, section), attr)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).lower().removeprefix("torch.")


def check_spec(
    runner: RunnerProtocol, spec: Any, *, view: RunnerView
) -> EligibilityResult | None:
    """Enforce a spec's declarative fields before `create`: `chips`,
    `tp_sizes`, `collective_domain`, `parallelism`, `features`, then
    `requires` (except `BIND_REQUIRES`). Returns the first
    named decline (`None` if all pass). Reads config and local device facts
    only, identical on every rank: no collective."""
    tp_size = view.tp_size
    if spec.chips:
        kind = view.device_kind
        # Only TPU chips are checked; a CPU (interpret mode) device isn't.
        if kind.upper().startswith("TPU") and not any(
            kind.lower().startswith(c.lower()) for c in spec.chips
        ):
            msg = (
                f"Megakernel model folder supports chips {spec.chips}, not "
                f"{kind!r}; skipping."
            )
            return EligibilityResult(False, UNSUPPORTED_TPU_CHIP, msg)
    if spec.tp_sizes and tp_size not in spec.tp_sizes:
        msg = (
            f"Megakernel model folder supports TP sizes {spec.tp_sizes}, not "
            f"{tp_size}; skipping."
        )
        return EligibilityResult(False, UNSUPPORTED_TP_SIZE, msg)
    domain = spec.collective_domain
    if domain != DOMAIN_TP:
        return _decline(
            f"{PARALLELISM_UNSUPPORTED}:{domain}",
            f"agrees across the TP group only: collective_domain {domain!r} "
            "is unsupported",
        )
    for kind in detect_parallelism(runner, tp_size):
        if kind not in spec.parallelism:
            return _decline(
                f"{PARALLELISM_UNSUPPORTED}:{kind}",
                f"{_PARALLELISM_DETAIL[kind]} (parallelism {kind!r} undeclared)",
            )
    el = check_runner_features(runner, spec.features)
    if el is not None:
        return el
    return check_requires(
        runner, {k: v for k, v in spec.requires.items() if k not in BIND_REQUIRES}
    )


def check_requires(
    runner: RunnerProtocol, requires: Mapping[str, str]
) -> EligibilityResult | None:
    """The first `requires` setting the server doesn't match, as a named
    decline (`None` if all match). Config only: no collective."""
    for key, want in sorted(requires.items()):
        got = _requires_value(runner, key)
        if got != want.lower():
            msg = (
                f"Megakernel model folder requires {key}={want} (this server: "
                f"{got}); pass --{key.replace('_', '-')} {want}; skipping."
            )
            return EligibilityResult(False, f"{REQUIRES_UNMET}:{key}", msg)
    return None


def _model_hooks_registered(runner: Any) -> bool:
    """Whether the model registered a model adapter or runner hooks
    (`runner.model_adapter` / `runner.model_hooks`, set in `load_model` before
    `maybe_create`); without a registration the runner holds the no-op base
    `ModelHooks`."""
    return (
        runner.model_adapter is not None or type(model_hooks(runner)) is not ModelHooks
    )


def check_runner_features(
    runner: RunnerProtocol, features: frozenset[str]
) -> EligibilityResult | None:
    """The first framework feature that is on but not declared, as a named
    decline (`None` if all are covered). Config only: no collective."""
    v_cfg = runner.vllm_config
    rules: list[tuple[bool, str, str]] = [
        (
            not runner.megakernel_forward,
            "runner_forward_unsupported",
            f"{type(runner).__name__} runs its own forward, which never reaches "
            "the megakernel",
        ),
        (
            _model_hooks_registered(runner),
            "model_adapter_unsupported",
            "a model adapter (registered model hooks) owns this model's runner "
            "path: its steps carry model kwargs the megakernel can't consume",
        ),
        (
            runner.supports_mm_inputs and "multimodal" not in features,
            "multimodal_inputs",
            "requires text-only input_ids (multimodal inputs)",
        ),
        (
            v_cfg.lora_config is not None and "lora" not in features,
            "lora_enabled",
            "does not support LoRA adapters",
        ),
        (
            bool(_aux_hidden_layers(_runner_backbone(runner)))
            and "aux_hidden_states" not in features,
            "aux_hidden_states",
            "does not support aux_hidden_state_layers",
        ),
    ]
    for bad, code, detail in rules:
        if bad:
            return _decline(code, detail)
    spec_cfg = v_cfg.speculative_config
    # Offloading and transfer are separate features: a multi-connector may
    # mix an offloading child with a transfer child.
    kv_names = kv_connector_names(v_cfg.kv_transfer_config)
    offload = any(n in _OFFLOADING_CONNECTORS for n in kv_names)
    other_kv = next((n for n in kv_names if n not in _OFFLOADING_CONNECTORS), None)
    rules = [
        (
            spec_cfg is not None
            and spec_cfg.num_speculative_tokens > 0
            and "spec_decode" not in features,
            "spec_decode_unsupported",
            "plugin does not declare speculative decoding",
        ),
        (
            runner.uses_mrope and "mrope" not in features,
            "mrope_unsupported",
            "plugin does not declare M-RoPE",
        ),
        (
            v_cfg.cache_config.enable_prefix_caching
            and "prefix_caching" not in features,
            "prefix_caching_unsupported",
            "plugin does not declare prefix caching",
        ),
        (
            offload and "kv_offload" not in features,
            "kv_offload_unsupported",
            "plugin does not declare KV offloading",
        ),
        (
            other_kv is not None and "kv_transfer" not in features,
            f"kv_connector_unsupported:{other_kv}",
            f"plugin does not declare KV transfer (connector {other_kv})",
        ),
        (
            v_cfg.parallel_config.enable_eplb and "eplb_dynamic" not in features,
            "eplb_dynamic_unsupported",
            "plugin does not declare dynamic EPLB",
        ),
        # vLLM's `ModelConfig.enable_sleep_mode`.
        (
            v_cfg.model_config.enable_sleep_mode and "sleep_mode" not in features,
            "sleep_mode_unsupported",
            "plugin does not declare sleep mode",
        ),
        # --enable-return-routed-experts: the stock MoE layers write the
        # routed-expert table, and a megakernel step doesn't run them.
        (
            v_cfg.aux_output_config.enabled and "routed_experts" not in features,
            "routed_experts_unsupported",
            "plugin does not declare routed-expert output",
        ),
        # Routing counts: the stock MoE layers count the routes, and a
        # megakernel step doesn't run them.
        (
            bool(moe_routing_counts_dir(v_cfg)),
            "routing_counts_unsupported",
            "steps skip the stock MoE layers, where "
            f"{MOE_ROUTING_COUNTS_DIR_KEY!r} counts the routes",
        ),
    ]
    for bad, code, detail in rules:
        if bad:
            return _decline(code, detail)
    return None
