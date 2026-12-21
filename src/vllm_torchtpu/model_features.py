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
"""Default-off shared features a model directory turns on for its configs.

Contract, compile cache key and graph-neutral fields: "Shared features" in
``docs/developers_guide/model_directories.md``.
"""

import dataclasses
import importlib
import types
from collections.abc import Mapping
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Field metadata for a feature that changes no compiled program directly (see
# `graph_neutral_fields`). Declare the field as
# ``dataclasses.field(default=..., metadata=GRAPH_NEUTRAL)`` and say in its
# comment why no traced program reads it. Read-only: field metadata keeps a
# view of this mapping, so a write would change every marked field.
GRAPH_NEUTRAL: Mapping[str, bool] = types.MappingProxyType({"compile_key": False})


@dataclasses.dataclass(frozen=True)
class SharedFeatures:
    """Every shared feature a model directory can turn on, with its default.

    Each field is documented where shared code reads it. Its comment here
    also says why it is off by default and, in a ``TODO(<owner>)``, what makes
    it the default (and the upstream issue when it changes vLLM's behaviour);
    the field is then removed. A value must have the field's type (an ``int``
    is accepted for a ``float``; a ``bool`` only for a ``bool``).
    """

    # Runner (spec decode, hybrid models with a checkpoint window): select
    # every group's speculative seed-copy sources and fan them out over the
    # pool split in one compiled program per buffer set (one upload) instead
    # of an eager gather chain per group.
    # Off by default: it adds one compiled program per buffer set, timed only
    # on Qwen4Exp. TODO(DRZDONG): make it the default and delete this field
    # and the eager selection `TPUModelRunner._spec_seed_sources` (whose
    # source rule `spec_seed_rows.spec_seed_rows_impl` repeats) once a
    # same-rig TPU run of a second hybrid model with MTP (Qwen3.5) shows a
    # decode step time with the field on no higher than with it off.
    spec_seed_rows_compiled: bool = False

    # The module whose `fused_conv1d_gdn` the dense and pooled GDN ops run
    # (`layers/core/gdn_attention.gdn_kernel_wrapper`); the PCP prefills always
    # run the default. A model directory with its own copy of the kernel names
    # the copy for the configurations it was validated on (`models/qwen3_5`).
    # The module may also provide the optional entry points `kernel_options`
    # (`gdn_attention.gdn_kernel_options`) and `two_slot_ckpts_fit`
    # (`gdn_two_slot_ckpts`).
    # Off by default: a copy is validated only on its own model's
    # configurations. TODO(mshrihari3): removed once that copy's changes are
    # folded back into kernels/gdn/v3 and the copy is deleted
    # (models/qwen3_5/README.md, "GDN kernel copy").
    gdn_kernel_module: str = "vllm_torchtpu.kernels.gdn.v3.wrapper"

    # GDN layers and the runner (speculative decoding of at least 2 tokens on
    # the unified pool): keep two state blocks per request, the verify
    # window's start state and its last state, instead of one per window
    # position (`gdn_pool_layout.gdn_two_slot_ckpts`, `runner/gdn_two_slot.py`).
    # Needs a `gdn_kernel_module` that runs them (its `two_slot_ckpts_fit`).
    # Off by default: no kernel in kernels/gdn/v3 runs them, and they were
    # timed only on Qwen3.8-2.4T. TODO(yinlin09): removed once two-slot
    # checkpoints move into kernels/gdn/v3 and a same-rig decode A/B of
    # Qwen3.5 with MTP on v7x and v6e shows no step slower with them on.
    gdn_two_slot_ckpts: bool = False

    # The batched RPA kernel package whose kernel the batched RPA attention
    # layers run (`layers/adapter/attention.batched_rpa_kernel_module`; the
    # default, kernels/experimental/batched_rpa, is called directly). A model
    # directory with its own copy of the kernel names the copy, which builds
    # each layer's kernel call and its options, for the configurations it was
    # validated on (`models/qwen3_5`, Qwen3.8-2.4T decode profile).
    # Off by default: a copy is validated only on its own model's
    # configurations. TODO(yinlin09): removed once that copy's changes
    # (one-pass verify windows, one-query draft passes, interior decode blocks,
    # page runs) are folded back into kernels/experimental/batched_rpa and the
    # copy is deleted, after a same-rig decode A/B of Qwen3.5 with MTP on the
    # batched RPA backend shows no slower step.
    batched_rpa_kernel_module: str = "vllm_torchtpu.kernels.experimental.batched_rpa"

    # KV cache setup (batched RPA, HND pages, unified KV layout): hand every
    # attention layer its kernel pages per manager block
    # (`runner/kv_page_runs.bind_kv_page_runs`), which decode steps copy with
    # one DMA. Needs a `batched_rpa_kernel_module` whose kernel copies them.
    # Off by default: timed only on Qwen3.8-2.4T decode. TODO(yinlin09): make
    # it the default and delete this field once a same-rig decode A/B of a
    # second model with HND pages shows no slower step and the page-run kernel
    # is folded back into kernels/experimental/batched_rpa.
    batched_rpa_kv_page_runs: bool = False

    # The module of a model directory's ragged all-to-all MoE exchange ("":
    # none; every MoE layer keeps its main path). The NVFP4 and unquantized
    # MoE methods offer their layers to it at weight load and run the admitted
    # ones with it, the MoE runner asks it for each layer's owner combine, and
    # the Eagle3 drafter marks its padded rows for it; the token padding mask
    # then skips writing a row range it already holds (`token_padding`).
    # The module provides `offer_nvfp4(layer, method)` and
    # `offer_unquantized(layer, method)` (whether it takes the layer, asked
    # before the method installs its weights), `offers_unquantized(method)`
    # (whether the unquantized method will offer it), `refuse_fused_ep_op(op)`
    # (raises for a fused EP op prebuilt for a layer it took; None passes),
    # `prebuild(layer, method, *, activation, scaled=True)` (arms a taken
    # layer; `scaled=False`: unscaled experts), `forward(layer, x,
    # topk_weights, topk_ids, *, activation, w1_scale, w2_scale)` (the MoE
    # output of an armed layer), `bind_runner(runner)`,
    # `owner_combine_armed(routed_experts)` (the layer's op returns its tokens
    # summed over TP, shared expert included), `apply_owner_combine(runner,
    # ...)` (runs such a layer, with `MoERunner._apply_quant_method`'s
    # arguments) and `ragged_a2a_enabled()` (the drafter marks its padded
    # rows).
    # Off by default: the exchange is validated only on Qwen3.8-2.4T decode
    # under DP + EP. TODO(yinlin09): removed once a same-rig decode A/B of a
    # second DP + EP MoE model (NVFP4 Qwen3.5-397B or GLM-5) shows no slower
    # step with it; the exchange then moves into layers/ as a shared EP path
    # and the folder's copy is deleted.
    moe_exchange_module: str = ""

    # The module whose `expert_mlp` runs the MoE expert GMMs
    # (`fused_moe_gmm.expert_mlp`). The default runs gmm_v2's two GMMs in
    # fused_moe_gmm; another value names a model directory's module with an
    # `expert_mlp`, imported only then.
    # Off by default: the fused gate/up + down kernel and the weight
    # lookahead were timed only on Qwen3.8-2.4T decode. TODO(yinlin09):
    # removed once `gmm_v2_mlp` and the weight lookahead move into
    # kernels/megablox after a same-rig decode A/B of a second NVFP4 MoE model
    # shows no slower step with them.
    moe_gmm_module: str = "vllm_torchtpu.kernels.megablox.gmm_v2"

    # The module whose `softmax_select` picks the experts of a softmax-scored
    # MoE layer from its logits before `moe_routing.select_experts` scores
    # them itself ("": none). `moe_routing.bind_router_topk` imports it when a
    # MoE runner is built, outside the traced forward.
    # Off by default: the softmax top-k kernel was timed only on Qwen3.8-2.4T
    # decode. TODO(yinlin09): removed once the kernel moves to
    # kernels/router_topk.py after a same-rig decode A/B of a second
    # softmax-scored MoE model shows no slower step with it.
    moe_router_topk_module: str = ""

    # The module whose `get_model_all_reduce()` supplies the platform's
    # `ModelAllReduce` (`distributed/tpu_communicator.install_model_all_reduce`)
    # for a model class that does not implement `SupportsModelAllReduce`
    # (`models/qwen3_5`: the hierarchical TP4 all-reduce under the Qwen3.8-2.4T
    # decode profile). A model that supplies its own as well fails to load.
    # Off by default: the TP4 all-reduce sums in a fixed order, not XLA's, and
    # is validated only on Qwen3.8-2.4T decode at DP x TP4. TODO(yinlin09):
    # removed when the model directory owns its model class and implements
    # `SupportsModelAllReduce`, or when the kernel moves to a shared home after
    # a same-rig decode A/B of a second model with TP4 on two chips shows no
    # slower step.
    model_all_reduce_module: str = ""

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            value = self.__dict__[field.name]
            expected = field.type
            assert isinstance(expected, type), field
            ok = isinstance(value, expected) or (
                expected is float and isinstance(value, int)
            )
            if isinstance(value, bool) and expected is not bool:
                ok = False
            if not ok:
                raise TypeError(
                    f"shared feature {field.name!r} must be {expected.__name__}, "
                    f"got {value!r}"
                )


_current = SharedFeatures()
_configured = False


def configure(vllm_config: Any) -> None:
    """Collect the model directories' features for `vllm_config` (first call
    with a model in a process wins; later calls are no-ops).

    A config without a model (``None``, or a bare ``VllmConfig()``) does not
    count: no directory can answer for it, and a later call with the real
    config must still configure the process.
    """
    global _configured, _current
    if _configured or vllm_config is None or vllm_config.model_config is None:
        return
    from vllm_torchtpu.models import MODEL_DIRECTORIES

    names = {field.name for field in dataclasses.fields(SharedFeatures)}
    values: dict[str, Any] = {}
    for name in MODEL_DIRECTORIES:
        package = importlib.import_module(f"vllm_torchtpu.models.{name}")
        provider = package.__dict__.get("shared_features")
        if provider is None:
            continue
        if not callable(provider):
            raise TypeError(
                f"model directory {name} defines shared_features as "
                f"{type(provider).__name__}; it must be a function "
                "shared_features(vllm_config) -> dict"
            )
        raw = provider(vllm_config)
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"model directory {name}: shared_features() returned "
                f"{type(raw).__name__}; it must return a dict of SharedFeatures "
                "field names to values"
            )
        asked = dict(raw)
        unknown = sorted(set(asked) - names)
        if unknown:
            raise ValueError(
                f"model directory {name} asks for unknown shared features {unknown}"
            )
        values.update(asked)
    _current = SharedFeatures(**values)
    _configured = True
    if values:
        logger.info("Model shared features: %s", values)


def current() -> SharedFeatures:
    """This process's shared features (all defaults until `configure`)."""
    return _current


def non_default() -> dict[str, Any]:
    """This process's features that differ from their defaults, by name
    (``{}`` when no directory turned one on). The TPU compile cache key
    includes the ones that are not graph-neutral (`compile_key_features`)."""
    default = dataclasses.asdict(SharedFeatures())
    return {
        name: value
        for name, value in dataclasses.asdict(_current).items()
        if value != default[name]
    }


def graph_neutral_fields() -> frozenset[str]:
    """The `SharedFeatures` fields declared with ``metadata=GRAPH_NEUTRAL``.

    Every compile cache key factor that carries a shared feature leaves these
    out: `compile_key_features` here, and a model directory's own
    ``env_factors`` (`register_compile_cache_key`) for the values it maps onto
    them."""
    return frozenset(
        field.name
        for field in dataclasses.fields(SharedFeatures)
        if not field.metadata.get("compile_key", True)
    )


def compile_key_features() -> dict[str, Any]:
    """The `non_default` features minus the `graph_neutral_fields`. The TPU
    compile cache key includes exactly these."""
    neutral = graph_neutral_fields()
    return {name: value for name, value in non_default().items() if name not in neutral}


def reset() -> None:
    """Forget the collected features (tests)."""
    global _configured, _current
    _current = SharedFeatures()
    _configured = False
