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
    # Off by default: a copy is validated only on its own model's
    # configurations. TODO(mshrihari3): removed once that copy's changes are
    # folded back into kernels/gdn/v3 and the copy is deleted
    # (models/qwen3_5/README.md, "GDN kernel copy").
    gdn_kernel_module: str = "vllm_torchtpu.kernels.gdn.v3.wrapper"

    # Engine core: prefix hits at the hash block inside a group block D times
    # larger, with vLLM DCP size 1 (core/internal_dcp_fine_prefix.py).
    # Off by default: only DCP inside a model gives this layout.
    # TODO(https://github.com/vllm-project/vllm/issues/71725): remove once vLLM's
    # DCP hybrid coordinator hits at the hash unit.
    # Graph-neutral: only the scheduler reads it; the runner's copy path is unchanged.
    internal_dcp_fine_prefix: bool = dataclasses.field(
        default=False, metadata=GRAPH_NEUTRAL
    )

    # With internal_dcp_fine_prefix: at free, also register the hash boundaries
    # inside the request's last block. Needs a Mamba checkpoint at each of them
    # (prefix_cache_retention_interval) to raise the hit; at 0 it is metadata only.
    # Off by default: same layout as internal_dcp_fine_prefix.
    # TODO(https://github.com/vllm-project/vllm/issues/71725): removed with it.
    # Graph-neutral, like internal_dcp_fine_prefix.
    internal_dcp_fine_prefix_seq_tail: bool = dataclasses.field(
        default=False, metadata=GRAPH_NEUTRAL
    )

    # `gdn_kernel_module` options (`gdn_attention_op.gdn_kernel_options`).
    # Off by default: kernels/gdn/v3 takes none. TODO(yinlin09): removed once
    # the kernel paths they select move into kernels/gdn/v3 and a same-rig
    # decode A/B of Qwen3.5 with MTP on v7x and v6e shows no step slower with
    # them on.
    gdn_kernel_options: tuple = ()
    gdn_pooled_kernel_options: tuple = ()

    # GDN layers and the runner (speculative decoding of at least 2 tokens on
    # the unified pool): keep two state blocks per request, the verify
    # window's start state and its last state, instead of one per window
    # position (docs/developers_guide/model_directories.md, "Two-slot GDN
    # checkpoints"). Needs a `gdn_kernel_module` that runs them (its
    # `two_slot_ckpts_fit`).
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
    # ones with it, and the MoE runner hands it each layer whose owner combine
    # it armed (its functions: "MoE exchange module" in
    # docs/developers_guide/model_directories.md).
    # Off by default: the exchange is validated only on Qwen3.8-2.4T decode
    # under DP + EP. TODO(yinlin09): removed once a same-rig decode A/B of a
    # second DP + EP MoE model (NVFP4 Qwen3.5-397B or GLM-5) shows no slower
    # step with it; the exchange then moves into layers/ as a shared EP path
    # and the folder's copy is deleted.
    moe_exchange_module: str = ""

    # The router top-k module that `moe_routing.select_experts` tries first ("": none).
    # Off by default: the softmax top-k kernel was timed only on Qwen3.8-2.4T
    # decode. TODO(yinlin09): removed once the kernel moves to
    # kernels/router_topk.py after a same-rig decode A/B of a second
    # softmax-scored MoE model shows no slower step with it.
    moe_router_topk_module: str = ""

    # Engine core (hybrid models, Mamba "align" prefix caching): "own" holds
    # the checkpoints a request publishes until it is freed, "own_and_hit"
    # also the one it resumed from (`core/mamba_checkpoint_retention.py`).
    # Graph-neutral: it changes only scheduler block bookkeeping.
    # Off by default: a request holds one more state block per retained
    # checkpoint and state group, and prefix-cache eviction order changes.
    # TODO(hhb): delete this field and `core/mamba_checkpoint_retention.py`
    # once the pinned vLLM keeps the prompt-boundary state until the request
    # is freed (vllm-project/vllm#61281, vllm-project/vllm#61282).
    mamba_checkpoint_retention: str = dataclasses.field(
        default="off", metadata=GRAPH_NEUTRAL
    )

    # Planner + runner (hybrid models): uniform-page KV cache group sizing rule
    # ("min" = upstream vLLM default; "gcd" = GCD of multi-layer buckets,
    # padding smaller buckets up to it).
    # Off by default: "gcd" changes vLLM's grouping heuristic and can split
    # attention into more groups on non-divisible ratios. TODO(hhb): remove
    # once upstream vLLM supports configurable GCD group sizing
    # (https://github.com/vllm-project/vllm/issues/54106).
    kv_cache_group_size_rule: str = "min"

    # KV offload (`raiden_store.has_multi_shapes_kv_caches`): a KV cache
    # whose MLA-family layers share one geometry is registered array by array
    # all the same, because the runner splits each sparse-MLA layer's cache
    # into (nope, rope) arrays of different shapes (a model that keeps its
    # indexer state outside the KV cache spec shows one geometry in its specs).
    # Off by default: the recorded specs of a dense MLA model with one
    # geometry (DeepSeek-V3) look the same, and that model tiles one common
    # row. TODO(OswaldHe): remove once the recorded leaf specs say which
    # layers keep split (nope, rope) arrays, so the store decides from them
    # for every model.
    # Graph-neutral: only the host KV offload's registration reads it; no
    # traced program does.
    sparse_mla_kv_arrays_multi_shape: bool = dataclasses.field(
        default=False, metadata=GRAPH_NEUTRAL
    )

    # Spec decode (`deepseek_v4_indexer.static_verify_q_len`): the runner
    # leads the verify segment with the full windows of 1 + K queries and
    # writes their count into `request_distribution[1]`, for a model whose
    # attention ops score that segment as verify windows in a static
    # query-length pass. Off by default: every other attention backend reads
    # that segment as the prefill-only bucket. TODO(OswaldHe): remove once
    # the attention layers the runner built declare the pass, so the runner
    # decides from them for every model.
    static_verify_windows: bool = False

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
        for name in ("gdn_kernel_options", "gdn_pooled_kernel_options"):
            self._check_gdn_kernel_options(name, self.__dict__[name])
        if self.kv_cache_group_size_rule not in ("min", "gcd"):
            raise ValueError(
                "shared feature 'kv_cache_group_size_rule' must be 'min' or "
                f"'gcd', got {self.kv_cache_group_size_rule!r}"
            )

    def _check_gdn_kernel_options(self, name: str, options: tuple) -> None:
        """Options are (name, bool) pairs with unique names, and only for a
        `gdn_kernel_module` other than kernels/gdn/v3."""
        if not all(
            isinstance(option, tuple)
            and len(option) == 2
            and isinstance(option[0], str)
            and isinstance(option[1], bool)
            for option in options
        ):
            raise TypeError(
                f"shared feature {name!r} must be (name, bool) pairs, got {options!r}"
            )
        names = [option[0] for option in options]
        if len(set(names)) != len(names):
            raise ValueError(
                f"shared feature {name!r} names an option twice: {options!r}"
            )
        if options and self.gdn_kernel_module == SharedFeatures.gdn_kernel_module:
            raise ValueError(
                f"shared feature {name!r} needs a gdn_kernel_module whose kernel "
                f"takes it; kernels/gdn/v3 takes none, got {options!r}"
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
