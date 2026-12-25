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

    # Spec decode (MTP): evaluate draft step 0 at each request's last token
    # only for a draft implementing `supports_draft_rows`.
    # Off by default: requires a draft supporting row-selected step 0 and
    # either K == 1 or a fused draft loop, validated only on Qwen4Exp.
    # TODO(hhb): make it the default for supporting drafts once a second MTP
    # model implements `supports_draft_rows` and passes TPU decode latency
    # and accuracy parity checks.
    mtp_draft_rows: bool = False

    # Spec decode (MTP, with `mtp_draft_rows`): run a separately compiled
    # step-0 program evaluating `decode_rows_count(T, K + 1)` rows when a
    # chunk's request count fits within that bound.
    # Off by default: adds a second compiled step-0 program per accepted
    # bucket (permanent HBM reservation), timed only on Qwen4Exp.
    # TODO(hhb): evaluate making it the default once HBM reservation and
    # decode step latency are verified across MTP models with
    # `VLLM_XLA_CHECK_RECOMPILATION=1`.
    mtp_draft_decode_rows: bool = False

    # Spec decode (MTP, with `TPU_MOE_SKIP_PADDED_TOKENS`): update the MoE
    # token padding mask before row-evaluated draft forwards.
    # Graph-neutral: read only eagerly in `Eagle3Proposer._mark_draft_padding`
    # to update `TokenPaddingState.local_padding_mask` in place via H2D
    # `copy_`; no traced program reads it (traced MoE graphs are governed by
    # `TPU_MOE_SKIP_PADDED_TOKENS`).
    # Off by default: timed only on Qwen4Exp MoE drafts.
    # TODO(hhb): make it the default whenever `TPU_MOE_SKIP_PADDED_TOKENS`
    # is active once verified on a second MoE MTP model.
    mtp_draft_padding_mask: bool = dataclasses.field(
        default=False, metadata=GRAPH_NEUTRAL
    )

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
