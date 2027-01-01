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

    # API server: tokenize chat prompts piecewise between added tokens and
    # reuse cached pieces across turns (segment_tokenize.py), with a cache of
    # `segment_tokenize_cache_tokens` tokens and prefix reuse over the last
    # `segment_tokenize_prefix_prompts` prompts. Exact. Off by default: only
    # DeepSeek-V4.1's served tokenizer was measured. TODO(deepseek-v41):
    # default once a second model's serving run shows equal prompts.
    segment_tokenize: bool = False
    segment_tokenize_cache_tokens: int = 33554432
    segment_tokenize_prefix_prompts: int = 0
    # API server: prime the first-token detokenizer with a short prompt suffix.
    # Off by default: checked against one tokenizer family only.
    # TODO(https://github.com/vllm-project/vllm/issues/71728): remove at vLLM >= 0.35.0.
    # Graph-neutral: only the API server reads it (detok_prime_suffix.py).
    detok_prime_suffix: bool = dataclasses.field(default=False, metadata=GRAPH_NEUTRAL)
    # Data-parallel front end: move a request off vLLM's engine choice when that
    # engine's pending prompt tokens exceed the least backlogged engine's by
    # more than `dp_prompt_backlog_margin` times the prompt
    # (core/dp_prompt_backlog.py). Off by default: changes vLLM's DP load
    # balancing; measured on DeepSeek-V4.1 DP8 only. TODO(deepseek-v41):
    # default once measured on a second DP model (upstream: vLLM DP load
    # balancing has no prompt-token signal).
    dp_prompt_backlog: bool = False
    dp_prompt_backlog_margin: float = 1.0
    # Data-parallel front end: send a request to the least loaded engine that
    # took its longest remembered prompt prefix, unless it is more than
    # `dp_prefix_affinity_load_margin` requests busier (core/dp_prefix_affinity.py).
    # Off by default: changes vLLM's DP load balancing; measured on
    # DeepSeek-V4.1 DP8 only. TODO(deepseek-v41): default once measured on a
    # second DP model (upstream: vLLM DP load balancing ignores prefix caches).
    dp_prefix_affinity: bool = False
    dp_prefix_affinity_chunk_tokens: int = 4096
    dp_prefix_affinity_load_margin: int = 2
    dp_prefix_affinity_table_size: int = 65536
    # How the cyclic garbage collector runs while serving (gc_policy.py):
    # "freeze" freezes the post-warmup heap and collects every
    # `gc_collect_every` DP-coordinated steps (0: never); "default" keeps
    # CPython's cadence. Off by default: measured on DeepSeek-V4.1 DP8 only.
    # TODO(deepseek-v41): default once a second model's run shows no regression.
    gc_policy: str = "default"
    gc_collect_every: int = 500
    # Look up short per-request tables by token as a one-hot sum instead of a
    # gather or bucketize (layers/core/table_lookup.py). Integer-exact. Off by
    # default: changes graphs; measured on DeepSeek-V4.1 only.
    # TODO(deepseek-v41): default once a second model's run shows no regression.
    onehot_table_lookup: bool = False
    # Keep the staged block tables on device between steps and upload only the
    # changed entries (layers/core/block_table_delta.py), copying only the
    # active columns of each row. Same tables. Off by default: measured on
    # DeepSeek-V4.1 only. TODO(deepseek-v41): default once a second
    # multi-group model's run shows no regression.
    incremental_block_table_upload: bool = False
    # Async spec decode: build the next step's substitution source and rejected
    # counts, and correct seq_lens/positions, each as one compiled program
    # (runner/tpu_runner_async_output.py). Integer-exact. Off by default:
    # changes graphs; measured with DSpark on DeepSeek-V4.1 only.
    # TODO(deepseek-v41): default once an MTP/EAGLE model's run shows no regression.
    fused_spec_next_inputs: bool = False
    # Compile with --xla_tpu_enable_deduplicated_calls=false unless
    # LIBTPU_INIT_ARGS sets it (env_override.apply_feature_libtpu_flags). Code
    # layout only. Off by default: measured on DeepSeek-V4.1 only.
    # TODO(deepseek-v41): default once a second model's run shows no regression.
    inline_deduplicated_calls: bool = False
    # Also hand the DP token counts to the forward context as a host tuple
    # ("tpu_num_tokens_across_dp_cpu"), for host-side model code. Off by
    # default: no other model reads it. TODO(deepseek-v41): default (and drop
    # the field) once a second model reads it.
    host_dp_token_counts: bool = False
    # DFlash/DSpark: skip the draft proposal (and its DP pairing) in steps where
    # no request finishes its prompt; only the context KV is updated. Off by
    # default: measured with DeepSeek-V4.1 DSpark only. TODO(deepseek-v41):
    # default once a DFlash model's run shows no regression.
    skip_prefill_draft_proposals: bool = False
    # Skip the logprobs assembly and the sampled-token copies of a step whose
    # every request discards its token (partial prefill chunks). Same outputs.
    # Off by default: measured on DeepSeek-V4.1 only. TODO(deepseek-v41):
    # default once a second model's run shows no regression.
    skip_empty_output_copies: bool = False
    # Fill a one-request prefill chunk's input ids and positions as one slice
    # copy (runner._prepare_inputs). Same inputs. Off by default: measured on
    # DeepSeek-V4.1 only. TODO(deepseek-v41): default once a second model's run
    # shows no regression.
    single_request_prefill_fast_path: bool = False
    # Size requests per forward without the RPA SMEM page-table caps, for a
    # model whose attention kernels stage no page table in SMEM but whose
    # backends do not declare `uses_rpa_smem_page_table`. Off by default: the
    # caps protect every RPA model. TODO(deepseek-v41): remove once the
    # DeepSeek-V4.1 backends declare `uses_rpa_smem_page_table = False`.
    uncapped_num_reqs: bool = False
    # When > 0: keep vLLM's cache geometry, with this block size unless the
    # user set one, instead of the TPU backend's page sizing
    # (TpuPlatform.update_block_size_for_backend). Off by default (0): other
    # models use the backend's page size. TODO(deepseek-v41): remove once the
    # model's backend reports this block size itself.
    upstream_kv_block_size: int = 0
    # Place each KV cache group's pages largest first within a block-outer
    # block (kv_cache_group_patches.patch_kv_page_order). Off by default: changes
    # other models' cache layout. TODO(deepseek-v41): upstream the ordering
    # (vLLM orders pages by registration) and remove the field.
    kv_pages_largest_first: bool = False
    # Size packed state groups by the stride-aligned block
    # (kv_cache_group_patches.patch_packed_state_group_anchor). Off by default:
    # changes the cache layout of every packed-group model.
    # TODO(deepseek-v41): remove once the pinned vLLM has
    # https://github.com/vllm-project/vllm/pull/67171.
    packed_state_group_anchor: bool = False
    # DFlash/DSpark draft load: the draft's vLLM config carries the draft's
    # model config, and its compile sizes are the draft row buckets. Off by
    # default: other drafts load under the target's model config.
    # TODO(deepseek-v41): default once a DFlash model's run shows no regression.
    draft_own_model_config: bool = False
    # DFlash/DSpark draft-forward rows follow the request buckets
    # (padded requests x block size) instead of the target's token buckets.
    # Off by default: changes draft graphs. TODO(deepseek-v41): default once a
    # DFlash model's run shows no regression.
    draft_request_row_buckets: bool = False
    # DSpark on a deepseek_v41 draft conditions on target layer inputs
    # (`eagle_aux_hidden_state_layer_ids`, else the target layer ids) instead
    # of layer outputs. Off by default: other drafts keep the outputs.
    # TODO(deepseek-v41): remove once the draft config names its aux layers.
    dspark_aux_from_layer_inputs: bool = False
    # Also keep each model-owned 64-wide RoPE table (`_tpu_rope_cache`) packed
    # two rows per 128-lane row (`_tpu_rope_pairs`,
    # runner.utils.relayout_rope_tables), for a full-lane gather. Costs one
    # more copy of the compact table in HBM. Off by default: only
    # DeepSeek-V4.1 owns such tables. TODO(deepseek-v41): remove once the
    # model builds the paired table itself.
    rope_paired_rows: bool = False
    # Keep the EP mesh in EP-rank order instead of ascending device id
    # (distributed/ep_mesh._ep_mesh_order). Off by default: the device-id order
    # is faster for the fused MoE all-gathers measured on DeepSeek-V4.
    # TODO(deepseek-v41): remove once DeepSeek-V4.1 is measured on the
    # device-id order.
    ep_mesh_rank_order: bool = False
    # "module:Class" of the quantization config `get_tpu_quantization_config`
    # builds for this model's checkpoint instead of the quant-method table
    # (layers/adapter/quantization). Off by default (""): the table, since a
    # model directory cannot register a config under a method name a built-in
    # TPU config already serves. TODO(deepseek-v41): remove once the
    # DeepSeek-V4.1 config graduates into the built-in DeepSeek-V4 config.
    quant_config_class: str = ""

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
