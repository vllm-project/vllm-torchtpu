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

    # Runner (async scheduling, spec decode): launch the step's draft before
    # waiting on the previous step's sampled-token copy, for models whose
    # draft reads nothing that wait feeds (device-seeded drafts). The wait
    # still runs before a KV connector's save.
    # Off by default: the new order is timed only on Qwen4Exp's MTP draft.
    # Every async drafter in the tree (`Eagle3Proposer`, `DFlashProposer`)
    # seeds on device, so none needs the old order. TODO(DRZDONG): make it the
    # default and delete this field once a same-rig TPU run of an EAGLE3 and a
    # DFlash model shows a decode step time with it on no higher than off.
    draft_before_prev_copy_wait: bool = False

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

    # Runner: reuse the previous step's per-request sampling-parameter uploads
    # (temperature, top_k, top_p) while their values are unchanged, instead of
    # three host-to-device copies per sampled chunk.
    # Off by default: it adds a host compare per chunk and keeps the last
    # uploads alive, timed only on the models that ask for it.
    # TODO(DRZDONG): make it the default and remove this field once a
    # same-rig TPU step-time run of a model that does not ask for it shows no
    # regression.
    sampling_params_reuse: bool = False

    # Runner: memoize the padded sampling parameters and the top-k candidate
    # choice on the requests' host sampling values, so steady decode skips
    # their CPU staging (_padded_sampling_params, _sampler_topk_candidates).
    # Unlike sampling_params_reuse, which still stages the three tensors and
    # compares each upload, a hit returns the previous device tensors after
    # one bytes compare of the host values.
    # Off by default: it keeps up to 17 entries of device tensors per chunk
    # slot alive, timed only on the models that ask for it.
    # TODO(DRZDONG): merge it with sampling_params_reuse into one cache that
    # skips the staging, make that the default and remove both fields once a
    # same-rig TPU step-time run of a model that does not ask for it shows no
    # regression.
    sampling_params_memo: bool = False

    # Runner: InputBatch refreshes its device sampling buffers whole, one
    # shape per buffer, instead of one slice-write program per request count
    # (runner/sampling_copies.py); the whole copies are warmed in
    # capture_model.
    # Off by default: it warms one more program per buffer in capture_model
    # (startup time). TODO(DRZDONG): make it the default and remove this field
    # once a TPU run of a model that does not ask for it shows no startup or
    # step-time regression.
    sampling_copies_whole: bool = False

    # Runner: InputBatch stops rebuilding its device sampling metadata on
    # every batch change. The TPU samplers read the CPU sampling tensors and
    # min_tokens has its own tracker, so nothing reads it.
    # Off by default: a sampler that reads the device sampling metadata would
    # see stale values. TODO(DRZDONG): make it the default and remove this
    # field once no TPU sampler path reads that metadata (checked by a CPU
    # test over every sampler).
    skip_device_sampling_metadata: bool = False

    # Runner (async spec decode, hybrid models): compute the post-verify mamba
    # read offsets of every group in one compiled program
    # (_update_read_offsets_compiled) instead of ~10 eager ops; the values
    # written are unchanged. Off by default: timed only on Qwen4Exp.
    # TODO(DRZDONG): make the compiled update the default for every hybrid
    # model and remove this field once a same-rig TPU step-time run of a
    # second hybrid model with MTP (besides Qwen4Exp) shows no regression.
    fused_read_offset_update: bool = False

    # Runner (async spec decode): build a one-chunk step's substitution
    # source and rejected count in one compiled program
    # (runner/spec_step_glue.py), warmed for every live request count.
    # Off by default: it warms one program per live request count, timed only
    # on the models that ask for it. TODO(DRZDONG): make it the default and
    # remove this field once a same-rig TPU run of a second async spec-decode
    # model shows no startup or step-time regression.
    spec_tail_compiled: bool = False

    # Runner (async spec decode, fast token substitution): a 1:1 steady-decode
    # substitution is one compiled slice of the parked source
    # (runner/spec_step_glue.py) instead of an eager view; with
    # subst_extract_fused the verified drafts are gathered in the same
    # program.
    # Off by default: each adds compiled programs, timed only on the models
    # that ask for them. TODO(DRZDONG): make both the default and remove these
    # fields once a same-rig TPU run of a second async spec-decode model with
    # fast token substitution shows no regression.
    subst_fresh_ids: bool = False
    subst_extract_fused: bool = False

    # Runner (hybrid models): stage the chunk's mamba seed copies, read-offset
    # resets and input-staging fence right before the forward
    # (runner/spec_step_glue.py), after the substitution and draft gather.
    # Off by default: it moves the input-staging fence, timed only on the
    # models that ask for it. TODO(DRZDONG): make it the default and remove
    # this field once a same-rig TPU step-time run of a second hybrid model
    # with async spec decode shows no regression.
    seed_copies_late: bool = False

    # Runner (async spec decode): enqueue the verified-draft gather after the
    # target forward is launched; only the rejection sampler reads it.
    # Off by default: timed only on the models that ask for it.
    # TODO(DRZDONG): make it the default and remove this field once a
    # same-rig TPU step-time run of a second async spec-decode model shows no
    # regression.
    extract_after_forward: bool = False

    # Runner: per-request sampled-token lists built in plain Python
    # (valid_token_lists) instead of four torch CPU ops.
    # Off by default: faster only for the few rows of a decode step; not
    # timed on large batches. TODO(DRZDONG): make it the default and remove
    # this field once a host-time run at the largest served batch shows no
    # regression.
    host_token_lists: bool = False

    # Runner: copy sampled tokens into a ring of preallocated pinned host
    # buffers instead of a fresh pageable tensor each step.
    # Off by default: TpuPlatform reports no pinned memory, so this relies on
    # the torch_tpu host allocator (test_pinned_token_copy_from_tpu_chunks
    # covers it on TPU CI), and no same-rig step-time comparison exists yet.
    # TODO(DRZDONG): make it the default and remove this field once a same-rig
    # TPU run shows no regression.
    pinned_token_copy: bool = False

    # Runner: reuse a single-chunk steady-decode step's batch-shape host
    # products and uploads while its key repeats
    # (runner/steady_decode_metadata.py); every tensor is bitwise identical
    # to the full rebuild.
    # Off by default: it keeps a per-key host cache whose hit test must cover
    # every input of the rebuild. TODO(DRZDONG): make it the default and
    # remove this field once a same-rig TPU run of a model that does not ask
    # for it shows no regression and matching outputs.
    steady_decode_metadata: bool = False

    # Runner: zero the seq_lens of padded request slots each step, so a
    # batch-wide maximum does not read an earlier, longer step's lengths.
    # Off by default: one more host write per step. TODO(DRZDONG): make it
    # the default and remove this field once a TPU run of a model that does
    # not ask for it shows no step-time regression.
    zero_padded_seq_lens: bool = False

    # Runner: reuse a metadata walk's previous packed block-table upload while
    # its bytes repeat (_stage_block_tables).
    # Off by default: it keeps one more device copy of the packed tables per
    # walk (HBM). TODO(DRZDONG): make it the default and remove this field
    # once a TPU run of a model that does not ask for it shows no HBM or
    # step-time regression.
    block_table_upload_reuse: bool = False

    # Runner stage timing (runner/stage_timing.py): record only while a KV
    # connector can report the samples; time stages on the host only, with
    # no TpuEvent pair per stage.
    # Off by default: they drop timings (without a KV connector) and device
    # time from the stage records. TODO(DRZDONG): make both the default and
    # remove these fields once no stage-timing reader needs either.
    stage_timing_needs_sink: bool = False
    stage_timing_host_only: bool = False

    # Runner (spec decode): also warm compute_selected_logits at every verify
    # logits length (token buckets up to max_num_reqs * (1 + K)).
    # Off by default: it warms more programs (startup time and HBM).
    # TODO(DRZDONG): make it the default and remove this field once a TPU run
    # of a second spec-decode model shows that the serve-time compiles it
    # removes are worth that startup time and HBM.
    warm_spec_logits_lengths: bool = False

    # Static-shape glue regions built with compilation/direct_dispatch.py's
    # tpu_compile (the runner's, and a model's) call their graphs directly
    # once their inputs repeat. Each region reads this field at its first
    # call, so a region built at import follows the configured value;
    # TPUModelRunner.profile_run drops the direct calls after its dynamo
    # reset.
    # Off by default: a direct call skips Dynamo's guards, so it relies on
    # each region's inputs keeping their shapes and types.
    # TODO(DRZDONG): make it the default and remove this field once a TPU run
    # of a model that does not ask for it shows matching outputs and no
    # recompilation.
    direct_dispatch: bool = False

    # Runner (async spec decode): leave the step's input ids on the host in
    # _prepare_inputs and upload them in _apply_async_token_substitution only
    # on the paths that read them. A steady step whose substitution runs in
    # the model adapter's input program (ModelHooks.accepts_substitution) is
    # then only sized, by a cached device tensor, with no upload.
    # Off by default: it moves the H2D upload of every step's input ids,
    # timed only on Qwen4Exp. TODO(DRZDONG): make it the default and remove
    # this field once a same-rig TPU run of a model without an accepting
    # adapter shows no step-time regression and matching outputs.
    upload_input_ids_when_read: bool = False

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
