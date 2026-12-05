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
"""Default-off shared features that a model directory turns on for its configs.

A package in `models.MODEL_DIRECTORIES` may define, next to ``register()``,
``shared_features(vllm_config) -> dict``: the shared features it wants for
this config, by `SharedFeatures` field name (``{}`` for a config that is not
its model). Like ``register()`` it must stay import-free. `configure` collects
them once per process, from the process's own ``VllmConfig``, before the
lifecycle patches of that process run (platform activation, engine core
start, worker init), and checks them against `SharedFeatures`: an unknown name
or a value of the wrong type raises. Shared code then reads `current()`. With
no directory asking, every feature keeps its default (off).

``shared_features`` reads only ``vllm_config`` (no environment variable, file or
other process state), and only the fields that every process sees the same (for
example ``model_config.architectures``), not the ones
``TpuPlatform.check_and_update_config`` or a data-parallel rank changes later.
The fields that differ from their defaults (`non_default`) are part of the TPU
compile cache key (``compute_tpu_compilation_hash``), so a feature that changes
a graph never reuses a program compiled without it.
"""

import dataclasses
import importlib
import sys
from collections.abc import Mapping
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


@dataclasses.dataclass(frozen=True)
class SharedFeatures:
    """Every shared feature a model directory can turn on, with its default.

    Each field is documented where shared code reads it. Its comment here
    also says why it is off by default and, in a ``TODO(<owner>)``, what makes
    it the default (and the upstream issue when it changes vLLM's behaviour);
    the field is then removed. A value must have the field's type (an ``int``
    is accepted for a ``float``; a ``bool`` only for a ``bool``).
    """

    # Runner (async scheduling, spec decode, no KV connector): launch the
    # step's draft before waiting on the previous step's sampled-token copy,
    # for models whose draft reads nothing that wait feeds (device-seeded
    # drafts).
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
    # source and rejected count in one compiled program (_spec_tail), warmed
    # for every live request count. A drafter that returns its K draft
    # columns unstacked (DraftColumns) has them stacked inside that program
    # (_spec_tail_columns) when nothing else reads the drafts first.
    # Off by default: it warms one program per live request count, timed only
    # on the models that ask for it. TODO(DRZDONG): make it the default and
    # remove this field once a same-rig TPU run of a second async spec-decode
    # model shows no startup or step-time regression.
    spec_tail_compiled: bool = False

    # Runner (async spec decode, fast token substitution): a 1:1 steady-decode
    # substitution is one compiled slice of the parked source
    # (_substitute_fresh_ids) instead of an eager view; with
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
    # (_stage_seed_copies_late), after the substitution and draft gather.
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
    # the torch_tpu host allocator; no TPU CI test runs it yet.
    # TODO(DRZDONG): make it the default and remove this field once a TPU CI
    # test runs from_device_chunks with it on and a same-rig TPU run shows no
    # regression.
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

    # API server: count a streamed response's reasoning tokens without re-
    # parsing its tool calls (core/reasoning_count_patch.py).
    # Off by default: it replaces a vLLM method, and only the Qwen3.8 reasoning and
    # tool parsers are checked against the re-parse. TODO(https://github.com/vllm-
    # project/vllm/issues/71723): remove once the pinned vLLM counts reasoning
    # tokens without re-parsing tool calls.
    reasoning_count_skip_tools: bool = False

    # API server: segment-cached prompt tokenization (segment_tokenize.py).
    # Off by default: it replaces vLLM's renderer tokenization, and the token-
    # identity check covers the Qwen3.8 chat template only.
    # TODO(https://github.com/vllm-project/vllm/issues/71724): remove once the
    # pinned vLLM caches prompt segments itself.
    segment_tokenize: bool = False

    # Worker: keep env reads after warmup (envs_freeze.freeze_reads, called
    # last in TPUWorker.compile_or_warm_up_model).
    # Off by default: a frozen read returns the warmup-time value, so a later env
    # change in the worker process is not seen; timed only on Qwen4Exp.
    # TODO(DRZDONG): make it the default and remove this field once no shared
    # code changes an env var after warmup and a TPU run of a second model shows
    # no regression.
    envs_freeze: bool = False

    # Every process that configures (API server, engine core, workers):
    # sys.setswitchinterval in microseconds; 0 keeps Python's default (5000).
    # A shorter interval lets a thread waiting for the GIL (the step thread
    # behind a host-side helper) take it sooner. Host scheduling only;
    # `configure` applies it. Off by default: the best interval depends on
    # the process's thread mix, and only the Qwen3.8 served profiles (200 us)
    # have measured it. TODO(DRZDONG): remove the field and keep Python's
    # default if the Qwen3.8 same-rig A/B shows no p90 E2EL / TPS gain;
    # otherwise make 200 us the default once a second model measures it
    # neutral or better.
    gil_switch_interval_us: int = 0

    # Worker: reuse the KV byte budget an earlier start with the same compile
    # hash recorded, when it fits and is within this fraction of the measured
    # budget (worker/kv_budget_pin.py); 0 is off.
    # Off by default: a pinned budget can leave measured free HBM unused when the
    # new measurement is larger; timed only on Qwen4Exp restarts.
    # TODO(DRZDONG): make it the default and remove this field once the pin
    # record keys on aot_compile_hash_factors and a TPU run of a second model
    # shows reused compile caches and no KV-capacity regression.
    kv_budget_pin_tolerance: float = 0.0

    # Engine core: with blocks split over ranks inside the model (main-KV
    # DCP), prefix-cache hits at the hash unit instead of the D*B scheduler
    # block, with copy-on-write of a partially hit block
    # (vllm_torchtpu._patch_vllm_qsa_dcp_fine_prefix_hits). Any KV connector
    # turns it off.
    # Off by default: only Qwen4Exp splits KV blocks over ranks inside the model,
    # and the finer hits change which blocks the scheduler shares.
    # TODO(DRZDONG): make it the default and remove this field once a second
    # model with model-internal DCP shows matching outputs and higher prefix
    # hits.
    qsa_dcp_fine_prefix: bool = False

    # With qsa_dcp_fine_prefix: at request free, also register partial entries
    # at the hash boundaries inside the request's last block, not only at the
    # prompt's last boundary.
    # Off by default: only Qwen4Exp splits KV blocks over ranks inside the model,
    # and the finer hits change which blocks the scheduler shares.
    # TODO(DRZDONG): make it the default and remove this field once a second
    # model with model-internal DCP shows matching outputs and higher prefix
    # hits.
    qsa_dcp_fine_prefix_seq_tail: bool = False

    # Engine core: count a Mamba prefix hit's evictable blocks from its tail
    # instead of scanning every entry (core/kv_coord_replay.py). Exact; host-
    # only.
    # Off by default: timed only on Qwen4Exp's many Mamba align groups; the
    # coordinator path it replaces is vLLM's.
    # TODO(DRZDONG): make it the default and remove this field once a TPU run of
    # a second hybrid model shows identical block allocations and no regression.
    kv_coord_tail_scan: bool = False

    # Engine core: in the hybrid KV cache coordinator, run one Mamba align
    # group of each same-spec set and skip the others for a request when that
    # call changed nothing and their per-request state is verified identical.
    # Exact; host-only.
    # Off by default: timed only on Qwen4Exp's many Mamba align groups; the
    # coordinator path it replaces is vLLM's.
    # TODO(DRZDONG): make it the default and remove this field once a TPU run of
    # a second hybrid model shows identical block allocations and no regression.
    kv_coord_group_replay: bool = False

    # Engine core: PrefixAwareScheduler skips the warmth scoring (one prefix-
    # cache lookup per waiting request, every step) when no seat is free and
    # the whole queue fits the window; admission order is unchanged.
    # Off by default: timed only with Qwen4Exp's served PrefixAwareScheduler
    # queue.
    # TODO(DRZDONG): make it the default and remove this field once a second
    # model served with PrefixAwareScheduler shows the same admission order and
    # no regression.
    paw_skip_full: bool = False

    # Every TorchTPU-compiled graph calls its split GraphModule and compiled
    # pieces' forward directly when no nn.Module hook could run
    # (compilation/split_direct_call.py). Host-side call path only.
    # Off by default: the direct call skips nn.Module.__call__, so it relies on
    # no hook being registered on the split pieces; timed only on Qwen4Exp.
    # TODO(DRZDONG): make it the default and remove this field once the pinned
    # torch_tpu calls its split pieces without nn.Module.__call__ when no hook
    # can run.
    split_direct_call: bool = False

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
        if self.gil_switch_interval_us < 0:
            raise ValueError("shared feature 'gil_switch_interval_us' must be >= 0")


_current = SharedFeatures()
_configured = False


def configure(vllm_config: Any) -> None:
    """Collect the model directories' features for `vllm_config` (first call
    with a model in a process wins; later calls are no-ops) and apply the
    process-wide ones.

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
    if _current.gil_switch_interval_us:
        sys.setswitchinterval(_current.gil_switch_interval_us / 1e6)
    if values:
        logger.info("Model shared features: %s", values)


def current() -> SharedFeatures:
    """This process's shared features (all defaults until `configure`)."""
    return _current


def non_default() -> dict[str, Any]:
    """This process's features that differ from their defaults, by name
    (``{}`` when no directory turned one on). The TPU compile cache key
    includes them."""
    default = dataclasses.asdict(SharedFeatures())
    return {
        name: value
        for name, value in dataclasses.asdict(_current).items()
        if value != default[name]
    }


def reset() -> None:
    """Forget the collected features (tests)."""
    global _configured, _current
    _current = SharedFeatures()
    _configured = False
