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
"""

import dataclasses
import importlib
import sys
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


@dataclasses.dataclass(frozen=True)
class SharedFeatures:
    """Every shared feature a model directory can turn on, with its default.

    Each field is documented where shared code reads it. A value must have the
    field's type (an ``int`` is accepted for a ``float``; a ``bool`` only for a
    ``bool``).
    """

    # API server: count a streamed response's reasoning tokens without re-
    # parsing its tool calls (core/reasoning_count_patch.py).
    reasoning_count_skip_tools: bool = False

    # API server: segment-cached prompt tokenization (segment_tokenize.py).
    segment_tokenize: bool = False

    # Worker: keep env reads after warmup (envs_freeze.freeze_reads, called
    # last in TPUWorker.compile_or_warm_up_model).
    envs_freeze: bool = False

    # Worker: reuse the KV byte budget an earlier start with the same compile
    # hash recorded, when it fits and is within this fraction of the measured
    # budget (worker/kv_budget_pin.py); 0 is off.
    kv_budget_pin_tolerance: float = 0.0

    # Engine core: hybrid KV coordinator speedups for many Mamba "align"
    # groups, exact (core/kv_coord_replay.py): count a Mamba hit's evictable
    # blocks from its tail; replay one align group per same-spec set.
    kv_coord_tail_scan: bool = False
    kv_coord_group_replay: bool = False

    # Engine core: PrefixAwareScheduler skips the warmth scoring when no seat
    # is free and the whole queue fits the window (same admission order).
    paw_skip_full: bool = False

    # Engine core: with blocks split over ranks inside the model (main-KV
    # DCP), prefix-cache hits at the hash unit instead of the scheduler block
    # (vllm_torchtpu._patch_vllm_qsa_dcp_fine_prefix_hits); with seq_tail, also
    # register partial entries inside a freed request's last block.
    qsa_dcp_fine_prefix: bool = False
    qsa_dcp_fine_prefix_seq_tail: bool = False

    # Every TorchTPU-compiled graph calls its split GraphModule and compiled
    # pieces' forward directly when no nn.Module hook could run
    # (compilation/split_direct_call.py).
    split_direct_call: bool = False

    # Every process that configures (API server, engine core, workers):
    # sys.setswitchinterval in microseconds; 0 keeps Python's default (5000).
    # A shorter interval lets a thread waiting for the GIL (the step thread
    # behind a host-side helper) take it sooner. Host scheduling only;
    # `configure` applies it.
    gil_switch_interval_us: int = 0

    # Runner (async scheduling, spec decode, no KV connector): launch the
    # step's draft before waiting on the previous step's sampled-token copy,
    # for models whose draft reads nothing that wait feeds (device-seeded
    # drafts).
    draft_before_prev_copy_wait: bool = False

    # Runner (spec decode, hybrid models with a checkpoint window): select
    # every group's speculative seed-copy sources and fan them out over the
    # pool split in one compiled program per buffer set (one upload) instead
    # of an eager gather chain per group.
    spec_seed_rows_compiled: bool = False

    # Runner: reuse the previous step's per-request sampling-parameter uploads
    # (temperature, top_k, top_p) while their values are unchanged, instead of
    # three host-to-device copies per sampled chunk.
    sampling_params_reuse: bool = False

    # Runner: memoize the padded sampling parameters and the top-k candidate
    # choice on the requests' host sampling values, so steady decode skips
    # their CPU staging (_padded_sampling_params, _sampler_topk_candidates).
    sampling_params_memo: bool = False

    # Runner: InputBatch refreshes its device sampling buffers whole, one
    # shape per buffer, instead of one slice-write program per request count
    # (runner/sampling_copies.py); the whole copies are warmed in
    # capture_model.
    sampling_copies_whole: bool = False

    # Runner: InputBatch stops rebuilding its device sampling metadata on
    # every batch change. The TPU samplers read the CPU sampling tensors and
    # min_tokens has its own tracker, so nothing reads it.
    skip_device_sampling_metadata: bool = False

    # Runner (async spec decode, hybrid models): compute the post-verify mamba
    # read offsets of every group in one compiled program
    # (_update_read_offsets_compiled) instead of ~10 eager ops; the values
    # written are unchanged.
    fused_read_offset_update: bool = False

    # Runner (async spec decode): build a one-chunk step's substitution
    # source and rejected count in one compiled program (_spec_tail), warmed
    # for every live request count.
    spec_tail_compiled: bool = False

    # Runner (async spec decode, fast token substitution): a 1:1 steady-decode
    # substitution is one compiled slice of the parked source
    # (_substitute_fresh_ids) instead of an eager view; with
    # subst_extract_fused the verified drafts are gathered in the same
    # program.
    subst_fresh_ids: bool = False
    subst_extract_fused: bool = False

    # Runner (hybrid models): stage the chunk's mamba seed copies, read-offset
    # resets and input-staging fence right before the forward
    # (_stage_seed_copies_late), after the substitution and draft gather.
    seed_copies_late: bool = False

    # Runner (async spec decode): enqueue the verified-draft gather after the
    # target forward is launched; only the rejection sampler reads it.
    extract_after_forward: bool = False

    # Runner: per-request sampled-token lists built in plain Python
    # (valid_token_lists) instead of four torch CPU ops.
    host_token_lists: bool = False

    # Runner: copy sampled tokens into a ring of preallocated pinned host
    # buffers instead of a fresh pageable tensor each step.
    pinned_token_copy: bool = False

    # Runner: reuse a single-chunk steady-decode step's batch-shape host
    # products and uploads while its key repeats
    # (runner/steady_decode_metadata.py); every tensor is bitwise identical
    # to the full rebuild.
    steady_decode_metadata: bool = False

    # Runner: zero the seq_lens of padded request slots each step, so a
    # batch-wide maximum does not read an earlier, longer step's lengths.
    zero_padded_seq_lens: bool = False

    # Runner: reuse a metadata walk's previous packed block-table upload while
    # its bytes repeat (_stage_block_tables).
    block_table_upload_reuse: bool = False

    # Runner stage timing (runner/stage_timing.py): record only while a KV
    # connector can report the samples; time stages on the host only, with
    # no TpuEvent pair per stage.
    stage_timing_needs_sink: bool = False
    stage_timing_host_only: bool = False

    # Runner precompile passes run at serving's torch thread count (Dynamo
    # guards on it); passes run before compile_or_warm_up_model drops the
    # threads otherwise compile again on the first served step.
    warm_serving_threads: bool = False

    # Runner (spec decode): also warm compute_selected_logits at every verify
    # logits length (token buckets up to max_num_reqs * (1 + K)).
    warm_spec_logits_lengths: bool = False

    # Static-shape glue regions compiled with compilation/direct_dispatch.py
    # (the runner's, and a model's compiled after configure) call their
    # graphs directly once their inputs repeat; a model that turns it on
    # resets them from its dynamo-reset hook.
    direct_dispatch: bool = False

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
    in a process wins; later calls are no-ops) and apply the process-wide
    ones."""
    global _configured, _current
    if _configured or vllm_config is None:
        return
    from vllm_torchtpu.models import MODEL_DIRECTORIES

    names = {field.name for field in dataclasses.fields(SharedFeatures)}
    values: dict[str, Any] = {}
    for name in MODEL_DIRECTORIES:
        package = importlib.import_module(f"vllm_torchtpu.models.{name}")
        provider = package.__dict__.get("shared_features")
        if not callable(provider):
            continue
        asked = dict(provider(vllm_config))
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


def reset() -> None:
    """Forget the collected features (tests)."""
    global _configured, _current
    _current = SharedFeatures()
    _configured = False
