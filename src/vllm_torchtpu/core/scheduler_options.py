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
"""Options of the TPU schedulers, from ``additional_config["tpu_scheduler"]``.

    --additional-config '{"tpu_scheduler": {"kv_prefetch": true}}'

Every option defaults to main's behaviour without it. The options change
which requests a scheduler admits and runs, in which order, how many tokens
a prefill chunk takes and how many KV blocks the scheduler keeps pinned, and
never change a compiled program, so the section stays out of the
compile-cache key (``HASH_IGNORED_ADDITIONAL_CONFIG_KEYS``). Parse once at
init with :func:`get`.
"""

from dataclasses import dataclass
from typing import Any

from vllm_torchtpu import config_section

SECTION = "tpu_scheduler"


@dataclass(frozen=True)
class SchedulerOptions:
    promote_warmest: bool = True
    """Promote the warmest request of each waiting queue to its head once per
    step (``PrefixAwareScheduler``). False admits in FCFS order. The TP8
    decode legs of the validation entries run false; p01's runs the
    default."""

    kv_prefetch: bool = False
    """Start remote KV loads for the head of ``waiting`` while the running set
    is full (``PrefixAwareScheduler`` on a KV consumer with a connector;
    refused elsewhere), holding at most 8 requests and keeping 512 blocks for
    the running set. Every decode leg of the validation entries sets it."""

    decode_inflight_throttle: bool = False
    """Throttle remote loads (``PrefixAwareScheduler`` on a KV consumer with
    decode context parallelism > 1; refused elsewhere): refuse a new load
    while 16 are in flight, and otherwise reserve the largest of vLLM's own
    async-load reservation, 128 blocks and 8 blocks x (running + in flight).
    The validation entries' DCP 4 decode legs set it."""

    prefix_aware_levers: bool = False
    """Run ``PrefixAwareScheduler``'s decode-leg levers on an engine that is
    not a KV consumer (no KV transfer, a KV producer, or ``kv_both``):
    decoding requests ahead of partial prefills, warmest-first promotion of
    both waiting queues (once per step), the cross-step prefix-hit memo,
    packed prompt ids, the trimmed token-id resend and the per-minute
    admission telemetry. A KV consumer runs the levers anyway, so there it
    adds nothing. The cost is host-side: the memo's prefix-cache change log,
    at most 65536 entries. Only ``PrefixAwareScheduler`` (``--scheduler-cls``)
    reads it; another scheduler class, the pipeline chunk scheduler (PP > 1)
    included, ignores it, as it ignores ``kv_prefetch`` and
    ``decode_inflight_throttle``. A
    permanent opt-in, off by default: measured on an aggregated
    Qwen3.5-397B-A17B engine only; an aggregated engine's serving config
    turns it on."""

    hybrid_state_retention: bool = False
    """Keep the GDN state snapshots a later turn of a conversation hits on
    (``core/hybrid_retention.py``) in ``PrefixAwareScheduler``. An engine that
    cannot keep them refuses it at start: a KV consumer, no Mamba or no
    full-attention KV cache group, prefix caching off, or a pool under 20
    blocks. Its prefill checkpoint stops need
    ``--mamba-cache-mode align``, under which vLLM splits prefill chunks at
    Mamba blocks. It pins up to 360 Mamba blocks of HBM, at most 5% of the
    pool, which an allocation that runs short evicts. A permanent opt-in,
    off by default: measured on an aggregated Qwen3.5-397B-A17B engine only;
    an aggregated engine's serving config turns it on. The pipeline chunk
    scheduler (PP > 1) reads ``tpu_pp_scheduler.hybrid_state_retention``
    instead."""

    prefill_chunk_cap: bool = False
    """Cap prefill chunks against the step's decoders
    (``PrefixAwareScheduler``; needs ``prefix_aware_levers``). With at least
    three quarters of ``max_num_seqs`` (counted up to 16) requests decoding,
    a cold prefill (more prompt tokens left than the token budget) takes at
    most a quarter of the budget (at least 512) minus the decode tokens, but
    at least a block, and a step's later prefills fill it only up to half the
    budget (at least 1024). A running cold prefill is capped with fewer
    decoders too while any
    request waits (one whose KV load is in flight included). A request
    resumed from preemption counts as a prefill until it has replayed its
    output. A budget of 8192 and 16 or more sequences give 2048 / 4096
    tokens from 12 decoders. Bounds the decoders' step time, at the cost of
    more steps per long prompt. The pipeline chunk scheduler (PP > 1) does
    not read it, nor the two options below."""

    srpf_running: bool = False
    """Schedule running prefills fewest remaining prefill tokens first (a
    resumed request's replayed output included), behind the decoding requests
    (``PrefixAwareScheduler``; needs ``prefix_aware_levers``). A resumed
    request past its prompt stays among the decoders, as the levers'
    decoders-first order puts it."""

    admission_tiers: bool = False
    """Rank waiting requests in four tiers (``PrefixAwareScheduler``; needs
    ``prefix_aware_levers``): when the head does not fit the free blocks,
    warm requests that do; then preempted requests; then warm ones; then
    cold ones; fewest uncached tokens first within a tier. A request's
    blocks are counted as vLLM's ``allocate_slots`` counts them, against the
    free blocks plus the retention's pinned ones; a KV consumer ranks without
    the fit tier. Needs ``promote_warmest`` (the default). Costs a block count
    for the head, and one for each warm request of the window while the head
    does not fit."""

    def __post_init__(self) -> None:
        shaping = {
            "prefill_chunk_cap": self.prefill_chunk_cap,
            "srpf_running": self.srpf_running,
            "admission_tiers": self.admission_tiers,
        }
        needs_levers = [name for name, on in shaping.items() if on]
        if needs_levers and not self.prefix_aware_levers:
            raise ValueError(
                f"additional_config.{SECTION}.{needs_levers[0]} shapes the "
                "prefills of the prefix-aware levers; also set "
                f"{SECTION}.prefix_aware_levers to true"
            )
        if self.admission_tiers and not self.promote_warmest:
            raise ValueError(
                f"additional_config.{SECTION}.admission_tiers ranks the "
                f"warmest-first promotion, which {SECTION}.promote_warmest=false "
                "turns off"
            )


def parse(raw: Any) -> SchedulerOptions:
    """The ``tpu_scheduler`` section as options; None gives the defaults.

    Strict: an unknown key, or a value whose type is not exactly the field's
    (``0`` for a bool, say), raises ``ValueError`` (``config_section.parse``).
    """
    return config_section.parse(SchedulerOptions, SECTION, raw)


def get(vllm_config: Any) -> SchedulerOptions:
    """The engine's scheduler options (``config_section.get``)."""
    return config_section.get(SchedulerOptions, SECTION, vllm_config)
