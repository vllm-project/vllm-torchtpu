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
"""Asynchronous scheduling of a prefill-only (P) engine.

Under ``--async-scheduling`` the engine core schedules and dispatches step
N+1 while step N runs on the device. A disaggregated prefill server gets
nothing from the flag alone: a DSpark PD producer refuses async scheduling,
its worker waits for every forward in ``sample_tokens``, its finish-time
send registration waits for the device again, and during N's flight the
scheduler rarely has a request it can run. ``additional_config
["prefill_async"]`` (default off) turns on the pieces that let N+1 overlap
N:

- the runner admits a DSpark PD producer under async scheduling;
- the producer enqueues the drafter's context-KV writes without waiting
  for them; the sampled-token copy's ready event is moved behind them, so
  the first token (which the consumer's pull is gated on) still reaches
  the host only after every KV write of the step executed;
- a TP Stage-3 producer (MiniMax) registers a request's send in the step
  that completes its prompt (``register_ahead``), and packed staging packs
  those blocks after that step's forward and drafter are enqueued, under
  the same token-copy fence, instead of at a later step behind a host wait;
- the async prefill scheduler, when it schedules while a step is in
  flight (lookahead), ranks waiting requests that can compute now ahead
  of those that would first start a host KV load (``lookahead``), and the
  regular schedule leaves ``reserve_tokens`` worth of free KV blocks to
  the lookahead one, so a lookahead admission does not fail on blocks
  that only N's output frees.

Values:

- ``true``: everything on, ``reserve_tokens`` = ``max_num_batched_tokens``.
- ``{"register_ahead": bool, "lookahead": bool, "reserve_tokens": N}``:
  the same with parts off (all keys optional; reserve 0 = no reserve).

The math, the transferred KV (draft KV included) and the send/finish
ordering are unchanged; only when the host waits moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Same string as vllm_torchtpu.runner.utils.PREFILL_ASYNC_KEY (compile-hash ignored).
KEY = "prefill_async"
_KEYS = frozenset({"register_ahead", "lookahead", "reserve_tokens"})


@dataclass(frozen=True)
class PrefillAsyncConfig:
    register_ahead: bool = True
    lookahead: bool = True
    # None: max_num_batched_tokens of the server.
    reserve_tokens: int | None = None


def parse(value: Any) -> PrefillAsyncConfig | None:
    """The parsed key, None when off."""
    if value is None or value is False:
        return None
    if value is True:
        return PrefillAsyncConfig()
    if isinstance(value, dict):
        unknown = set(value) - _KEYS
        if unknown:
            raise ValueError(f"additional_config.{KEY}: unknown keys {sorted(unknown)}")
        for key in ("register_ahead", "lookahead"):
            if key in value and not isinstance(value[key], bool):
                raise ValueError(
                    f"additional_config.{KEY}.{key} must be true/false, "
                    f"got {value[key]!r}"
                )
        reserve = value.get("reserve_tokens")
        if reserve is not None and (
            isinstance(reserve, bool) or not isinstance(reserve, int) or reserve < 0
        ):
            raise ValueError(
                f"additional_config.{KEY}.reserve_tokens must be an integer >= 0, "
                f"got {reserve!r}"
            )
        return PrefillAsyncConfig(
            register_ahead=value.get("register_ahead", True),
            lookahead=value.get("lookahead", True),
            reserve_tokens=reserve,
        )
    raise ValueError(
        f"additional_config.{KEY} must be true/false or "
        f'{{"register_ahead": .., "lookahead": .., "reserve_tokens": N}}, '
        f"got {value!r}"
    )


def config(vllm_config: Any) -> PrefillAsyncConfig | None:
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        return None
    return parse(additional.get(KEY))


def enabled(vllm_config: Any) -> bool:
    return config(vllm_config) is not None


def register_ahead(vllm_config: Any) -> bool:
    """Whether a TP Stage-3 producer publishes its sends ahead of the finish."""
    cfg = config(vllm_config)
    return cfg is not None and cfg.register_ahead


def reserve_tokens(vllm_config: Any) -> int:
    cfg = config(vllm_config)
    if cfg is None:
        return 0
    if cfg.reserve_tokens is not None:
        return cfg.reserve_tokens
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    return int(getattr(scheduler_config, "max_num_batched_tokens", 0) or 0)


def check_async_scheduling(vllm_config: Any) -> None:
    """The key only acts under --async-scheduling; refuse a silent no-op."""
    if not enabled(vllm_config):
        return
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if not bool(getattr(scheduler_config, "async_scheduling", False)):
        raise ValueError(
            f"additional_config.{KEY} requires --async-scheduling (and the async "
            "vllm_torchtpu.core.prefill_spacing_scheduler.PrefillSpacingScheduler)."
        )


def check_dspark_producer_scheduling(vllm_config: Any) -> None:
    """A DSpark PD producer runs under async scheduling only with the key."""
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if bool(getattr(scheduler_config, "async_scheduling", False)) and not enabled(
        vllm_config
    ):
        raise ValueError(
            "DSpark PD producer currently requires sync scheduling "
            f"(additional_config {KEY} admits async)."
        )
