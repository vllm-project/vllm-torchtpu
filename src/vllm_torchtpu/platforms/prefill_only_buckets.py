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
"""The token-bucket set of a prefill-only (kv_producer) server.

A disaggregated prefill server runs prefill chunks only: every request
finishes after its first token, so it never decodes or verifies. Its steps
still take any size from 1 token up to max_num_batched_tokens (a tail chunk,
or a prompt that is almost all prefix hits), so no bucket up to the budget
is unreachable. What it does not need is the small decode-sized buckets: a
small prefill step costs little when padded up to a larger bucket, while
every bucket costs a backbone executable, the drafter's KV-update program
at the same size, and a row of the logits programs (num_tokens x num_reqs),
in host memory and startup time.

``additional_config["prefill_only_buckets"]`` (default off), on a server
with ``kv_role`` "kv_producer" only:

- ``true``: drop every bucket below 128 tokens; the smallest bucket at or
  above 128 stays, so a smaller step pads up to it.
- an integer N: the same with N in place of 128.
- ``{"min_tokens": N, "drop": [sizes]}``: also drop the listed sizes.

The largest bucket (the token budget) is always kept, so every step still
fits. Every per-bucket program on the server (backbone, drafter KV update,
logits / top-token programs, structured decoding) follows the runner's
buckets, so a dropped bucket is a padding change, never a missing program.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

KEY = "prefill_only_buckets"
DEFAULT_MIN_TOKENS = 128


def is_kv_producer_only(vllm_config: Any) -> bool:
    """Whether the server only produces KV (kv_role "kv_producer")."""
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    return transfer is not None and getattr(transfer, "kv_role", None) == "kv_producer"


def parse(value: Any) -> tuple[int, frozenset[int]] | None:
    """(min tokens, extra sizes to drop) from the config value, None if off."""
    if value is None or value is False:
        return None
    if value is True:
        return DEFAULT_MIN_TOKENS, frozenset()
    if isinstance(value, int):
        if value <= 0:
            return None
        return value, frozenset()
    if isinstance(value, dict):
        unknown = set(value) - {"min_tokens", "drop"}
        if unknown:
            raise ValueError(f"additional_config.{KEY}: unknown keys {sorted(unknown)}")
        min_tokens = int(value.get("min_tokens", DEFAULT_MIN_TOKENS))
        drop = frozenset(int(v) for v in value.get("drop", ()))
        if min_tokens < 1:
            raise ValueError(f"additional_config.{KEY}.min_tokens must be >= 1")
        return min_tokens, drop
    raise ValueError(
        f"additional_config.{KEY} must be true/false, an integer or "
        f'{{"min_tokens": N, "drop": [...]}}, got {value!r}'
    )


def config(vllm_config: Any) -> tuple[int, frozenset[int]] | None:
    """The parsed key when it applies to this server (a kv_producer)."""
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        return None
    parsed = parse(additional.get(KEY))
    if parsed is None or not is_kv_producer_only(vllm_config):
        return None
    return parsed


def enabled(vllm_config: Any) -> bool:
    return config(vllm_config) is not None


def select(
    paddings: Sequence[int], min_tokens: int, drop: frozenset[int] = frozenset()
) -> tuple[list[int], list[int]]:
    """(kept, dropped) buckets: drop those below the smallest bucket at or
    above `min_tokens`, and `drop`; the largest bucket always stays."""
    sizes = sorted(int(p) for p in paddings)
    if not sizes:
        return [], []
    largest = sizes[-1]
    floor = next((s for s in sizes if s >= min_tokens), largest)
    kept = [s for s in sizes if s == largest or (s >= floor and s not in drop)]
    dropped = [s for s in sizes if s not in kept]
    return kept, dropped
