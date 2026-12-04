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
"""q38 L6 lever fskip (RBPAR port, ``VLLM_TPU_L6_FENCE_SKIP``): record no
input-staging fence on a carried chunk that issued no upload since the previous
fence point (default off).

Ported from the private branch's ``runner/l6_fskip.py`` (3b7cd58eaf,
_forms/hix). Same key, default and semantics, as a uniform switch (this tree
has no l6_ab).

``TPUModelRunner._record_input_staging_fence`` records a ``torch.tpu.Event``
before every chunk's forward, and the next chunk's ``_prepare_inputs`` waits on
it (``_wait_input_staging_fence``, a no-op on None) before rewriting the
reusable host staging tensors and releasing the per-call host sources
``stage_h2d_upload`` registered. The event orders every upload enqueued before
it against host writes after the next wait. If no upload was issued since the
previous fence point (recorded or skipped), a new event orders nothing the
previous one did not, so the record (``Event.record`` blocks the main thread
until the materialize thread takes the snapshot) buys nothing.

Rule (at the record site, once per chunk, ``skip(runner)``): skip iff the lever
is on, the chunk was carried by lever carry (runner/decode_carry.py), ``S.n ==
0``, VLLM_TPU_PAM_INCR is off and the runner holds no unfenced
``stage_h2d_upload`` source. ``S.n``
counts upload statements since the previous record-site visit and is reset
there whether the lever is on or off. The count is conservative: it also counts
uploads from fresh temporaries, so the rule never relies on classifying a
source; over-counting only adds fences. The unfenced-source condition is this
tree's addition: ``stage_h2d_upload`` sources are released only by the wait on
a recorded fence, so skipping while one is pending would keep it (and every
later one) alive until the next record; ``S.n`` already implies it (the stage
site is counted), the check makes it explicit.

Counted sites: every possibly non-blocking host-to-device call in
src/vllm_torchtpu (``non_blocking=`` not the literal False,
``copy_(src, flag)``, or vLLM's ``async_tensor_h2d``, which the private scan
did not cover) carries a ``_l6_fskip.S.n += 1`` that runs whenever the upload
does; tests/runner/test_l6_fskip.py scans the tree and fails on an unmarked
one. A mark sits after a reuse helper's cache-hit return, so a reused upload
is not counted; the cached spec-metadata path counts its draft-id upload only
when it is issued (not deferred). Exempt (exact counts in the test):
pooling-model inputs (runner/tpu_pooling.py ``forward`` 2, ``_to_device`` 1;
pooling models never take the async-spec carried path).

PAM_INCR (this tree's addition): runner/pam_incr.py rewrites one of two
alternating host block-table buffers on any walk issued while no input-staging
fence is pending, draft walks included, and relies on the per-chunk fence being
pending after the record. After a skipped record no fence is pending until the
next recorded one, so three incremental packs could fall in one fence-free
interval and rewrite a buffer whose upload is still in flight. With
VLLM_TPU_PAM_INCR on, the lever therefore never skips (``rec_pam``).

Host-only: the forward, every compiled program and every input value are
unchanged; the next chunk simply finds no fence to wait on. No CHECK mode: what
the fence protects (an in-flight DMA reading host memory) has no host-side
equivalent to compare.

Engagement: one ``L6 FENCE_SKIP (q38): on`` line, then ``L6 FENCE_SKIP (q38):
skip=.. rec_up=.. rec_nocarry=.. rec_pam=.. rec_staged=..`` at most every 20 s
(``rec_up``: recorded, an upload was counted; ``rec_nocarry``: recorded, the
chunk was not carried; ``rec_pam``: recorded, VLLM_TPU_PAM_INCR is on;
``rec_staged``: recorded, an unfenced staged source was pending with no counted
upload, which the marks should make impossible).
"""

from __future__ import annotations

import time
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Read at import; tests set the module globals.
ENABLED = bool(envs.VLLM_TPU_L6_FENCE_SKIP)
PAM_INCR = bool(envs.VLLM_TPU_PAM_INCR)

_KEYS = ("skip", "rec_up", "rec_nocarry", "rec_pam", "rec_staged")
_COUNTS: dict[str, int] = dict.fromkeys(_KEYS, 0)
_LOG_NS = 20_000_000_000
_log_t: list[int | None] = [None]


class S:
    """Per-process counters (one model runner per worker process)."""

    # Host-to-device uploads counted since the previous record site.
    n = 0
    # The current chunk was carried (decode_carry); set by _prepare_inputs.
    carried = False


def _reset_for_tests() -> None:
    S.n = 0
    S.carried = False
    _COUNTS.update(dict.fromkeys(_KEYS, 0))
    _log_t[0] = None


def _note(key: str) -> None:
    _COUNTS[key] += 1
    now = time.monotonic_ns()
    if _log_t[0] is None:
        _log_t[0] = now
        logger.info("L6 FENCE_SKIP (q38): on (VLLM_TPU_L6_FENCE_SKIP=1)")
        return
    if now - _log_t[0] >= _LOG_NS:
        logger.info(
            "L6 FENCE_SKIP (q38): %s",
            " ".join(f"{k}={v}" for k, v in _COUNTS.items()),
        )
        _log_t[0] = now


def skip(runner: Any) -> bool:
    """Called once per chunk at the record site: whether to skip the fence.
    Resets the counters for the next chunk either way."""
    n, carried = S.n, S.carried
    S.n = 0
    S.carried = False
    if not ENABLED:
        return False
    if not carried:
        _note("rec_nocarry")
        return False
    if n:
        _note("rec_up")
        return False
    if PAM_INCR:
        _note("rec_pam")
        return False
    if runner.__dict__.get("_unfenced_h2d_sources"):
        _note("rec_staged")
        return False
    _note("skip")
    return True
