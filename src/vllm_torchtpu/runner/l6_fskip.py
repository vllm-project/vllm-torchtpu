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
"""Skip recording the input-staging fence of a carried chunk that issued no
non-blocking H2D upload since the previous fence site (VLLM_TPU_L6_FENCE_SKIP,
default off; host-only, compile-ignored).

``TPUModelRunner._record_input_staging_fence`` records a ``torch.tpu.Event``
before every chunk's forward, and the next chunk's ``_prepare_inputs`` waits on
it (``_wait_input_staging_fence``, a no-op on None) before rewriting the
reusable host staging tensors. The event orders every upload enqueued before it
against host writes after the next wait. If no non-blocking host-to-device
upload was issued since the previous fence point (recorded or skipped), a new
event orders nothing the previous one did not, so the record (which blocks the
main thread until the materialize thread takes the snapshot) buys nothing.

Rule (at the record site, once per chunk, ``skip()``): skip iff the lever is
on, the chunk was carried (``S.carried``: the decode carry skipped the input
id / position / sequence-length uploads from the staging tensors) and
``S.n == 0``. ``S.n`` counts upload statements since the previous record-site
visit and is reset there, with ``S.carried``, whether the flag is on or off.
The count is conservative: any non-blocking H2D upload (and any non-empty
``_unfenced_h2d_sources`` list) increments ``S.n``, so over-counting only adds
fences and never misses one. Every upload site on the decode path carries a
mark, in the shared runner and in the model runners that override its input
preparation.

The flag is the L6 lever ``fskip`` (core/l6_ab.py): 0 / 1 / ab:<classes>.
Engagement on the L6AB window line: ``fskip.skip``, ``fskip.rec_up`` (an
upload was counted) and ``fskip.rec_nocarry`` (the chunk was not carried).
"""

from __future__ import annotations

from vllm_torchtpu.core import l6_ab as _l6_ab

LEVER = "fskip"


class S:
    """Per-process counters (one model runner per worker process)."""

    # Host-to-device uploads counted since the previous record site.
    n = 0
    # The current chunk was carried (set by the decode carry).
    carried = False


def enabled() -> bool:
    return _l6_ab.ACTIVE and _l6_ab.on(LEVER)


def skip() -> bool:
    """Called once per chunk at the record site: whether to skip the fence.

    Resets the counters for the next chunk either way.
    """
    n, carried = S.n, S.carried
    S.n = 0
    S.carried = False
    if not enabled():
        return False
    if carried and n == 0:
        _l6_ab.note(LEVER, "skip")
        return True
    _l6_ab.note(LEVER, "rec_up" if n else "rec_nocarry")
    return False
