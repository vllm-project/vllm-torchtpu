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
"""Skips the unread sampling-metadata rebuild on the TPU runner's batch.

``VLLM_TPU_NEWREQ_REFRESH_SKIP=1`` turns it on (default off: nothing is
patched; host-only, excluded from the compile key).

Every step ``GPUModelRunner._update_states`` ends with
``InputBatch.refresh_metadata()``. After an admission, finish or reorder it
applies the batch update to the logits processors and rebuilds
``self.sampling_metadata`` with ``_make_sampling_metadata()``: a
``SamplingMetadata`` object, device copies of the temperature / top-p / top-k
slices when requests are not greedy, and (with penalties or token-id logits
processors) the padded prompt-token tensor and its host-to-device copy.

Nothing on the TPU path reads that object or the device slices it fills: the
TPU runner overrides ``sample_tokens`` and reads only the host tensors
(``temperature_cpu_tensor``, ``top_k_cpu_tensor``, ``top_p_cpu_tensor``),
``all_greedy``, ``max_num_logprobs`` and ``generators``.

With the key on, ``refresh_metadata`` on a registered TPU runner's current
``input_batch`` runs the vendored body without the rebuild: the batch update is
taken and every logits processor's ``update_state`` runs, in the same order.
Any other batch (not a registered runner's ``input_batch``, a pooling model's
batch) takes the vendored function unchanged. The patch refuses to install
(RuntimeError) if the vendored ``refresh_metadata`` or
``_make_sampling_metadata`` differ from the sources it was written against.
"""

import hashlib
import inspect
import weakref
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# One call per step, so about one line a minute per rank at high-batch decode.
LOG_EVERY = 2500
_PATCH_FLAG = "_tpu_newreq_refresh_patch"
# sha256 of the normalized sources (blank lines dropped, lines right-stripped,
# "\0" after each function) of the vendored InputBatch.refresh_metadata (patched)
# and InputBatch._make_sampling_metadata (the skipped rebuild).
REFRESH_SHA256 = "d3f74ebbb9e9b89775479637451c5bd766cb5b99bf5857f1dbb89750555f2de8"

_runners: list[Any] = []


class _Stats:
    calls = 0
    skipped = 0
    idle = 0
    stock = 0


def enabled() -> bool:
    return bool(envs.VLLM_TPU_NEWREQ_REFRESH_SKIP)


def source_sha256(*fns: Any) -> str:
    h = hashlib.sha256()
    for fn in fns:
        src = inspect.getsource(inspect.unwrap(fn))
        lines = (line.rstrip() for line in src.splitlines() if line.strip())
        h.update("\n".join(lines).encode())
        h.update(b"\0")
    return h.hexdigest()


def _register(runner: Any) -> None:
    live = [ref for ref in _runners if ref() is not None]
    if not any(ref() is runner for ref in live):
        live.append(weakref.ref(runner))
    _runners[:] = live


def _owner(batch: Any) -> Any:
    """The registered TPU runner whose current input_batch is ``batch``."""
    for ref in _runners:
        runner = ref()
        if runner is not None and getattr(runner, "input_batch", None) is batch:
            return runner
    return None


def _tick(runner: Any) -> None:
    _Stats.calls += 1
    if _Stats.calls % LOG_EVERY == 0:
        logger.info(
            "NEWREQ_REFRESH_SKIP skipped=%d idle=%d stock=%d calls=%d rank=%s",
            _Stats.skipped,
            _Stats.idle,
            _Stats.stock,
            _Stats.calls,
            getattr(runner, "_profiler_rank", None),
        )


def make_refresh_metadata(stock: Any) -> Any:
    """``InputBatch.refresh_metadata`` without the sampling-metadata rebuild on
    a registered TPU runner's batch."""

    def refresh_metadata(self: Any) -> None:
        runner = None if self.is_pooling_model else _owner(self)
        if runner is None:
            _Stats.stock += 1
            return stock(self)
        batch_update = self.batch_update_builder.get_and_reset(self.num_reqs)
        for logit_proc in self.logitsprocs.all:
            logit_proc.update_state(batch_update)
        if batch_update:
            _Stats.skipped += 1
        else:
            _Stats.idle += 1
        _tick(runner)
        return None

    setattr(refresh_metadata, _PATCH_FLAG, True)
    refresh_metadata.__dict__["__wrapped__"] = stock
    return refresh_metadata


def patch_refresh_skip(runner: Any = None) -> bool:
    """TPUModelRunner.__init__; a no-op unless VLLM_TPU_NEWREQ_REFRESH_SKIP=1."""
    if not enabled():
        return False
    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import InputBatch

    cur = InputBatch.refresh_metadata
    if not getattr(cur, _PATCH_FLAG, False):
        sha = source_sha256(cur, InputBatch._make_sampling_metadata)
        if sha != REFRESH_SHA256:
            raise RuntimeError(
                "VLLM_TPU_NEWREQ_REFRESH_SKIP refused: InputBatch.refresh_metadata "
                f"/ _make_sampling_metadata ({sha[:12]}, want {REFRESH_SHA256[:12]}) "
                "differ from the sources this patch was written against; review "
                "runner/newreq_refresh.py and update REFRESH_SHA256."
            )
        InputBatch.refresh_metadata = make_refresh_metadata(cur)  # type: ignore[method-assign]
        logger.info(
            "VLLM_TPU_NEWREQ_REFRESH_SKIP=1: the TPU runner's batch refresh keeps "
            "the logits-processor updates and skips the unread sampling-metadata "
            "rebuild (stats every %d refreshes)",
            LOG_EVERY,
        )
    if runner is not None:
        _register(runner)
    return True
