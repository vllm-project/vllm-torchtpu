"""Async-scheduling fence for V4.1's Engram lookback upload.

The runner (``vllm_torchtpu/runner/tpu_runner.py`` ``forward_model``) uploads
the lookback ids through ``TPUModelRunner._upload_lookback_rows``, which
refills a reused host buffer and copies it with ``non_blocking=True``. That
upload is issued after the runner's ``_record_input_staging_fence``, so under
async scheduling the next step can refill the host buffer while the previous
upload still reads it. Rather than edit the shared runner, V4.1 wraps that one
method to fence its own upload: wait for the previous upload before refilling,
record an event after copying (before the forward is dispatched, like the
runner's staging fence). A step that reuses the last upload refills nothing
and needs no fence.
"""

import numpy as np
import torch


def install_lookback_fence() -> None:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    original = TPUModelRunner._upload_lookback_rows
    if getattr(original, "_deepseek_v41_fenced", False):
        return

    def upload(self, rows: np.ndarray) -> torch.Tensor:
        fence = getattr(self, "_deepseek_v41_lookback_fence", None)
        if fence is not None:
            fence.synchronize()
        ids = original(self, rows)
        fence = torch.tpu.Event()
        fence.record()
        self._deepseek_v41_lookback_fence = fence
        return ids

    upload._deepseek_v41_fenced = True  # type: ignore[attr-defined]
    TPUModelRunner._upload_lookback_rows = upload  # type: ignore[method-assign]
