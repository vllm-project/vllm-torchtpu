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
"""The padded-token mask written without a blocking copy
(TPU_PADDING_MASK_ASYNC), on CPU.

These check the mask values, when a write is issued, and where its source
lives; that the device runs the copy after the forwards already queued is a
property of the in-order TPU queue and is checked on the device.
"""

import types

import pytest
import torch
from torch.overrides import TorchFunctionMode

from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.layers.core.sequence_layout import SequenceLayoutKind
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

# (valid, padded) pairs with repeats, empty and out-of-range spans.
PAIRS = [
    (3, 6),
    (3, 6),
    (0, 8),
    (8, 8),
    (5, 20),
    (5, 20),
    (6, 2),
    (0, 0),
    (3, 6),
    (2, 2),
    (8, 4),
]
# A write is issued only where the selected rows change; every empty span is
# the same all-valid mask.
ISSUED = [True, False, True, True, True, False, True, False, True, True, False]


def _blocking_mask(n: int, valid: int, padded: int) -> TokenPaddingState:
    ref = TokenPaddingState(local_padding_mask=torch.ones(n, dtype=torch.bool))
    ref.update(valid, padded)
    return ref


class _CopyLog(TorchFunctionMode):
    """Records the device of every `Tensor.copy_` source."""

    def __init__(self):
        super().__init__()
        self.sources: list[str] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.copy_:
            self.sources.append(args[1].device.type)
        return func(*args, **(kwargs or {}))


def test_update_async_matches_blocking_update():
    n = 8
    state = TokenPaddingState(local_padding_mask=torch.zeros(n, dtype=torch.bool))
    uploads = []

    def upload(host: torch.Tensor) -> torch.Tensor:
        uploads.append(host)
        return host.clone()

    issued = []
    for valid, padded in PAIRS:
        issued.append(state.update_async(valid, padded, upload))
        ref = _blocking_mask(n, valid, padded)
        assert torch.equal(state.local_padding_mask, ref.local_padding_mask)
        assert state.padded_rows == ref.padded_rows
    assert issued == ISSUED
    assert len(uploads) == sum(ISSUED)


def test_update_async_writes_the_same_tensor_from_the_upload():
    mask = torch.zeros(8, dtype=torch.bool)
    ptr = mask.data_ptr()
    state = TokenPaddingState(local_padding_mask=mask)
    sent = {}

    def upload(host: torch.Tensor) -> torch.Tensor:
        sent["dev"] = host.clone()
        return sent["dev"]

    assert state.update_async(2, 5, upload)
    # The compiled forward reads this tensor, so it is written in place.
    assert state.local_padding_mask is mask and mask.data_ptr() == ptr
    assert torch.equal(mask, sent["dev"])
    assert mask.tolist() == [False, False, True, True, True, False, False, False]


def test_update_async_copies_from_the_mask_device():
    mask = torch.zeros(8, dtype=torch.bool, device="meta")
    state = TokenPaddingState(local_padding_mask=mask)

    def upload(host: torch.Tensor) -> torch.Tensor:
        assert host.device.type == "cpu"
        return host.to(mask.device, non_blocking=True)

    with _CopyLog() as log:
        assert state.update_async(2, 5, upload)
    assert log.sources == ["meta"]
    # The blocking write copies straight from host memory.
    with _CopyLog() as log:
        state.update(1, 5)
    assert log.sources == ["cpu"]


def test_blocking_write_between_async_writes_is_not_skipped():
    state = TokenPaddingState(local_padding_mask=torch.zeros(8, dtype=torch.bool))
    uploads = []

    def upload(host: torch.Tensor) -> torch.Tensor:
        uploads.append(host)
        return host.clone()

    assert state.update_async(3, 6, upload)
    # A draft forward's mark_padding() takes the blocking path.
    state.update(0, 8)
    assert state.update_async(3, 6, upload)
    assert len(uploads) == 2
    assert torch.equal(
        state.local_padding_mask, _blocking_mask(8, 3, 6).local_padding_mask
    )


def _fake_runner(n: int) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        _token_padding_state=TokenPaddingState(
            local_padding_mask=torch.zeros(n, dtype=torch.bool)
        ),
        _last_sequence_layout_plan=types.SimpleNamespace(
            kind=SequenceLayoutKind.ALL, local_num_tokens=0
        ),
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        device=torch.device("cpu"),
    )


# (scheduled tokens, bucket) of consecutive steps.
STEPS = [(240, 256), (240, 256), (256, 256), (240, 256), (120, 128)]


def _run_steps(runner, monkeypatch, *, async_mask: bool):
    if async_mask:
        monkeypatch.setenv("TPU_PADDING_MASK_ASYNC", "1")
    else:
        monkeypatch.delenv("TPU_PADDING_MASK_ASYNC", raising=False)
    calls = {"update": [], "update_async": []}
    orig_update = TokenPaddingState.update
    orig_async = TokenPaddingState.update_async

    def update(self, valid, padded):
        calls["update"].append((valid, padded))
        return orig_update(self, valid, padded)

    def update_async(self, valid, padded, upload):
        calls["update_async"].append((valid, padded))
        return orig_async(self, valid, padded, upload)

    monkeypatch.setattr(TokenPaddingState, "update", update)
    monkeypatch.setattr(TokenPaddingState, "update_async", update_async)
    masks = []
    for tokens, bucket in STEPS:
        runner._last_sequence_layout_plan.local_num_tokens = tokens
        TPUModelRunner._token_padding_update(runner, bucket)
        masks.append(runner._token_padding_state.local_padding_mask.clone())
    return calls, masks


def test_runner_flag_off_takes_the_blocking_write(monkeypatch):
    runner = _fake_runner(256)
    calls, masks = _run_steps(runner, monkeypatch, async_mask=False)
    assert calls["update"] == STEPS
    assert calls["update_async"] == []
    assert runner._unfenced_h2d_sources == []
    for (tokens, bucket), mask in zip(STEPS, masks):
        assert torch.equal(mask, _blocking_mask(256, tokens, bucket).local_padding_mask)


@pytest.mark.parametrize("n", [256, 4096])
def test_runner_flag_on_stages_changed_masks_only(monkeypatch, n):
    runner = _fake_runner(n)
    calls, masks = _run_steps(runner, monkeypatch, async_mask=True)
    assert calls["update"] == []
    assert calls["update_async"] == STEPS
    # (240, 256) repeats on the second step; the other steps change the rows.
    staged = [host for host, _ in runner._unfenced_h2d_sources]
    assert len(staged) == 4
    expected = [_blocking_mask(n, t, b).local_padding_mask for t, b in STEPS]
    assert all(torch.equal(m, e) for m, e in zip(masks, expected))
    # Each staged host source holds the mask it uploaded, kept alive until the
    # runner's next input-staging fence has been waited on.
    for host, i in zip(staged, [0, 2, 3, 4]):
        assert torch.equal(host, expected[i])
