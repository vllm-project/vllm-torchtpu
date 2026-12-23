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
"""The ring hand-off of a stage output without a residual
(VLLM_TPU_QWEN4_PP_NO_RESIDUAL): the hidden states go out as they are, and an
output with a residual still goes out as the sum.
"""

import pytest
import torch

from tests.distributed.test_pp_ring import HIDDEN, _build, _outgoing, _until, _Work


def _sent(monkeypatch):
    """Records every tensor the first stage sends; each send completes at once."""
    sent = []

    def record(tensor, dst, tag):
        sent.append(tensor)
        return _Work()

    monkeypatch.setattr(torch.distributed, "isend", record)
    return sent


@pytest.mark.parametrize("residual", [False, True])
def test_first_stage_hands_on_hidden_states(monkeypatch, residual):
    _, rings = _build(monkeypatch, stages=2)
    first = rings[0, 0]
    sent = _sent(monkeypatch)
    hidden = torch.arange(8 * HIDDEN, dtype=torch.float32).reshape(8, HIDDEN) - 20.0
    outgoing = {"hidden_states": hidden}
    if residual:
        outgoing["residual"] = torch.full((8, HIDDEN), 0.5)
    first.start_forward(8)
    first.end_forward(outgoing, 8)
    assert _until(lambda: len(sent) == 1)
    if residual:
        assert torch.equal(sent[0], hidden + 0.5)
    else:
        # The forward's own output, with no program to make a copy of it.
        assert sent[0] is hidden
    first.close()


def test_missing_hidden_states_is_still_refused(monkeypatch):
    _, rings = _build(monkeypatch, stages=2)
    first = rings[0, 0]
    first.start_forward(8)
    with pytest.raises(RuntimeError, match="produced no"):
        first.end_forward({"residual": _outgoing(8)["residual"]}, 8)
