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
"""W0 beside an unattached sink (VLLM_TPU_QSA_DRAFT_SHARED_SELECTION off: no
target layer holds a ``_selection_sink`` and no MTP draft reads the
program's sink rows).

- A program without a qsa.sink output binds only beside an unattached sink.
- The step writes the program's sink rows when it has them and none
  otherwise.
- The shadow compare reads no sink: the stock step writes no selection, so
  the discard buffer holds -1 on every row.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import w0_check, w0_operands, w0_step
from vllm_torchtpu.runner.w0_interface import OutputSlot

WIDTH = 7


def _spec(with_sink):
    b = SimpleNamespace(rows=8, hc=2, hidden=4)
    outs = [
        OutputSlot("out.streams", (8, 8), torch.bfloat16, "out_streams"),
        OutputSlot("out.mixed", (8, 4), torch.bfloat16, "out_mixed"),
    ]
    if with_sink:
        outs.append(OutputSlot("qsa.sink", (9, WIDTH), torch.int32, "sink"))
    outs.append(OutputSlot("ex.meta", (8, 128), torch.int32, "meta"))
    return SimpleNamespace(binding=b, outputs=outs)


def test_a_program_without_a_sink_binds_beside_an_unattached_sink_only():
    sink = torch.full((9, WIDTH), -1, dtype=torch.int32)
    names = w0_operands.check_outputs(_spec(False), sink, unattached_sink=True)
    assert "sink" not in names and names["out_mixed"] == "out.mixed"
    with pytest.raises(w0_operands.W0BindError, match="one sink output"):
        w0_operands.check_outputs(_spec(False), sink)
    assert (
        w0_operands.check_outputs(_spec(True), sink, unattached_sink=True)["sink"]
        == "qsa.sink"
    )


@pytest.mark.parametrize("with_sink", [True, False])
def test_program_part_sink_rows(monkeypatch, with_sink):
    """With qsa.sink the program's rows go into the buffer; without it the
    step returns the buffer's own rows and writes nothing there."""
    spec = _spec(with_sink)
    n = 8
    outs = {
        "out.streams": torch.ones(n, 8, dtype=torch.bfloat16),
        "out.mixed": torch.ones(n, 4, dtype=torch.bfloat16),
        "qsa.sink": torch.arange(9 * WIDTH, dtype=torch.int32).reshape(9, WIDTH),
        "ex.meta": torch.zeros(8, 128, dtype=torch.int32),
    }
    monkeypatch.setattr(w0_step.w0_tables, "plant_tables", lambda t, p, w: t)
    monkeypatch.setattr(w0_step.w0_tables, "entry_rows", lambda e, live, w, p: e)
    monkeypatch.setattr(w0_step, "program_args", lambda spec, **kw: [])
    monkeypatch.setattr(w0_step, "check_operands", lambda program, args: None)
    w0 = SimpleNamespace(
        k=3,
        program=SimpleNamespace(spec=spec),
        program_op=lambda args: [outs[o.name] for o in spec.outputs],
        ops=None,
        host_pack=None,
    )
    module = SimpleNamespace(w0_names={})
    sink = torch.full((9, WIDTH), -1, dtype=torch.int32)
    copied = []

    def update_rows_(dst, rows):
        copied.append(rows)
        dst[: rows.shape[0]] = rows

    mixed, streams, rows, *others = w0_step.program_part(
        module, w0, torch.zeros(n, 8), {"live": None}, None, sink, None, update_rows_
    )
    if with_sink:
        assert len(copied) == 1 and torch.equal(sink[:n], outs["qsa.sink"][:n])
    else:
        assert not copied and bool((sink == -1).all())
        assert torch.equal(rows, sink[:n])
    assert len(others) == 1  # ex.meta


def _verdict(sink):
    rng = np.random.default_rng(1)
    rows, live = 16, 12
    mixed = rng.standard_normal((rows, 8)).astype(np.float32)
    streams = rng.standard_normal((rows, 32)).astype(np.float32)
    top = rng.integers(0, 100, rows)
    ctx = [4_000] * live
    return w0_check.shadow_verdict(
        mixed=(mixed, mixed),
        streams=(streams, streams),
        top1=(top, top),
        sink=sink,
        written=[],
        live_rows=live,
        ctx=ctx,
        sink_lens=ctx,
        sink_ratio=4,
    )


def test_shadow_verdict_without_a_sink():
    """No sink: the verdict holds no sink metrics and no sink reason. The
    control compares the program's rows with the discard buffer (-1 on every
    row, which no stock step writes) and fails on every live row."""
    v = _verdict(None)
    assert v.metrics["sink"] is None
    assert not any(r.startswith("sink") for r in v.reasons), v.reasons

    program = np.tile(np.arange(WIDTH, dtype=np.int32), (17, 1))
    program[12:] = -1  # pad rows
    discard = np.full((12, WIDTH), -1, dtype=np.int32)
    control = _verdict((program, discard))
    assert not control.passed
    assert any(r.startswith("sink") for r in control.reasons), control.reasons
