# SPDX-License-Identifier: Apache-2.0
"""W0 with the MTP draft running its own selection
(VLLM_TPU_QSA_DRAFT_SHARED_SELECTION unset).

- The engine binds without a selection sink: the program's qsa.sink output
  goes to a private buffer of the shape the shared selection would bind, which
  nothing reads; a program without that output binds only beside it.
- Refusals: two sinks, whole compressed keys (the programs write each rank's
  owned units only), the drafts part (it attends part 0's qsa.sink as the
  draft's selection).
- The shadow compare reads no sink when the stock step writes none.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from vllm_torchtpu.runner.w0_interface import OutputSlot

from vllm_torchtpu.runner import w0_check, w0_operands, w0_standin, w0_step
from vllm_torchtpu.runner import w0_program as wp

WIDTH = 7


class _Attention(nn.Module):
    def __init__(self, prefix, compressed=True):
        super().__init__()
        self.prefix = prefix
        self.max_selected_tokens = WIDTH
        self.compress_ratio = 4
        self.token_topk = WIDTH - 3
        self._compressed_dcp = compressed
        self.register_buffer("rope_cache", torch.zeros(1), persistent=False)


def _layer(i, layer_type, compressed=True):
    layer = nn.Module()
    layer.layer_type = layer_type
    if layer_type == "full_attention":
        layer.self_attn = _Attention(f"model.layers.{i}.self_attn", compressed)
    return layer


def _model(
    types=("full_attention", "linear_attention", "full_attention"), compressed=True
):
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList(
        _layer(i, t, compressed) for i, t in enumerate(types)
    )
    return model


def test_private_sink_without_the_shared_selection():
    model = _model()
    owner, sink, private = w0_standin.selection_sink(model, 256)
    assert private
    assert owner is model.model.layers[2].self_attn  # the last QSA layer
    assert sink.shape == (257, WIDTH) and sink.dtype == torch.int32
    assert bool((sink == -1).all())
    # Nothing in the model holds it: no draft module can read it.
    assert not any(t is sink for t in model.buffers())
    assert not any(hasattr(m, "_selection_sink") for m in model.modules())


def test_bound_sink_with_the_shared_selection():
    model = _model()
    bound = torch.full((257, WIDTH), -1, dtype=torch.int32)
    target = model.model.layers[2].self_attn
    target.register_buffer("_selection_sink", bound, persistent=False)
    owner, sink, private = w0_standin.selection_sink(model, 256)
    assert not private and owner is target and sink is bound


def test_two_sinks_refused():
    model = _model()
    for i in (0, 2):
        model.model.layers[i].self_attn.register_buffer(
            "_selection_sink",
            torch.zeros((3, WIDTH), dtype=torch.int32),
            persistent=False,
        )
    with pytest.raises(RuntimeError, match="2 modules hold a selection sink"):
        w0_standin.selection_sink(model, 256, env="VLLM_TPU_W0")


def test_whole_compressed_keys_refused():
    w0_step.require_split_keys(_model().model.layers)
    with pytest.raises(RuntimeError, match="keep whole compressed keys"):
        w0_step.require_split_keys(_model(compressed=False).model.layers)


def test_drafts_part_refused_without_the_shared_selection(tmp_path, monkeypatch):
    """A program file naming a drafts part beside a private sink is refused by
    name; control: beside a bound sink the bind goes on to load the part (here
    failing on the empty sidecar, not refused)."""
    pf = tmp_path / "w0-x.json"
    conf = {"root": "r", "rev": "v", "plan": "p", "step": "s", "module": "m.json"}
    pf.write_text(json.dumps({**conf, "drafts_module": "d.json"}))
    monkeypatch.setenv("TPU_MK_PROGRAM_ROOT", str(tmp_path))
    monkeypatch.setattr(w0_step.envs, "VLLM_TPU_W0_PROGRAM", "")

    def w0(private):
        w = object.__new__(w0_step.W0)
        w.program_file, w.label, w.private_sink = str(pf), "", private
        return w

    plain = SimpleNamespace(spec=SimpleNamespace(gdn_ring=None), side={})
    with pytest.raises(RuntimeError, match="refused without VLLM_TPU_QSA_DRAFT_SHARED"):
        w0(True)._bind_drafts(None, plain, None, None)
    with pytest.raises(Exception) as e:
        w0(False)._bind_drafts(None, plain, None, None)
    assert "refused without" not in str(e.value)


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


def test_a_program_without_a_sink_binds_beside_a_private_sink_only():
    sink = torch.full((9, WIDTH), -1, dtype=torch.int32)
    names = w0_operands.check_outputs(_spec(False), sink, private_sink=True)
    assert "sink" not in names and names["out_mixed"] == "out.mixed"
    with pytest.raises(w0_operands.W0BindError, match="one sink output"):
        w0_operands.check_outputs(_spec(False), sink, private_sink=False)
    assert (
        w0_operands.check_outputs(_spec(True), sink, private_sink=True)["sink"]
        == "qsa.sink"
    )


def test_output_slots_take_a_call_without_qsa_sink():
    b = SimpleNamespace(rows=8, hc=2, hidden=4, sink_rows=9, sink_width=WIDTH, tp=1)
    got = wp.output_slots(b, ["out.streams", "out.mixed", "ex.meta"])
    assert [o.role for o in got] == ["out_streams", "out_mixed", "meta"]
    with pytest.raises(wp.W0ProgramError, match="needs"):
        wp.output_slots(b, ["out.streams", "ex.meta"])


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


def test_shadow_verdict_without_a_sink():
    rng = np.random.default_rng(1)
    rows, live = 16, 12
    mixed = rng.standard_normal((rows, 8)).astype(np.float32)
    streams = rng.standard_normal((rows, 32)).astype(np.float32)
    top = rng.integers(0, 100, rows)
    ctx = [4_000] * live
    v = w0_check.shadow_verdict(
        mixed=(mixed, mixed),
        streams=(streams, streams),
        top1=(top, top),
        sink=None,
        written=[],
        live_rows=live,
        ctx=ctx,
        sink_lens=ctx,
        sink_ratio=4,
    )
    assert v.metrics["sink"] is None
    assert not any(r.startswith("sink") for r in v.reasons), v.reasons
