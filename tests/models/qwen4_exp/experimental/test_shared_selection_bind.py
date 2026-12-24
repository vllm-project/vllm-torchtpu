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
"""Qwen4ExpMTP.bind_shared_selection runs at model load, before the pool is
bound (and with it the shared QSA ops), so it must bind the buffers then."""

from types import SimpleNamespace

import torch
from torch import nn

from tests.models.qwen4_exp.experimental.qwen38_test_utils import pin_plan
from vllm_torchtpu.models.qwen4_exp.experimental import mtp as mtp_module

WIDTH, TOKENS = 7, 16


def _shared_selection(monkeypatch, on):
    pin_plan(monkeypatch, VLLM_TPU_QSA_DRAFT_SHARED_SELECTION=on)


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.max_selected_tokens = WIDTH
        self.rope_cache = torch.zeros(1)


def _layer(layer_type):
    layer = nn.Module()
    layer.layer_type = layer_type
    layer.self_attn = _Attention()
    return layer


def _models():
    target = SimpleNamespace(
        model=SimpleNamespace(
            layers=[
                _layer("full_attention"),
                _layer("linear_attention"),
                _layer("full_attention"),
            ]
        )
    )
    draft = mtp_module.Qwen4ExpMTP.__new__(mtp_module.Qwen4ExpMTP)
    nn.Module.__init__(draft)
    draft.model = nn.Module()
    draft.model.layers = nn.ModuleList([_layer("full_attention")])
    return target, draft


def test_binds_before_the_shared_ops_exist(monkeypatch):
    _shared_selection(monkeypatch, True)
    target, draft = _models()
    assert draft.bind_shared_selection(target, TOKENS)
    sink = target.model.layers[2].self_attn._selection_sink  # the last QSA layer
    assert sink.shape == (TOKENS, WIDTH) and sink.dtype == torch.int32
    assert not hasattr(target.model.layers[0].self_attn, "_selection_sink")
    attention = draft.model.layers[0].self_attn
    assert attention._selection_source is sink
    assert attention._selection_rows.shape == sink.shape
    assert attention._selection_rows.data_ptr() != sink.data_ptr()


def test_off_when_the_plan_disables_it(monkeypatch):
    _shared_selection(monkeypatch, False)
    target, draft = _models()
    assert not draft.bind_shared_selection(target, TOKENS)
    assert not hasattr(target.model.layers[2].self_attn, "_selection_sink")


def test_write_selection_sink_expands_compact_group_ids(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import attention as attn_mod

    def _fake_update_rows_(buf: torch.Tensor, rows: torch.Tensor) -> None:
        assert rows.shape[1] == buf.shape[1], (
            f"width mismatch: rows {rows.shape} vs sink {buf.shape}"
        )
        buf[: rows.shape[0]] = rows.to(buf.dtype)

    monkeypatch.setattr(attn_mod, "update_rows_", _fake_update_rows_)

    attn = attn_mod.Qwen4ExpQSA.__new__(attn_mod.Qwen4ExpQSA)
    nn.Module.__init__(attn)
    attn.compress_ratio = 4
    attn.token_topk = 16
    attn.max_selected_tokens = 19
    sink = torch.full((8, 19), -1, dtype=torch.int32)
    attn.register_buffer("_selection_sink", sink, persistent=False)

    compact = torch.tensor([[0, 3, 7, -1], [2, 5, -1, -1]], dtype=torch.int32)
    attn.write_selection_sink(compact)

    # pooled_qsa reads shared[:, :token_topk:compress_ratio] // compress_ratio
    strided = sink[:2, :16:4]
    recovered = torch.where(strided >= 0, strided // 4, -1)
    assert torch.equal(recovered, compact)
    assert torch.equal(
        sink[0, :16],
        torch.tensor(
            [0, 1, 2, 3, 12, 13, 14, 15, 28, 29, 30, 31, -1, -1, -1, -1],
            dtype=torch.int32,
        ),
    )
    assert torch.all(sink[:2, 16:] == -1)
    assert torch.all(sink[2:] == -1)


def test_forward_wholestep_tail_writes_last_selection_sink():
    from vllm_torchtpu.models.qwen4_exp.experimental.model import Qwen4ExpBackbone

    recorded: list[torch.Tensor] = []

    class _LastAttn(nn.Module):
        def write_selection_sink(self, selected: torch.Tensor) -> None:
            recorded.append(selected)

    last_layer = nn.Module()
    last_layer.layer_type = "full_attention"
    last_layer.self_attn = _LastAttn()

    expected_sel = torch.tensor([[1, 2, -1, -1], [0, -1, -1, -1]], dtype=torch.int32)

    class _FakeWhole:
        tail = True
        last_selection = None

        def __call__(self, hidden, positions, query_start_loc, context_lens):
            self.last_selection = expected_sel
            return hidden

    backbone = SimpleNamespace(
        hc_count=1,
        emit_mtp_hidden=False,
        layers=[last_layer],
        embed_tokens=lambda ids: torch.zeros((ids.shape[0], 4), dtype=torch.float32),
        _megakernel_host_ple=lambda *a, **kw: None,
        _merged_head_embed=lambda *a, **kw: None,
        hyper_connection_mixer=SimpleNamespace(
            mix=lambda h, small_rows=True: (h, None)
        ),
    )
    segment_call = SimpleNamespace(head_groups=())
    ids = torch.zeros(2, dtype=torch.int32)
    out = Qwen4ExpBackbone.forward_wholestep(
        backbone,
        ids,
        ids,
        segment_call,
        _FakeWhole(),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        ngram_context=None,
        state_slots=None,
        context_lens=torch.tensor([2], dtype=torch.int32),
        valid_tokens=torch.tensor(2, dtype=torch.int32),
        main_block_table=None,
        compressed_block_table=None,
    )
    assert out.shape == (2, 4)
    assert len(recorded) == 1
    assert torch.equal(recorded[0], expected_sel)


def test_attach_whole_enables_emit_last_selection_for_l47_with_sink(monkeypatch):
    import contextlib

    from vllm_torchtpu.models.qwen4_exp.experimental import model as model_mod
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import (
        options as mk_options,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_driver,
        qwen38_wholestep,
    )

    seen: list[bool] = []

    class _FakeWholeStep:
        def __init__(self, *args, emit_last_selection: bool = False, **kwargs):
            seen.append(emit_last_selection)
            self.tail = bool(
                mk_options.VLLM_TPU_MK_WHOLE_L47 or mk_options.VLLM_TPU_MK_WHOLE_L45
            )
            self.n_w = 0

        def bind_pool(self, pool, layout):
            pass

    monkeypatch.setattr(qwen38_wholestep, "Qwen38WholeStep", _FakeWholeStep)
    monkeypatch.setattr(
        model_mod, "Qwen4ExpWholeStepModel", lambda **kw: SimpleNamespace(**kw)
    )

    def _run_attach(*, has_sink: bool, l47: bool, l45: bool) -> bool:
        seen.clear()
        monkeypatch.setattr(mk_options, "VLLM_TPU_MK_WHOLE_L47", l47)
        monkeypatch.setattr(mk_options, "VLLM_TPU_MK_WHOLE_L45", l45)
        layer = _layer("full_attention")
        layer.self_attn.token_topk = 2048
        layer.self_attn.compress_ratio = 4
        if has_sink:
            layer.self_attn.register_buffer(
                "_selection_sink",
                torch.full((16, 2051), -1, dtype=torch.int32),
                persistent=False,
            )
        drv = qwen38_driver.Qwen38SegmentDriver.__new__(
            qwen38_driver.Qwen38SegmentDriver
        )
        drv.g = object()
        drv.mesh = object()
        drv.buckets = (16,)
        drv.whole_cap = 262144
        drv.whole_max_rows = 64
        drv.whole_hold = "buffer"
        drv.wholecheck_left = 0
        drv.cfg = SimpleNamespace(
            compilation_config=SimpleNamespace(compile_sizes=[16])
        )
        drv.segments = SimpleNamespace(layers=[layer], pool=object(), layout=object())
        drv._contexts = lambda runner, name: contextlib.nullcontext()
        runner = SimpleNamespace(
            model=SimpleNamespace(model=SimpleNamespace(layers=[layer]))
        )
        drv._attach_whole(runner)
        assert len(seen) == 1
        return seen[0]

    assert _run_attach(has_sink=True, l47=True, l45=False) is True
    assert _run_attach(has_sink=True, l47=False, l45=True) is True
    assert _run_attach(has_sink=False, l47=True, l45=True) is False
    assert _run_attach(has_sink=True, l47=False, l45=False) is False
