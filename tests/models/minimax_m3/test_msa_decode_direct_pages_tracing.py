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
"""TPU_MINIMAX_M3_MSA_DECODE_DIRECT_PAGES / _ROW_SPAN under Dynamo: the 4-bit DCP4 decode op
over two KV heads (c48 / c64) traces with ``torch.compile(fullgraph=True)``
over meta tensors at decode token counts with the flag off and on, and the
flag leaves the piecewise subgraphs' placeholder lists unchanged (it is read
in the JAX kernel wrapper only, which Dynamo never runs). Nothing lowers or
runs."""

import pytest
import torch

from tests.models.minimax_m3 import test_msa_index_reuse_fake_tracing as ft
from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

pytest.importorskip("torch_tpu")

FLAGS = ("TPU_MINIMAX_M3_MSA_DECODE_DIRECT_PAGES", "TPU_MINIMAX_M3_MSA_DECODE_ROW_SPAN")
SHAPE = dict(ft.SERVED["c64"], dcp=4, g=2)
ENVS = {
    "TPU_MINIMAX_M3_MSA_DECODE_OPT": "pair+rows",
    "TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL": "1",
    "TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL": "1",
}
_SCALE = ft.SCALE * 3.125  # unique op names in this process


@pytest.fixture(scope="module")
def op():
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    real = dcp_mod.get_dcp_group
    mp = pytest.MonkeyPatch()
    for k, v in ENVS.items():
        mp.setenv(k, v)
    dcp_mod.get_dcp_group = lambda: ft._Group(SHAPE["dcp"])
    try:
        built = ft._keep(
            ("row_span", SHAPE["dcp"]),
            lambda: msa_ops.get_msa_dcp_op(
                _SCALE, ft.TOPK, 0, 1, SHAPE["dcp"], SHAPE["reps"], fp4=True,
                decode_rows=8,
            ),
        )  # fmt: skip
    finally:
        dcp_mod.get_dcp_group = real
    yield built
    mp.undo()


def _make(num):
    args = [
        ft._empty((num, SHAPE["heads"], ft.HEAD_DIM), ft.BF16),
        ft._empty((num, 1, ft.HEAD_DIM), ft.BF16),
        ft._empty((num, 1, ft.HEAD_DIM), ft.BF16),
        ft._empty((num, 1, ft.HEAD_DIM), ft.BF16),
        ft._empty((num, ft.HEAD_DIM), ft.BF16),
    ]
    return [a.to("meta") for a in args]


def _fn(built):
    from vllm_torchtpu.distributed import dcp as dcp_mod

    meta = ft._Metadata(
        *[t.to("meta") for t in ft._meta(SHAPE)], ft._empty((3,), ft.I32).to("meta")
    )
    caches = [ft._kv(SHAPE).to("meta"), ft._index(SHAPE).to("meta")]
    extra = dict(
        dcp_rank=ft._empty((1,), ft.I32).to("meta"),
        scale_cache=ft._scale(SHAPE).to("meta"),
        hadamard=ft._empty((ft.HEAD_DIM, ft.HEAD_DIM), ft.BF16).to("meta"),
    )
    dcp_mod.get_dcp_group = lambda: ft._Group(SHAPE["dcp"])

    def fn(q, k, v, iq, ik):
        return built(q, k, v, iq, ik, *caches, meta, **extra) + 1

    return fn


@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize("value", ["0", "1"])
def test_decode_flag_dynamo_fullgraph(op, monkeypatch, value, flag):
    from vllm_torchtpu.distributed import dcp as dcp_mod

    monkeypatch.setattr(dcp_mod, "get_dcp_group", dcp_mod.get_dcp_group)
    for k, v in ENVS.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv(flag, value)
    for num in (256, 512):
        args = _make(num)
        torch._dynamo.reset()
        out = torch.compile(_fn(op), backend="eager", fullgraph=True)(*args)
        assert out.shape == (num, SHAPE["heads"], ft.HEAD_DIM)


@pytest.mark.parametrize("flag", FLAGS)
def test_decode_flag_keeps_placeholders(op, monkeypatch, flag):
    from vllm_torchtpu.distributed import dcp as dcp_mod

    monkeypatch.setattr(dcp_mod, "get_dcp_group", dcp_mod.get_dcp_group)
    for k, v in ENVS.items():
        monkeypatch.setenv(k, v)
    fn = _fn(op)

    assert_flag_keeps_placeholders(
        fn, _make, flag=flag, monkeypatch=monkeypatch, num_tokens=(256, 384, 512)
    )
