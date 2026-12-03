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
"""S1 (TPU_MINIMAX_M3_S1_ATTN_FUSE) as a torch_tpu ``jax_op``: its fake fits
the op schema with a symbolic token count, the 4-bit DCP-2 op takes it for
decode steps within both caps only (the score op and the fused attention op
otherwise), Dynamo traces the whole DCP op with ``fullgraph=True``, and the
flag keeps the compiled region's placeholder lists
(tests/utils/placeholder_signature.py) at the c4 / c16 decode buckets, with
steps past the cap in the same comparison. The flag is read when the DCP op
is built, so both variants are built and compared
(`assert_same_placeholders`). Nothing lowers or runs."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from tests.utils.placeholder_signature import assert_same_placeholders

pytest.importorskip("torch_tpu")

HEAD_DIM, TOPK, HEADS = 128, 16, 8
SEQS, PPS, PAGES = 16, 1024, 256
I32, BF16 = torch.int32, torch.bfloat16
SCALE = HEAD_DIM**-0.5 * 1.8125  # unique op names in this file
FUSED_MAX = 48
NUM_TOKENS = (8, 16, 24, 32, 40, 48, 64)  # 64: past both caps


def _empty(shape, dtype, device="cpu"):
    return torch.empty(shape, dtype=dtype, device=device)


class _Group:
    world_size = 2

    def all_gather(self, x, dim):
        return torch.cat([x] * 2, dim=dim)


class _Metadata:
    def __init__(self, device="cpu"):
        self.seq_lens = _empty((SEQS,), I32, device)
        self.block_tables = _empty((SEQS * PPS,), I32, device)
        self.query_start_loc = _empty((SEQS + 1,), I32, device)
        self.request_distribution = _empty((3,), I32, device)


class _Recorder:
    def __init__(self, op):
        self.op, self.calls = op, []

    def __call__(self, *args):
        self.calls.append(args[0].shape[0])
        return self.op(*args)


_BUILT: dict = {}


@pytest.fixture(scope="module")
def ops():
    """The 4-bit DCP-2 op with S1 off and with S1 at 48 rows (both with the
    fused attention call at 48 rows), and the S1 op's call recorder."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    mp = pytest.MonkeyPatch()
    mp.setattr(dcp_mod, "get_dcp_group", lambda: _Group())
    mp.setattr(envs, "TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS", FUSED_MAX, raising=False)
    real = msa_ops._s1_attn_op
    recorders = []

    def spy(*a, **kw):
        s1_max, op = real(*a, **kw)
        if op is not None:
            op = _Recorder(op)
            recorders.append(op)
        return s1_max, op

    mp.setattr(msa_ops, "_s1_attn_op", spy)
    built = {}
    try:
        # S1 off, S1 at 48 rows, and S1-K rung 2a (in-kernel slot top-k).
        for i, (key, s1, ikc) in enumerate(((0, 0, False), (48, 48, False), ("48i", 48, True))):
            mp.setattr(envs, "TPU_MINIMAX_M3_S1_ATTN_FUSE", s1, raising=False)
            mp.setattr(envs, "TPU_MINIMAX_M3_S1_ATTN_INDEXER", ikc, raising=False)
            built[key] = msa_ops.get_msa_dcp_op(
                SCALE * (1 + 0.125 * i), TOPK, 0, 1, 2, 2, fp4=True, decode_rows=8
            )
    finally:
        msa_ops.get_msa_dcp_op.cache_clear()
    yield built, recorders, mp
    mp.undo()


def _operands(num, device="cpu"):
    return [
        _empty((HEADS, num, HEAD_DIM), BF16, device),
        _empty((num, 1, HEAD_DIM), BF16, device),
        _empty((num, 1, HEAD_DIM), BF16, device),
        _empty((num, 1, HEAD_DIM), BF16, device),
        _empty((num, HEAD_DIM), BF16, device),
    ]


def _state(device="cpu"):
    caches = [
        _empty((PAGES, 16, 4, 2 * HEAD_DIM), torch.uint8, device),
        _empty((PAGES, 17, 4, HEAD_DIM), torch.uint8, device),
    ]
    extra = dict(
        dcp_rank=_empty((1,), I32, device),
        scale_cache=_empty((PAGES, 8, 128), torch.float32, device),
        hadamard=_empty((HEAD_DIM, HEAD_DIM), BF16, device),
    )
    return caches, _Metadata(device), extra


def test_off_builds_no_s1_op(ops):
    _, recorders, _ = ops
    assert len(recorders) == 2  # only the S1=48 variants built it


def test_s1_op_fake_schema(ops):
    _, recorders, _ = ops
    op = recorders[0].op
    assert len(op._opoverload._schema.returns) == 4
    with FakeTensorMode():
        caches, meta, extra = _state()
        q, k, v, iq, ik = _operands(24)
        outs = op(
            k, v, iq, ik, *caches, extra["scale_cache"], meta.seq_lens,
            meta.block_tables, meta.query_start_loc, meta.request_distribution,
            extra["dcp_rank"], q, extra["hadamard"],
        )  # fmt: skip
    assert outs[0].shape == caches[0].shape and outs[1].shape == caches[1].shape
    assert outs[2].shape == extra["scale_cache"].shape
    assert outs[3].shape == (24, HEADS * HEAD_DIM) and outs[3].dtype == BF16


def test_dcp_op_takes_s1_within_caps(ops):
    built, recorders, _ = ops
    rec = recorders[0]
    rec.calls.clear()
    for num in NUM_TOKENS:
        with FakeTensorMode():
            caches, meta, extra = _state()
            out = built[48](*_operands(num), *caches, meta, **extra)
        assert out.shape == (num, HEADS * HEAD_DIM)
    assert rec.calls == [8, 16, 24, 32, 40, 48]


def test_s1_keeps_placeholders(ops):
    built, recorders, _ = ops
    caches, meta, extra = _state("meta")

    def variant(s1):
        op = built[s1]

        def fn(qt, k, v, iq, ik):
            # q token-major as an argument (its token dim is dim 0, as the
            # helper marks it), head-major into the op as served.
            return op(qt.transpose(0, 1), k, v, iq, ik, *caches, meta, **extra)

        return fn

    recorders[0].calls.clear()
    recorders[1].calls.clear()
    assert_same_placeholders(
        {"S1=0": variant(0), "S1=48": variant(48), "S1-K": variant("48i")},
        lambda t: [_operands(t, "meta")[0].transpose(0, 1), *_operands(t, "meta")[1:]],
        NUM_TOKENS,
    )
    assert recorders[0].calls, "the S1 variant did not take the S1 op"
    assert recorders[1].calls, "the S1-K variant did not take the S1 op"


def test_s1k_takes_s1_within_caps(ops):
    """S1-K (TPU_MINIMAX_M3_S1_ATTN_INDEXER) keeps S1's routing and schema:
    the same op at T 8..48, the S1 output shape."""
    built, recorders, _ = ops
    rec = recorders[1]
    rec.calls.clear()
    for num in NUM_TOKENS:
        with FakeTensorMode():
            caches, meta, extra = _state()
            out = built["48i"](*_operands(num), *caches, meta, **extra)
        assert out.shape == (num, HEADS * HEAD_DIM)
    assert rec.calls == [8, 16, 24, 32, 40, 48]


# ------------------------------------------- rung 1: the o_proj epilogue
N_OUT = 6144


@pytest.fixture(scope="module")
def oproj_ops():
    """The 4-bit DCP-2 op with S1 at 48 rows, without and with the o_proj
    epilogue (TPU_MINIMAX_M3_S1_ATTN_OPROJ)."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    mp = pytest.MonkeyPatch()
    mp.setattr(dcp_mod, "get_dcp_group", lambda: _Group())
    mp.setattr(envs, "TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS", FUSED_MAX, raising=False)
    mp.setattr(envs, "TPU_MINIMAX_M3_S1_ATTN_FUSE", 48, raising=False)
    built = {}
    try:
        for i, on in enumerate((False, True)):
            mp.setattr(envs, "TPU_MINIMAX_M3_S1_ATTN_OPROJ", on, raising=False)
            built[on] = msa_ops.get_msa_dcp_op(
                SCALE * (1.5 + 0.125 * i), TOPK, 0, 1, 2, 2, fp4=True, decode_rows=8
            )
    finally:
        msa_ops.get_msa_dcp_op.cache_clear()
    yield built
    mp.undo()


def _o_proj_operands(device="cpu"):
    return (
        _empty((HEADS * HEAD_DIM, N_OUT), torch.float8_e4m3fn, device),
        _empty((N_OUT,), torch.float32, device),
    )


def test_oproj_modes_built(oproj_ops):
    assert oproj_ops[False].s1_oproj_modes == ()
    assert set(oproj_ops[True].s1_oproj_modes) == {"split", "bf16"}


@pytest.mark.parametrize("mode", ["split", "bf16"])
def test_oproj_returns_partial_within_caps(oproj_ops, mode):
    for num in NUM_TOKENS:
        with FakeTensorMode():
            caches, meta, extra = _state()
            w, s = _o_proj_operands()
            out = oproj_ops[True](
                *_operands(num), *caches, meta, **extra, o_proj=(w, s, mode)
            )
        want = N_OUT if num <= 48 else HEADS * HEAD_DIM
        assert out.shape == (num, want), (num, out.shape)


@pytest.mark.parametrize("mode", ["split", "bf16"])
def test_oproj_keeps_placeholders(oproj_ops, mode):
    """The attention side as attention.py runs it: without the epilogue the
    heads go through o_proj (here a torch stand-in on the same weight and
    scale) after the DCP op; with it the DCP op takes the weight and scale
    and returns the partial within the caps. The weight and scale are read
    in the same place of the input list either way."""
    caches, meta, extra = _state("meta")
    w, s = _o_proj_operands("meta")

    def variant(on):
        op = oproj_ops[on]

        def fn(qt, k, v, iq, ik):
            kw = {"o_proj": (w, s, mode)} if on else {}
            out = op(qt.transpose(0, 1), k, v, iq, ik, *caches, meta, **extra, **kw)
            if out.shape[-1] == N_OUT:
                return out
            return torch.matmul(out, w.to(BF16)) * s.to(BF16)

        return fn

    assert_same_placeholders(
        {"OPROJ=0": variant(False), "OPROJ=1": variant(True)},
        lambda t: [_operands(t, "meta")[0].transpose(0, 1), *_operands(t, "meta")[1:]],
        NUM_TOKENS,
    )


def test_s1_oproj_mode_mirrors_apply(monkeypatch):
    """quant.s1_oproj_mode picks the formula MiniMaxM3Mxfp8LinearMethod.apply
    runs at each row count (c4 / c16 envs: split up to 96 rows)."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import quant

    layer = torch.nn.Module()
    layer.quant_method = quant.MiniMaxM3Mxfp8LinearMethod.__new__(
        quant.MiniMaxM3Mxfp8LinearMethod
    )
    layer.weight = torch.nn.Parameter(
        _empty((HEADS * HEAD_DIM, N_OUT), torch.float8_e4m3fn), requires_grad=False
    )
    layer.bias = None
    layer.prefix = "model.layers.0.self_attn.o_proj"
    for name, value in (
        ("TPU_MINIMAX_M3_FP8_W8A8_MIN_ROWS", 0),
        ("TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS", 0),
        ("TPU_MINIMAX_M3_FP8_SPLIT_MIN_ROWS", 0),
        ("TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS", 96),
        ("TPU_MINIMAX_M3_FP8_SPLIT_BF16", False),
        ("TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM", True),
        ("TPU_MINIMAX_M3_FP8_CAST_MIN_ROWS", 1024),
    ):
        monkeypatch.setattr(envs, name, value, raising=False)
    assert quant.s1_oproj_mode(layer, 8) == "split"
    assert quant.s1_oproj_mode(layer, 48) == "split"
    assert quant.s1_oproj_mode(layer, 128) == "bf16"
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FP8_SPLIT_BF16", True)
    assert quant.s1_oproj_mode(layer, 8) is None


def test_attention_asks_for_epilogue_only_when_applicable(monkeypatch):
    """MiniMaxM3SparseAttention._s1_oproj_mode: off without the flag, without the
    DCP op's epilogues, under S2's o_proj mode, or (residual path) with the
    e4m3 rows of FUSED_RESIDUAL_AR_E4M3; else the apply / op_b formula."""
    from types import SimpleNamespace

    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import attention, quant

    monkeypatch.setattr(quant, "s1_oproj_mode", lambda layer, rows: "split")
    me = SimpleNamespace(
        dcp_size=2,
        msa_op=SimpleNamespace(s1_oproj_modes=("split", "bf16")),
        scale_cache=object(),
        o_proj=None,
    )
    mode = attention.MiniMaxM3SparseAttention._s1_oproj_mode
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_S1_ATTN_OPROJ", False, raising=False)
    assert mode(me, 8, True, False) is None
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_S1_ATTN_OPROJ", True, raising=False)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_E4M3", False, raising=False)
    assert mode(me, 8, True, False) == "split"
    assert mode(me, 8, False, True) == "bf16"
    assert mode(me, 8, False, False) is None
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_E4M3", True, raising=False)
    assert mode(me, 8, False, True) is None
    monkeypatch.setattr(attention, "_S2_MOVES_O_PROJ", True)
    assert mode(me, 8, True, False) is None
    monkeypatch.setattr(attention, "_S2_MOVES_O_PROJ", False)
    me.msa_op = SimpleNamespace()
    assert mode(me, 8, True, False) is None
