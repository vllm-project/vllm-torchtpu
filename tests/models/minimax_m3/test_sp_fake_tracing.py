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
"""The MiniMax-M3 sequence-parallel jax_ops (TPU_MINIMAX_M3_SP_*) as torch_tpu
``jax_op``s: their fakes fit the op schemas with a symbolic token count under
``FakeTensorMode`` and under ``torch.compile(fullgraph=True)`` over meta
tensors (as Dynamo runs them in the runner's warmup). Nothing lowers or runs."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    StatelessSymbolicContext,
)

pytest.importorskip("torch_tpu")

TP, HIDDEN, K, N = 4, 256, 128, 256
TOKENS = 64  # hint of the symbolic token count
E4M3, BF16, F32 = torch.float8_e4m3fn, torch.bfloat16, torch.float32
EPS = 1.25e-6  # unique op name in this file (torch's op registry)


def _sp_o_proj():
    from vllm_torchtpu.models.minimax_m3 import sp_o_proj

    return sp_o_proj


def _cases():
    """(name, op, args builder from the token count, expected outputs)."""
    from vllm_torchtpu.models.minimax_m3 import quant
    from vllm_torchtpu.models.minimax_m3.ops.sp_norm import (
        get_add_norm_quant_op,
        get_fp4_words_op,
    )

    sp = _sp_o_proj()
    e = torch.empty
    return {
        "quantize_rows_pow2": (
            sp._quantize_op,
            lambda t: [e((t, K), dtype=BF16)],
            lambda t: [((t, K), E4M3), ((t, 1), F32)],
        ),
        "quantize_rows_pow2_amax": (
            sp._quantize_amax_op,
            lambda t: [e((t, K), dtype=BF16), e((t, 1), dtype=F32)],
            lambda t: [((t, K), E4M3), ((t, 1), F32)],
        ),
        "o_proj_e4m3": (
            sp._o_proj_e4m3_op,
            lambda t: [
                e((TP, t, K), dtype=E4M3),
                e((TP, t, 1), dtype=F32),
                e((TP, K, N), dtype=E4M3),
                e((N,), dtype=BF16),
            ],
            lambda t: [((t, N), BF16)],
        ),
        "o_proj_e4m3_rotated": (
            sp._o_proj_e4m3_rotated_op,
            lambda t: [
                e((TP, t, K), dtype=E4M3),
                e((TP, t, 1), dtype=F32),
                e((1, 1), dtype=torch.int32),
                e((TP, K, N), dtype=E4M3),
                e((N,), dtype=BF16),
            ],
            lambda t: [((t, N), BF16)],
        ),
        "e4m3_rows_matmul": (
            quant._e4m3_matmul,
            lambda t: [
                e((t, HIDDEN), dtype=E4M3),
                e((t, 1), dtype=F32),
                e((HIDDEN, N), dtype=E4M3),
                e((N,), dtype=BF16),
            ],
            lambda t: [((t, N), BF16)],
        ),
        "add_norm_quant": (
            get_add_norm_quant_op(EPS),
            lambda t: [e((t, HIDDEN), dtype=BF16), e((t, HIDDEN), dtype=BF16), e((HIDDEN,), dtype=F32)],
            lambda t: [((t, HIDDEN), BF16), ((t, HIDDEN), E4M3), ((t, 1), F32)],
        ),
        "add_norm_quant_ep": (
            get_add_norm_quant_op(EPS, ep_rows=True),
            lambda t: [e((t, HIDDEN), dtype=BF16), e((t, HIDDEN), dtype=BF16), e((HIDDEN,), dtype=F32)],
            lambda t: [
                ((t, HIDDEN), BF16),
                ((t, HIDDEN), E4M3),
                ((t, 1), F32),
                ((t, HIDDEN // 128, 128), E4M3),
            ],
        ),
        "add_norm_rows": (
            get_add_norm_quant_op(EPS, res=False),
            lambda t: [e((t, HIDDEN), dtype=BF16), e((t, HIDDEN), dtype=BF16), e((HIDDEN,), dtype=F32)],
            lambda t: [((t, HIDDEN), E4M3), ((t, 1), F32)],
        ),
        "add_res": (
            get_add_norm_quant_op(EPS, rows=False),
            lambda t: [e((t, HIDDEN), dtype=BF16), e((t, HIDDEN), dtype=BF16), e((HIDDEN,), dtype=F32)],
            lambda t: [((t, HIDDEN), BF16)],
        ),
        "add_norm_quant_fp4": (
            get_add_norm_quant_op(EPS, fp4=True, res=False, rows=False),
            lambda t: [e((t, HIDDEN), dtype=BF16), e((t, HIDDEN), dtype=BF16), e((HIDDEN,), dtype=F32)],
            lambda t: [
                ((t // 2, HIDDEN // 4 + 128), torch.int32),
                ((t, 1), F32),
            ],
        ),
        "fp4_words": (
            get_fp4_words_op(),
            lambda t: [e((t // 2, HIDDEN // 4 + 128), dtype=torch.int32)],
            lambda t: [((t // 2 * 2, HIDDEN // 4), torch.int32)],
        ),
    }


def _outs(out):
    return list(out) if isinstance(out, (tuple, list)) else [out]


@pytest.mark.parametrize(
    "name",
    [
        "quantize_rows_pow2",
        "quantize_rows_pow2_amax",
        "o_proj_e4m3",
        "o_proj_e4m3_rotated",
        "e4m3_rows_matmul",
        "add_norm_quant",
        "add_norm_quant_ep",
        "add_norm_rows",
        "add_res",
        "add_norm_quant_fp4",
        "fp4_words",
    ],
)
def test_fake_symbolic(name):
    op, args, want = _cases()[name]
    mode = FakeTensorMode(shape_env=ShapeEnv())
    seed = mode.from_tensor(
        torch.empty(TOKENS),
        symbolic_context=StatelessSymbolicContext(dynamic_sizes=[DimDynamic.DYNAMIC]),
    )
    with mode:
        t = seed.shape[0]
        assert isinstance(t, torch.SymInt)
        outs = _outs(op(*[mode.from_tensor(a) for a in args(t)]))
    assert [(tuple(o.shape), o.dtype) for o in outs] == want(t)
    assert isinstance(outs[0].shape[0], torch.SymInt)


@pytest.mark.parametrize(
    "name",
    [
        "quantize_rows_pow2",
        "quantize_rows_pow2_amax",
        "o_proj_e4m3",
        "o_proj_e4m3_rotated",
        "e4m3_rows_matmul",
        "add_norm_quant",
        "add_norm_quant_ep",
        "add_norm_rows",
        "add_res",
        "add_norm_quant_fp4",
        "fp4_words",
    ],
)
def test_dynamo_meta(name):
    op, args, want = _cases()[name]
    meta = [a.to("meta") for a in args(TOKENS)]
    # The token dim: axis 1 of the [TP, T, ...] o_proj operands, else axis 0.
    for a in meta:
        if a.dim() >= 2 and a.is_floating_point():
            torch._dynamo.mark_dynamic(a, 1 if a.dim() == 3 else 0)
    torch._dynamo.reset()
    outs = _outs(torch.compile(lambda *xs: op(*xs), backend="eager", fullgraph=True)(*meta))
    assert [(tuple(o.shape), o.dtype) for o in outs] == want(TOKENS)


@pytest.mark.parametrize("kind", ["rows", "res"])
def test_blocks_op_fakes(kind):
    """The column-block variant (a list operand) under FakeTensorMode and
    Dynamo over meta, as the attention norm calls it."""
    from vllm_torchtpu.models.minimax_m3.ops.sp_norm import get_add_norm_quant_op

    flags = {"rows": dict(res=False), "res": dict(rows=False)}
    op = get_add_norm_quant_op(EPS, blocks=True, **flags[kind])

    def want(t):
        if kind == "rows":
            return [((t, HIDDEN), E4M3), ((t, 1), F32)]
        return [((t, HIDDEN), BF16)]

    def operands(t, make):
        quarter = HIDDEN // 4
        blocks = [make((t, quarter), BF16) for _ in range(4)]
        return make((t, HIDDEN), BF16), blocks, make((HIDDEN,), F32)

    mode = FakeTensorMode(shape_env=ShapeEnv())
    seed = mode.from_tensor(
        torch.empty(TOKENS),
        symbolic_context=StatelessSymbolicContext(dynamic_sizes=[DimDynamic.DYNAMIC]),
    )
    with mode:
        t = seed.shape[0]
        outs = _outs(op(*operands(t, lambda shape, dt: torch.empty(shape, dtype=dt))))
    assert [(tuple(o.shape), o.dtype) for o in outs] == want(t)

    def meta(shape, dt):
        x = torch.empty(shape, dtype=dt, device="meta")
        if x.dim() == 2:
            torch._dynamo.mark_dynamic(x, 0)
        return x

    torch._dynamo.reset()
    fn = torch.compile(lambda s, u, w: op(s, u, w), backend="eager", fullgraph=True)
    outs = _outs(fn(*operands(TOKENS, meta)))
    assert [(tuple(o.shape), o.dtype) for o in outs] == want(TOKENS)
