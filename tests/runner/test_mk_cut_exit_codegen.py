# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The cut step's exit (CutOp._exit) compiles under vLLM's piecewise split.

vLLM lays every item read of the split op's outputs (operator.getitem on them,
and on those reads) in the op's own submodule, and its code generation
(vllm/compilation/codegen.py) takes integer item reads only. Each exit form is
traced with dynamo behind a stand-in split op, split at it, the pieces between
split ops replaced by callables as VllmBackend compiles them, and the split
graph run through the code generation, which raises on a slice read.
"""

import pytest
import torch

from vllm_torchtpu.runner import mk_program as MP

split_graph = pytest.importorskip("vllm.compilation.backends").split_graph
generate_execution_code = pytest.importorskip(
    "vllm.compilation.codegen"
).generate_execution_code

OP = "mk_test_exit::cut_b16"
ROWS, HIDDEN, RANKS = 16, 256, 8


@torch.library.custom_op(OP, mutates_args=())
def _cut(xs: list[torch.Tensor]) -> list[torch.Tensor]:
    return [x.clone() for x in xs]


@_cut.register_fake
def _(xs):
    return [torch.empty_like(x) for x in xs]


def _cut_op(exit, pair_rows="share", cols=0, short=None):
    cut = MP.CutOp.__new__(MP.CutOp)
    cut.exit = exit
    cut.pair_rows = pair_rows
    cut.pair = ("upd", "res")
    cut.out_pos = {"upd": 0, "res": 1}
    cut.spec = {"rows": ROWS}
    cut.carried_short = short
    cut.carried_cols = cols
    cut.carried_width = HIDDEN
    cut.res_pos = 1
    return cut


def _bf16(*shape):
    return torch.randn(shape).to(torch.bfloat16)


# (cut op, operands): the carried gather's buffer (both parities where the
# exit reads parity 0) and the residual.
SHORT = {"n": 2, "nb": 1, "seg": 4, "members": 8}
CASES = {
    "pair_whole_cols": (
        _cut_op("pair", "whole", cols=4),
        [_bf16(2, HIDDEN // 128 * 4, 128), _bf16(ROWS, HIDDEN)],
    ),
    "pair_whole_short": (
        _cut_op("pair", "whole", short=SHORT),
        [
            torch.randint(0, 2**16, (2, 8 * 4, 128), dtype=torch.int32).view(
                torch.uint32
            ),
            _bf16(ROWS, HIDDEN),
        ],
    ),
    "pair_whole_plain": (
        _cut_op("pair", "whole"),
        [_bf16(2, ROWS, HIDDEN), _bf16(ROWS, HIDDEN)],
    ),
    "pair": (_cut_op("pair"), [_bf16(ROWS, HIDDEN), _bf16(ROWS, HIDDEN)]),
    "normed": (_cut_op("normed"), [_bf16(ROWS, HIDDEN), _bf16(ROWS, HIDDEN)]),
    "res": (_cut_op(None), [_bf16(ROWS, HIDDEN), _bf16(ROWS, HIDDEN)]),
}


@pytest.mark.parametrize("case", list(CASES))
def test_the_cut_exit_compiles_under_the_split(monkeypatch, case):
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed, "tensor_model_parallel_all_gather", lambda t, dim=0: t
    )
    cut, xs = CASES[case]
    graphs = []

    def capture(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    def step(a, b):
        outs = torch.ops.mk_test_exit.cut_b16([a, b])
        return cut._exit(outs, [a, b], ROWS // RANKS)

    torch._dynamo.reset()
    eager = step(*xs)
    traced = torch.compile(step, backend=capture, fullgraph=True)(*xs)
    assert len(graphs) == 1
    split_gm, items = split_graph(graphs[0], [OP])
    # As VllmBackend lays them: the pieces between split ops compiled (no
    # longer graph modules), the split op's own submodules inlined by the code
    # generation.
    for item in items:
        if not item.is_splitting_graph:
            split_gm.__dict__[item.submod_name] = item.graph.forward
    generate_execution_code(split_gm)
    for e, t in zip(
        eager if isinstance(eager, tuple) else (eager,),
        traced if isinstance(traced, tuple) else (traced,),
    ):
        # (bit for bit: the short form's planted words hold NaN patterns)
        assert torch.equal(e.view(torch.int16), t.view(torch.int16))


def test_the_column_blocks_read_their_rows():
    """The carried gather in column blocks gives back the rows _carried_lay
    laid, the rows past its T zero."""
    cut = _cut_op("pair", "whole", cols=4)
    rows = _bf16(3, HIDDEN)
    buf = cut._carried_lay(rows, torch.bfloat16)
    got = cut._carried_rows(buf, ROWS)
    assert got.shape == (ROWS, HIDDEN)
    assert torch.equal(got[:3], rows) and not got[3:].any()
