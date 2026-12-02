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
"""tests/utils/placeholder_signature.py catches the warmup hand-over bugs.

Each case is one of the ways two traces of a compile range came to give a
subgraph different inputs: a buffer read earlier (a slice ahead of the op,
the Kernel A padding mask), two buffers that alias on one path only (a cached
tensor reused as a second buffer), and a structure that depends on the bucket.
"""

import pytest
import torch

from tests.utils.placeholder_signature import (
    assert_flag_keeps_placeholders,
    assert_same_placeholders,
    trace_placeholders,
)

H = 16

_lib = torch.library.Library("placeholder_signature_test", "DEF")
_lib.define("op(Tensor x, Tensor[] rest) -> Tensor")
_lib.define("cut(Tensor x) -> Tensor")


@torch.library.impl(_lib, "op", "CompositeExplicitAutograd")
def _op(x, rest):
    return x.clone()


@torch.library.impl(_lib, "cut", "CompositeExplicitAutograd")
def _cut(x):
    return x.clone()


OP = torch.ops.placeholder_signature_test.op


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.Parameter(torch.ones(H), requires_grad=False)
        self.gate = torch.nn.Parameter(torch.ones(4, H), requires_grad=False)
        self.bias = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
        self.w = torch.nn.Parameter(torch.ones(H, H), requires_grad=False)
        self.w2 = torch.nn.Parameter(torch.ones(H, H), requires_grad=False)


LAYER = Layer()
# The step's padding mask: a long-lived buffer, sliced per step.
MASK = torch.zeros(64, dtype=torch.bool)


def args(t):
    return (torch.ones(t, H), torch.ones(t, H))


def served(x, residual):
    """The reference: reads the norm, gate and bias, then slices the mask."""
    x = x * 1.0
    r = residual * 1.0
    n = LAYER.norm * 1.0
    g = LAYER.gate * 1.0
    b = LAYER.bias * 1.0
    valid = MASK[: x.shape[0]]
    return OP(x, [r, n, g, b, valid, LAYER.w])


def kernel_sliced(x, residual):
    """Bug 2's shape: the kernel path slices the mask before the op."""
    mask = MASK[: x.shape[0]]
    return OP(x, [residual, LAYER.norm, LAYER.gate, LAYER.bias, mask, LAYER.w])


def kernel_whole(x, residual):
    """Its fix: the whole buffer is an operand, its first use is the op."""
    return OP(x, [residual, LAYER.norm, LAYER.gate, LAYER.bias, MASK, LAYER.w])


def test_a_slice_ahead_of_the_op_moves_the_buffer():
    with pytest.raises(AssertionError, match="dtype=torch.bool"):
        assert_same_placeholders({"served": served, "kernel": kernel_sliced}, args)


def test_the_whole_buffer_keeps_the_served_order():
    traces = assert_same_placeholders({"served": served, "kernel": kernel_whole}, args)
    assert {t.num_tokens for t in traces} == {4, 8}
    (inputs,) = traces[0].subgraphs
    # The mask is read after the bias in both: the order is what is compared.
    kinds = [e[3] for e in inputs if e[2] == "Tensor"]
    assert kinds.index("torch.bool") > 3


def test_aliasing_on_one_path_only_is_caught():
    """INDEX_SPLIT's class: a cached tensor reused as the second buffer."""
    base = torch.ones(2 * H)
    first = base[:H]

    def with_second(second):
        def forward(x, residual):
            return OP(x, [first, second])

        return forward

    apart = with_second(torch.ones(H))
    together = with_second(base[H:])  # same storage as `first`
    # Same names, dtypes and shapes: only the aliasing differs.
    with pytest.raises(AssertionError, match=r"alias=3\) vs .*alias=2\)"):
        assert_same_placeholders({"apart": apart, "together": together}, args)


def test_swapped_weights_of_one_shape_are_caught():
    """Same dtypes and shapes, but the executable would read the wrong weight."""

    def gate_then_up(x, residual):
        return OP(x, [LAYER.norm * 1.0, LAYER.w, LAYER.w2])

    def up_then_gate(x, residual):
        return OP(x, [LAYER.norm * 1.0, LAYER.w2, LAYER.w])

    with pytest.raises(AssertionError, match="identity=param:"):
        assert_same_placeholders({"a": gate_then_up, "b": up_then_gate}, args)


def test_a_structure_that_depends_on_the_bucket_is_caught():
    def by_bucket(x, residual):
        if x.shape[0] > 4:
            return OP(x, [MASK, LAYER.norm])
        return OP(x, [LAYER.norm, MASK])

    with pytest.raises(AssertionError, match="@T=8 vs .*@T=4"):
        assert_same_placeholders({"model": by_bucket}, args, (4, 8))


def test_flag_off_and_on(monkeypatch):
    from vllm_torchtpu import envs

    def forward(x, residual):
        if getattr(envs, "TPU_PLACEHOLDER_SIGNATURE_TEST_FLAG", False):
            return kernel_sliced(x, residual)
        return kernel_whole(x, residual)

    with pytest.raises(AssertionError, match="TPU_PLACEHOLDER_SIGNATURE_TEST_FLAG"):
        assert_flag_keeps_placeholders(
            forward, args, "TPU_PLACEHOLDER_SIGNATURE_TEST_FLAG", monkeypatch
        )

    def harmless(x, residual):
        y = kernel_whole(x, residual)
        if getattr(envs, "TPU_PLACEHOLDER_SIGNATURE_TEST_FLAG", False):
            y = y * 2
        return y

    assert_flag_keeps_placeholders(
        harmless, args, "TPU_PLACEHOLDER_SIGNATURE_TEST_FLAG", monkeypatch
    )


def test_splitting_ops_compare_each_piecewise_subgraph():
    cut = torch.ops.placeholder_signature_test.cut

    def two_pieces(x, residual):
        y = cut(x * LAYER.norm)
        return OP(y, [MASK, residual])

    (trace,) = trace_placeholders(
        two_pieces,
        args,
        (4,),
        splitting_ops=["placeholder_signature_test::cut"],
    )
    assert len(trace.subgraphs) == 2
    # The second piece takes the first's output by position, not by name.
    assert trace.subgraphs[1][0][1] == "~"
