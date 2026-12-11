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
"""TPU_MINIMAX_M3_MK_BACKBONE load-time restack (layers/adapter/mkb_layout.py)
on CPU: rows equal the originals bit for bit, the originals are gone from
their modules, every layer's operand comes from one stack, and the layer
operand is a slice of one table."""

import pytest
import torch

from vllm_torchtpu.layers.adapter import mkb_layout


@pytest.fixture(autouse=True)
def _reset():
    mkb_layout.reset()
    yield
    mkb_layout.reset()


class _Routed(torch.nn.Module):
    def __init__(self, seed: int, e: int = 3, h: int = 8, n: int = 6):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w13_weight = torch.nn.Parameter(
            torch.randint(0, 255, (e, h, 2 * n), generator=g, dtype=torch.uint8), requires_grad=False)
        self.w2_weight = torch.nn.Parameter(
            torch.randint(0, 255, (e, n, h), generator=g, dtype=torch.uint8), requires_grad=False)
        self.w13_weight_scale = torch.nn.Parameter(torch.randn(e, 2, 1, 2 * n, generator=g), requires_grad=False)
        self.w2_weight_scale = torch.nn.Parameter(torch.randn(e, 1, 1, h, generator=g), requires_grad=False)


def test_restack_rows_bitwise_and_originals_freed():
    layers = [_Routed(i) for i in range(5)]
    want = [{a: getattr(m, a).detach().clone() for a in mkb_layout.EP_ATTRS} for m in layers]
    mkb_layout.restack_ep(layers)
    for g, a in zip(mkb_layout.EP_GROUPS, mkb_layout.EP_ATTRS):
        s = mkb_layout.stack(g)
        assert s.shape == (5,) + tuple(want[0][a].shape)
        for r, m in enumerate(layers):
            assert torch.equal(s[r], want[r][a])
            assert not hasattr(m, a), f"{a} still held by layer {r}"
            assert a not in dict(m.named_parameters())
            assert mkb_layout.row(m, g) == r
    assert mkb_layout.ep_row(layers[3]) == 3
    # Every layer reads the same stack objects.
    ops = [mkb_layout.ep_operands(m) for m in layers]
    assert all(o[i] is ops[0][i] for o in ops for i in range(4))
    st = mkb_layout.stats()["groups"]
    assert set(st) == set(mkb_layout.EP_GROUPS)
    assert st["ep_w13"]["bytes"] == 5 * want[0]["w13_weight"].numel()


def test_unstacked_operands_are_the_layer_tensors():
    m = _Routed(0)
    assert mkb_layout.ep_row(m) is None
    ops = mkb_layout.ep_operands(m)
    assert all(o is getattr(m, a) for o, a in zip(ops, mkb_layout.EP_ATTRS))


def test_layer_id_is_a_slice_of_one_table():
    layers = [_Routed(i) for i in range(4)]
    mkb_layout.restack_ep(layers)
    ids = [mkb_layout.layer_id(r) for r in range(4)]
    assert [int(i.item()) for i in ids] == [0, 1, 2, 3]
    assert all(i.shape == (1,) and i.dtype == torch.int32 for i in ids)
    base = ids[0].untyped_storage().data_ptr()
    assert all(i.untyped_storage().data_ptr() == base for i in ids)


def test_restack_uses_put_once_per_layer_and_frees_in_order():
    layers = [_Routed(i) for i in range(3)]
    seen = []

    def put(stack, piece, r):
        # The previous layers' originals are already gone when row r is copied.
        assert all(not hasattr(m, "w13_weight") for m in layers[:r])
        assert all(hasattr(m, "w13_weight") for m in layers[r:])
        seen.append(r)
        stack[r].copy_(piece)
        return stack

    mkb_layout.restack("ep_w13", [(m, "w13_weight") for m in layers], put=put)
    assert seen == [0, 1, 2]


def test_restack_rejects_mismatch_dtype_and_twice():
    a, b = _Routed(0), _Routed(1, n=7)
    with pytest.raises(ValueError, match="first is"):
        mkb_layout.restack("ep_w13", [(a, "w13_weight"), (b, "w13_weight")])
    assert hasattr(a, "w13_weight"), "a refused restack must not free anything"
    with pytest.raises(ValueError, match="stack wants"):
        mkb_layout.restack("ep_w13s", [(a, "w13_weight_scale")], dtype=torch.bfloat16)
    mkb_layout.restack("ep_w13", [(a, "w13_weight")])
    with pytest.raises(AssertionError, match="twice"):
        mkb_layout.restack("ep_w13", [(_Routed(2), "w13_weight")])
