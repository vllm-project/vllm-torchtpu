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
"""Main's test cases for `test_token_padding.py` that the submitted version
of that file does not carry.

Kept beside it unchanged (both sides kept); the helpers and imports are main's.
"""

import contextlib

import pytest
import torch

from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState


@contextlib.contextmanager
def _padding_state(
    max_tokens: int = 8,
    *,
    valid: int | None = None,
    padded: int = 8,
):
    state = TokenPaddingState.create(max_tokens, "cpu")
    if valid is not None:
        state.update(valid, padded)
    token_padding.set_padding_state(state)
    try:
        yield state
    finally:
        token_padding.set_padding_state(None)


def _sequence_parallel_state(rank: int) -> TokenPaddingState:
    """A 12-row step with 7 valid rows, split over 4 TP ranks (3 rows each):
    rank 0 [F, F, F], rank 1 [F, F, F], rank 2 [F, T, T], rank 3 [T, T, T]."""
    state = TokenPaddingState.create(
        12, device="cpu", sequence_parallel_rank=rank, sequence_parallel_size=4
    )
    state.update(local_valid_tokens=7, local_padded_tokens=12)
    return state


def test_padding_of_rows_sees_the_selected_rows():
    state = token_padding.TokenPaddingState.create(8, "cpu")
    token_padding.set_padding_state(state)
    try:
        state.update(5, 8)
        rows = torch.tensor([7, 0, 6, 1])
        with token_padding.padding_of_rows(lambda mask: mask[rows]):
            inner = token_padding._padding_state.get_local_padding_mask(4)
            assert inner.tolist() == [True, False, True, False]
        assert token_padding._padding_state is state
    finally:
        token_padding.set_padding_state(None)


def test_padding_of_rows_nested_maps_the_outer_rows():
    state = token_padding.TokenPaddingState.create(8, "cpu")
    token_padding.set_padding_state(state)
    try:
        state.update(5, 8)
        outer = torch.tensor([7, 0, 6, 1])
        inner = torch.tensor([1, 2])
        with token_padding.padding_of_rows(lambda mask: mask[outer]):
            with token_padding.padding_of_rows(lambda mask: mask[inner]):
                got = token_padding._padding_state.get_local_padding_mask(2)
                assert got.tolist() == [False, True]
            got = token_padding._padding_state.get_local_padding_mask(4)
            assert got.tolist() == [True, False, True, False]
        assert token_padding._padding_state is state
    finally:
        token_padding.set_padding_state(None)


def test_padding_of_rows_returns_selected_padding_mask():
    """get_padding_mask_for_tokens sees the selected rows' padding mask."""
    state = token_padding.TokenPaddingState.create(8, "cpu")
    token_padding.set_padding_state(state)
    try:
        state.update(3, 8)
        rows = torch.tensor([7, 0, 6, 1])
        with token_padding.padding_of_rows(lambda mask: mask[rows]):
            mask = token_padding.get_padding_mask_for_tokens(4, is_local_tensor=True)
            assert mask is not None
            assert mask.tolist() == [True, False, True, False]
    finally:
        token_padding.set_padding_state(None)


def test_padding_of_rows_masks_routing_of_the_selected_rows():
    state = token_padding.TokenPaddingState.create(8, "cpu")
    token_padding.set_padding_state(state)
    try:
        state.update(5, 8)
        rows = torch.tensor([7, 0, 6, 1])
        ids = torch.zeros(4, 2, dtype=torch.int32)
        weights = torch.ones(4, 2)
        with token_padding.padding_of_rows(lambda mask: mask[rows]):
            _, w = token_padding.zero_routing_weights_for_padding(
                ids, weights, is_local_tensor=True
            )
            logits = token_padding.mask_router_logits_for_padding(torch.ones(4, 3))
        assert w.sum(dim=1).tolist() == [0.0, 2.0, 0.0, 2.0]
        assert torch.isnan(logits[:, 0]).tolist() == [True, False, True, False]
    finally:
        token_padding.set_padding_state(None)


def test_padding_of_rows_rejects_sequence_parallel_moe():
    state = token_padding.TokenPaddingState.create(
        8, "cpu", sequence_parallel_rank=0, sequence_parallel_size=2
    )
    token_padding.set_padding_state(state)
    try:
        state.update(5, 8)
        rows = torch.tensor([7, 0, 6, 1])
        with token_padding.padding_of_rows(lambda mask: mask[rows]):
            with pytest.raises(NotImplementedError, match="Sequence-parallel"):
                token_padding.zero_routing_weights_for_padding(
                    torch.zeros(2, 2, dtype=torch.int32),
                    torch.ones(2, 2),
                    is_local_tensor=True,
                    is_sequence_parallel=True,
                )
            with pytest.raises(NotImplementedError, match="Sequence-parallel"):
                token_padding.zero_routing_weights_for_padding(
                    torch.zeros(4, 2, dtype=torch.int32),
                    torch.ones(4, 2),
                    is_local_tensor=False,
                    is_sequence_parallel=True,
                )
            with pytest.raises(NotImplementedError, match="Sequence-parallel"):
                token_padding.mask_router_logits_for_padding(
                    torch.ones(2, 3), is_sequence_parallel=True
                )
    finally:
        token_padding.set_padding_state(None)


def test_moe_tp_decode_rejects_padding_of_rows():
    """The decode kernel reads the mask as a valid prefix (n_valid rows)."""
    from vllm_torchtpu.layers.adapter import moe_tp_decode

    state = token_padding.TokenPaddingState.create(8, "cpu")
    token_padding.set_padding_state(state)
    try:
        rows = torch.tensor([7, 0, 6, 1])
        with (
            token_padding.padding_of_rows(lambda mask: mask[rows]),
            pytest.raises(NotImplementedError, match="padding_of_rows"),
        ):
            moe_tp_decode.moe_tp_decode_forward(
                None, None, torch.zeros(4, 2), torch.zeros(4, 3)
            )
    finally:
        token_padding.set_padding_state(None)


def test_padding_of_rows_without_padding_state_is_a_no_op():
    """The default path (no padding state): nothing is wrapped or masked."""
    token_padding.set_padding_state(None)
    weights = torch.ones(4, 2)
    with token_padding.padding_of_rows(lambda mask: mask[torch.tensor([1, 0])]):
        assert token_padding._padding_state is None
        _, w = token_padding.zero_routing_weights_for_padding(
            torch.zeros(4, 2, dtype=torch.int32), weights, is_local_tensor=True
        )
        logits = token_padding.mask_router_logits_for_padding(torch.ones(4, 3))
        assert (
            token_padding.get_padding_mask_for_tokens(4, is_local_tensor=True) is None
        )
    assert w is weights
    assert not torch.isnan(logits).any()
    assert token_padding._padding_state is None


def test_padding_of_rows_does_not_call_select_unless_the_mask_is_read():
    state = token_padding.TokenPaddingState.create(8, "cpu")
    token_padding.set_padding_state(state)
    calls = []

    def select(mask):
        calls.append(mask.shape[0])
        return mask[torch.tensor([7, 0])]

    try:
        state.update(5, 8)
        with token_padding.padding_of_rows(select):
            assert calls == []
            token_padding._padding_state.get_local_padding_mask(2)
        # select gets the whole buffer, not the step's rows.
        assert calls == [state.local_padding_mask.shape[0]]
    finally:
        token_padding.set_padding_state(None)


def test_padding_of_rows_restores_the_state_when_the_body_raises():
    state = token_padding.TokenPaddingState.create(8, "cpu")
    token_padding.set_padding_state(state)
    try:
        with (
            pytest.raises(RuntimeError, match="body failed"),
            token_padding.padding_of_rows(lambda mask: mask[torch.tensor([1])]),
        ):
            assert token_padding._padding_state is not state
            raise RuntimeError("body failed")
        assert token_padding._padding_state is state
    finally:
        token_padding.set_padding_state(None)


def test_padding_of_rows_under_torch_compile_fullgraph():
    """Dynamo traces the swap of the module-global state and its restore."""
    state = token_padding.TokenPaddingState.create(8, "cpu")
    token_padding.set_padding_state(state)
    rows = torch.tensor([7, 0, 6, 1])

    def forward(ids, weights):
        with token_padding.padding_of_rows(lambda mask: mask[rows]):
            _, w = token_padding.zero_routing_weights_for_padding(
                ids, weights, is_local_tensor=True
            )
        return w

    try:
        state.update(5, 8)
        torch._dynamo.reset()
        compiled = torch.compile(forward, backend="eager", fullgraph=True)
        w = compiled(torch.zeros(4, 2, dtype=torch.int32), torch.ones(4, 2))
        assert w.sum(dim=1).tolist() == [0.0, 2.0, 0.0, 2.0]
        assert token_padding._padding_state is state
    finally:
        torch._dynamo.reset()
        token_padding.set_padding_state(None)
