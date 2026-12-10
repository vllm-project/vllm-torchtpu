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
import contextlib
from typing import cast

import pytest
import torch

from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState


def test_local_suffix_update():
    retained: list[torch.Tensor] = []
    mask = TokenPaddingState(
        local_padding_mask=torch.zeros(8, dtype=torch.bool),
        retain_host=retained.append,
    )
    mask.update(3, 6)
    assert mask.get_local_padding_mask(6).tolist() == [
        False,
        False,
        False,
        True,
        True,
        True,
    ]
    assert retained[-1][:6].tolist() == [False, False, False, True, True, True]
    token_padding.set_padding_state(mask)
    try:
        token_padding.mark_padding(2, 2)
    finally:
        token_padding.set_padding_state(None)
    assert mask.get_local_padding_mask(8).sum().item() == 0
    assert len(retained) == 2 and retained[-1].sum().item() == 0


def test_dummy_batch_is_all_padding():
    state = TokenPaddingState(local_padding_mask=torch.zeros(8, dtype=torch.bool))
    state.update(0, 6)
    assert state.get_local_padding_mask(6).tolist() == [True] * 6


def test_zero_routing_weights_for_padding_zeroes_weights_keeps_ids(monkeypatch):
    provider = TokenPaddingState(local_padding_mask=torch.zeros(4, dtype=torch.bool))
    token_padding.set_padding_state(provider)

    class _FakeGroup:
        world_size = 1

    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group", lambda: _FakeGroup()
    )
    try:
        provider.update(1, 4)
        ids = torch.arange(8, dtype=torch.int32).reshape(4, 2)
        weights = torch.full((4, 2), 0.5)
        ids2, w2 = token_padding.zero_routing_weights_for_padding(ids, weights)
        # ids untouched everywhere; weights zeroed on padded rows only
        assert torch.equal(ids2, ids)
        assert w2[0].tolist() == [0.5, 0.5]
        assert float(w2[1:].abs().sum()) == 0.0
    finally:
        token_padding.set_padding_state(None)
    ids3, w3 = token_padding.zero_routing_weights_for_padding(ids, weights)
    assert ids3 is ids and w3 is weights


def test_zero_routing_weights_for_padding_dp_gather_rank_order(monkeypatch):
    # Rank-local mask [F, T]; fake DP group of 2 whose all_gather stacks
    # rank0 then rank1 masks -> gathered [F, T, T, F].
    provider = TokenPaddingState(local_padding_mask=torch.tensor([False, True]))
    token_padding.set_padding_state(provider)

    class _FakeGroup:
        world_size = 2

        @staticmethod
        def all_gather(t, dim=0):
            other = torch.tensor([1, 0], dtype=t.dtype)
            return torch.cat([t, other], dim=dim)

    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group", lambda: _FakeGroup()
    )
    try:
        ids = torch.arange(8, dtype=torch.int32).reshape(4, 2)
        weights = torch.full((4, 2), 0.5)
        ids2, w2 = token_padding.zero_routing_weights_for_padding(ids, weights)
        assert torch.equal(ids2, ids)
        # rows: rank0=[valid, pad], rank1=[pad, valid]
        assert w2[0].tolist() == [0.5, 0.5]
        assert float(w2[1].abs().sum()) == 0.0
        assert float(w2[2].abs().sum()) == 0.0
        assert w2[3].tolist() == [0.5, 0.5]
    finally:
        token_padding.set_padding_state(None)


def test_zero_routing_weights_for_padding_pcp_gather_rank_order(monkeypatch):
    # Rank-local mask [F, T]; fake PCP group of 2 whose all_gather stacks
    # rank0 then rank1 masks -> gathered [F, T, T, F].
    provider = TokenPaddingState(local_padding_mask=torch.tensor([False, True]))
    token_padding.set_padding_state(provider)

    class _FakeDpGroup:
        world_size = 1

    class _FakePcpGroup:
        world_size = 2

        @staticmethod
        def all_gather(t, dim=0):
            other = torch.tensor([1, 0], dtype=t.dtype)
            return torch.cat([t, other], dim=dim)

    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group", lambda: _FakeDpGroup()
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pcp_group", lambda: _FakePcpGroup()
    )
    try:
        ids = torch.arange(8, dtype=torch.int32).reshape(4, 2)
        weights = torch.full((4, 2), 0.5)
        ids2, w2 = token_padding.zero_routing_weights_for_padding(ids, weights)
        assert torch.equal(ids2, ids)
        # rows: rank0=[valid, pad], rank1=[pad, valid]
        assert w2[0].tolist() == [0.5, 0.5]
        assert float(w2[1].abs().sum()) == 0.0
        assert float(w2[2].abs().sum()) == 0.0
        assert w2[3].tolist() == [0.5, 0.5]
    finally:
        token_padding.set_padding_state(None)


def test_zero_routing_weights_for_padding_dp_and_pcp_gather_order(monkeypatch):
    provider = TokenPaddingState(local_padding_mask=torch.tensor([False]))
    token_padding.set_padding_state(provider)

    class _FakeDpGroup:
        world_size = 2

        @staticmethod
        def all_gather(t, dim=0):
            other = torch.tensor([1], dtype=t.dtype)
            return torch.cat([t, other], dim=dim)

    class _FakePcpGroup:
        world_size = 2

        @staticmethod
        def all_gather(t, dim=0):
            other = torch.tensor([1, 0], dtype=t.dtype)
            return torch.cat([t, other], dim=dim)

    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group", lambda: _FakeDpGroup()
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pcp_group", lambda: _FakePcpGroup()
    )
    try:
        ids = torch.arange(8, dtype=torch.int32).reshape(4, 2)
        weights = torch.full((4, 2), 0.5)
        ids2, w2 = token_padding.zero_routing_weights_for_padding(ids, weights)
        assert torch.equal(ids2, ids)
        assert w2[0].tolist() == [0.5, 0.5]
        assert float(w2[1].abs().sum()) == 0.0
        assert float(w2[2].abs().sum()) == 0.0
        assert w2[3].tolist() == [0.5, 0.5]
    finally:
        token_padding.set_padding_state(None)


def test_zero_routing_weights_for_padding_is_local_tensor(monkeypatch):
    provider = TokenPaddingState(local_padding_mask=torch.tensor([False, True]))
    token_padding.set_padding_state(provider)

    class _FakeGroup:
        world_size = 2

        @staticmethod
        def all_gather(t, dim=0):
            raise AssertionError(
                "all_gather should not be called when is_local_tensor=True"
            )

    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group", lambda: _FakeGroup()
    )
    try:
        ids = torch.arange(4, dtype=torch.int32).reshape(2, 2)
        weights = torch.full((2, 2), 0.5)
        ids2, w2 = token_padding.zero_routing_weights_for_padding(
            ids, weights, is_local_tensor=True
        )
        assert torch.equal(ids2, ids)
        assert w2[0].tolist() == [0.5, 0.5]
        assert float(w2[1].abs().sum()) == 0.0
    finally:
        token_padding.set_padding_state(None)


def test_mask_router_logits_for_padding():
    provider = TokenPaddingState(local_padding_mask=torch.zeros(4, dtype=torch.bool))
    token_padding.set_padding_state(provider)
    try:
        provider.update(1, 4)
        logits = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        masked = token_padding.mask_router_logits_for_padding(logits)
        assert torch.equal(masked[0], logits[0])
        assert torch.isnan(masked[1:]).all()
    finally:
        token_padding.set_padding_state(None)
    assert token_padding.mask_router_logits_for_padding(logits) is logits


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


def test_get_padding_mask_for_tokens_none_when_unset():
    token_padding.set_padding_state(None)
    assert token_padding.get_padding_mask_for_tokens(8, is_local_tensor=True) is None
    assert token_padding.get_padding_mask_for_tokens(8, is_local_tensor=False) is None


def test_get_padding_mask_for_tokens_local_and_dp_gather(monkeypatch):
    class _FakeDpGroup:
        def __init__(self, world_size: int, peer_masks: list[list[bool]] | None = None):
            self.world_size = world_size
            self._peer_masks = peer_masks

        def all_gather(self, t, dim=0):
            if self._peer_masks is None:
                raise AssertionError(
                    f"all_gather must not be called for world_size={self.world_size}"
                )
            assert t.dtype == torch.int8
            peers = [torch.tensor(m, dtype=t.dtype) for m in self._peer_masks]
            return torch.cat([t, *peers], dim=dim)

    pcp_single = _FakeDpGroup(1)
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.pcp.get_pcp_group", lambda: pcp_single
    )

    with _padding_state(max_tokens=8, valid=3, padded=4):
        dp2_no_call = _FakeDpGroup(2)
        monkeypatch.setattr(
            "vllm.distributed.parallel_state.get_dp_group", lambda: dp2_no_call
        )
        local = token_padding.get_padding_mask_for_tokens(4, is_local_tensor=True)
        assert local is not None
        assert local.dtype == torch.bool
        assert local.tolist() == [False, False, False, True]

        dp1 = _FakeDpGroup(1)
        monkeypatch.setattr("vllm.distributed.parallel_state.get_dp_group", lambda: dp1)
        single = token_padding.get_padding_mask_for_tokens(4, is_local_tensor=False)
        assert single is not None
        assert single.dtype == torch.bool
        assert single.tolist() == [False, False, False, True]

        dp2 = _FakeDpGroup(2, [[True, True, True, True]])
        monkeypatch.setattr("vllm.distributed.parallel_state.get_dp_group", lambda: dp2)
        gathered = token_padding.get_padding_mask_for_tokens(8, is_local_tensor=False)
        assert gathered is not None
        assert gathered.dtype == torch.bool
        assert gathered.tolist() == [
            False,
            False,
            False,
            True,
            True,
            True,
            True,
            True,
        ]


def _sequence_parallel_state(rank: int) -> TokenPaddingState:
    """A 12-row step with 7 valid rows, split over 4 TP ranks (3 rows each):
    rank 0 [F, F, F], rank 1 [F, F, F], rank 2 [F, T, T], rank 3 [T, T, T]."""
    state = TokenPaddingState.create(
        12, device="cpu", sequence_parallel_rank=rank, sequence_parallel_size=4
    )
    state.update(local_valid_tokens=7, local_padded_tokens=12)
    return state


@pytest.mark.parametrize(
    "rank, padded", [(0, [False] * 3), (2, [False, True, True]), (3, [True] * 3)]
)
def test_sequence_parallel_masks_this_rank_shard(rank, padded):
    """Both local-row maskers read this TP rank's rows of the step mask."""
    token_padding.set_padding_state(_sequence_parallel_state(rank))
    try:
        ids = torch.arange(6, dtype=torch.int32).reshape(3, 2)
        _, weights = token_padding.zero_routing_weights_for_padding(
            ids, torch.ones((3, 2)), is_local_tensor=True, is_sequence_parallel=True
        )
        logits = token_padding.mask_router_logits_for_padding(
            torch.ones((3, 2)), is_sequence_parallel=True
        )
    finally:
        token_padding.set_padding_state(None)
    assert (weights == 0).all(dim=1).tolist() == padded
    assert torch.isnan(logits).all(dim=1).tolist() == padded


def test_sequence_parallel_mask_is_one_graph_for_every_rank():
    """The rank is tensor data, so each TP rank compiles the same graph and
    graph fingerprint (a Python-int rank would bake a different slice into each)."""
    from vllm_torchtpu.compilation.graph_fingerprint import _graph_fingerprint

    graphs = []
    fingerprints = []

    def backend(gm, example_inputs):
        graphs.append(gm.code)
        fingerprints.append(_graph_fingerprint(gm))
        return gm.forward

    def masked_weights(ids, weights):
        return token_padding.zero_routing_weights_for_padding(
            ids, weights, is_local_tensor=True, is_sequence_parallel=True
        )[1]

    ids = torch.arange(6, dtype=torch.int32).reshape(3, 2)
    try:
        for rank, padded in ((0, [False] * 3), (2, [False, True, True])):
            token_padding.set_padding_state(_sequence_parallel_state(rank))
            torch._dynamo.reset()
            compiled = torch.compile(masked_weights, backend=backend, fullgraph=True)
            weights = compiled(ids, torch.ones((3, 2)))
            assert (weights == 0).all(dim=1).tolist() == padded
    finally:
        token_padding.set_padding_state(None)
        torch._dynamo.reset()
    assert len(graphs) == 2
    assert graphs[0] == graphs[1]
    assert fingerprints[0] is not None
    assert fingerprints[0] == fingerprints[1]


def test_sequence_parallel_mask_rejects_a_short_mask_and_a_missing_rank():
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.ones((4, 2))
    # 12 mask rows cannot cover 4 ranks * 4 rows: raise, do not read rank 0's rows.
    token_padding.set_padding_state(_sequence_parallel_state(1))
    try:
        with pytest.raises(ValueError, match="cannot cover"):
            token_padding.zero_routing_weights_for_padding(
                ids, weights, is_local_tensor=True, is_sequence_parallel=True
            )
        token_padding.set_padding_state(TokenPaddingState.create(16, device="cpu"))
        with pytest.raises(ValueError, match="sequence_parallel_rank"):
            token_padding.zero_routing_weights_for_padding(
                ids, weights, is_local_tensor=True, is_sequence_parallel=True
            )
    finally:
        token_padding.set_padding_state(None)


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
        assert calls == [8]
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


def _assert_dirty_skip_behavior() -> None:
    """Verify ``TokenPaddingState.update`` skips unchanged ranges cleanly."""
    state = TokenPaddingState.create(8, "cpu")

    state.update(3, 6)
    assert state.local_padding_mask.tolist() == [
        False,
        False,
        False,
        True,
        True,
        True,
        False,
        False,
    ]
    assert state._written == (3, 6)

    # Mutate sentinel in place: an identical update must skip host-to-device copy.
    state.local_padding_mask[0] = True
    state.update(3, 6)
    assert bool(state.local_padding_mask[0].item()) is True

    # A changed range rewrites the buffer.
    state.update(1, 4)
    assert state.local_padding_mask.tolist() == [
        False,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    assert state._written == (1, 4)

    # Equal-bounds updates share empty mask range (0, 0) and skip copy on
    # (6, 6) -> (2, 2).
    state.update(6, 6)
    assert state.local_padding_mask.sum().item() == 0
    assert state._written == (0, 0)
    state.local_padding_mask[7] = True
    state.update(2, 2)
    assert bool(state.local_padding_mask[7].item()) is True

    with pytest.raises(ValueError, match="non-negative"):
        state.update(-1, 4)
    with pytest.raises(ValueError, match="non-negative"):
        state.update(0, -1)
    with pytest.raises(ValueError, match="exceeds padding mask capacity"):
        state.update(2, 9)


def _assert_drop_padded_routes_behavior() -> None:
    """Verify ``drop_padded_routes`` masks padded rows locally and under SP."""
    num_tokens = 6
    valid_tokens = 2
    ids = torch.arange(num_tokens * 2, dtype=torch.int32).reshape(num_tokens, 2)
    weights = torch.full((num_tokens, 2), 0.5, dtype=torch.bfloat16)

    token_padding.set_padding_state(None)
    unchanged_ids, unchanged_weights = token_padding.drop_padded_routes(
        ids, weights, is_local_tensor=True
    )
    assert unchanged_ids is ids
    assert unchanged_weights is weights

    state = TokenPaddingState.create(num_tokens, "cpu")
    state.update(valid_tokens, num_tokens)
    token_padding.set_padding_state(state)
    try:
        dropped_ids, dropped_weights = token_padding.drop_padded_routes(
            ids, weights, is_local_tensor=True
        )
    finally:
        token_padding.set_padding_state(None)

    assert dropped_ids.dtype == ids.dtype
    assert dropped_weights.dtype == weights.dtype
    assert torch.equal(dropped_ids[:valid_tokens], ids[:valid_tokens])
    assert torch.equal(dropped_weights[:valid_tokens], weights[:valid_tokens])
    assert (dropped_ids[valid_tokens:] == -1).all().item()
    assert (dropped_weights[valid_tokens:] == 0).all().item()

    sp_ids = torch.arange(6, dtype=torch.int32).reshape(3, 2)
    sp_weights = torch.ones((3, 2), dtype=torch.bfloat16)
    for rank, expected_padded in (
        (0, [False, False, False]),
        (2, [False, True, True]),
        (3, [True, True, True]),
    ):
        token_padding.set_padding_state(_sequence_parallel_state(rank))
        try:
            shard_ids, shard_weights = token_padding.drop_padded_routes(
                sp_ids, sp_weights, is_local_tensor=True, is_sequence_parallel=True
            )
        finally:
            token_padding.set_padding_state(None)
        assert (shard_ids == -1).all(dim=1).tolist() == expected_padded
        assert (shard_weights == 0).all(dim=1).tolist() == expected_padded


def _assert_mark_padding_updates_active_state() -> None:
    """Verify ``mark_padding`` updates active state and is a no-op when unset."""
    token_padding.set_padding_state(None)
    token_padding.mark_padding(2, 6)

    state = TokenPaddingState.create(8, "cpu")
    token_padding.set_padding_state(state)
    try:
        token_padding.mark_padding(5, 8)
        assert state.get_local_padding_mask(8).tolist() == [False] * 5 + [True] * 3

        token_padding.mark_padding(0, 6)
        assert state.get_local_padding_mask(6).tolist() == [True] * 6
    finally:
        token_padding.set_padding_state(None)


def test_token_padding_dirty_skip_and_drop_padded_routes() -> None:
    """Verify dirty-skip, ``drop_padded_routes``, SP shards, and ``mark_padding``."""
    _assert_dirty_skip_behavior()
    _assert_drop_padded_routes_behavior()
    _assert_mark_padding_updates_active_state()


def test_token_padding_rejects_valid_gt_padded() -> None:
    """Verify TokenPaddingState.update raises when valid tokens exceed padded."""
    state = TokenPaddingState.create(8, "cpu")
    with pytest.raises(ValueError, match="local_valid_tokens"):
        state.update(5, 4)


class _FailOnceCopyTensor:
    """Tensor wrapper that fails its first ``copy_`` to verify retry atomicity."""

    def __init__(self, inner: torch.Tensor) -> None:
        """Wrap ``inner`` so the first ``copy_`` raises ``RuntimeError``."""
        self.inner = inner
        self.calls = 0

    @property
    def shape(self) -> torch.Size:
        """Return the underlying tensor shape."""
        return self.inner.shape

    def copy_(self, src: torch.Tensor, *, non_blocking: bool = False) -> torch.Tensor:
        """Fail on call 1 and delegate to ``inner.copy_`` on retry."""
        self.calls += 1
        if self.calls == 1:
            msg = "transient device copy failure"
            raise RuntimeError(msg)
        return self.inner.copy_(src, non_blocking=non_blocking)


def test_token_padding_update_retries_after_copy_failure() -> None:
    """Verify dirty-skip caches update strictly after ``copy_`` succeeds."""
    mask_wrap = _FailOnceCopyTensor(torch.zeros(8, dtype=torch.bool))
    state = TokenPaddingState(
        local_padding_mask=cast("torch.Tensor", mask_wrap),
    )
    with pytest.raises(RuntimeError, match="transient device copy failure"):
        state.update(2, 6)
    assert mask_wrap.inner.tolist() == [False] * 8
    assert state._written is None

    # Retry the exact same (2, 6): copy succeeds and commits _written.
    expected_calls = 2
    state.update(2, 6)
    assert mask_wrap.calls == expected_calls
    assert mask_wrap.inner.tolist() == [
        False,
        False,
        True,
        True,
        True,
        True,
        False,
        False,
    ]
    assert state._written == (2, 6)

    # Identical (2, 6) skips redundant copy once _written is committed.
    state.update(2, 6)
    assert mask_wrap.calls == expected_calls
