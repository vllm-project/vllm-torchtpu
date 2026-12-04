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
import pytest
import torch

from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState


def test_local_suffix_update():
    mask = TokenPaddingState(local_padding_mask=torch.zeros(8, dtype=torch.bool))
    mask.update(3, 6)
    assert mask.get_local_padding_mask(6).tolist() == [
        False,
        False,
        False,
        True,
        True,
        True,
    ]
    mask.update(2, 2)
    assert mask.get_local_padding_mask(8).sum().item() == 0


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


def test_valid_tokens_allocation_is_gated_by_track_valid_tokens():
    state_off = TokenPaddingState.create(8, "cpu")
    assert state_off.local_valid_tokens is None
    token_padding.set_padding_state(state_off)
    try:
        state_off.update(3, 8)
        assert state_off.local_valid_tokens is None
        assert token_padding.get_local_valid_tokens() is None
    finally:
        token_padding.set_padding_state(None)

    state_on = TokenPaddingState.create(8, "cpu", track_valid_tokens=True)
    assert state_on.local_valid_tokens is not None
    assert state_on.local_valid_tokens.shape == (1,)
    assert state_on.local_valid_tokens.dtype == torch.int32
    token_padding.set_padding_state(state_on)
    try:
        state_on.update(5, 8)
        count = token_padding.get_local_valid_tokens()
        assert count is state_on.local_valid_tokens
        assert count is not None and count.tolist() == [5]
        state_on.update(0, 8)
        assert count.tolist() == [0]
    finally:
        token_padding.set_padding_state(None)
    assert token_padding.get_local_valid_tokens() is None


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


def test_mask_has_spare_rows_that_are_never_padding():
    # Spare rows past the largest bucket: slicing the mask at the largest
    # bucket never takes the whole buffer.
    max_tokens = 256
    state = TokenPaddingState.create(max_tokens, device=torch.device("cpu"))
    assert state.local_padding_mask.shape == (max_tokens + token_padding._SPARE_ROWS,)
    state.update(max_tokens - 3, max_tokens)
    assert not state.local_padding_mask[max_tokens:].any()
    mask = state.get_local_padding_mask(max_tokens)
    assert mask.shape == (max_tokens,) and mask.sum() == 3
    # A view strictly inside the buffer, even at the largest bucket.
    assert mask.numel() < state.local_padding_mask.numel()


def test_largest_step_is_stored_on_the_state():
    """`create` records the largest step; a constructor-built state (no
    spare rows) takes its whole mask, so the sequence-parallel check is not
    128 rows short, and a step longer than the largest one is refused
    instead of spilling into the spare rows."""
    state = TokenPaddingState.create(256, device=torch.device("cpu"))
    assert state.max_local_tokens == 256
    with pytest.raises(ValueError, match="exceeds the largest step"):
        state.update(0, 257)

    plain = TokenPaddingState(
        local_padding_mask=torch.zeros(8, dtype=torch.bool),
        sequence_parallel_rank=torch.tensor([1]),
        sequence_parallel_size=2,
    )
    assert plain.max_local_tokens == 8
    plain.update(6, 8)
    assert token_padding._local_padding_mask(plain, 4, True).tolist() == [
        False,
        False,
        True,
        True,
    ]


def test_compiled_mask_slice_keeps_one_graph_across_buckets():
    # The profile run comes first at the largest bucket; smaller buckets must
    # reuse the same dynamic graph under fullgraph compilation.
    from torch._dynamo.testing import CompileCounter

    max_tokens = 256
    state = TokenPaddingState.create(max_tokens, device=torch.device("cpu"))

    def zero_padding(x):
        mask = state.get_local_padding_mask(x.shape[0])
        return x.masked_fill(mask[:, None], 0.0)

    counter = CompileCounter()
    compiled = torch.compile(zero_padding, backend=counter, fullgraph=True)
    for n in (max_tokens, 128, 64, 192):
        x = torch.ones(n, 4)
        torch._dynamo.mark_dynamic(x, 0)
        state.update(n - 3, n)
        out = compiled(x)
        assert out[n - 3 :].sum() == 0 and out[: n - 3].sum() == (n - 3) * 4
    assert counter.frame_count == 1


def test_padding_of_rows_sees_the_selected_rows():
    from vllm_torchtpu.layers.adapter import token_padding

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


def test_padding_reuse_skips_unchanged_updates(monkeypatch):
    from vllm_torchtpu import model_features
    from vllm_torchtpu.layers.adapter import token_padding

    assert not token_padding.TokenPaddingState.create(8, "cpu").reuse
    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(token_padding_reuse=True),
    )
    state = token_padding.TokenPaddingState.create(8, "cpu")
    assert state.reuse
    state.update(5, 8)
    state.local_padding_mask.fill_(False)
    state.update(5, 8)  # unchanged rows: no rewrite
    assert not state.local_padding_mask.any()
    state.update(6, 8)
    assert state.local_padding_mask[:8].tolist() == [False] * 6 + [True] * 2
