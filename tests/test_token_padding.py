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


def test_a_repeated_count_pair_skips_the_valid_count_copy():
    """The tracked count's synchronous copy runs only when the (valid,
    padded) counts change, including when only the padded count does."""
    state = TokenPaddingState.create(8, device="cpu", track_valid_tokens=True)
    copies = []
    real_copy = state.local_valid_tokens.copy_

    def counting_copy(src, **kwargs):
        copies.append(int(src[0]))
        return real_copy(src, **kwargs)

    state.local_valid_tokens.copy_ = counting_copy
    # decode steps, an MTP rejection that shrinks the valid count, padding
    # bucket growth with the same valid count, then an earlier pair
    steps = [(3, 4), (3, 4), (2, 4), (2, 4), (2, 8), (3, 4), (3, 4)]
    for valid, padded in steps:
        state.update(valid, padded)
        assert state.local_valid_tokens.tolist() == [valid]
    assert copies == [3, 2, 2, 3]


def test_the_valid_count_is_kept_for_the_step():
    state = TokenPaddingState.create(8, device="cpu", track_valid_tokens=True)
    assert token_padding.get_local_valid_tokens() is None
    with token_padding.use_padding_state(state):
        state.update(3, 8)
        assert token_padding.get_local_valid_tokens() is state.local_valid_tokens
        assert token_padding.get_local_valid_tokens().tolist() == [3]
        state.update(5, 8)
        assert state.get_local_valid_tokens().tolist() == [5]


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


def test_use_padding_state_binds_and_restores():
    outer = TokenPaddingState.create(4, device="cpu")
    inner = TokenPaddingState.create(4, device="cpu")
    token_padding.set_padding_state(outer)
    try:
        with token_padding.use_padding_state(inner):
            assert token_padding._padding_state is inner
            with token_padding.use_padding_state(None):
                assert token_padding._padding_state is None
            assert token_padding._padding_state is inner
        assert token_padding._padding_state is outer
        try:
            with token_padding.use_padding_state(inner):
                raise RuntimeError("loop graph failed")
        except RuntimeError:
            pass
        assert token_padding._padding_state is outer
    finally:
        token_padding.set_padding_state(None)


def test_retain_padding_graph_input_reads_the_mask_and_keeps_the_values():
    """With a padding state bound, the traced graph takes the state's mask
    buffer as an input and its output depends on it, so every compiled MoE
    graph keeps the buffer; the values are the output's, even where the
    mask is True. Without a state the output is returned as it is."""
    out = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    assert token_padding.retain_padding_graph_input(out) is out
    state = TokenPaddingState.create(4, device="cpu")
    graphs = []

    def capture(gm, example_inputs):
        graphs.append((gm, list(example_inputs)))
        return gm.forward

    compiled = torch.compile(
        token_padding.retain_padding_graph_input,
        backend=capture,
        fullgraph=True,
        dynamic=False,
    )
    torch._dynamo.reset()
    try:
        with token_padding.use_padding_state(state):
            # Every row is padding, so the mask's first element is True.
            state.update(0, 4)
            assert state.local_padding_mask[0]
            eager = token_padding.retain_padding_graph_input(out)
            kept = compiled(out)
    finally:
        torch._dynamo.reset()
    assert eager is not out and kept is not out
    assert torch.equal(eager, out) and torch.equal(kept, out)
    ((gm, inputs),) = graphs
    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    (mask,) = [
        node
        for node, value in zip(placeholders, inputs)
        if value is state.local_padding_mask
    ]
    (output,) = [node for node in gm.graph.nodes if node.op == "output"]
    reached, pending = set(), [output]
    while pending:
        node = pending.pop()
        if node not in reached:
            reached.add(node)
            pending.extend(node.all_input_nodes)
    assert mask in reached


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


def test_mask_padded_router_logits():
    """Padded rows at -inf, the rest unchanged; without a padding state the
    logits themselves. Local: this rank's own mask, no DP gather."""
    provider = TokenPaddingState(local_padding_mask=torch.zeros(4, dtype=torch.bool))
    token_padding.set_padding_state(provider)
    try:
        provider.update(1, 4)
        logits = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        masked = token_padding.mask_padded_router_logits(logits, is_local_tensor=True)
        assert torch.equal(masked[0], logits[0])
        assert torch.isneginf(masked[1:]).all()
    finally:
        token_padding.set_padding_state(None)
    assert token_padding.mask_padded_router_logits(logits) is logits


def test_mask_padded_router_logits_gathers_the_mask_over_dp(monkeypatch):
    """The default, DP-gathered mask, which the scores entry's apply() uses:
    rank-local mask [F, T] on a fake DP group of 2 whose all_gather stacks
    rank 0's then rank 1's [T, F], so rows 1 and 2 are padded."""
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
        logits = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        masked = token_padding.mask_padded_router_logits(logits)
        assert torch.equal(masked[[0, 3]], logits[[0, 3]])
        assert torch.isneginf(masked[[1, 2]]).all()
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


def test_padding_mask_for_passes_both_flags_on():
    """padding_mask_for is get_padding_mask_for_tokens with positional flags:
    a sequence-parallel local tensor gets this TP rank's shard, a plain local
    one the step's rows."""
    assert token_padding.padding_mask_for(3, True, True) is None
    token_padding.set_padding_state(_sequence_parallel_state(2))
    try:
        shard = token_padding.padding_mask_for(3, True, True)
        step = token_padding.padding_mask_for(12, True)
    finally:
        token_padding.set_padding_state(None)
    assert shard.tolist() == [False, True, True]
    assert step.tolist() == [False] * 7 + [True] * 5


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


@pytest.mark.parametrize("warmup", [True, False], ids=["warmup", "serving"])
def test_replicated_step_lifts_the_rank_only_in_the_warmup(monkeypatch, warmup):
    """In the warmup a replicated step's mask reads the TP rank, as a sliced
    step's does, so the two forms' traces lift the same buffers and the warmup
    can hand a bucket from one to the other; outside it the replicated graph
    takes no rank. The mask is the whole step's either way."""
    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.layers.adapter import sequence_parallel

    monkeypatch.setattr(shape_variants, "in_warmup", lambda: warmup)
    # A 6-row step with 4 valid rows, over 2 TP ranks; this is rank 1.
    state = TokenPaddingState.create(
        12, device="cpu", sequence_parallel_rank=1, sequence_parallel_size=2
    )
    state.update(local_valid_tokens=4, local_padded_tokens=6)
    lifted = []  # the graph inputs of each form, replicated first

    def backend(gm, example_inputs):
        lifted.append([n.name for n in gm.graph.nodes if n.op == "placeholder"])
        return gm.forward

    def masked(logits):
        return token_padding.mask_router_logits_for_padding(
            logits, is_sequence_parallel=True
        )

    rows = {False: 6, True: 3}  # replicated: the whole step; sliced: a shard
    padded = {False: [False] * 4 + [True] * 2, True: [False, True, True]}
    token_padding.set_padding_state(state)
    try:
        for active in (False, True):
            monkeypatch.setattr(sequence_parallel, "_ACTIVE", active)
            torch._dynamo.reset()
            compiled = torch.compile(masked, backend=backend, fullgraph=True)
            logits = compiled(torch.ones((rows[active], 2)))
            assert torch.isnan(logits).all(dim=1).tolist() == padded[active]
    finally:
        token_padding.set_padding_state(None)
        torch._dynamo.reset()

    def rank_inputs(names):
        return [name for name in names if "sequence_parallel_rank" in name]

    assert len(lifted) == 2, lifted
    replicated, sliced = (rank_inputs(names) for names in lifted)
    assert len(sliced) == 1, lifted
    assert replicated == (sliced if warmup else []), lifted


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


def test_a_sequence_parallel_valid_count_needs_the_rank():
    """`valid_tokens_for` counts this rank's shard under sequence-parallel
    MoE, so a state created without sequence_parallel_rank raises; the
    step's count without sequence parallelism is still read."""
    token_padding.set_padding_state(
        TokenPaddingState.create(128, "cpu", track_valid_tokens=True)
    )
    try:
        token_padding.mark_padding(80, 128)
        with pytest.raises(ValueError, match="sequence_parallel_rank"):
            token_padding.valid_tokens_for(64, is_sequence_parallel=True)
        assert token_padding.valid_tokens_for(64).tolist() == [80]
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


@pytest.mark.parametrize("track_valid_tokens", [False, True])
def test_padding_of_rows_has_no_valid_row_count(track_valid_tokens):
    """A valid-row count is a prefix of the step's rows; a selection has none:
    untracked stays None, a tracked count raises instead of dropping rows."""
    state = token_padding.TokenPaddingState.create(
        8, "cpu", track_valid_tokens=track_valid_tokens
    )
    token_padding.set_padding_state(state)
    try:
        state.update(3, 8)
        rows = torch.tensor([7, 0, 6, 1])
        with token_padding.padding_of_rows(lambda mask: mask[rows]):
            if track_valid_tokens:
                with pytest.raises(NotImplementedError, match="valid-row count"):
                    token_padding.get_local_valid_tokens()
            else:
                assert token_padding.get_local_valid_tokens() is None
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


def test_get_padding_mask_for_tokens_dp_sp_gathered_matches_dp_major_ep_order(
    monkeypatch,
):
    """At DP > 1 with SP=1 and is_local_tensor=False, get_padding_mask_for_tokens
    gathers each DP rank's full step mask across DP, matching DP-major EP gather."""
    # DP=2, TP=2, 2 tokens per TP rank -> 4 tokens per DP step -> 8 gathered rows.
    # DP0 valid=1 -> [F, T, T, T]; DP1 valid=2 -> [F, F, T, T].
    # Use sequence_parallel_rank=1 so an un-gathered _local_padding_mask call
    # returns rank 1's shard ([F, F, F, F]) instead of DP0's step mask.
    dp0_state = token_padding.TokenPaddingState.create(
        8, "cpu", sequence_parallel_rank=1, sequence_parallel_size=2
    )
    dp0_state.update(1, 4)
    token_padding.set_padding_state(dp0_state)

    class _FakeDpGroup:
        world_size = 2

        @staticmethod
        def all_gather(t, dim=0):
            assert t.dtype == torch.int8
            dp1_step = torch.tensor([0, 0, 1, 1], dtype=t.dtype)
            return torch.cat([t, dp1_step], dim=dim)

    class _FakePcpGroup:
        world_size = 1

    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group", lambda: _FakeDpGroup()
    )
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.pcp.get_pcp_group", lambda: _FakePcpGroup()
    )
    try:
        mask = token_padding.get_padding_mask_for_tokens(
            8, is_local_tensor=False, is_sequence_parallel=True
        )
        assert mask is not None
        assert mask.dtype == torch.bool
        assert mask.tolist() == [False, True, True, True, False, False, True, True]
    finally:
        token_padding.set_padding_state(None)


def _count_writes(monkeypatch, state):
    writes = []
    real_copy = state.local_padding_mask.copy_

    def counting_copy(src, **kwargs):
        writes.append(src.clone())
        return real_copy(src, **kwargs)

    monkeypatch.setattr(state.local_padding_mask, "copy_", counting_copy)
    return writes


def test_update_writes_only_changed_padded_rows(monkeypatch):
    """Only `update` writes the mask, so a repeat of the last padded row range
    writes nothing, with every shared feature at its default."""
    state = TokenPaddingState(local_padding_mask=torch.zeros(8, dtype=torch.bool))
    writes = _count_writes(monkeypatch, state)
    state.update(3, 6)
    state.update(3, 6)
    state.update(1, 4)
    state.update(3, 6)
    assert len(writes) == 3
    # No padded row: the same mask whatever the counts.
    state.update(6, 6)
    state.update(2, 2)
    state.update(4, 3)
    assert len(writes) == 4
    state.update(3, 6)
    assert len(writes) == 5
    assert (
        state.get_local_padding_mask(8).tolist()
        == [False] * 3 + [True] * 3 + [False] * 2
    )


def test_mark_padding_describes_a_draft_forward():
    """A drafter marks its own rows before it runs; the next target step's
    mark replaces them."""
    state = TokenPaddingState(local_padding_mask=torch.zeros(8, dtype=torch.bool))
    token_padding.set_padding_state(state)
    try:
        token_padding.mark_padding(5, 8)
        assert state.get_local_padding_mask(8).tolist() == [False] * 5 + [True] * 3
        token_padding.mark_padding(2, 6)
        assert state.get_local_padding_mask(8).tolist() == (
            [False] * 2 + [True] * 4 + [False] * 2
        )
    finally:
        token_padding.set_padding_state(None)


def test_local_valid_count_counts_unpadded_prefix():
    state = TokenPaddingState.create(16, device="cpu")
    token_padding.set_padding_state(state)
    try:
        state.update(local_valid_tokens=5, local_padded_tokens=8)
        count = token_padding.local_valid_count(8)
        assert count.shape == (1,) and count.dtype == torch.int32
        assert count.tolist() == [5]
        assert token_padding.local_valid_count(4).tolist() == [4]
        with (
            token_padding.padding_of_rows(
                lambda mask: mask[torch.tensor([7, 0, 6, 1])]
            ),
            pytest.raises(NotImplementedError, match="padding_of_rows"),
        ):
            token_padding.local_valid_count(4)
    finally:
        token_padding.set_padding_state(None)
    with pytest.raises(AssertionError, match="padding state"):
        token_padding.local_valid_count(4)


def test_the_valid_count_is_written_when_only_the_mask_write_is_skipped(
    monkeypatch,
):
    """With no padded row the mask repeats whatever the counts, so its write
    is skipped, but a tracked valid count still follows every change."""
    state = TokenPaddingState.create(8, device="cpu", track_valid_tokens=True)
    writes = _count_writes(monkeypatch, state)
    state.update(5, 5)
    assert len(writes) == 1
    assert state.local_valid_tokens.tolist() == [5]
    state.update(8, 8)
    assert len(writes) == 1
    assert state.local_valid_tokens.tolist() == [8]
    state.update(8, 8)
    state.update(3, 6)
    assert len(writes) == 2
    assert state.local_valid_tokens.tolist() == [3]
