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
from torch.utils import _pytree as pytree

from tests.dispatch_test_utils import RecordOps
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


def test_update_skips_the_copy_only_when_counts_repeat():
    state = TokenPaddingState(local_padding_mask=torch.zeros(8, dtype=torch.bool))
    copies = []
    real_copy = state.local_padding_mask.copy_

    def counting_copy(src):
        copies.append(src.clone())
        return real_copy(src)

    state.local_padding_mask.copy_ = counting_copy
    # decode steps, an MTP rejection that shrinks the valid count, padding
    # bucket growth, then back to an earlier count pair
    steps = [(3, 4), (3, 4), (2, 4), (2, 4), (2, 8), (3, 4)]
    for valid, padded in steps:
        state.update(valid, padded)
        expected = torch.zeros(8, dtype=torch.bool)
        expected[valid:padded] = True
        assert torch.equal(state.local_padding_mask, expected)
    assert len(copies) == 4


def test_update_writes_the_zero_mask_once_across_unpadded_steps():
    """An unpadded step after another unpadded one leaves the mask as it is;
    the padded step after them still writes its own suffix."""
    state = TokenPaddingState.create(8, device="cpu")
    copies = []
    real_copy = state.local_padding_mask.copy_

    def counting_copy(src):
        copies.append(src.clone())
        return real_copy(src)

    state.local_padding_mask.copy_ = counting_copy
    writes = []
    for valid, padded in [(3, 6), (4, 4), (5, 5), (2, 6), (6, 6)]:
        before = len(copies)
        state.update(valid, padded)
        writes.append(len(copies) - before)
        expected = torch.zeros(8, dtype=torch.bool)
        expected[valid:padded] = True
        assert torch.equal(state.local_padding_mask, expected), (valid, padded)
    # (5, 5) follows the unpadded (4, 4), so it writes nothing.
    assert writes == [1, 1, 0, 1, 1]


class _DeviceOps(RecordOps):
    """RecordOps, keeping only the ops that read or write a tensor on
    `device_type`."""

    def __init__(self, device_type):
        super().__init__()
        self.device_type = device_type

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if any(
            isinstance(t, torch.Tensor) and t.device.type == self.device_type
            for t in pytree.tree_leaves((args, kwargs, out))
        ):
            self.ops.append(str(func.overloadpacket))
        return out


def test_update_only_uploads_and_copies_on_the_device():
    """update builds each mask and count on the host, uploads it and copies
    it into the state's tensors, and runs no other op on the device. On TPU
    any other device op runs as a program of its own, compiled the first time
    it runs, so an op that only some steps reach (such as the first unpadded
    step after a padded one) would compile after warmup. A meta device
    stands in for the TPU."""
    state = TokenPaddingState.create(8, device="meta", track_valid_tokens=True)
    with _DeviceOps("meta") as recorded:
        for valid, padded in [(0, 8), (3, 8), (8, 8), (5, 8), (6, 6), (2, 8)]:
            state.update(valid, padded)
    # The uploads (Tensor.to, and torch.tensor with a device) and the copies.
    assert set(recorded.ops) == {"aten._to_copy", "aten.copy_"}


def test_a_full_mask_cache_admits_a_new_pair_by_evicting_the_oldest(monkeypatch):
    """A count pair seen after the cache filled is cached too, so its next
    appearance reuses the device mask instead of uploading again."""
    monkeypatch.setattr(token_padding, "MASK_CACHE_SIZE", 2)
    monkeypatch.setattr(token_padding, "VALID_CACHE_SIZE", 2)
    state = TokenPaddingState(
        local_padding_mask=torch.zeros(8, dtype=torch.bool),
        local_valid_tokens=torch.zeros(1, dtype=torch.int32),
    )
    for counts in ((1, 4), (2, 4), (3, 4)):
        state.update(*counts)
    assert list(state._mask_cache) == [(2, 4), (3, 4)]
    assert list(state._valid_cache) == [2, 3]
    cached = state._mask_cache.get((3, 4))
    state.update(1, 2)
    state.update(3, 4)
    assert state._mask_cache.get((3, 4)) is cached
    assert (
        state.get_local_padding_mask(8).tolist() == [False] * 3 + [True] + [False] * 4
    )
    assert state.get_local_valid_tokens().tolist() == [3]


def test_the_valid_count_is_kept_for_the_step():
    state = TokenPaddingState.create(8, device="cpu", track_valid_tokens=True)
    assert token_padding.get_local_valid_tokens() is None
    with token_padding.use_padding_state(state):
        state.update(3, 8)
        assert token_padding.get_local_valid_tokens() is state.local_valid_tokens
        assert token_padding.get_local_valid_tokens().tolist() == [3]
        state.update(5, 8)
        assert state.get_local_valid_tokens().tolist() == [5]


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
    out = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    assert token_padding.retain_padding_graph_input(out) is out
    state = TokenPaddingState.create(4, device="cpu")
    with token_padding.use_padding_state(state):
        state.update(1, 4)
        kept = token_padding.retain_padding_graph_input(out)
    assert kept is not out
    assert torch.equal(kept, out)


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
        assert token_padding.get_local_valid_tokens() is None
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
            assert token_padding.get_local_valid_tokens() is None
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
