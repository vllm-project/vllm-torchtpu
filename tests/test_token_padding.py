from types import SimpleNamespace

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


@pytest.mark.parametrize("is_local_tensor", [False, True])
def test_zero_routing_weights_for_padding_gathers_a_drafter_mask_over_dp(
    monkeypatch, is_local_tensor
):
    """A draft forward's own mask covers this rank's rows. On the non-fused
    path the routing rows of a non-local tensor span every DP rank, so the
    mask is gathered in rank order, as the runner's mask is. A stale runner
    mask (all rows real, from the target step) must not be used."""
    stale = TokenPaddingState(local_padding_mask=torch.zeros(4, dtype=torch.bool))
    monkeypatch.setattr(token_padding, "_padding_state", stale)
    context = SimpleNamespace(additional_kwargs={})

    class _FakeGroup:
        world_size = 2

        @staticmethod
        def all_gather(t, dim=0):
            other = torch.tensor([1, 0], dtype=t.dtype)
            return torch.cat([t, other], dim=dim)

    monkeypatch.setattr(token_padding.envs, "TPU_MOE_SKIP_PADDED_TOKENS", True)
    monkeypatch.setattr(token_padding, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(token_padding, "get_forward_context", lambda: context)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group", lambda: _FakeGroup()
    )
    # This rank's draft rows: [real, padding].
    token_padding.mark_stage_padding(torch.tensor([0, 1, 1], dtype=torch.int32), 2)

    rows = 2 if is_local_tensor else 4
    ids = torch.zeros((rows, 2), dtype=torch.int32)
    _, weights = token_padding.zero_routing_weights_for_padding(
        ids, torch.full((rows, 2), 0.5), is_local_tensor=is_local_tensor
    )

    # Gathered: rank0 = [real, padding], rank1 = [padding, real].
    want = [0.5, 0.0] if is_local_tensor else [0.5, 0.0, 0.0, 0.5]
    assert weights[:, 0].tolist() == want


@pytest.mark.parametrize(("is_local_tensor", "rows"), [(True, 3), (False, 6)])
def test_zero_routing_weights_for_padding_ignores_a_mask_of_other_rows(
    monkeypatch, is_local_tensor, rows
):
    """A stage mask whose size does not match the routing rows (3 local rows,
    or 6 gathered over DP 2, against a 2-row mask) leaves the weights as they
    are instead of failing inside the MoE forward."""
    monkeypatch.setattr(token_padding, "_padding_state", None)
    context = SimpleNamespace(
        additional_kwargs={"token_padding_mask": torch.tensor([False, True])}
    )

    class _FakeGroup:
        world_size = 2

        @staticmethod
        def all_gather(t, dim=0):
            return torch.cat([t, t], dim=dim)

    monkeypatch.setattr(token_padding.envs, "TPU_MOE_SKIP_PADDED_TOKENS", True)
    monkeypatch.setattr(token_padding, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(token_padding, "get_forward_context", lambda: context)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group", lambda: _FakeGroup()
    )
    weights = torch.full((rows, 2), 0.5)

    _, out = token_padding.zero_routing_weights_for_padding(
        torch.zeros((rows, 2), dtype=torch.int32),
        weights,
        is_local_tensor=is_local_tensor,
    )

    assert out is weights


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


def test_local_padding_rows_reads_runner_mask_for_matching_rows():
    provider = TokenPaddingState(local_padding_mask=torch.zeros(8, dtype=torch.bool))
    token_padding.set_padding_state(provider)
    try:
        provider.update(3, 6)
        assert token_padding.local_padding_rows(6).tolist() == [
            False,
            False,
            False,
            True,
            True,
            True,
        ]
        assert token_padding.local_padding_rows(9) is None
    finally:
        token_padding.set_padding_state(None)
    assert token_padding.local_padding_rows(6) is None


@pytest.mark.parametrize(
    "stage_mask,expected",
    [
        (torch.tensor([False, True, True, True]), [False, True, True, True]),
        (torch.tensor([False, True]), None),
    ],
)
def test_local_padding_rows_prefers_the_stage_mask(monkeypatch, stage_mask, expected):
    provider = TokenPaddingState(local_padding_mask=torch.zeros(8, dtype=torch.bool))
    token_padding.set_padding_state(provider)
    context = SimpleNamespace(additional_kwargs={"token_padding_mask": stage_mask})
    monkeypatch.setattr(token_padding, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(token_padding, "get_forward_context", lambda: context)
    try:
        provider.update(3, 4)
        rows = token_padding.local_padding_rows(4)
        assert (rows if rows is None else rows.tolist()) == expected
    finally:
        token_padding.set_padding_state(None)


def _stage_metadata(query_start_loc, positions):
    return SimpleNamespace(
        query_start_loc=torch.tensor(query_start_loc, dtype=torch.int32),
        input_positions=positions,
    )


def _attn_context(metadata):
    return SimpleNamespace(
        additional_kwargs={},
        attn_metadata={"layer": metadata},
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_skip_switch_is_the_only_global_control(monkeypatch, enabled):
    provider = TokenPaddingState(local_padding_mask=torch.zeros(4, dtype=torch.bool))
    provider.update(1, 4)
    token_padding.set_padding_state(provider)
    context = _attn_context(
        _stage_metadata([0, 1, 1, 1], torch.zeros(4, dtype=torch.int32))
    )
    context.additional_kwargs = {
        "token_padding_mask": torch.tensor([False, True, True, True])
    }
    monkeypatch.setattr(token_padding.envs, "TPU_MOE_SKIP_PADDED_TOKENS", enabled)
    monkeypatch.setattr(token_padding, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(token_padding, "get_forward_context", lambda: context)
    try:
        rows = token_padding.local_padding_rows(4)
        assert rows.tolist() == [False, True, True, True] if enabled else rows is None
    finally:
        token_padding.set_padding_state(None)


@pytest.mark.parametrize(
    "valid_rows,expected",
    [
        (0, [True] * 4),
        (3, [False, False, False, True]),
        (4, [False] * 4),
    ],
)
def test_local_padding_rows_derives_the_mask_from_attention_metadata(
    monkeypatch, valid_rows, expected
):
    token_padding.set_padding_state(None)
    metadata = _stage_metadata(
        [0, valid_rows, valid_rows, valid_rows], torch.zeros(4, dtype=torch.int32)
    )
    monkeypatch.setattr(token_padding.envs, "TPU_MOE_SKIP_PADDED_TOKENS", True)
    monkeypatch.setattr(token_padding, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        token_padding, "get_forward_context", lambda: _attn_context(metadata)
    )
    rows = token_padding.local_padding_rows(4)
    assert rows.tolist() == expected
    assert rows.dtype == torch.bool


@pytest.mark.parametrize("enabled", [False, True])
def test_mark_stage_padding_gives_a_drafter_its_own_rows(monkeypatch, enabled):
    """A draft forward's metadata carries the target step's 32 positions, so
    no mask is derived from it; its own mask marks the rows past its 8 real
    ones."""
    token_padding.set_padding_state(None)
    qsl = [0, 4, 8, 8]
    context = _attn_context(_stage_metadata(qsl, torch.zeros(32, dtype=torch.int32)))
    monkeypatch.setattr(token_padding.envs, "TPU_MOE_SKIP_PADDED_TOKENS", enabled)
    monkeypatch.setattr(token_padding, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(token_padding, "get_forward_context", lambda: context)
    assert token_padding.local_padding_rows(16) is None

    token_padding.mark_stage_padding(torch.tensor(qsl, dtype=torch.int32), 16)

    rows = token_padding.local_padding_rows(16)
    assert (rows if rows is None else rows.tolist()) == (
        [False] * 8 + [True] * 8 if enabled else None
    )
    assert ("token_padding_mask" in context.additional_kwargs) is enabled


def test_local_padding_rows_refuses_a_sharded_stage(monkeypatch):
    token_padding.set_padding_state(None)
    metadata = _stage_metadata([0, 512], torch.zeros(2048, dtype=torch.int32))
    monkeypatch.setattr(token_padding.envs, "TPU_MOE_SKIP_PADDED_TOKENS", True)
    monkeypatch.setattr(token_padding, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        token_padding, "get_forward_context", lambda: _attn_context(metadata)
    )
    assert token_padding.local_padding_rows(512) is None


def test_local_padding_rows_without_attention_metadata_falls_back(monkeypatch):
    provider = TokenPaddingState(local_padding_mask=torch.zeros(4, dtype=torch.bool))
    provider.update(2, 4)
    token_padding.set_padding_state(provider)
    context = SimpleNamespace(additional_kwargs={}, attn_metadata=None)
    monkeypatch.setattr(token_padding.envs, "TPU_MOE_SKIP_PADDED_TOKENS", True)
    monkeypatch.setattr(token_padding, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(token_padding, "get_forward_context", lambda: context)
    try:
        rows = token_padding.local_padding_rows(4)
        assert rows.tolist() == [False, False, True, True]
    finally:
        token_padding.set_padding_state(None)


def _eplb_dropped_fill_rule(monkeypatch, masked: bool):
    """Dynamic EPLB treating padded rows as masked (or not), and a spy on the
    trace-time warning."""
    warnings = []
    monkeypatch.setattr(token_padding.expert_load, "padded_rows_masked", lambda: masked)
    monkeypatch.setattr(
        token_padding.logger, "warning_once", lambda msg, *args: warnings.append(args)
    )
    return warnings


def _forward_context(monkeypatch, context):
    monkeypatch.setattr(token_padding.envs, "TPU_MOE_SKIP_PADDED_TOKENS", True)
    monkeypatch.setattr(token_padding, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(token_padding, "get_forward_context", lambda: context)


def _unmarked_draft_context():
    # A draft forward that marked no mask of its own: the target step's 32
    # positions do not describe its 16 rows.
    return _attn_context(
        _stage_metadata([0, 4, 8, 8], torch.zeros(32, dtype=torch.int32))
    )


@pytest.mark.parametrize(
    ("masked", "counted", "warns"),
    [(True, True, True), (False, True, False), (True, False, False)],
    ids=["fill_rule_dropped", "fill_rule_kept", "layer_not_counted"],
)
def test_counted_rows_without_a_mask_warn_only_when_the_fill_rule_is_dropped(
    monkeypatch, masked, counted, warns
):
    token_padding.set_padding_state(None)
    warnings = _eplb_dropped_fill_rule(monkeypatch, masked)
    _forward_context(monkeypatch, _unmarked_draft_context())

    assert token_padding.local_padding_rows(16, counted=counted) is None
    assert warnings == ([("no mask describes its rows",)] if warns else [])


@pytest.mark.parametrize(
    ("context", "reason"),
    [
        (
            SimpleNamespace(
                additional_kwargs={"token_padding_mask": torch.tensor([False, True])}
            ),
            "its own mask has a different row count",
        ),
        # No attention metadata (a DBO ubatch past the list, for one) and no
        # runner mask: nothing marks the padded rows.
        (
            SimpleNamespace(additional_kwargs={}, attn_metadata=None),
            "no mask describes its rows",
        ),
    ],
    ids=["own_mask_of_other_rows", "no_metadata"],
)
def test_every_unmasked_counted_forward_warns(monkeypatch, context, reason):
    token_padding.set_padding_state(None)
    warnings = _eplb_dropped_fill_rule(monkeypatch, True)
    _forward_context(monkeypatch, context)

    assert token_padding.local_padding_rows(3, counted=True) is None
    assert warnings == [(reason,)]


def test_masked_counted_forwards_do_not_warn(monkeypatch):
    """A mask derived from the stage's metadata, and the runner's mask when
    the metadata gives none, both cover the rows."""
    warnings = _eplb_dropped_fill_rule(monkeypatch, True)
    token_padding.set_padding_state(None)
    _forward_context(
        monkeypatch,
        _attn_context(_stage_metadata([0, 3, 3, 3], torch.zeros(4, dtype=torch.int32))),
    )
    assert token_padding.local_padding_rows(4, counted=True).tolist() == [
        False,
        False,
        False,
        True,
    ]

    provider = TokenPaddingState(local_padding_mask=torch.zeros(4, dtype=torch.bool))
    provider.update(2, 4)
    token_padding.set_padding_state(provider)
    _forward_context(
        monkeypatch, SimpleNamespace(additional_kwargs={}, attn_metadata=None)
    )
    try:
        assert token_padding.local_padding_rows(4, counted=True).tolist() == [
            False,
            False,
            True,
            True,
        ]
    finally:
        token_padding.set_padding_state(None)
    assert warnings == []


@pytest.mark.parametrize("has_accumulator", [False, True])
def test_fused_moe_ep_counts_the_rows_of_a_layer_with_an_accumulator(
    monkeypatch, has_accumulator
):
    """`fused_moe_ep` asks for the padding mask as counted exactly when the
    layer hands it an expert-load accumulator, and masks the padded rows."""
    from vllm_torchtpu.layers.adapter import fused_moe_ep

    seen, logits_in = [], []

    def spy(num_rows, *, counted=False):
        seen.append((num_rows, counted))
        return torch.tensor([False, True])

    def op(hidden, w1, w2, s1, s2, router_logits, rank_buffer, *extra):
        logits_in.append(router_logits)
        return (hidden, extra[0] + 1) if extra else hidden

    monkeypatch.setattr(fused_moe_ep.token_padding, "local_padding_rows", spy)
    owner = SimpleNamespace(**{fused_moe_ep.FUSED_MOE_EP_OP_ATTR: op})
    load = torch.zeros(4, dtype=torch.int32) if has_accumulator else None
    hidden = torch.ones(2, 8)
    out = fused_moe_ep.fused_moe_ep(
        owner,
        hidden,
        torch.zeros(4, 8, 8),
        torch.zeros(4, 8, 8),
        torch.ones(4, 8),
        torch.ones(4, 8),
        torch.zeros(2, 4),
        expert_load=load,
    )

    assert out is hidden
    assert seen == [(2, has_accumulator)]
    assert torch.isinf(logits_in[0][1]).all() and not torch.isinf(logits_in[0][0]).any()
    if has_accumulator:
        assert load.tolist() == [1, 1, 1, 1]


def test_the_warning_compiles_with_a_dynamic_row_count(monkeypatch):
    """vLLM traces with a symbolic token count; the warning must not break the
    graph or fail to convert its arguments, and it fires during the trace."""
    token_padding.set_padding_state(None)
    warnings = _eplb_dropped_fill_rule(monkeypatch, True)
    _forward_context(monkeypatch, _unmarked_draft_context())

    def route(x):
        rows = token_padding.local_padding_rows(x.shape[0], counted=True)
        return x if rows is None else x.masked_fill(rows[:, None], 0)

    torch._dynamo.reset()
    compiled = torch.compile(route, backend="eager", fullgraph=True, dynamic=True)
    assert compiled(torch.ones(16, 4)).sum().item() == 64
    assert warnings == [("no mask describes its rows",)]
