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
"""Unit tests for opt-in ForwardContext.is_padding built from query_start_loc."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.additional_config_flags import MOE_DEVICE_PADDING_MASK_KEY
from vllm_torchtpu.layers.adapter import moe_tp_decode, token_padding
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


@contextlib.contextmanager
def _forward_is_padding(monkeypatch, is_padding: torch.Tensor | None):
    import vllm.forward_context as fc_mod

    ctx = SimpleNamespace(is_padding=is_padding)
    monkeypatch.setattr(fc_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fc_mod, "get_forward_context", lambda: ctx)
    yield


def _attn_meta(
    qsl: list[int],
    *,
    use_pcp_streaming: bool = False,
    pcp_metadata: object | None = None,
) -> AttentionMetadata:
    return AttentionMetadata(
        input_positions=None,
        query_start_loc=torch.tensor(qsl, dtype=torch.int32),
        use_pcp_streaming=use_pcp_streaming,
        pcp_metadata=pcp_metadata,  # type: ignore[arg-type]
    )


def _device_state(
    max_tokens: int,
    *,
    sp_rank: int | None = None,
    tp_size: int = 1,
    retain_calls: list[torch.Tensor] | None = None,
) -> token_padding.TokenPaddingState:
    state = token_padding.TokenPaddingState.create(
        max_tokens,
        torch.device("cpu"),
        sequence_parallel_rank=sp_rank,
        sequence_parallel_size=tp_size,
        retain_host=None if retain_calls is None else retain_calls.append,
        use_device_qsl_mask=True,
    )

    def _fail_copy(*_args, **_kwargs):
        raise AssertionError("unexpected H2D copy on local_padding_mask")

    state.local_padding_mask.copy_ = _fail_copy  # type: ignore[method-assign]
    return state


def test_device_qsl_key_not_hash_ignored() -> None:
    assert MOE_DEVICE_PADDING_MASK_KEY not in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


def test_device_qsl_update_skips_h2d_and_retain_host() -> None:
    retained: list[torch.Tensor] = []
    state = _device_state(16, retain_calls=retained)
    state.update(3, 16)
    token_padding.set_padding_state(state)
    try:
        token_padding.mark_padding(5, 16)
    finally:
        token_padding.set_padding_state(None)
    assert retained == []


@pytest.mark.parametrize(
    "sp_rank,tp_size,qsl,padded",
    [
        (None, 1, [0, 4, 7, 10, 10], 16),
        (0, 4, [0, 3, 6, 6], 16),
        (1, 4, [0, 3, 6, 6], 16),
        (2, 4, [0, 3, 6, 6], 16),
        (3, 4, [0, 3, 6, 6], 16),
        # Active step shorter than padded bucket (profiling / real step).
        (None, 1, [0, 1, 2, 3, 4], 16),
    ],
)
def test_device_qsl_padding_mask_sp_and_non_sp(
    monkeypatch, sp_rank, tp_size, qsl, padded
) -> None:
    is_sp = sp_rank is not None
    state = _device_state(padded, sp_rank=sp_rank, tp_size=tp_size)
    token_padding.set_padding_state(state)

    # Include a non-AttentionMetadata entry first to verify isinstance filtering.
    meta = {
        "empty_meta": SimpleNamespace(query_start_loc=torch.tensor([99])),
        "layer0": _attn_meta(qsl),
    }

    class _SingleRankGroup:
        world_size = 1

    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group",
        lambda: _SingleRankGroup(),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.pcp.get_pcp_group",
        lambda: _SingleRankGroup(),
    )

    try:
        is_padding = token_padding.build_device_padding_mask(meta, padded, state=state)
        assert is_padding is not None
        with _forward_is_padding(monkeypatch, is_padding):
            local_rows = padded // tp_size
            ids = torch.zeros((local_rows, 2), dtype=torch.int32)
            weights = torch.full((local_rows, 2), 0.5, dtype=torch.float32)
            logits = torch.ones((local_rows, 3), dtype=torch.float32)

            _, out_weights = token_padding.zero_routing_weights_for_padding(
                ids,
                weights.clone(),
                is_local_tensor=is_sp,
                is_sequence_parallel=is_sp,
            )
            out_logits = token_padding.mask_router_logits_for_padding(
                logits.clone(),
                is_sequence_parallel=is_sp,
            )

            start = (sp_rank or 0) * local_rows
            is_pad = torch.arange(start, start + local_rows) >= qsl[-1]
            expected_weights = torch.where(
                is_pad[:, None], torch.zeros_like(weights), weights
            )
            assert torch.equal(out_weights, expected_weights)
            assert torch.isnan(out_logits).all(dim=1).tolist() == is_pad.tolist()
    finally:
        token_padding.set_padding_state(None)


def test_device_qsl_dp_gather_non_local(monkeypatch) -> None:
    state = _device_state(4)
    token_padding.set_padding_state(state)

    class _FakeDpGroup:
        world_size = 2

        @staticmethod
        def all_gather(t, dim=0):
            assert t.dtype == torch.int8
            peer = torch.tensor([0, 1, 1, 1], dtype=t.dtype)
            return torch.cat([t, peer], dim=dim)

    class _SinglePcpGroup:
        world_size = 1

    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group", lambda: _FakeDpGroup()
    )
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.pcp.get_pcp_group", lambda: _SinglePcpGroup()
    )
    try:
        is_padding = token_padding.build_device_padding_mask(
            _attn_meta([0, 2, 2]), 4, state=state
        )
        with _forward_is_padding(monkeypatch, is_padding):
            mask = token_padding.get_padding_mask_for_tokens(8, is_local_tensor=False)
            assert mask is not None
            assert mask.tolist() == [
                False,
                False,
                True,
                True,
                False,
                True,
                True,
                True,
            ]
    finally:
        token_padding.set_padding_state(None)


def test_device_qsl_sequence_parallel_compiles_one_graph(monkeypatch) -> None:
    from vllm_torchtpu.compilation.graph_fingerprint import _graph_fingerprint

    graphs: list[str] = []
    fingerprints: list[str | None] = []

    def backend(gm, example_inputs):
        graphs.append(gm.code)
        fingerprints.append(_graph_fingerprint(gm))
        return gm.forward

    def masked_weights(ids, weights):
        return token_padding.zero_routing_weights_for_padding(
            ids, weights, is_local_tensor=True, is_sequence_parallel=True
        )[1]

    try:
        for rank, qsl, total, expected_pad in (
            (0, [0, 3, 6, 6], 16, [False, False, False, False]),
            (1, [0, 3, 6, 6], 16, [False, False, True, True]),
        ):
            state = _device_state(32, sp_rank=rank, tp_size=4)
            token_padding.set_padding_state(state)
            torch._dynamo.reset()
            is_padding = token_padding.build_device_padding_mask(
                _attn_meta(qsl), total, state=state
            )
            assert is_padding is not None
            ids = torch.zeros((total // 4, 2), dtype=torch.int32)
            weights = torch.ones((total // 4, 2))
            for tensor in (ids, weights, is_padding):
                torch._dynamo.mark_dynamic(tensor, 0)
            compiled = torch.compile(masked_weights, backend=backend, fullgraph=True)
            with _forward_is_padding(monkeypatch, is_padding):
                out = compiled(ids, weights)
                assert (out == 0).all(dim=1).tolist() == expected_pad

                if rank == 1:
                    # Re-run on a second bucket size without recompiling.
                    is_padding_32 = token_padding.build_device_padding_mask(
                        _attn_meta([0, 5, 10, 10]), 32, state=state
                    )
                    assert is_padding_32 is not None
                    import vllm.forward_context as fc_mod

                    fc_mod.get_forward_context().is_padding = is_padding_32
                    out_32 = compiled(
                        torch.zeros((8, 2), dtype=torch.int32),
                        torch.ones((8, 2)),
                    )
                    assert (out_32 == 0).all(dim=1).tolist() == [
                        False,
                        False,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                    ]
    finally:
        token_padding.set_padding_state(None)
        torch._dynamo.reset()

    assert len(graphs) == 2
    assert graphs[0] == graphs[1]
    assert fingerprints[0] is not None
    assert fingerprints[0] == fingerprints[1]


def test_device_qsl_sp_rejects_short_mask_and_missing_rank(monkeypatch) -> None:
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.ones((4, 2))
    short_padding = torch.zeros(12, dtype=torch.bool)
    full_padding = torch.zeros(16, dtype=torch.bool)
    try:
        token_padding.set_padding_state(_device_state(16, sp_rank=1, tp_size=4))
        with (
            _forward_is_padding(monkeypatch, short_padding),
            pytest.raises(ValueError, match="cannot cover"),
        ):
            token_padding.zero_routing_weights_for_padding(
                ids, weights, is_local_tensor=True, is_sequence_parallel=True
            )
        token_padding.set_padding_state(_device_state(16))
        with (
            _forward_is_padding(monkeypatch, full_padding),
            pytest.raises(ValueError, match="sequence_parallel_rank"),
        ):
            token_padding.zero_routing_weights_for_padding(
                ids, weights, is_local_tensor=True, is_sequence_parallel=True
            )
    finally:
        token_padding.set_padding_state(None)


def test_device_qsl_build_validation() -> None:
    state = _device_state(16)
    with pytest.raises(RuntimeError, match="AttentionMetadata"):
        token_padding.build_device_padding_mask(
            {"other": SimpleNamespace()}, 8, state=state
        )
    with pytest.raises(RuntimeError, match="non-empty Tensor"):
        token_padding.build_device_padding_mask(_attn_meta([]), 8, state=state)
    with pytest.raises(NotImplementedError, match="prefill context parallelism"):
        token_padding.build_device_padding_mask(
            _attn_meta([0, 2, 2], use_pcp_streaming=True), 8, state=state
        )
    with pytest.raises(NotImplementedError, match="prefill context parallelism"):
        token_padding.build_device_padding_mask(
            _attn_meta([0, 2, 2], pcp_metadata=object()), 8, state=state
        )
    # Attention-free models have empty attn_metadata and provide fallback_qsl.
    mask = token_padding.build_device_padding_mask(
        {}, 8, state=state, query_start_loc=torch.tensor([0, 3], dtype=torch.int32)
    )
    assert mask is not None
    assert mask.tolist() == [False] * 3 + [True] * 5


def test_device_qsl_unavailable_context_never_reads_stale_zeros(monkeypatch) -> None:
    import vllm.forward_context as fc_mod

    state = _device_state(8)
    token_padding.set_padding_state(state)
    try:
        for mode in ("no_context", "none_is_padding"):
            with monkeypatch.context() as mp:
                if mode == "no_context":
                    mp.setattr(fc_mod, "is_forward_context_available", lambda: False)
                    ctx = contextlib.nullcontext()
                else:
                    ctx = _forward_is_padding(mp, None)
                with ctx:
                    if mode == "none_is_padding":
                        assert fc_mod.is_forward_context_available()
                    for call in (
                        lambda: token_padding.get_padding_mask_for_tokens(
                            4, is_local_tensor=True
                        ),
                        lambda: token_padding.zero_routing_weights_for_padding(
                            torch.zeros((4, 2), dtype=torch.int32),
                            torch.ones((4, 2)),
                            is_local_tensor=True,
                        ),
                        lambda: token_padding.mask_router_logits_for_padding(
                            torch.ones((4, 3))
                        ),
                        lambda: state.get_local_padding_mask(4),
                    ):
                        with pytest.raises(RuntimeError, match="ForwardContext"):
                            call()
                    with token_padding.padding_of_rows(
                        lambda m: m[torch.tensor([3, 0])]
                    ):
                        with pytest.raises(RuntimeError, match="ForwardContext"):
                            token_padding.get_padding_mask_for_tokens(
                                2, is_local_tensor=True
                            )
                        with pytest.raises(RuntimeError, match="ForwardContext"):
                            assert token_padding._padding_state is not None
                            token_padding._padding_state.get_local_padding_mask(2)
    finally:
        token_padding.set_padding_state(None)


def test_device_qsl_draft_rows_and_all_padded_never_upload() -> None:
    state = token_padding.TokenPaddingState.create(
        16, torch.device("cpu"), use_device_qsl_mask=True
    )

    def _fail_copy(*_args, **_kwargs):
        raise AssertionError("unexpected H2D copy on local_padding_mask")

    state.local_padding_mask.copy_ = _fail_copy  # type: ignore[method-assign]
    meta = _attn_meta([0, 2, 5, 5])
    assert token_padding.build_device_padding_mask(meta, 8, state=None) is None

    draft_rows = torch.full((16,), -1, dtype=torch.int32)
    draft_rows[:3] = torch.tensor([1, 3, 4], dtype=torch.int32)
    mask = token_padding.build_device_padding_mask(
        meta, 8, state=state, draft_rows=draft_rows
    )
    assert mask is not None
    assert mask.shape == (16,) and mask.dtype == torch.bool
    assert mask.tolist() == [False] * 3 + [True] * 13

    dummy_rows_mask = token_padding.build_device_padding_mask(
        meta, 8, state=state, draft_rows=draft_rows, all_padded=True
    )
    assert dummy_rows_mask is not None
    assert dummy_rows_mask.shape == (16,) and dummy_rows_mask.all()


def test_device_qsl_dummy_run_masks_every_row_without_recompile(monkeypatch) -> None:
    """Non-profiling _dummy_run / idle DP-lockstep passes all_padded=True even
    though query_start_loc[-1] > 0. Every row must be masked via zero_qsl_like
    without changing the compiled graph or copying to local_padding_mask."""
    state = _device_state(16)
    token_padding.set_padding_state(state)
    graphs: list[str] = []

    def backend(gm, example_inputs):
        graphs.append(gm.code)
        return gm.forward

    def masked_weights(ids, weights):
        return token_padding.zero_routing_weights_for_padding(
            ids, weights, is_local_tensor=True
        )[1]

    ids = torch.zeros((8, 2), dtype=torch.int32)
    ones = torch.ones((8, 2))
    meta = _attn_meta([0, 1, 2, 3, 4, 4])
    assert meta.query_start_loc is not None
    assert state.zero_qsl_like(meta.query_start_loc) is state.zero_qsl_like(
        meta.query_start_loc
    )
    try:
        import vllm.forward_context as fc_mod

        torch._dynamo.reset()
        real_mask = token_padding.build_device_padding_mask(meta, 8, state=state)
        dummy_mask = token_padding.build_device_padding_mask(
            meta, 8, state=state, all_padded=True
        )
        assert real_mask is not None and dummy_mask is not None
        for tensor in (ids, ones, real_mask):
            torch._dynamo.mark_dynamic(tensor, 0)
        compiled = torch.compile(masked_weights, backend=backend, fullgraph=True)

        with _forward_is_padding(monkeypatch, real_mask):
            real_out = compiled(ids, ones)
            assert (real_out == 0).all(dim=1).tolist() == [False] * 4 + [True] * 4

            fc_mod.get_forward_context().is_padding = dummy_mask
            dummy_out = compiled(ids, ones)
            assert (dummy_out == 0).all(dim=1).tolist() == [True] * 8

            fc_mod.get_forward_context().is_padding = real_mask
            real_out2 = compiled(ids, ones)
            assert (real_out2 == 0).all(dim=1).tolist() == [False] * 4 + [True] * 4
        assert len(graphs) == 1
    finally:
        token_padding.set_padding_state(None)
        torch._dynamo.reset()


def test_device_qsl_composes_with_padding_of_rows(monkeypatch) -> None:
    state = _device_state(8)
    token_padding.set_padding_state(state)
    outer = torch.tensor([7, 0, 6, 1])
    inner = torch.tensor([1, 2])
    try:
        is_padding = token_padding.build_device_padding_mask(
            _attn_meta([0, 5, 5]), 8, state=state
        )
        with (
            _forward_is_padding(monkeypatch, is_padding),
            token_padding.padding_of_rows(lambda mask: mask[outer]),
        ):
            got_outer = token_padding.get_padding_mask_for_tokens(
                4, is_local_tensor=True
            )
            assert got_outer is not None
            assert got_outer.tolist() == [True, False, True, False]
            with token_padding.padding_of_rows(lambda mask: mask[inner]):
                got_inner = token_padding.get_padding_mask_for_tokens(
                    2, is_local_tensor=True
                )
                assert got_inner is not None
                assert got_inner.tolist() == [False, True]
            with pytest.raises(NotImplementedError, match="Sequence-parallel"):
                token_padding.zero_routing_weights_for_padding(
                    torch.zeros(4, 2, dtype=torch.int32),
                    torch.ones(4, 2),
                    is_local_tensor=True,
                    is_sequence_parallel=True,
                )
    finally:
        token_padding.set_padding_state(None)


def test_moe_tp_decode_uses_device_qsl_mask(monkeypatch) -> None:
    state = _device_state(8)
    token_padding.set_padding_state(state)
    captured: dict[str, torch.Tensor] = {}

    def _fake_op(x, scores, bias, pad_mask, *_rest):
        captured["pad_mask"] = pad_mask
        return x

    layer = SimpleNamespace(
        scoring_func="sigmoid",
        w13_weight=torch.zeros(1),
        w2_weight=torch.zeros(1),
        w13_weight_scale_inv=torch.ones(1),
        w2_weight_scale_inv=torch.ones(1),
        **{name: torch.zeros(1) for name in moe_tp_decode._BUFFERS},
    )
    quant_method = SimpleNamespace(**{moe_tp_decode._OP_ATTR: _fake_op})
    monkeypatch.setattr(
        moe_tp_decode.moe_routing,
        "_apply_scoring_fn",
        lambda _fn, logits: logits,
    )
    try:
        is_padding = token_padding.build_device_padding_mask(
            _attn_meta([0, 3, 3]), 8, state=state
        )
        with _forward_is_padding(monkeypatch, is_padding):
            moe_tp_decode.moe_tp_decode_forward(
                quant_method, layer, torch.zeros(4, 2), torch.zeros(4, 2)
            )
            assert captured["pad_mask"].tolist() == [False, False, False, True]

        with (
            _forward_is_padding(monkeypatch, None),
            pytest.raises(RuntimeError, match="ForwardContext.is_padding"),
        ):
            moe_tp_decode.moe_tp_decode_forward(
                quant_method, layer, torch.zeros(4, 2), torch.zeros(4, 2)
            )
    finally:
        token_padding.set_padding_state(None)
