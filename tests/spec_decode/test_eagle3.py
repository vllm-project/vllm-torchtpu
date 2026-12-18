# Copyright 2025 Google LLC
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
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from vllm.model_executor.models.deepseek_mtp import DeepSeekMultiTokenPredictor
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from vllm_torchtpu.compilation.owned_args import static_shape_args_owned
from vllm_torchtpu.layers.core.sequence_layout import (
    PCP_STREAMING_SEQUENCE_LAYOUT_PROTOCOL,
    SequenceLayoutDescriptor,
    SequenceLayoutKind,
    SequenceLayoutPlan,
)
from vllm_torchtpu.spec_decode import utils as spec_decode_utils
from vllm_torchtpu.spec_decode.eagle3 import (
    DraftChunkInputs,
    Eagle3Proposer,
    _force_draft_tp1,
    _maybe_pad_dim0,
)

from .proposer_test_utils import make_proposer


def _staged_runner(**fields):
    """A runner stand-in with main's input-staging registry: the draft input
    prep uploads through stage_h2d_upload, which reads it, and the real runner
    creates it in __init__."""
    return SimpleNamespace(
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        _free_h2d_sources={},
        **fields,
    )


def _make_vocab_models():
    target_embed = torch.nn.Embedding(3, 2)
    target_embed.org_vocab_size = 3
    draft_embed = torch.nn.Embedding(3, 2)
    draft_embed.org_vocab_size = 3
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=target_embed),
        lm_head=torch.nn.Linear(2, 3, bias=False),
    )
    draft = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=draft_embed),
        lm_head=torch.nn.Linear(2, 3, bias=False),
        logits_processor=SimpleNamespace(_gather_logits=lambda logits: logits.clone()),
        has_own_embed_tokens=False,
        has_own_lm_head=False,
    )
    return draft, target


def _fake_gather_sharded_weight(module):
    weight = module.weight.detach().clone()
    return weight, weight.shape[0], weight.shape[1], weight.device


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "data, target_len, expected",
    [
        # 1-D: pad up with zeros.
        ([1, 2, 3], 5, [1, 2, 3, 0, 0]),
        # 2-D: pad rows, leave columns intact.
        ([[1, 2], [3, 4]], 4, [[1, 2], [3, 4], [0, 0], [0, 0]]),
        # noop: target equals current dim0.
        ([1, 2, 3], 3, [1, 2, 3]),
        # noop: target smaller than current dim0.
        ([1, 2, 3], 2, [1, 2, 3]),
    ],
)
def test_maybe_pad_dim0(device, data, target_len, expected):
    out = _maybe_pad_dim0(torch.tensor(data, device=device), target_len)
    assert torch.equal(out, torch.tensor(expected, device=device))


@pytest.mark.tpu_test
def test_maybe_pad_dim0_rejects_3d(device):
    with pytest.raises(ValueError):
        _maybe_pad_dim0(torch.zeros((2, 2, 2), device=device), 4)


def test_force_draft_tp1_overrides_and_restores():
    fake_tp = SimpleNamespace(world_size=8, rank_in_group=3)
    with mock.patch(
        "vllm.distributed.parallel_state.get_tp_group", return_value=fake_tp
    ):
        with _force_draft_tp1():
            assert fake_tp.world_size == 1
            assert fake_tp.rank_in_group == 0
        # Restored on normal exit.
        assert fake_tp.world_size == 8
        assert fake_tp.rank_in_group == 3


def test_force_draft_tp1_restores_on_exception():
    fake_tp = SimpleNamespace(world_size=4, rank_in_group=2)
    with mock.patch(
        "vllm.distributed.parallel_state.get_tp_group", return_value=fake_tp
    ):
        with pytest.raises(RuntimeError), _force_draft_tp1():
            raise RuntimeError("boom")
        assert fake_tp.world_size == 4
        assert fake_tp.rank_in_group == 2


def test_draft_tp_defaults_to_target_tp():
    # vLLM's _verify_and_get_draft_tp already resolves an unset eagle3 draft
    # tp to target_tp; Eagle3Proposer sets it explicitly too (defensive +
    # self-documenting).
    proposer = make_proposer(draft_tp=None, target_tp=8)
    assert proposer.speculative_config.draft_tensor_parallel_size == 8
    assert proposer._draft_replicated is False


@pytest.mark.parametrize("draft_tp,target_tp", [(1, 1), (1, 8), (8, 8)])
def test_load_model_vocab_weights_follow_tp_layout(draft_tp, target_tp, monkeypatch):
    proposer = make_proposer(draft_tp=draft_tp, target_tp=target_tp, method="mtp")
    draft, target = _make_vocab_models()
    draft_head = draft.lm_head
    original_gather_logits = draft.logits_processor._gather_logits

    def load_draft_model(_target):
        proposer.draft_model = draft

    proposer._load_draft_model = load_draft_model
    monkeypatch.setattr(
        spec_decode_utils, "gather_sharded_weight", _fake_gather_sharded_weight
    )

    with mock.patch(
        "vllm_torchtpu.spec_decode.eagle3.get_layers_from_vllm_config", return_value={}
    ):
        proposer.load_model(target)

    if draft_tp == target_tp:
        assert draft.model.embed_tokens is target.model.embed_tokens
        assert draft.lm_head is target.lm_head
    else:
        assert draft.model.embed_tokens is not target.model.embed_tokens
        assert torch.equal(
            draft.model.embed_tokens.weight, target.model.embed_tokens.weight
        )
        assert draft.lm_head is draft_head

    if draft_tp == 1:
        logits = torch.randn(2, 3)
        assert draft.logits_processor._gather_logits(logits) is logits
    else:
        assert draft.logits_processor._gather_logits is original_gather_logits


@pytest.mark.parametrize("draft_tp", [2, 4])
def test_draft_tp_invalid_raises(draft_tp):
    # Only replicated (1) or fully sharded (== target tp) are supported.
    with pytest.raises(ValueError):
        make_proposer(draft_tp=draft_tp, target_tp=8)


class TestDpLockstepSharded:
    """Which drafts must have their collective trace replayed by idle DP ranks.

    A draft emits cross-DP collectives either because it is TP-sharded, or
    because it carries MoE whose experts are expert-parallel across the DP
    group — the latter holds even at draft_tp=1, since forcing the draft to
    tp=1 does not make its MoE rank-local.
    """

    def _proposer(self, *, target_tp, lockstep, has_moe, loaded=True):
        proposer = make_proposer(draft_tp=None, target_tp=target_tp)
        proposer.runner._dp_lockstep_enabled = lambda: lockstep
        proposer.draft_model = object() if loaded else None
        return proposer, mock.patch(
            "vllm.model_executor.models.interfaces.is_mixture_of_experts",
            return_value=has_moe,
        )

    def test_replicated_moe_draft_under_ep_dp_pairs(self):
        # TP=1 + DP>1 + EP: the MoE draft still needs idle-rank pairing.
        proposer, moe_patch = self._proposer(target_tp=1, lockstep=True, has_moe=True)
        with moe_patch:
            assert proposer._dp_lockstep_sharded() is True

    def test_replicated_dense_draft_does_not_pair(self):
        # A tp=1 dense draft is entirely rank-local: nothing to pair with.
        proposer, moe_patch = self._proposer(target_tp=1, lockstep=True, has_moe=False)
        with moe_patch:
            assert proposer._dp_lockstep_sharded() is False

    def test_sharded_draft_pairs_regardless_of_moe(self):
        proposer, moe_patch = self._proposer(target_tp=8, lockstep=True, has_moe=False)
        with moe_patch:
            assert proposer._dp_lockstep_sharded() is True

    def test_no_lockstep_never_pairs(self):
        # DP=1 or EP off: no cross-DP collective program to match.
        proposer, moe_patch = self._proposer(target_tp=1, lockstep=False, has_moe=True)
        with moe_patch:
            assert proposer._dp_lockstep_sharded() is False

    def test_moe_detection_is_cached(self):
        proposer, moe_patch = self._proposer(target_tp=1, lockstep=True, has_moe=True)
        with moe_patch as m:
            assert proposer._dp_lockstep_sharded() is True
            assert proposer._dp_lockstep_sharded() is True
            assert m.call_count == 1

    def test_unloaded_draft_reports_no_moe(self):
        # Queried before load_model: must not raise, and must not cache a
        # False that would outlive the load.
        proposer, moe_patch = self._proposer(
            target_tp=1, lockstep=True, has_moe=True, loaded=False
        )
        with moe_patch:
            assert proposer._dp_lockstep_sharded() is False
            proposer.draft_model = object()
            assert proposer._dp_lockstep_sharded() is True


def _make_chunk(
    *,
    input_ids,
    position_ids,
    query_start_loc_np,
    start_index,
    num_reqs,
    hidden=8,
    device,
    padded_tokens=None,
    attn_ctx=None,
    hidden_states=None,
    draft_lengths=None,
    sequence_layout_plan=None,
):
    """Build a DraftChunkInputs for tests. aux/attn_ctx are only needed by
    paths that consume them; _prepare_draft_inputs does not touch attn_ctx, so
    it defaults to an inert placeholder. Pass a real attn_ctx for the propose
    loop, which reads attn_ctx.use_max_model_len."""
    padded_tokens = padded_tokens or input_ids.shape[0]
    chunk = DraftChunkInputs(
        input_ids=input_ids,
        position_ids=position_ids,
        query_start_loc_np=query_start_loc_np,
        attn_ctx=attn_ctx,
        start_index=start_index,
        num_reqs=num_reqs,
        # Eagle3 always exposes exactly 3 aux hidden states (the draft combine
        # consumes 3 * hidden); the compiled _draft_combine_hidden_states wrapper
        # takes them positionally, so provide 3.
        aux_hidden_states=[
            torch.zeros((padded_tokens, hidden), device=device) for _ in range(3)
        ],
        hidden_states=hidden_states,
        draft_lengths=draft_lengths,
    )
    if sequence_layout_plan is not None:
        chunk.sequence_layout_plan = sequence_layout_plan
    return chunk


def _rank0_pcp_plan() -> SequenceLayoutPlan:
    return SequenceLayoutPlan(
        descriptor=SequenceLayoutDescriptor(
            kind=SequenceLayoutKind.PARTIAL,
            protocol=PCP_STREAMING_SEQUENCE_LAYOUT_PROTOCOL,
        ),
        token_slice=slice(0, 3),
        global_num_tokens=5,
        global_padded_num_tokens=6,
        local_num_tokens=3,
        local_padded_num_tokens=3,
        _packed_to_request_major_token_indices=np.array(
            [0, 2, 4, 1, 3, -1], dtype=np.int64
        ),
        _request_major_to_packed_token_indices=np.array(
            [0, 3, 1, 4, 2], dtype=np.int64
        ),
    )


class _CarryAggregationAfterGatherPlan:
    def __init__(self, events):
        self._events = events

    def aggregate_request_aligned_tensor(self, tensor, owner_mask):
        if "gather" not in self._events:
            raise AssertionError("layout aggregation ran before carry gather")
        self._events.append("aggregate")
        assert owner_mask.tolist() == [False, True]
        return tensor


@pytest.mark.tpu_test
def test_prepare_draft_inputs(device):
    proposer = make_proposer(draft_tp=1)
    proposer.runner = _staged_runner(
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32, 64, 128],
        num_reqs_paddings=[16],
        _dp_lockstep_enabled=lambda: False,
    )
    scheduler_output = SimpleNamespace(num_scheduled_tokens={})

    # Single chunk covering the whole batch (start_index=0). Chunk-local
    # padded token buffer is [0..10]; req lengths are 4 and 7.
    chunk = _make_chunk(
        input_ids=torch.arange(11, dtype=torch.int32, device=device),
        position_ids=torch.arange(11, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 4, 11], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        device=device,
    )

    (draft_input_ids, _positions, last_token_indices, num_rejected_np) = (
        proposer._prepare_draft_inputs(
            chunk,
            sampled_token_ids=[[101], [202]],
            discard_sampled_tokens_req_indices=[],
            num_rejected_tokens_np=np.array([1, 3], dtype=np.int32),
            scheduler_output=scheduler_output,
        )
    )

    # Rejection counts clamp to per-request lengths-1 [3, 6] -> [1, 3].
    assert np.array_equal(num_rejected_np, np.array([1, 3]))
    # Accepted-prefix ends: qsl[1:]-1-rejected = [3,10]-[1,3] = [2, 7].
    # The returned gather index is bucket-padded (tail repeats the last real
    # entry); check the real [:num_reqs] prefix.
    assert torch.equal(
        last_token_indices.cpu()[:2], torch.tensor([2, 7], dtype=torch.int64)
    )

    # input_ids [0..10]; left shift -> [1,2,...,10,10]; then patch the last
    # sampled token at the accepted-prefix slots [2, 7] with [101, 202].
    expected_ids = torch.tensor(
        [1, 2, 101, 4, 5, 6, 7, 202, 9, 10, 10], dtype=torch.int32, device=device
    )
    assert torch.equal(draft_input_ids, expected_ids)


@pytest.mark.tpu_test
def test_prepare_draft_inputs_chunk_offset(device):
    """A non-zero start_index must slice the batch-level sampled tokens and
    rejection counts by the chunk's offset."""
    proposer = make_proposer(draft_tp=1)
    proposer.runner = _staged_runner(
        input_batch=SimpleNamespace(req_ids=["r0", "r1", "r2", "r3"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32, 64, 128],
        num_reqs_paddings=[16],
        _dp_lockstep_enabled=lambda: False,
    )
    scheduler_output = SimpleNamespace(num_scheduled_tokens={})

    # Second chunk: batch requests 2 and 3, lengths 3 and 2 (chunk-local
    # padded buffer [0..4]).
    chunk = _make_chunk(
        input_ids=torch.arange(5, dtype=torch.int32, device=device),
        position_ids=torch.arange(5, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 3, 5], dtype=np.int32),
        start_index=2,
        num_reqs=2,
        device=device,
    )

    (draft_input_ids, _positions, last_token_indices, num_rejected_np) = (
        proposer._prepare_draft_inputs(
            chunk,
            # Batch-level arrays of length 4; only [2:4] applies to this chunk.
            sampled_token_ids=[[0], [0], [201], [202]],
            discard_sampled_tokens_req_indices=[],
            num_rejected_tokens_np=np.array([9, 9, 1, 0], dtype=np.int32),
            scheduler_output=scheduler_output,
        )
    )

    # Chunk slice of rejections [1, 0], clamped to lengths-1 [2, 1] -> [1, 0].
    assert np.array_equal(num_rejected_np, np.array([1, 0]))
    # qsl[1:]-1-rejected = [2,4]-[1,0] = [1, 4]. Returned gather index is
    # bucket-padded; check the real [:num_reqs] prefix.
    assert torch.equal(
        last_token_indices.cpu()[:2], torch.tensor([1, 4], dtype=torch.int64)
    )
    # [0..4] left shift -> [1,2,3,4,4]; patch [1,4] with batch tokens [201,202].
    expected_ids = torch.tensor([1, 201, 3, 4, 202], dtype=torch.int32, device=device)
    assert torch.equal(draft_input_ids, expected_ids)


@pytest.mark.tpu_test
@pytest.mark.parametrize("seed_source", ["host", "device_seed", "next_tokens_device"])
def test_prepare_draft_inputs_pcp_mtp_seeds_request_major_then_localizes(
    device, seed_source
):
    """The seed scatter stays in request-major coordinates; only the final
    draft input and gather values cross the chunk-local PCP layout boundary."""
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.runner = _staged_runner(
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32],
        num_reqs_paddings=[16],
        _dp_lockstep_enabled=lambda: False,
    )
    plan = _rank0_pcp_plan()
    request_major = torch.tensor(
        [10, 11, 20, 21, 22, 0], dtype=torch.int32, device=device
    )
    local_positions = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    chunk = _make_chunk(
        input_ids=request_major,
        position_ids=local_positions,
        query_start_loc_np=np.array([0, 2, 5], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        device=device,
        attn_ctx=SimpleNamespace(
            query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32, device=device)
        ),
        sequence_layout_plan=plan,
    )

    kwargs = {}
    if seed_source == "device_seed":
        kwargs["device_seed"] = torch.tensor(
            [101, 202], dtype=torch.int32, device=device
        )
    elif seed_source == "next_tokens_device":
        kwargs["next_tokens_device"] = torch.tensor(
            [[101, -1], [202, -1]], dtype=torch.int32, device=device
        )
    draft_input_ids, positions, local_gather_indices, rejected = (
        proposer._prepare_draft_inputs(
            chunk,
            sampled_token_ids=([[101], [202]] if seed_source == "host" else None),
            discard_sampled_tokens_req_indices=[],
            num_rejected_tokens_np=None,
            scheduler_output=SimpleNamespace(
                num_scheduled_tokens={}, scheduled_spec_decode_tokens={}
            ),
            **kwargs,
        )
    )

    # Full request-major shift/scatter is
    # [10,11,20,21,22,0] -> [11,101,21,22,202,0]. Rank 0 then owns
    # request-major rows [0,2,4]. Shifting the already-local target tensor or
    # scattering with local gather values produces a different literal result.
    torch.testing.assert_close(
        draft_input_ids.cpu(),
        torch.tensor([11, 21, 202], dtype=torch.int32),
    )
    assert positions is local_positions
    assert local_gather_indices.cpu()[:2].tolist() == [-1, 2]
    assert local_gather_indices.cpu()[2:].eq(-1).all()
    if isinstance(rejected, torch.Tensor):
        assert rejected.cpu().tolist() == [0, 0]
    else:
        assert np.array_equal(rejected, np.zeros(2, dtype=np.int32))


@pytest.mark.tpu_test
def test_prepare_draft_inputs_all_layout_keeps_device_seed_gathers(device, monkeypatch):
    import vllm_torchtpu.spec_decode.eagle3 as e3

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.runner = _staged_runner(
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32],
        num_reqs_paddings=[16],
        _dp_lockstep_enabled=lambda: False,
    )
    chunk = _make_chunk(
        input_ids=torch.tensor(
            [10, 11, 20, 21, 22, 0], dtype=torch.int32, device=device
        ),
        position_ids=torch.tensor([0, 1, 0, 1, 2, 0], dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 2, 5], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        device=device,
    )

    device_seed = torch.tensor([101, 202], dtype=torch.int32, device=device)

    def reject_device_padding(*_args, **_kwargs):
        raise AssertionError("device_seed gather padding must stay on host")

    monkeypatch.setattr(e3, "_maybe_pad_dim0", reject_device_padding)

    draft_input_ids, positions, gather_indices, _ = proposer._prepare_draft_inputs(
        chunk,
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
        device_seed=device_seed,
    )

    torch.testing.assert_close(
        draft_input_ids.cpu(),
        torch.tensor([11, 101, 21, 22, 202, 0], dtype=torch.int32),
    )
    assert positions is chunk.position_ids
    assert gather_indices.cpu()[:2].tolist() == [1, 4]
    # Padded to the loop bucket by repeating the last request, as the sync
    # path does.
    assert gather_indices.cpu()[2:].eq(4).all()


@pytest.mark.tpu_test
@pytest.mark.parametrize("discard", [[], [1]])
def test_prepare_draft_inputs_device_seed_pads_to_loop_bucket(device, discard):
    """The bootstrap seed scatter runs at the loop bucket, like the
    host-seeded path's: padded rows repeat the last request, and a request in
    partial prefill seeds from its next prompt token, not its sample."""
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={
            "r1": SimpleNamespace(num_computed_tokens=0, get_token_id=lambda i: 300 + i)
        },
        num_tokens_paddings=[16, 32],
        num_reqs_paddings=[16],
        _dp_lockstep_enabled=lambda: False,
    )
    chunk = _make_chunk(
        input_ids=torch.arange(16, dtype=torch.int32, device=device),
        position_ids=torch.arange(16, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 2, 5], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        device=device,
    )
    seeds = []
    seed_input_ids = proposer._draft_seed_input_ids

    def recorded(input_ids, last_token_indices, next_token_ids):
        seeds.append(next_token_ids.cpu().tolist())
        return seed_input_ids(input_ids, last_token_indices, next_token_ids)

    proposer._draft_seed_input_ids = recorded
    draft_input_ids, _, _, _ = proposer._prepare_draft_inputs(
        chunk,
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=discard,
        num_rejected_tokens_np=None,
        # r1's next prompt token is the one at 0 computed + 3 scheduled.
        scheduler_output=SimpleNamespace(num_scheduled_tokens={"r1": 3}),
        device_seed=torch.tensor([101, 999], dtype=torch.int32, device=device),
    )
    r1_seed = 303 if discard else 999
    assert seeds == [[101] + [r1_seed] * 15]
    # [0..15] left shift, then the seeds at the last slots [1, 4].
    expected = list(range(1, 16)) + [15]
    expected[1], expected[4] = 101, r1_seed
    assert draft_input_ids.cpu().tolist() == expected


class _RecordOpShapes(TorchDispatchMode):
    """Records every aten op dispatched while active, with the shapes and
    dtypes of its tensor inputs and outputs."""

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        tensors = [
            (tuple(t.shape), t.dtype)
            for t in torch.utils._pytree.tree_leaves((args, kwargs, out))
            if isinstance(t, torch.Tensor)
        ]
        self.ops.append((str(func.overloadpacket), tensors))
        return out


@pytest.mark.parametrize("seed_source", ["device_seed", "next_tokens_device"])
def test_draft_seed_ops_ignore_request_count_and_partial_prefill(seed_source):
    """torch-tpu compiles its deferred eager ops per op sequence and shapes,
    so on the device-seeded paths the seed ops are the same for any request
    count within a bucket and whether or not a request is in partial
    prefill; the compiled scatter itself is precompiled per bucket."""
    device = torch.device("cpu")
    req_ids = [f"r{i}" for i in range(8)]
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.runner = _staged_runner(
        input_batch=SimpleNamespace(req_ids=req_ids),
        device=device,
        requests={
            rid: SimpleNamespace(num_computed_tokens=0, get_token_id=lambda i: 300 + i)
            for rid in req_ids
        },
        num_tokens_paddings=[16, 32],
        num_reqs_paddings=[16],
        _dp_lockstep_enabled=lambda: False,
    )
    proposer._draft_seed_input_ids = lambda input_ids, *_: input_ids
    # The async prep is one compiled program, which torch.compile does not run
    # under the recording dispatch mode; record its body's ops instead.
    raw_prep = Eagle3Proposer._draft_async_prepare_inputs.__wrapped__.__wrapped__
    proposer._draft_async_prepare_inputs = lambda *a, **k: raw_prep(proposer, *a, **k)

    def seed_ops(num_reqs, discard):
        # Requests 1.. of the batch, two tokens each: start_index offsets
        # every host lookup.
        qsl = np.arange(0, 2 * num_reqs + 1, 2, dtype=np.int32)
        chunk = _make_chunk(
            input_ids=torch.arange(32, dtype=torch.int32),
            position_ids=torch.arange(32, dtype=torch.int32),
            query_start_loc_np=qsl,
            start_index=1,
            num_reqs=num_reqs,
            device=device,
            # Padded to the sampler width + 1 by repeating the last end, as
            # the runner uploads it.
            attn_ctx=SimpleNamespace(
                query_start_loc=torch.from_numpy(np.pad(qsl, (0, 8 - num_reqs), "edge"))
            ),
        )
        kwargs = (
            {"device_seed": torch.arange(100, 108, dtype=torch.int32)}
            if seed_source == "device_seed"
            else {"next_tokens_device": torch.full((8, 4), 7, dtype=torch.int32)}
        )
        with _RecordOpShapes() as rec:
            proposer._prepare_draft_inputs(
                chunk,
                sampled_token_ids=None,
                discard_sampled_tokens_req_indices=discard,
                num_rejected_tokens_np=None,
                scheduler_output=SimpleNamespace(
                    num_scheduled_tokens=dict.fromkeys(req_ids, 2),
                    scheduled_spec_decode_tokens={},
                ),
                **kwargs,
            )
        return rec.ops

    # The first call also imports modules that build tensors at import time.
    seed_ops(5, [])
    baseline = seed_ops(5, [])
    assert seed_ops(6, []) == baseline
    assert seed_ops(6, [6]) == baseline


def test_propose_delegates_carry_aggregation_after_gather():
    device = torch.device("cpu")
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 1
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=2, req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32],
        num_reqs_paddings=[16],
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: False,
    )
    events = []
    chunk = _make_chunk(
        input_ids=torch.zeros(3, dtype=torch.int32, device=device),
        position_ids=torch.zeros(3, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 1, 2], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        hidden=1,
        device=device,
        hidden_states=torch.zeros((3, 1), device=device),
        attn_ctx=SimpleNamespace(use_max_model_len=True),
        sequence_layout_plan=_CarryAggregationAfterGatherPlan(events),
    )
    proposer.draft_chunks = [chunk]
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(use_aux_hidden_state=False)
    )
    proposer._prepare_draft_inputs = lambda *_args, **_kwargs: (
        torch.zeros(3, dtype=torch.int32, device=device),
        chunk.position_ids,
        torch.tensor([-1, 2], dtype=torch.int64, device=device),
        np.zeros(2, dtype=np.int32),
    )
    proposer._forward_draft = lambda **_kwargs: (
        torch.tensor([[99.0], [7.0], [20.0]], device=device),
        torch.zeros((3, 1), device=device),
    )

    def record_gather(hidden, positions, last_hidden, gather_indices):
        events.append("gather")
        assert gather_indices.cpu().tolist() == [0, 2]
        return (hidden[:2], positions[:2], last_hidden[gather_indices])

    proposer._draft_gather_rows = record_gather

    def record_token(last_hidden):
        events.append("propose_token")
        return last_hidden[:, 0].to(torch.int32)

    proposer._draft_propose_token = record_token
    proposer.propose(
        sampled_token_ids=[[101], [202]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )

    assert events == ["gather", "aggregate", "propose_token"]


@pytest.mark.tpu_test
def test_prepare_draft_inputs_async_device(device):
    """Async device path derives the seed token, the seed *position*
    (last_token_indices) and the rejected count from the on-device rejection
    output — matching the host path fed the equivalent num_rejected."""
    proposer = make_proposer(draft_tp=1)
    proposer.runner = _staged_runner(
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32, 64, 128],
        num_reqs_paddings=[16],
        _dp_lockstep_enabled=lambda: False,
    )
    scheduler_output = SimpleNamespace(num_scheduled_tokens={})

    def make_chunk():
        # K=3 verify spans of 4 tokens each (qsl [0, 4, 8]); input_ids 0..7.
        # The async path reads num_draft on-device from chunk.draft_lengths and
        # qsl_end from chunk.attn_ctx.query_start_loc (mirroring production), so
        # both must be supplied. K=3 drafts per req here.
        return _make_chunk(
            input_ids=torch.arange(8, dtype=torch.int32, device=device),
            position_ids=torch.arange(8, dtype=torch.int32, device=device),
            query_start_loc_np=np.array([0, 4, 8], dtype=np.int32),
            start_index=0,
            num_reqs=2,
            device=device,
            draft_lengths=torch.tensor([3, 3], dtype=torch.int32, device=device),
            attn_ctx=SimpleNamespace(
                query_start_loc=torch.tensor(
                    [0, 4, 8], dtype=torch.int32, device=device
                )
            ),
        )

    # Device rejection output: req0 has 3 valid (bonus 201, 1 draft rejected),
    # req1 has 1 valid (bonus 202, 3 rejected) -> num_rejected = orig - num_valid
    # = [4, 4] - [3, 1] = [1, 3]; seeds (bonus) = [201, 202].
    next_tokens = torch.tensor(
        [[91, 92, 201, -1], [202, -1, -1, -1]], dtype=torch.int32, device=device
    )
    dev_ids, _, dev_last, dev_rej = proposer._prepare_draft_inputs(
        make_chunk(),
        sampled_token_ids=None,  # async path ignores the host count/list
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=scheduler_output,
        next_tokens_device=next_tokens,
    )

    # Host path fed the equivalent num_rejected=[1,3] and bonus seeds.
    host_ids, _, host_last, host_rej = proposer._prepare_draft_inputs(
        make_chunk(),
        sampled_token_ids=[[201], [202]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=np.array([1, 3], dtype=np.int32),
        scheduler_output=scheduler_output,
    )

    assert torch.equal(dev_ids, host_ids)
    # Gather-index real prefix matches (seed positions [2, 4]); the padded tail
    # differs by pad convention (async zero-pads, sync repeats the last entry)
    # and is sliced off by propose(), so compare only [:num_reqs].
    assert torch.equal(dev_last.cpu()[:2], host_last.cpu()[:2])
    assert dev_rej.cpu().tolist() == host_rej.tolist() == [1, 3]


@pytest.mark.tpu_test
@pytest.mark.parametrize("discard", [[], [1]])
def test_prepare_draft_inputs_async_device_keeps_padded_width(device, discard):
    """The async path works at the sampler's padded request width: rows past
    num_reqs repeat the last real request's seed position and token, so the
    scatter result equals the host path's, and they report no rejections.
    A last request still in partial prefill seeds from its known next prompt
    token, and the padding rows repeat that token, not its sampled one."""
    proposer = make_proposer(draft_tp=1)
    proposer.runner = _staged_runner(
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={
            "r1": SimpleNamespace(num_computed_tokens=0, get_token_id=lambda _i: 777)
        },
        num_tokens_paddings=[16, 32, 64, 128],
        num_reqs_paddings=[16],
        _dp_lockstep_enabled=lambda: False,
    )
    scheduler_output = SimpleNamespace(num_scheduled_tokens={"r1": 4})

    def make_chunk():
        # Two real requests (qsl [0, 4, 8]) inside a request padding of 4:
        # the padded qsl and draft_lengths rows repeat the last real value.
        return _make_chunk(
            input_ids=torch.arange(8, dtype=torch.int32, device=device),
            position_ids=torch.arange(8, dtype=torch.int32, device=device),
            query_start_loc_np=np.array([0, 4, 8], dtype=np.int32),
            start_index=0,
            num_reqs=2,
            device=device,
            draft_lengths=torch.tensor([3, 3, 3, 3], dtype=torch.int32, device=device),
            attn_ctx=SimpleNamespace(
                query_start_loc=torch.tensor(
                    [0, 4, 8, 8, 8], dtype=torch.int32, device=device
                )
            ),
        )

    # Padding rows carry no valid token at all; without the mask their
    # clamp(min=1) seed would land on a real request's slot.
    next_tokens = torch.tensor(
        [[91, 92, 201, -1], [202, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        dtype=torch.int32,
        device=device,
    )
    dev_ids, _, dev_last, dev_rej = proposer._prepare_draft_inputs(
        make_chunk(),
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=discard,
        num_rejected_tokens_np=None,
        scheduler_output=scheduler_output,
        next_tokens_device=next_tokens,
    )
    host_ids, _, host_last, host_rej = proposer._prepare_draft_inputs(
        make_chunk(),
        sampled_token_ids=[[201], [202]],
        discard_sampled_tokens_req_indices=discard,
        num_rejected_tokens_np=np.array([1, 3], dtype=np.int32),
        scheduler_output=scheduler_output,
    )

    assert torch.equal(dev_ids, host_ids)
    assert torch.equal(dev_last.cpu()[:2], host_last.cpu()[:2])
    assert dev_last.shape[0] == 16
    assert dev_rej.shape[0] == 4
    assert dev_rej.cpu().tolist() == [1, 3, 0, 0]
    assert host_rej.tolist() == [1, 3]


@pytest.mark.tpu_test
def test_prepare_draft_inputs_async_device_bucketed(device):
    """Bucketed async device prep pads num_rejected to knr and repeats the last
    valid request across the loop bucket p without recompiling across num_reqs."""
    proposer = make_proposer(draft_tp=1)
    proposer.runner = _staged_runner(
        input_batch=SimpleNamespace(req_ids=[f"r{i}" for i in range(8)]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32, 64, 128],
        num_reqs_paddings=[16],
        _dp_lockstep_enabled=lambda: False,
    )
    scheduler_output = SimpleNamespace(num_scheduled_tokens={})

    knr = 8
    T = 16
    num_reqs = 2
    qsl_np = np.array([0, 4, 8, 8, 8, 8, 8, 8, 8], dtype=np.int32)
    dl_np = np.array([3, 3, 0, 0], dtype=np.int32)

    def make_bucketed_chunk():
        return _make_chunk(
            input_ids=torch.arange(T, dtype=torch.int32, device=device),
            position_ids=torch.arange(T, dtype=torch.int32, device=device),
            query_start_loc_np=qsl_np[: num_reqs + 1].copy(),
            start_index=0,
            num_reqs=num_reqs,
            device=device,
            draft_lengths=torch.from_numpy(dl_np).to(device),
            attn_ctx=SimpleNamespace(
                query_start_loc=torch.from_numpy(qsl_np).to(device)
            ),
        )

    next_tokens = torch.tensor(
        [
            [91, 92, 201, -1],
            [202, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
        ],
        dtype=torch.int32,
        device=device,
    )
    dev_ids, _, dev_last, dev_rej = proposer._prepare_draft_inputs(
        make_bucketed_chunk(),
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=scheduler_output,
        next_tokens_device=next_tokens,
    )
    host_ids, _, host_last, host_rej = proposer._prepare_draft_inputs(
        make_bucketed_chunk(),
        sampled_token_ids=[[201], [202]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=np.array([1, 3], dtype=np.int32),
        scheduler_output=scheduler_output,
    )
    assert torch.equal(dev_ids.cpu(), host_ids.cpu())
    assert torch.equal(dev_last.cpu(), host_last.cpu())
    assert dev_rej.shape[0] == knr
    assert dev_rej.cpu()[:num_reqs].tolist() == host_rej.tolist() == [1, 3]
    assert dev_rej.cpu()[num_reqs:].tolist() == [0] * (knr - num_reqs)


@pytest.mark.tpu_test
def test_prepare_draft_inputs_async_device_with_discard(device):
    """Mixed chunked-prefill + decode step where discard_sampled_tokens_req_indices
    is non-empty (partial prefill request): async device prep overrides the
    discarded request's seed token on-device via ov_tokens while staying on the
    bucketed _draft_async_prepare_inputs path."""
    proposer = make_proposer(draft_tp=1)
    proposer.runner = _staged_runner(
        input_batch=SimpleNamespace(req_ids=[f"r{i}" for i in range(8)]),
        device=device,
        requests={
            "r0": SimpleNamespace(num_computed_tokens=10, get_token_id=lambda sl: 999),
            "r1": SimpleNamespace(num_computed_tokens=100, get_token_id=lambda sl: 555),
        },
        num_tokens_paddings=[16, 32, 64, 128],
        num_reqs_paddings=[16],
        _dp_lockstep_enabled=lambda: False,
    )
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"r0": 4, "r1": 8},
        scheduled_spec_decode_tokens={"r0": [1, 2, 3], "r1": []},
    )

    knr = 8
    T = 16
    num_reqs = 2
    qsl_np = np.array([0, 4, 12, 12, 12, 12, 12, 12, 12], dtype=np.int32)
    dl_np = np.array([3, 0, 0, 0], dtype=np.int32)

    def make_mixed_chunk():
        return _make_chunk(
            input_ids=torch.arange(T, dtype=torch.int32, device=device),
            position_ids=torch.arange(T, dtype=torch.int32, device=device),
            query_start_loc_np=qsl_np[: num_reqs + 1].copy(),
            start_index=0,
            num_reqs=num_reqs,
            device=device,
            draft_lengths=torch.from_numpy(dl_np).to(device),
            attn_ctx=SimpleNamespace(
                query_start_loc=torch.from_numpy(qsl_np).to(device)
            ),
        )

    next_tokens = torch.tensor(
        [
            [91, 92, 201, -1],
            [777, -1, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
        ],
        dtype=torch.int32,
        device=device,
    )
    dev_ids, _, dev_last, dev_rej = proposer._prepare_draft_inputs(
        make_mixed_chunk(),
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=[1],
        num_rejected_tokens_np=None,
        scheduler_output=scheduler_output,
        next_tokens_device=next_tokens,
    )
    host_ids, _, host_last, host_rej = proposer._prepare_draft_inputs(
        make_mixed_chunk(),
        sampled_token_ids=[[201], [777]],
        discard_sampled_tokens_req_indices=[1],
        num_rejected_tokens_np=np.array([1, 0], dtype=np.int32),
        scheduler_output=scheduler_output,
    )
    assert torch.equal(dev_ids.cpu(), host_ids.cpu())
    assert torch.equal(dev_last.cpu(), host_last.cpu())
    assert dev_rej.shape[0] == knr
    assert dev_rej.cpu()[:num_reqs].tolist() == host_rej.tolist() == [1, 0]
    assert dev_rej.cpu()[num_reqs:].tolist() == [0] * (knr - num_reqs)
    # Request 1's last position (qsl_end[1] - 1 = 11) must hold the override token 555.
    assert int(dev_ids.cpu()[11]) == 555


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_speculative_tokens", [1, 3, 8])
@pytest.mark.parametrize("chunk_sizes", [[2], [2, 2], [3, 1]])
@pytest.mark.parametrize("return_device", [False, True])
def test_propose(num_speculative_tokens, chunk_sizes, return_device, device):
    # Each variant exercises the @torch.compile draft wrappers at distinct
    # shapes; across the full parametrize sweep they otherwise accumulate past
    # dynamo's recompile_limit (8) in one process (FailOnRecompileLimitHit).
    # Reset dynamo so each variant starts fresh. (Production hits only a bounded
    # bucketed set after warmup, so this is a test-only concern.)
    import torch._dynamo

    torch._dynamo.reset()
    hidden_size = 8
    vocab_size = 128
    num_reqs = sum(chunk_sizes)
    # Distinct base token per request so cross-chunk ordering is checkable.
    base_token_ids = [40 + 10 * i for i in range(num_reqs)]

    proposer = make_proposer(draft_tp=1)
    proposer.speculative_config.num_speculative_tokens = num_speculative_tokens
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=num_reqs),
        max_num_reqs=16,
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=16,
        num_tokens_paddings=[16, 32, 64, 128],
        num_reqs_paddings=[16],
        device=device,
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: False,
    )

    chunks = []
    start = 0
    for nr in chunk_sizes:
        chunks.append(
            _make_chunk(
                input_ids=torch.zeros(16, dtype=torch.int32, device=device),
                position_ids=torch.zeros(16, dtype=torch.int32, device=device),
                query_start_loc_np=np.arange(nr + 1, dtype=np.int32),
                start_index=start,
                num_reqs=nr,
                hidden=hidden_size,
                device=device,
                attn_ctx=SimpleNamespace(use_max_model_len=True),
            )
        )
        start += nr
    proposer.draft_chunks = chunks

    # A traceable stub (not a MagicMock): propose() now calls
    # combine_hidden_states / compute_logits inside @torch.compile regions
    # (_draft_combine_hidden_states / _draft_propose_token), and torch.compile
    # with fullgraph=True cannot trace a MagicMock. combine is identity; the
    # argmax of the one-hot logits recovers round(hidden[:, 0]) as the token.
    class _StubDraftModel:
        # Mirrors the real draft's `.model.use_aux_hidden_state`, read by
        # _draft_uses_aux_hidden_state() to pick the combine path.
        model = SimpleNamespace(use_aux_hidden_state=True)

        def combine_hidden_states(self, x):
            return x

        def compute_logits(self, hidden):
            tokens = hidden[:, 0].round().clamp(min=0).to(torch.int64)
            return torch.nn.functional.one_hot(tokens, vocab_size).to(torch.float32)

    proposer.draft_model = _StubDraftModel()

    # Per-chunk next_tokens sentinels to verify propose threads the right one
    # to each chunk's _prepare_draft_inputs.
    nt_per_chunk = [
        torch.full(
            (nr, num_speculative_tokens + 1), 700 + ci, dtype=torch.int32, device=device
        )
        for ci, nr in enumerate(chunk_sizes)
    ]
    received_next_tokens = []

    # Per-chunk: accepted-prefix slots are the first `num_reqs` rows.
    def _prepare(chunk, *_args, **_kwargs):
        received_next_tokens.append(_kwargs.get("next_tokens_device"))
        padded = 16
        local_idx = torch.arange(chunk.num_reqs, device=device)
        # num_rejected: the async (is_async, return_device) path consumes this
        # via _maybe_pad_dim0, so it must be a device tensor (mirroring the real
        # async _prepare_draft_inputs, which derives it on-device), not numpy.
        return (
            torch.zeros(padded, dtype=torch.int32, device=device),
            torch.zeros(padded, dtype=torch.int32, device=device),
            local_idx,
            torch.ones(chunk.num_reqs, dtype=torch.int32, device=device),
        )

    proposer._prepare_draft_inputs = _prepare

    def _forward_draft(*, chunk, input_ids, step_idx, **_kwargs):
        n = input_ids.shape[0]
        last_hidden = torch.zeros((n, hidden_size), device=device)
        if step_idx == 0:
            base = torch.tensor(
                base_token_ids[chunk.start_index : chunk.start_index + chunk.num_reqs],
                dtype=torch.float32,
                device=device,
            )
            last_hidden[torch.arange(chunk.num_reqs, device=device), 0] = base
        else:
            # input_ids carries the previous step's draft tokens; +1 each step.
            last_hidden[:, 0] = (input_ids + 1).to(torch.float32)
        return last_hidden, last_hidden

    proposer._forward_draft = _forward_draft

    result = proposer.propose(
        sampled_token_ids=[[0]] * num_reqs,
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
        return_device=return_device,
        next_tokens_per_chunk=nt_per_chunk,
    )

    # propose threads each chunk's next_tokens to its _prepare_draft_inputs.
    assert len(received_next_tokens) == len(chunk_sizes)
    for ci in range(len(chunk_sizes)):
        assert received_next_tokens[ci] is nt_per_chunk[ci]

    expected = [
        [base_token_ids[i] + step for step in range(num_speculative_tokens)]
        for i in range(num_reqs)
    ]
    if return_device:
        # Async path: raw [num_reqs, K] device tensor, same values.
        assert isinstance(result, torch.Tensor)
        assert result.shape == (num_reqs, num_speculative_tokens)
        assert result.device.type == device.type
        assert result.cpu().tolist() == expected
    else:
        assert result == expected


def test_draft_combine_input_size_no_aux_hidden_state():
    proposer = make_proposer(draft_tp=1)
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8192),
        model=SimpleNamespace(use_aux_hidden_state=False),
    )
    assert proposer._draft_uses_aux_hidden_state() is False
    assert proposer._draft_combine_input_size() == 8192


def test_draft_combine_input_size_with_aux_hidden_state():
    proposer = make_proposer(draft_tp=1)
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8192),
        model=SimpleNamespace(use_aux_hidden_state=True, fc_input_size=24576),
    )
    assert proposer._draft_uses_aux_hidden_state() is True
    assert proposer._draft_combine_input_size() == 24576


@pytest.mark.tpu_test
def test_propose_without_aux_hidden_state(device):
    hidden_size = 8
    proposer = make_proposer(draft_tp=1)
    proposer.speculative_config.num_speculative_tokens = 1
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=1),
        max_num_reqs=16,
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=16,
        num_tokens_paddings=[16],
        num_reqs_paddings=[16],
        device=device,
        _dp_lockstep_enabled=lambda: False,
    )

    aux = torch.full((16, hidden_size), 111.0, device=device)
    plain_hidden = torch.full((16, hidden_size), 222.0, device=device)
    chunk = _make_chunk(
        input_ids=torch.zeros(16, dtype=torch.int32, device=device),
        position_ids=torch.zeros(16, dtype=torch.int32, device=device),
        query_start_loc_np=np.arange(2, dtype=np.int32),
        start_index=0,
        num_reqs=1,
        hidden=hidden_size,
        device=device,
        attn_ctx=SimpleNamespace(use_max_model_len=True),
        hidden_states=plain_hidden,
    )
    chunk.aux_hidden_states = [aux]
    proposer.draft_chunks = [chunk]

    # Plain stub, not a MagicMock: compute_logits runs inside the
    # @torch.compile(fullgraph=True) _draft_propose_token wrapper, which
    # cannot trace mocks (same reason test_propose uses _StubDraftModel).
    combine_calls = []

    class _StubNoAuxDraftModel:
        model = SimpleNamespace(use_aux_hidden_state=False)

        def combine_hidden_states(self, x):
            combine_calls.append(x)
            return x

        def compute_logits(self, hidden):
            return torch.zeros((hidden.shape[0], 4), device=device)

    proposer.draft_model = _StubNoAuxDraftModel()

    def _prepare(chunk, *_args, **_kwargs):
        return (
            torch.zeros(16, dtype=torch.int32, device=device),
            torch.zeros(16, dtype=torch.int32, device=device),
            torch.arange(chunk.num_reqs, device=device),
            np.zeros(chunk.num_reqs, dtype=np.int32),
        )

    proposer._prepare_draft_inputs = _prepare

    def _forward_draft(*, input_ids, **_kwargs):
        n = input_ids.shape[0]
        last_hidden = torch.zeros((n, hidden_size), device=device)
        return last_hidden, last_hidden

    proposer._forward_draft = _forward_draft

    proposer.propose(
        sampled_token_ids=[[0]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )

    # combine_hidden_states must see the plain hidden_states tensor, not the
    # (single-element, but distinct-valued) aux_hidden_states concatenation.
    assert len(combine_calls) == 1
    assert torch.equal(combine_calls[0], plain_hidden)


def test_propose_empty_batch():
    proposer = make_proposer(draft_tp=1)
    proposer.runner = SimpleNamespace(input_batch=SimpleNamespace(num_reqs=0))
    assert (
        proposer.propose([], [], None, SimpleNamespace(num_scheduled_tokens={})) == []
    )


def _lockstep_draft_trace(
    monkeypatch, method, K, num_chunks, num_real, *, step0_gather=False
):
    """The draft programs one EP-DP lockstep rank emits in a step whose
    coordinated chunk bound is `num_chunks`: propose() with `num_real` real
    chunks, or the idle-rank replay when it has none.

    `step0_gather` installs the MTP step-0 post-attention gather on the draft,
    with the separate loop-step program it gets when the fused loop is off,
    and stubs `_forward_draft` on the class."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    monkeypatch.setattr(e3, "synchronize_tensors", lambda *a, **k: None)
    bucket, reqs = 64, 16
    proposer = make_proposer(draft_tp=1, method=method)
    proposer.speculative_config.num_speculative_tokens = K
    proposer._draft_has_moe_cache = True
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=num_real * reqs),
        _dp_target_bucket=bucket,
        _dp_step_max_reqs=reqs,
        _dp_step_num_chunks=num_chunks,
        num_reqs_max_model_len=reqs,
        num_reqs_most_model_len=None,
        max_num_reqs=reqs,
        num_tokens_paddings=[16, 32, 64],
        num_reqs_paddings=[16],
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.float32,
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: True,
    )
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8),
        model=SimpleNamespace(use_aux_hidden_state=True, fc_input_size=24),
    )

    trace = []

    def combine(*aux):
        trace.append(("combine", [tuple(a.shape) for a in aux]))
        return aux[0]

    def forward(*, step_idx, num_tokens_padded, step0_gather_indices=None, **_):
        trace.append(
            (
                "forward",
                step_idx,
                num_tokens_padded,
                None if step0_gather_indices is None else step0_gather_indices.shape,
            )
        )
        hidden = torch.zeros((num_tokens_padded, 8))
        return hidden, hidden

    def propose_token(hidden):
        trace.append(("lm_head", tuple(hidden.shape)))
        return torch.zeros(hidden.shape[0], dtype=torch.int32)

    proposer._draft_combine_hidden_states = combine
    if step0_gather:
        import vllm_torchtpu.models.vllm.qwen3_next_patch as qwen3_next_patch

        monkeypatch.setattr(
            qwen3_next_patch, "is_step0_post_attn_gather_installed", lambda _m: True
        )
        monkeypatch.setattr(
            Eagle3Proposer, "_forward_draft", lambda _self, **kw: forward(**kw)
        )
        proposer._mtp_loop_model = object()
    else:
        proposer._forward_draft = forward
    proposer._draft_propose_token = propose_token
    proposer._draft_gather_rows = lambda h, pos, lh, _idx, *_: (
        h[:reqs],
        pos[:reqs],
        lh[:reqs],
    )
    proposer._prepare_draft_inputs = lambda *_a, **_k: (
        torch.zeros(bucket, dtype=torch.int32),
        torch.zeros(bucket, dtype=torch.int32),
        torch.arange(reqs, dtype=torch.int64),
        np.zeros(reqs, dtype=np.int32),
    )

    if num_real == 0:
        proposer.run_dp_dummy_draft(num_chunks)
        return trace
    proposer.draft_chunks = [
        _make_chunk(
            input_ids=torch.zeros(bucket, dtype=torch.int32),
            position_ids=torch.zeros(bucket, dtype=torch.int32),
            query_start_loc_np=np.arange(reqs + 1, dtype=np.int32),
            start_index=ci * reqs,
            num_reqs=reqs,
            device=torch.device("cpu"),
            hidden_states=torch.zeros((bucket, 8)),
            attn_ctx=SimpleNamespace(use_max_model_len=True),
        )
        for ci in range(num_real)
    ]
    proposer.propose(
        sampled_token_ids=[[0]] * (num_real * reqs),
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )
    return trace


@pytest.mark.parametrize("method", ["eagle3", "mtp"])
@pytest.mark.parametrize("K", [1, 2, 3])
@pytest.mark.parametrize("num_chunks", [1, 2, 3])
def test_dp_lockstep_draft_trace_independent_of_real_chunk_count(
    monkeypatch, method, K, num_chunks
):
    """Every EP-DP lockstep rank must emit the same draft program sequence in a
    step, however many of the coordinated chunks it fills with real requests.

    Collectives pair across ranks in emission order. A rank that ran its
    padding chunks chunk-major after its real ones paired a first pass
    @bucket against a peer's loop step @p, and the DP group hung.
    """
    full = _lockstep_draft_trace(monkeypatch, method, K, num_chunks, num_chunks)
    for num_real in range(num_chunks):
        padded = _lockstep_draft_trace(monkeypatch, method, K, num_chunks, num_real)
        assert padded == full, f"{num_real} of {num_chunks} chunks real"


@pytest.mark.parametrize("K", [1, 2, 3])
@pytest.mark.parametrize("num_chunks", [1, 2, 3])
def test_dp_lockstep_draft_trace_matches_with_mtp_step0_gather(
    monkeypatch, K, num_chunks
):
    """An MTP draft with the step-0 post-attention gather installed still
    emits one draft program sequence per lockstep step, however many chunks
    are real: a real chunk's step 0 runs the plain forward over the
    coordinated bucket, as the padding chunks and the idle-rank replay do,
    and its MoE never runs over the gathered loop-bucket rows."""
    full = _lockstep_draft_trace(
        monkeypatch, "mtp", K, num_chunks, num_chunks, step0_gather=True
    )
    assert all(entry[3] is None for entry in full if entry[0] == "forward")
    for num_real in range(num_chunks):
        padded = _lockstep_draft_trace(
            monkeypatch, "mtp", K, num_chunks, num_real, step0_gather=True
        )
        assert padded == full, f"{num_real} of {num_chunks} chunks real"


@pytest.mark.parametrize("lockstep", [False, True])
def test_mtp_step0_post_attn_gather_off_under_dp_lockstep(monkeypatch, lockstep):
    """An installed step-0 gather runs on a MoE MTP draft unless EP-DP
    lockstep pads its draft steps."""
    import vllm_torchtpu.models.vllm.qwen3_next_patch as qwen3_next_patch

    monkeypatch.setattr(
        qwen3_next_patch, "is_step0_post_attn_gather_installed", lambda _m: True
    )
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer._draft_has_moe_cache = True
    proposer.draft_model = SimpleNamespace()
    proposer.runner = SimpleNamespace(_dp_lockstep_enabled=lambda: lockstep)
    chunk = SimpleNamespace(
        sequence_layout_plan=SimpleNamespace(kind=SequenceLayoutKind.ALL)
    )
    assert proposer._use_mtp_step0_post_attn_gather(chunk) is (not lockstep)


@pytest.mark.parametrize("lockstep", [False, True])
def test_fused_loop_is_not_built_under_dp_lockstep(monkeypatch, lockstep):
    """propose runs the per-step loop under EP-DP lockstep, so the fused MTP
    loop program, which _precompile_compute_logits would warm for every
    bucket, is built only off lockstep."""
    import vllm_torchtpu.spec_decode.eagle3 as e3
    import vllm_torchtpu.spec_decode.mtp_fused_loop as mtp_fused_loop

    monkeypatch.setattr(e3.envs, "VLLM_TPU_FUSED_DRAFT_LOOP", True)
    built = []

    def build(**kwargs):
        built.append(kwargs)
        return torch.nn.Identity()

    monkeypatch.setattr(mtp_fused_loop, "build_mtp_fused_loop", build)
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_kw: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        e3, "set_current_vllm_config", lambda _config: contextlib.nullcontext()
    )
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.draft_model = SimpleNamespace(
        _dynamic_arg_dims={"input_ids": 0, "positions": 0, "hidden_states": 0}
    )
    proposer.runner = SimpleNamespace(
        _dp_lockstep_enabled=lambda: lockstep, mesh=None, max_num_reqs=8
    )
    proposer._get_loop_vllm_config = lambda: SimpleNamespace()

    proposer._build_mtp_fused_loop()

    assert (proposer._mtp_fused_loop is None) is lockstep
    assert len(built) == (0 if lockstep else 1)


@pytest.mark.parametrize("installed", [False, True], ids=["no_gather", "gather"])
def test_fused_loop_takes_the_step0_gather_form(monkeypatch, installed):
    """With the step-0 post-attention gather installed, the fused MTP loop
    program takes step 0's carry at one fixed row count: it is built without
    a dynamic hidden_states dim, and its max p is the loop bucket of
    max_num_reqs. Without it, the program keeps the draft's dims and max p is
    0. Either way its lm-head is the greedy draft head."""
    import vllm_torchtpu.models.vllm.qwen3_next_patch as qwen3_next_patch
    import vllm_torchtpu.spec_decode.eagle3 as e3
    import vllm_torchtpu.spec_decode.mtp_fused_loop as mtp_fused_loop

    monkeypatch.setattr(e3.envs, "VLLM_TPU_FUSED_DRAFT_LOOP", True)
    built = []
    program = torch.nn.Identity()

    def build(**kwargs):
        built.append(kwargs)
        return program

    monkeypatch.setattr(mtp_fused_loop, "build_mtp_fused_loop", build)
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_kw: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        e3, "set_current_vllm_config", lambda _config: contextlib.nullcontext()
    )
    draft_dims = {"input_ids": 0, "positions": 0, "hidden_states": 0}
    draft = SimpleNamespace(_dynamic_arg_dims=dict(draft_dims))
    monkeypatch.setattr(
        qwen3_next_patch,
        "is_step0_post_attn_gather_installed",
        lambda model: installed and model is draft,
    )
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.draft_model = draft
    owner = SimpleNamespace()
    proposer._draft_greedy_head_owner = owner
    # Loop bucket of 12 requests: 16, not max_num_reqs itself.
    proposer.runner = SimpleNamespace(
        _dp_lockstep_enabled=lambda: False,
        mesh=None,
        max_num_reqs=12,
        num_reqs_paddings=[8],
        num_tokens_paddings=[8, 16, 32, 64],
    )
    proposer._get_loop_vllm_config = lambda: SimpleNamespace()

    proposer._build_mtp_fused_loop()

    gather = installed
    assert proposer._mtp_fused_loop is program
    assert len(built) == 1
    (kwargs,) = built
    assert kwargs["mtp"] is draft
    assert kwargs["num_steps"] == 2
    assert kwargs["greedy_head_owner"] is owner
    expected_dims = dict(draft_dims)
    if gather:
        del expected_dims["hidden_states"]
    assert kwargs["dynamic_arg_dims"] == expected_dims
    # The draft's own dims are not changed for its per-step forwards.
    assert draft._dynamic_arg_dims == draft_dims
    assert proposer._mtp_fused_loop_max_p == (16 if gather else 0)


@pytest.mark.parametrize("lockstep", [False, True])
def test_load_model_skips_step0_gather_loop_model_under_dp_lockstep(
    monkeypatch, lockstep
):
    """load_model builds the step-0 gather's loop-step program only where the
    gather can run, so under EP-DP lockstep steps 1..K-1 run the draft."""
    monkeypatch.setenv("VLLM_TPU_FUSED_DRAFT_LOOP", "0")
    proposer = make_proposer(draft_tp=1, target_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 2
    proposer.runner._dp_lockstep_enabled = lambda: lockstep
    proposer._draft_has_moe_cache = True
    draft, target = _make_vocab_models()

    def load_draft_model(_target):
        proposer.draft_model = draft

    proposer._load_draft_model = load_draft_model
    monkeypatch.setattr(
        spec_decode_utils, "gather_sharded_weight", _fake_gather_sharded_weight
    )
    built = []
    monkeypatch.setattr(
        Eagle3Proposer,
        "_build_mtp_step0_gather_loop_model",
        lambda _self: built.append(True),
    )

    with mock.patch(
        "vllm_torchtpu.spec_decode.eagle3.get_layers_from_vllm_config", return_value={}
    ):
        proposer.load_model(target)

    assert built == ([] if lockstep else [True])


def test_loop_bucket_follows_dp_step_max_reqs_under_sharded_lockstep():
    """Sharded EP-DP lockstep sizes the loop bucket from the step's DP-wide max
    per-chunk request count, not max_num_reqs; the replicated draft keeps the
    per-chunk bucket."""
    proposer = make_proposer(draft_tp=2, target_tp=2)
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[16, 32, 64, 128],
        num_reqs_paddings=[16],
        max_num_reqs=128,
        _dp_step_max_reqs=10,
        _dp_lockstep_enabled=lambda: True,
    )
    assert proposer._loop_bucket(1) == 16
    assert proposer._loop_bucket(10) == 16
    assert proposer._loop_bucket(0) == 16
    proposer.runner._dp_step_max_reqs = 50
    assert proposer._loop_bucket(1) == 64
    assert proposer._loop_bucket(33) == 64
    with pytest.raises(AssertionError, match="DP-coordinated"):
        proposer._loop_bucket(51)

    rep = make_proposer(draft_tp=1, target_tp=2)
    rep.runner = SimpleNamespace(
        num_tokens_paddings=[16, 32, 64, 128],
        num_reqs_paddings=[16],
        _dp_lockstep_enabled=lambda: False,
    )
    assert rep._loop_bucket(1) == 16
    assert rep._loop_bucket(33) == 64


def test_run_dp_dummy_draft_sharded_replays_propose_trace(monkeypatch):
    """Sharded draft under EP-DP lockstep: each padding chunk must replay the
    real propose's collective trace — combine (1/chunk), first-pass forward
    @bucket, K lm-head gathers @constant loop bucket, K-1 loop forwards @that
    bucket — not just K bare forwards, and in propose()'s step-major order."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    monkeypatch.setattr(e3, "synchronize_tensors", lambda *a, **k: None)

    proposer = make_proposer(draft_tp=2, target_tp=2)
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.runner = SimpleNamespace(
        _dp_target_bucket=64,
        _dp_step_max_reqs=16,
        num_reqs_max_model_len=16,
        max_num_reqs=16,
        num_tokens_paddings=[16, 32, 64],
        num_reqs_paddings=[16],
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.float32,
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: True,
    )
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8),
        model=SimpleNamespace(fc_input_size=24),
    )
    proposer._draft_uses_aux_hidden_state = lambda: True

    combine, fwd, tok_shapes = [], [], []
    proposer._draft_combine_hidden_states = lambda *a: combine.append(a)

    def fake_forward(**kw):
        fwd.append(kw)
        return (torch.zeros((kw["num_tokens_padded"], 8)), None)

    proposer._forward_draft = fake_forward

    def fake_propose_token(h):
        tok_shapes.append(tuple(h.shape))
        return torch.zeros(h.shape[0], dtype=torch.int32)

    proposer._draft_propose_token = fake_propose_token

    proposer.run_dp_dummy_draft(2)

    # One combine per chunk, at the coordinated bucket width (aux thirds).
    assert len(combine) == 2
    assert all(t.shape == (64, 8) for t in combine[0])
    # Both chunks' first passes @bucket=64, then each of the K-1 loop steps
    # @p=16 across both (p = pad(_dp_step_max_reqs)).
    assert [f["num_tokens_padded"] for f in fwd] == [64, 64, 16, 16, 16, 16]
    assert [f["step_idx"] for f in fwd] == [0, 0, 1, 1, 2, 2]
    # Loop steps carry the loop metadata tensors (shape parity with propose).
    assert all(
        f.get("loop_query_start_loc") is not None for f in fwd if f["step_idx"] > 0
    )
    # K lm-head gathers per chunk, all at the constant loop bucket.
    assert tok_shapes == [(16, 8)] * 6


def test_run_dp_dummy_draft_mtp_replays_no_combine(monkeypatch):
    """An MTP draft has no combine_hidden_states, so the replay must not
    emit one.

    propose() runs combine only for eagle3; MTP feeds the target hidden
    state straight to the forward. Replaying a combine here would both
    raise AttributeError on the draft and add a step the real trace does
    not have.
    """
    import vllm_torchtpu.spec_decode.eagle3 as e3

    monkeypatch.setattr(e3, "synchronize_tensors", lambda *a, **k: None)

    proposer = make_proposer(draft_tp=1, target_tp=1, method="qwen3_next_mtp")
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.runner = SimpleNamespace(
        _dp_target_bucket=64,
        _dp_step_max_reqs=16,
        num_reqs_max_model_len=16,
        max_num_reqs=16,
        num_tokens_paddings=[16, 32, 64],
        num_reqs_paddings=[16],
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.float32,
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: True,
    )
    # A real Qwen3_5MoeMTP has no combine_hidden_states attribute at all;
    # SimpleNamespace reproduces that, so a stray call raises here too.
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8),
        model=SimpleNamespace(use_aux_hidden_state=False),
    )
    proposer._draft_has_moe_cache = True

    fwd, tok_shapes = [], []

    def fake_forward(**kw):
        fwd.append(kw)
        return (torch.zeros((kw["num_tokens_padded"], 8)), None)

    proposer._forward_draft = fake_forward

    def fake_propose_token(h):
        tok_shapes.append(tuple(h.shape))
        return torch.zeros(h.shape[0], dtype=torch.int32)

    proposer._draft_propose_token = fake_propose_token

    proposer.run_dp_dummy_draft(2)

    # Same forward/lm-head trace as eagle3, only without the combine step.
    assert [f["num_tokens_padded"] for f in fwd] == [64, 64, 16, 16, 16, 16]
    assert [f["step_idx"] for f in fwd] == [0, 0, 1, 1, 2, 2]
    assert tok_shapes == [(16, 8)] * 6


def test_run_dp_dummy_draft_loop_bucket_below_num_reqs_max_model_len(monkeypatch):
    """An idle rank's loop steps run at the peers' coordinated p, which can be
    below num_reqs_max_model_len; the loop metadata must fit inside p."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    monkeypatch.setattr(e3, "synchronize_tensors", lambda *a, **k: None)

    proposer = make_proposer(draft_tp=1, target_tp=1, method="qwen3_next_mtp")
    proposer.speculative_config.num_speculative_tokens = 2
    proposer.runner = SimpleNamespace(
        _dp_target_bucket=64,
        _dp_step_max_reqs=5,
        num_reqs_max_model_len=64,
        max_num_reqs=64,
        num_tokens_paddings=[16, 32, 64],
        num_reqs_paddings=[16],
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.float32,
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: True,
    )
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8),
        model=SimpleNamespace(use_aux_hidden_state=False),
    )
    proposer._draft_has_moe_cache = True

    fwd, tok_shapes = [], []

    def fake_forward(**kw):
        fwd.append(kw)
        return (torch.zeros((kw["num_tokens_padded"], 8)), None)

    proposer._forward_draft = fake_forward

    def fake_propose_token(h):
        tok_shapes.append(tuple(h.shape))
        return torch.zeros(h.shape[0], dtype=torch.int32)

    proposer._draft_propose_token = fake_propose_token

    proposer.run_dp_dummy_draft(1)

    assert [f["num_tokens_padded"] for f in fwd] == [64, 16]
    assert tok_shapes == [(16, 8)] * 2
    loop = fwd[1]
    assert int(loop["loop_query_start_loc"].max()) == 16
    assert loop["loop_request_distribution"].tolist() == [16, 16, 16]


@pytest.mark.parametrize("uses_mrope", [False, True])
def test_run_dp_dummy_draft_positions_match_draft_graph_rank(monkeypatch, uses_mrope):
    """Dummy positions must carry the rank the draft graph was compiled for.

    The draft's compiled graph marks `positions` dim -1 dynamic, so on an
    mrope model it is specialized on the [3, N] rank the real propose
    passes. A 1-D dummy trips the guard with `IndexError: Dimension out of
    range`. The attn-metadata build is the opposite: it always wants the
    1-D token positions, like runner.position_ids.
    """
    import vllm_torchtpu.spec_decode.eagle3 as e3

    monkeypatch.setattr(e3, "synchronize_tensors", lambda *a, **k: None)

    proposer = make_proposer(draft_tp=1, target_tp=1, method="qwen3_next_mtp")
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.runner = SimpleNamespace(
        _dp_target_bucket=64,
        _dp_step_max_reqs=16,
        num_reqs_max_model_len=16,
        max_num_reqs=16,
        num_tokens_paddings=[16, 32, 64],
        num_reqs_paddings=[16],
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.float32,
        uses_mrope=uses_mrope,
        _dp_lockstep_enabled=lambda: True,
    )
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8),
        model=SimpleNamespace(use_aux_hidden_state=False),
    )
    proposer._draft_has_moe_cache = True

    fwd = []

    def fake_forward(**kw):
        fwd.append(kw)
        return (torch.zeros((kw["num_tokens_padded"], 8)), None)

    proposer._forward_draft = fake_forward
    proposer._draft_propose_token = lambda h: torch.zeros(h.shape[0], dtype=torch.int32)

    proposer.run_dp_dummy_draft(1)

    first, loop = fwd[0], fwd[1]
    if uses_mrope:
        # [3, N] for both the first pass (bucket) and the loop carry (p).
        assert first["positions"].shape == (3, 64)
        assert loop["positions"].shape == (3, 16)
    else:
        assert first["positions"].shape == (64,)
        assert loop["positions"].shape == (16,)
    # The attn-metadata override stays 1-D either way.
    assert first["chunk"].attn_ctx.position_ids_override.shape == (64,)


@pytest.mark.tpu_test
def test_build_draft_attn_metadata_loop_cache(device):
    """Loop iterations >= 2 must reuse the step-1 metadata objects with only
    seq_lens swapped (advanced by +1), value-identical to a full rebuild."""
    import dataclasses as dc

    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

    proposer = make_proposer(draft_tp=1)
    proposer._draft_attn_layer_names = {"draft.attn.0"}
    runner = SimpleNamespace(
        _has_mamba_state=False,
        _unified_kv_layout=False,
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=8,
        device=device,
        _attn_metadata_builder_ctx=None,
        empty_slot_mappings={},
    )
    proposer.runner = runner

    # chunk_ctx.seq_lens is the full [kernel_num_reqs]-padded tensor in
    # production; tail entries are ignored by the kernel.
    base_seq_lens = torch.tensor(
        [5, 9, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=device
    )
    chunk = SimpleNamespace(
        num_reqs=2,
        start_index=0,
        query_start_loc_np=np.array([0, 1, 2], dtype=np.int32),
        attn_ctx=SimpleNamespace(
            use_max_model_len=True,
            seq_lens=base_seq_lens,
            query_start_loc="QSL",
            request_distribution="RD",
            position_ids_override=None,
            sequence_layout_descriptor=SequenceLayoutDescriptor(),
        ),
    )

    build_calls = []

    def fake_build_attention_metadata(**kw):
        build_calls.append(kw)
        ctx = runner._attn_metadata_builder_ctx
        md = AttentionMetadata(
            input_positions=torch.zeros(1, device=device),
            block_tables=torch.zeros(1, dtype=torch.int32, device=device),
            seq_lens=ctx.seq_lens,
            query_start_loc=ctx.query_start_loc,
            request_distribution=ctx.request_distribution,
        )
        return {"draft.attn.0": md, "target.attn.0": md}, None

    runner._build_attention_metadata = fake_build_attention_metadata
    loop_qsl = torch.arange(9, dtype=torch.int32, device=device)
    loop_rd = torch.tensor([2, 2, 2], dtype=torch.int32, device=device)

    def build(step):
        return proposer._build_draft_attn_metadata(
            chunk,
            step_idx=step,
            seq_lens_delta=step,
            num_rejected_np=np.array([1, 0], dtype=np.int32),
            num_tokens_padded=8,
            loop_query_start_loc=loop_qsl,
            loop_request_distribution=loop_rd,
        )

    md1 = build(1)
    assert len(build_calls) == 1
    md2 = build(2)
    md3 = build(3)
    # No further upstream builder calls after step 1.
    assert len(build_calls) == 1
    # Draft-layer filter held; non-seq_lens fields are the SAME objects.
    assert set(md2) == {"draft.attn.0"}
    assert md2["draft.attn.0"].block_tables is md1["draft.attn.0"].block_tables
    assert md2["draft.attn.0"].query_start_loc is loop_qsl
    # seq_lens advance: step s = base + s - rejected.
    rej = torch.tensor([1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=device)
    for s, md in ((1, md1), (2, md2), (3, md3)):
        expect = base_seq_lens + s - rej
        assert torch.equal(md["draft.attn.0"].seq_lens.cpu(), expect.cpu()), s
    # Cached objects are fresh dataclass copies, not mutated step-1 objects.
    assert md2["draft.attn.0"] is not md1["draft.attn.0"]
    assert dc.is_dataclass(md2["draft.attn.0"])


@pytest.mark.tpu_test
def test_build_draft_attn_metadata_propagates_chunk_layout_descriptor(device):
    """Rebuilding draft metadata must preserve the target chunk's PCP
    descriptor; defaulting it to ALL selects an incompatible attention path."""
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer._draft_attn_layer_names = {"draft.attn.0"}
    descriptor = _rank0_pcp_plan().descriptor
    runner = SimpleNamespace(
        _has_mamba_state=False,
        _unified_kv_layout=False,
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=8,
        device=device,
        _attn_metadata_builder_ctx=None,
        empty_slot_mappings={},
    )
    proposer.runner = runner
    captured_descriptors = []

    def fake_build_attention_metadata(**_kwargs):
        ctx = runner._attn_metadata_builder_ctx
        captured_descriptors.append(ctx.sequence_layout_descriptor)
        md = AttentionMetadata(
            input_positions=torch.zeros(3, device=device),
            block_tables=torch.zeros(1, dtype=torch.int32, device=device),
            seq_lens=ctx.seq_lens,
            query_start_loc=ctx.query_start_loc,
            request_distribution=ctx.request_distribution,
        )
        return {"draft.attn.0": md}, None

    runner._build_attention_metadata = fake_build_attention_metadata
    chunk = SimpleNamespace(
        num_reqs=2,
        start_index=0,
        query_start_loc_np=np.array([0, 2, 5], dtype=np.int32),
        attn_ctx=SimpleNamespace(
            use_max_model_len=True,
            seq_lens=torch.tensor(
                [2, 3, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=device
            ),
            query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32, device=device),
            request_distribution=torch.tensor(
                [0, 2, 2], dtype=torch.int32, device=device
            ),
            position_ids_override=None,
            sequence_layout_descriptor=descriptor,
        ),
    )

    proposer._build_draft_attn_metadata(
        chunk,
        step_idx=0,
        seq_lens_delta=0,
        num_rejected_np=np.zeros(2, dtype=np.int32),
        num_tokens_padded=3,
    )

    assert captured_descriptors == [descriptor]


def _target_md_chunk(device, attn_metadata, position_ids_override=None):
    """A 2-request chunk whose target forward built `attn_metadata`."""
    return SimpleNamespace(
        num_reqs=2,
        start_index=0,
        query_start_loc_np=np.array([0, 4, 8], dtype=np.int32),
        attn_ctx=SimpleNamespace(
            use_max_model_len=True,
            seq_lens=torch.tensor(
                [5, 9, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=device
            ),
            query_start_loc=torch.tensor(
                [0, 4, 8, 8, 8, 8, 8, 8, 8], dtype=torch.int32, device=device
            ),
            request_distribution=torch.tensor(
                [0, 2, 2], dtype=torch.int32, device=device
            ),
            position_ids_override=position_ids_override,
            sequence_layout_descriptor=SequenceLayoutDescriptor(),
        ),
        attn_metadata=attn_metadata,
    )


def _md_reuse_runner(device):
    def no_rebuild(**_kwargs):
        raise AssertionError("draft metadata was rebuilt")

    return SimpleNamespace(
        _has_mamba_state=True,
        _unified_kv_layout=True,
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=8,
        device=device,
        _attn_metadata_builder_ctx=None,
        empty_slot_mappings={},
        _build_attention_metadata=no_rebuild,
    )


@pytest.mark.tpu_test
def test_build_draft_attn_metadata_reuses_target_metadata(device):
    """With the target forward's metadata on the chunk, step 0 returns its
    draft-layer entries and loop steps swap only seq_lens / query_start_loc /
    request_distribution, with no rebuild. Mamba state and the unified pool,
    which disable the rebuild-path loop cache, do not matter here."""
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer._draft_attn_layer_names = {"draft.attn.0", "draft.attn.1"}
    proposer.runner = _md_reuse_runner(device)
    chunk = _target_md_chunk(device, None)
    chunk_ctx = chunk.attn_ctx
    shared = AttentionMetadata(
        input_positions=torch.zeros(8, device=device),
        block_tables=torch.arange(16, dtype=torch.int32, device=device),
        seq_lens=chunk_ctx.seq_lens,
        query_start_loc=chunk_ctx.query_start_loc,
        request_distribution=chunk_ctx.request_distribution,
    )
    mamba = AttentionMetadata(input_positions=torch.zeros(8, device=device))
    chunk.attn_metadata = {
        "target.attn.0": shared,
        "draft.attn.0": shared,
        "draft.attn.1": shared,
        "target.gdn.0": mamba,
    }

    md0 = proposer._build_draft_attn_metadata(
        chunk, step_idx=0, seq_lens_delta=0, num_rejected_np=None
    )
    assert set(md0) == {"draft.attn.0", "draft.attn.1"}
    assert md0["draft.attn.0"] is md0["draft.attn.1"]
    step0_md = md0["draft.attn.0"]
    # Step 0 uses the target's tensors. On TPU only request_distribution is
    # swapped for a base copy of the same values (_with_base_request_distribution).
    assert step0_md.block_tables is shared.block_tables
    assert step0_md.seq_lens is shared.seq_lens
    assert step0_md.query_start_loc is shared.query_start_loc
    assert torch.equal(
        step0_md.request_distribution.cpu(), shared.request_distribution.cpu()
    )

    loop_input_deltas = []
    loop_step_attn_inputs = proposer._loop_step_attn_inputs

    def counting_loop_step_attn_inputs(*args, **kwargs):
        loop_input_deltas.append(kwargs["seq_lens_delta"])
        return loop_step_attn_inputs(*args, **kwargs)

    proposer._loop_step_attn_inputs = counting_loop_step_attn_inputs
    loop_qsl = torch.arange(9, dtype=torch.int32, device=device)
    loop_rd = torch.tensor([2, 2, 2], dtype=torch.int32, device=device)
    rej = torch.tensor([1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=device)
    for step in (1, 2, 3):
        md = proposer._build_draft_attn_metadata(
            chunk,
            step_idx=step,
            seq_lens_delta=step,
            num_rejected_np=None,
            num_rejected_dev=rej,
            loop_query_start_loc=loop_qsl,
            loop_request_distribution=loop_rd,
        )
        assert set(md) == {"draft.attn.0", "draft.attn.1"}
        # Layers sharing one metadata object still share one after the swap.
        assert md["draft.attn.0"] is md["draft.attn.1"]
        step_md = md["draft.attn.0"]
        assert step_md is not shared
        assert step_md.block_tables is shared.block_tables
        assert step_md.query_start_loc is loop_qsl
        assert step_md.request_distribution is loop_rd
        expect = chunk_ctx.seq_lens + step - rej
        assert torch.equal(step_md.seq_lens.cpu(), expect.cpu()), step
    # Steps >= 2 advance step 1's seq_lens rather than recomputing them.
    assert loop_input_deltas == [1]
    # The target's own metadata is untouched.
    assert shared.seq_lens is chunk_ctx.seq_lens
    assert shared.query_start_loc is chunk_ctx.query_start_loc


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "gap", ["missing_draft_layer", "dummy_chunk", "kv_shared_draft"]
)
def test_build_draft_attn_metadata_rebuilds_without_target_coverage(device, gap):
    """No reuse when the target metadata lacks a draft layer, the chunk is an
    EP-DP dummy (fixed positions), or the draft reads the target's KV cache
    (Gemma-4 MTP gets the group's full dict from the rebuild): the draft
    metadata is rebuilt."""
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer._draft_attn_layer_names = {"draft.attn.0"}
    runner = _md_reuse_runner(device)
    runner._has_mamba_state = False
    proposer.runner = runner
    md = AttentionMetadata(input_positions=torch.zeros(8, device=device))
    if gap == "missing_draft_layer":
        chunk = _target_md_chunk(device, {"target.attn.0": md})
    elif gap == "kv_shared_draft":
        proposer._draft_kv_shared = True
        chunk = _target_md_chunk(device, {"draft.attn.0": md})
    else:
        chunk = _target_md_chunk(
            device,
            {"draft.attn.0": md},
            position_ids_override=torch.zeros(8, dtype=torch.int32, device=device),
        )
    rebuilt = AttentionMetadata(input_positions=torch.ones(8, device=device))
    calls = []

    def rebuild(**kw):
        calls.append(kw)
        return {"draft.attn.0": rebuilt}, None

    runner._build_attention_metadata = rebuild
    out = proposer._build_draft_attn_metadata(
        chunk, step_idx=0, seq_lens_delta=0, num_rejected_np=None
    )
    assert len(calls) == 1
    assert out == {"draft.attn.0": rebuilt}


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_shared", [False, True], ids=["advancing", "kv_shared"])
def test_build_draft_attn_metadata_loop_cache_follows_seq_lens_delta(device, kv_shared):
    """A rebuilt loop step is reused by the steps after it, with seq_lens
    moved by the change in seq_lens_delta: +1 per step for a draft that
    appends a token, none for a KV-sharing draft (Gemma-4 MTP), whose
    seq_lens stay at step 1's."""
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer._draft_attn_layer_names = {"draft.attn.0"}
    proposer._draft_kv_shared = kv_shared
    runner = _md_reuse_runner(device)
    runner._has_mamba_state = False
    runner._unified_kv_layout = False
    proposer.runner = runner
    chunk = _target_md_chunk(device, None)
    rebuilds = []

    def rebuild(**_kwargs):
        seq_lens = runner._attn_metadata_builder_ctx.seq_lens
        rebuilds.append(seq_lens)
        md = AttentionMetadata(
            input_positions=torch.zeros(8, device=device), seq_lens=seq_lens
        )
        return {"draft.attn.0": md}, None

    runner._build_attention_metadata = rebuild
    loop_qsl = torch.arange(9, dtype=torch.int32, device=device)
    loop_rd = torch.tensor([2, 2, 2], dtype=torch.int32, device=device)
    rej = torch.tensor([1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=device)
    for step in (1, 2, 3):
        delta = 0 if kv_shared else step
        md = proposer._build_draft_attn_metadata(
            chunk,
            step_idx=step,
            seq_lens_delta=delta,
            num_rejected_np=None,
            num_rejected_dev=rej,
            loop_query_start_loc=loop_qsl,
            loop_request_distribution=loop_rd,
        )
        expect = chunk.attn_ctx.seq_lens + delta - rej
        assert torch.equal(md["draft.attn.0"].seq_lens.cpu(), expect.cpu()), step
    assert len(rebuilds) == 1


def test_load_draft_model_saves_and_wraps_with_draft_config(monkeypatch):
    """The exact copied config used to construct the draft must also be the
    TPU wrapper config; recovering it from an optional model attribute is not
    an equivalent contract."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.runner = SimpleNamespace(mesh=object())
    proposer.vllm_config.load_config = object()
    proposer.vllm_config.compilation_config = SimpleNamespace(
        inductor_compile_config={}
    )
    proposer.speculative_config.draft_model_config = SimpleNamespace(runner_type=None)
    loaded = {}

    class _Loader:
        def load_model(self, *, vllm_config, model_config):
            loaded["vllm_config"] = vllm_config
            loaded["model_config"] = model_config
            return object()

    wrapper_configs = []

    @contextlib.contextmanager
    def wrapper_context(*, mesh, vllm_config=None):
        del mesh
        wrapper_configs.append(vllm_config)
        yield

    monkeypatch.setattr(e3, "get_model_loader", lambda _cfg: _Loader())
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(
        e3, "set_current_vllm_config", lambda _cfg: contextlib.nullcontext()
    )
    monkeypatch.setattr(e3, "set_vllm_model_wrapper_context", wrapper_context)
    monkeypatch.setattr(e3, "_force_draft_tp1", lambda: contextlib.nullcontext())

    proposer._load_draft_model()

    assert proposer.draft_vllm_config is loaded["vllm_config"]
    assert wrapper_configs == [proposer.draft_vllm_config]


@pytest.mark.parametrize(
    "draft_tp, target_tp, draft_filter",
    [
        (1, 8, False),
        (8, 8, True),
        (1, 1, True),
    ],
)
def test_replicated_draft_load_disables_ep_weight_filter(
    monkeypatch, draft_tp, target_tp, draft_filter
):
    """A draft replicated below target TP (draft_tp=1, target_tp>1) forces tp=1
    while parallel_config stays at target TP, so loading must disable
    enable_ep_weight_filter on the active draft config without mutating the
    target config. Sharded drafts and target_tp=1 drafts keep the filter."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    proposer = make_proposer(draft_tp=draft_tp, target_tp=target_tp, method="mtp")
    proposer.vllm_config.parallel_config.enable_ep_weight_filter = True
    proposer.runner = SimpleNamespace(mesh=object())
    proposer.vllm_config.load_config = object()
    proposer.vllm_config.compilation_config = SimpleNamespace(
        inductor_compile_config={}
    )
    proposer.speculative_config.draft_model_config = SimpleNamespace(runner_type=None)
    active_config = [None]
    observed = {}

    @contextlib.contextmanager
    def _fake_set_current_vllm_config(cfg):
        prev = active_config[0]
        active_config[0] = cfg
        try:
            yield
        finally:
            active_config[0] = prev

    class _Loader:
        def load_model(self, *, vllm_config, model_config):
            observed["current_vllm_config"] = active_config[0]
            observed["arg_vllm_config"] = vllm_config
            return object()

    monkeypatch.setattr(e3, "get_model_loader", lambda _cfg: _Loader())
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(e3, "set_current_vllm_config", _fake_set_current_vllm_config)
    monkeypatch.setattr(
        e3,
        "set_vllm_model_wrapper_context",
        lambda **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(e3, "_force_draft_tp1", lambda: contextlib.nullcontext())

    proposer._load_draft_model()

    # Both model loaders read enable_ep_weight_filter via get_current_vllm_config().
    assert observed["current_vllm_config"] is not None
    assert observed["current_vllm_config"] is observed["arg_vllm_config"]
    assert (
        observed["current_vllm_config"].parallel_config.enable_ep_weight_filter
        is draft_filter
    )
    assert proposer.vllm_config.parallel_config.enable_ep_weight_filter is True


@pytest.mark.tpu_test
def test_forward_draft_uses_saved_draft_config_in_both_contexts(monkeypatch, device):
    """Both vLLM forward metadata and the TPU wrapper must observe the saved
    draft config so PCP descriptor and interleave configuration agree."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    proposer = make_proposer(draft_tp=1, method="mtp")
    draft_config = object()
    proposer.draft_vllm_config = draft_config
    proposer.runner = SimpleNamespace(
        mesh=object(),
        _dp_num_tokens_across_dp=lambda n: n,
        num_tokens_paddings=[16],
        num_reqs_paddings=[16],
        _token_padding_update=lambda *_a, **_k: None,
    )
    proposer._build_draft_attn_metadata = lambda **_kwargs: {"draft": "md"}

    class _Draft:
        def __call__(self, **kwargs):
            return kwargs["hidden_states"]

    proposer.draft_model = _Draft()
    seen = {}

    @contextlib.contextmanager
    def forward_context(metadata, vllm_config, **kwargs):
        seen["forward"] = (metadata, vllm_config, kwargs)
        yield

    @contextlib.contextmanager
    def wrapper_context(*, mesh, vllm_config=None):
        seen["wrapper"] = (mesh, vllm_config)
        yield

    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(e3, "set_forward_context", forward_context)
    monkeypatch.setattr(e3, "set_vllm_model_wrapper_context", wrapper_context)

    hidden = torch.arange(6, dtype=torch.float32, device=device).reshape(3, 2)
    last_hidden, carry = proposer._forward_draft(
        chunk=SimpleNamespace(num_reqs=3, query_start_loc_np=np.array([0, 1, 2, 3])),
        input_ids=torch.zeros(3, dtype=torch.int32, device=device),
        positions=torch.arange(3, dtype=torch.int32, device=device),
        target_hidden_states=hidden,
        step_idx=0,
        seq_lens_delta=0,
        num_rejected_np=None,
    )

    assert seen["forward"][1] is draft_config
    assert seen["wrapper"] == (proposer.runner.mesh, draft_config)
    assert torch.equal(last_hidden, hidden)
    assert torch.equal(carry, hidden)


def test_prefill_only_mtp_draft_cache_specs_require_full_attention():
    """A prefill-only producer rejects draft cache specs that need
    unsupported routing."""
    proposer = make_proposer(draft_tp=1, method="mtp")
    draft_attn_layer_names = {"draft.attn"}
    full_spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    proposer.runner = SimpleNamespace(
        get_kv_cache_spec=lambda: {"draft.attn": full_spec}
    )

    proposer._validate_prefill_only_draft_model(draft_attn_layer_names)

    mamba_spec = MambaSpec(block_size=1, shapes=((1, 4, 8),), dtypes=(torch.bfloat16,))
    proposer.runner = SimpleNamespace(
        get_kv_cache_spec=lambda: {"draft.attn": mamba_spec}
    )
    with pytest.raises(NotImplementedError, match="FullAttentionSpec.*draft.attn"):
        proposer._validate_prefill_only_draft_model(draft_attn_layer_names)


@pytest.mark.tpu_test
def test_build_draft_attn_metadata_cache_cleared_per_propose(device):
    """A new propose() run must not reuse a previous step's cached metadata
    for a recycled chunk id — the cache is cleared at propose entry."""
    proposer = make_proposer(draft_tp=1)
    proposer._draft_md_cache[12345] = ("stale", None)
    proposer.runner = SimpleNamespace(input_batch=SimpleNamespace(num_reqs=0))
    assert proposer.propose([], [], None, None) == []
    assert proposer._draft_md_cache == {}


# ---------------------------------------------------------------------------
# MTP IndexShare (GLM-5.2 / DeepSeek-V3.2)
# ---------------------------------------------------------------------------


class _FakeMlaAttn:
    def __init__(self, buf):
        self.topk_indices_buffer = buf


class _FakeMtpLayer:
    def __init__(self, buf):
        self.mtp_block = SimpleNamespace(
            self_attn=SimpleNamespace(mla_attn=_FakeMlaAttn(buf))
        )


class _FakeMtpModel:
    """Stands in for DeepSeekMultiTokenPredictor: one shared buffer, vLLM's own
    front-anchored compaction, and a runtime skip_topk toggle."""

    compact_topk_indices = DeepSeekMultiTokenPredictor.compact_topk_indices

    def __init__(self, buf, num_layers: int = 1):
        self.layers = {str(78 + i): _FakeMtpLayer(buf) for i in range(num_layers)}
        self.skip_topk = None

    def set_skip_topk(self, skip: bool):
        self.skip_topk = skip


def _mtp_proposer_with_buffer(
    buf,
    share: bool = True,
    num_layers: int = 1,
    max_num_reqs: int = 2,
    num_tokens_paddings=(2, 4, 6, 8),
):
    proposer = make_proposer(method="mtp")
    proposer.draft_model = SimpleNamespace(model=_FakeMtpModel(buf, num_layers))
    proposer.speculative_config.draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(index_share_for_mtp_iteration=share)
    )
    # `_init_mtp_index_sharing` checks the buffer against the loop bucket it
    # will be indexed by, which comes off the runner's token paddings.
    proposer.runner.max_num_reqs = max_num_reqs
    proposer.runner.num_tokens_paddings = list(num_tokens_paddings)
    proposer.vllm_config.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=buf.shape[0]
    )
    proposer._init_mtp_index_sharing()
    return proposer


def test_index_sharing_off_when_checkpoint_does_not_ask():
    buf = torch.zeros(8, 4, dtype=torch.int32)
    proposer = _mtp_proposer_with_buffer(buf, share=False)
    assert proposer._share_mtp_indices is False
    assert proposer._mtp_topk_buffers == []


def test_index_sharing_seeds_buffer_with_padding_sentinel():
    buf = torch.zeros(8, 4, dtype=torch.int32)
    proposer = _mtp_proposer_with_buffer(buf)
    assert proposer._share_mtp_indices is True
    # -1 is the sparse-MLA padding sentinel; an unwritten row must not gather.
    assert torch.equal(buf, torch.full((8, 4), -1, dtype=torch.int32))


def test_index_sharing_dedupes_aliased_buffers():
    buf = torch.zeros(8, 4, dtype=torch.int32)
    proposer = _mtp_proposer_with_buffer(buf, num_layers=3)
    assert len(proposer._mtp_topk_buffers) == 1


def test_compact_gathers_last_token_rows_to_front():
    buf = torch.arange(6 * 4, dtype=torch.int32).reshape(6, 4)
    proposer = _mtp_proposer_with_buffer(buf.clone())
    live = proposer._mtp_topk_buffers[0]
    live.copy_(buf)

    # Two requests whose last tokens sit at rows 1 and 4 of the step-0 forward.
    saved = proposer._mtp_compact_and_save(torch.tensor([1, 4]))

    assert torch.equal(live[0], buf[1])
    assert torch.equal(live[1], buf[4])
    assert torch.equal(saved[0], torch.stack([buf[1], buf[4]]))


def test_second_chunk_step0_clobbers_first_chunk_rows_and_restore_fixes_it():
    """The buffer is one tensor indexed by position-in-the-current-forward, so
    chunk 1's step-0 indexer write lands on chunk 0's compacted rows. The
    snapshot taken at compaction time is what makes IndexShare correct for more
    than one chunk."""
    buf = torch.zeros(6, 4, dtype=torch.int32)
    proposer = _mtp_proposer_with_buffer(buf)
    live = proposer._mtp_topk_buffers[0]

    # Chunk 0 step 0 writes its per-token rows, then compacts + snapshots.
    live.copy_(torch.arange(6 * 4, dtype=torch.int32).reshape(6, 4))
    chunk0_rows = torch.stack([live[1].clone(), live[4].clone()])
    saved0 = proposer._mtp_compact_and_save(torch.tensor([1, 4]))
    assert torch.equal(live[:2], chunk0_rows)

    # Chunk 1 step 0 writes over the front of the same buffer.
    live.copy_(torch.full((6, 4), 99, dtype=torch.int32))
    saved1 = proposer._mtp_compact_and_save(torch.tensor([0, 2]))
    assert not torch.equal(live[:2], chunk0_rows)  # chunk 0's rows are gone

    # Restoring before chunk 0's loop-step forward brings them back.
    proposer._mtp_restore_topk(saved0)
    assert torch.equal(live[:2], chunk0_rows)
    # ... and chunk 1's snapshot is still intact for its own turn.
    proposer._mtp_restore_topk(saved1)
    assert torch.equal(live[:2], torch.full((2, 4), 99, dtype=torch.int32))


@pytest.mark.parametrize("clobber", ["next_chunk", "dp_padding_chunk"])
# full_buffer is the case the fix is for (the aliasing clone covers the whole
# table); sub_slice passes with or without it and only checks coverage.
@pytest.mark.parametrize("num_rows", [6, 2], ids=["full_buffer", "sub_slice"])
def test_snapshot_is_a_buffer_of_its_own_when_clone_aliases(
    monkeypatch, aliasing_clone, num_rows, clobber
):
    """Another step-0 forward -- the next chunk's, or an EP-DP padding chunk's
    under DP lockstep -- writes the buffer between a chunk's snapshot and its
    restore, and on TPU that write donates the buffer. torch_tpu may satisfy
    a clone of a view that covers its whole base by aliasing the base's
    buffer; CPU torch always copies, so mimic that, and replace fresh_buffer
    by its TPU branch (`+ 0`). The snapshot must keep the chunk's rows."""
    buf = torch.zeros(6, 4, dtype=torch.int32)
    proposer = _mtp_proposer_with_buffer(buf)
    live = proposer._mtp_topk_buffers[0]
    live.copy_(torch.arange(6 * 4, dtype=torch.int32).reshape(6, 4))
    gather = torch.arange(num_rows).flip(0)
    chunk0_rows = live[gather]  # advanced indexing: a copy
    aliasing_clone()
    monkeypatch.setattr(
        "vllm_torchtpu.spec_decode.eagle3.fresh_buffer", lambda t: t + 0
    )

    saved0 = proposer._mtp_compact_and_save(gather)
    live.fill_(99)  # the other step-0 forward's write
    saved1 = None
    if clobber == "next_chunk":
        # Chunk 1 compacts and snapshots its own rows from the same buffer.
        saved1 = proposer._mtp_compact_and_save(torch.arange(num_rows))

    assert saved0[0].untyped_storage().data_ptr() != live.untyped_storage().data_ptr()
    proposer._mtp_restore_topk(saved0)
    assert torch.equal(live[:num_rows], chunk0_rows)
    if saved1 is not None:
        proposer._mtp_restore_topk(saved1)
        assert torch.equal(live[:num_rows], torch.full_like(chunk0_rows, 99))


def test_skip_topk_toggle_is_noop_without_sharing():
    buf = torch.zeros(8, 4, dtype=torch.int32)
    proposer = _mtp_proposer_with_buffer(buf, share=False)
    proposer._mtp_set_skip_topk(True)
    assert proposer.draft_model.model.skip_topk is None


def test_skip_topk_toggle_applies_with_sharing():
    buf = torch.zeros(8, 4, dtype=torch.int32)
    proposer = _mtp_proposer_with_buffer(buf)
    proposer._mtp_set_skip_topk(False)
    assert proposer.draft_model.model.skip_topk is False
    proposer._mtp_set_skip_topk(True)
    assert proposer.draft_model.model.skip_topk is True


def test_propose_index_share_order_across_two_chunks():
    """End-to-end ordering: compact+snapshot each chunk right after its step 0,
    and restore each chunk's rows before its own loop-step forward. Which
    program each step runs, and the skip_topk it runs with, is decided inside
    _forward_draft and tested through it below."""
    device = torch.device("cpu")
    K = 3
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = K
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=4, req_ids=["r0", "r1", "r2", "r3"]),
        device=device,
        requests={},
        num_tokens_paddings=[2, 4, 8],
        num_reqs_paddings=[2],
        max_num_reqs=2,
        uses_mrope=False,
        num_reqs_max_model_len=2,
        num_reqs_most_model_len=None,
        _dp_lockstep_enabled=lambda: False,
    )
    proposer.vllm_config.scheduler_config = SimpleNamespace(max_num_batched_tokens=8)

    buf = torch.zeros(8, 4, dtype=torch.int32)
    proposer.draft_model = SimpleNamespace(model=_FakeMtpModel(buf))
    proposer.speculative_config.draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(index_share_for_mtp_iteration=True)
    )
    proposer._init_mtp_index_sharing()
    assert proposer._share_mtp_indices is True

    chunks = []
    for ci in range(2):
        chunks.append(
            _make_chunk(
                input_ids=torch.zeros(2, dtype=torch.int32, device=device),
                position_ids=torch.zeros(2, dtype=torch.int32, device=device),
                query_start_loc_np=np.array([0, 1, 2], dtype=np.int32),
                start_index=ci * 2,
                num_reqs=2,
                hidden=1,
                device=device,
                hidden_states=torch.zeros((2, 1), device=device),
                attn_ctx=SimpleNamespace(use_max_model_len=True),
            )
        )
    proposer.draft_chunks = chunks
    proposer._prepare_draft_inputs = lambda *_a, **_k: (
        torch.zeros(2, dtype=torch.int32, device=device),
        torch.zeros(2, dtype=torch.int32, device=device),
        torch.tensor([0, 1], dtype=torch.int64, device=device),
        np.zeros(2, dtype=np.int32),
    )
    proposer._loop_bucket = lambda n: 2

    trace = []
    # Distinct per-chunk step-0 index rows, so a restore mix-up is visible.
    step0_rows = {
        0: torch.tensor([[10, 11, 12, 13], [14, 15, 16, 17]], dtype=torch.int32),
        1: torch.tensor([[20, 21, 22, 23], [24, 25, 26, 27]], dtype=torch.int32),
    }
    live = proposer._mtp_topk_buffers[0]
    # DraftChunkInputs holds tensors, so `==` is ambiguous; key by identity.
    chunk_ids = {id(c): i for i, c in enumerate(chunks)}

    def fake_forward(*, chunk, step_idx, **_k):
        ci = chunk_ids[id(chunk)]
        if step_idx == 0:
            # Simulate the indexer writing this chunk's per-token rows.
            live[:2] = step0_rows[ci]
        else:
            trace.append((step_idx, ci, live[:2].clone()))
        return (torch.zeros((2, 1), device=device), torch.zeros((2, 1), device=device))

    proposer._forward_draft = fake_forward
    proposer._draft_gather_rows = lambda h, p, lh, gi: (h[:2], p[:2], lh[:2])
    proposer._draft_propose_token = lambda lh: torch.zeros(
        2, dtype=torch.int32, device=device
    )

    proposer.propose(
        sampled_token_ids=[[1], [2], [3], [4]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )

    # Every loop-step forward saw its OWN chunk's step-0 rows, at every step.
    assert len(trace) == (K - 1) * 2
    for step_idx, ci, seen in trace:
        assert torch.equal(seen, step0_rows[ci]), (
            f"step {step_idx} chunk {ci} read the wrong chunk's indices"
        )


def test_propose_index_share_survives_dp_padding_first_pass(monkeypatch):
    """Under EP-DP lockstep a padding chunk's first pass runs the indexer
    between a real chunk's step 0 and its loop steps, rewriting the shared
    top-k buffer. The restore before each loop step must hand the real chunk
    its own rows back, also when it is the rank's only real chunk."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    monkeypatch.setattr(e3, "synchronize_tensors", lambda *a, **k: None)
    device = torch.device("cpu")
    K = 3
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = K
    proposer._draft_has_moe_cache = True
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=2, req_ids=["r0", "r1"]),
        device=device,
        num_tokens_paddings=[2, 4, 8],
        num_reqs_paddings=[2],
        max_num_reqs=2,
        uses_mrope=False,
        num_reqs_max_model_len=2,
        num_reqs_most_model_len=None,
        _hidden_states_dtype=torch.float32,
        _dp_lockstep_enabled=lambda: True,
        _dp_step_num_chunks=2,
        _dp_target_bucket=2,
        _dp_step_max_reqs=2,
    )
    proposer.vllm_config.scheduler_config = SimpleNamespace(max_num_batched_tokens=8)

    buf = torch.zeros(8, 4, dtype=torch.int32)
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=1), model=_FakeMtpModel(buf)
    )
    proposer.speculative_config.draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(index_share_for_mtp_iteration=True)
    )
    proposer._init_mtp_index_sharing()
    assert proposer._share_mtp_indices is True

    chunk = _make_chunk(
        input_ids=torch.zeros(2, dtype=torch.int32, device=device),
        position_ids=torch.zeros(2, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 1, 2], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        hidden=1,
        device=device,
        hidden_states=torch.zeros((2, 1), device=device),
        attn_ctx=SimpleNamespace(use_max_model_len=True),
    )
    proposer.draft_chunks = [chunk]
    proposer._prepare_draft_inputs = lambda *_a, **_k: (
        torch.zeros(2, dtype=torch.int32, device=device),
        torch.zeros(2, dtype=torch.int32, device=device),
        torch.tensor([0, 1], dtype=torch.int64, device=device),
        np.zeros(2, dtype=np.int32),
    )

    real_rows = torch.tensor([[10, 11, 12, 13], [14, 15, 16, 17]], dtype=torch.int32)
    padding_rows = torch.full((2, 4), 99, dtype=torch.int32)
    live = proposer._mtp_topk_buffers[0]
    seen = []

    def fake_forward(*, chunk, step_idx, **_k):
        is_real = chunk is proposer.draft_chunks[0]
        if step_idx == 0:
            live[:2] = real_rows if is_real else padding_rows
        elif is_real:
            seen.append(live[:2].clone())
        return (torch.zeros((2, 1), device=device), torch.zeros((2, 1), device=device))

    proposer._forward_draft = fake_forward
    proposer._draft_gather_rows = lambda h, p, lh, gi: (h[:2], p[:2], lh[:2])
    proposer._draft_propose_token = lambda lh: torch.zeros(
        lh.shape[0], dtype=torch.int32, device=device
    )

    proposer.propose(
        sampled_token_ids=[[1], [2]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )

    assert len(seen) == K - 1
    assert all(torch.equal(rows, real_rows) for rows in seen)


# --------------------------------------------------------------------------
# DSA (sparse-MLA) draft KV-cache validation
# --------------------------------------------------------------------------


def _dsa_layer_classes():
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache

    class _FakeIndexerCache(DeepseekV32IndexerCache):
        # The real __init__ registers itself in static_forward_context and
        # needs a CacheConfig; only isinstance matters here.
        def __init__(self):
            torch.nn.Module.__init__(self)

    class _FakeMlaLayer(MLAAttention):
        def __init__(self):
            torch.nn.Module.__init__(self)

    return _FakeIndexerCache, _FakeMlaLayer


def _dsa_draft_proposer(layers, specs, draft_tp=8, target_tp=8):
    proposer = make_proposer(draft_tp=draft_tp, target_tp=target_tp, method="mtp")
    proposer.runner.get_kv_cache_spec.return_value = specs
    return proposer, set(layers)


def test_validate_dsa_draft_is_a_noop_for_a_non_sparse_draft():
    """An eagle3 / plain-MTP draft has no lightning indexer, so the check must
    not even ask the runner for specs (it is called on every load)."""
    proposer = make_proposer(method="eagle3")
    layers = {"draft.attn": torch.nn.Module()}
    proposer._validate_dsa_draft(layers, {"draft.attn"})
    proposer.runner.get_kv_cache_spec.assert_not_called()


def test_validate_dsa_draft_rejects_an_indexer_without_mla():
    indexer_cls, _ = _dsa_layer_classes()
    layers = {"d.indexer.k_cache": indexer_cls()}
    proposer, names = _dsa_draft_proposer(layers, {})
    with pytest.raises(RuntimeError, match="no MLA attention layer"):
        proposer._validate_dsa_draft(layers, names)


def test_validate_dsa_draft_rejects_a_replicated_draft():
    """The sparse-MLA and indexer Pallas ops are mesh-sharded with no LOCAL
    variant to relocate to, unlike the dense RPA path."""
    indexer_cls, mla_cls = _dsa_layer_classes()
    layers = {
        "d.indexer.k_cache": indexer_cls(),
        "d.attn": mla_cls(),
    }
    proposer, names = _dsa_draft_proposer(layers, {}, draft_tp=1, target_tp=8)
    with pytest.raises(NotImplementedError, match="draft_tensor_parallel_size=1"):
        proposer._validate_dsa_draft(layers, names)


def test_validate_dsa_draft_rejects_a_layer_with_no_kv_cache_spec():
    """A layer the runner's spec walk skipped is allocated no KV cache, and the
    indexer then returns an unwritten top-k buffer with no error anywhere."""
    indexer_cls, mla_cls = _dsa_layer_classes()
    layers = {
        "d.indexer.k_cache": indexer_cls(),
        "d.attn": mla_cls(),
    }
    # Only the MLA layer got a spec.
    proposer, names = _dsa_draft_proposer(layers, {"d.attn": object()})
    with pytest.raises(RuntimeError, match="no KVCacheSpec"):
        proposer._validate_dsa_draft(layers, names)


def test_validate_dsa_draft_accepts_fully_registered_layers():
    indexer_cls, mla_cls = _dsa_layer_classes()
    layers = {
        "d.indexer.k_cache": indexer_cls(),
        "d.attn": mla_cls(),
        # A target layer of the same types must not be pulled in: the check
        # only ever looks at the draft's half of the registry.
        "t.attn": mla_cls(),
    }
    specs = {"d.attn": object(), "d.indexer.k_cache": object()}
    proposer, _ = _dsa_draft_proposer(layers, specs)
    proposer._validate_dsa_draft(layers, {"d.attn", "d.indexer.k_cache"})


def test_index_sharing_rejects_a_topk_buffer_smaller_than_the_loop_bucket():
    """The buffer is sized in tokens but indexed by request in the K-loop."""
    buf = torch.zeros(4, 4, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="topk_indices_buffer"):
        _mtp_proposer_with_buffer(buf, max_num_reqs=6, num_tokens_paddings=(2, 4, 8))


def test_validate_dsa_draft_allows_a_single_chip_tp1_run():
    """draft_tp=1 with target_tp=1 sets `_draft_replicated`, but nothing is
    sharded there -- only a draft replicated *below* the target's TP is a
    problem."""
    indexer_cls, mla_cls = _dsa_layer_classes()
    layers = {
        "d.indexer.k_cache": indexer_cls(),
        "d.attn": mla_cls(),
    }
    specs = {"d.attn": object(), "d.indexer.k_cache": object()}
    proposer, names = _dsa_draft_proposer(layers, specs, draft_tp=1, target_tp=1)
    proposer._validate_dsa_draft(layers, names)


def _nextn_layers(num_layers: int, with_shared_head: bool):
    """Nextn layers shaped like DeepSeekMTP's (`shared_head.head` per layer) or
    like Qwen3.5 MTP's (no per-layer head; one top-level lm_head instead)."""
    if with_shared_head:
        return [
            SimpleNamespace(shared_head=SimpleNamespace(head=object()))
            for _ in range(num_layers)
        ]
    return [SimpleNamespace() for _ in range(num_layers)]


def test_validate_mtp_layer_count_rejects_multi_layer_per_layer_heads():
    """DeepSeek-style: the proposer reads logits off layer 0's head at every
    step, and only the layer that ran at step 0 has its top-k buffer written."""
    proposer = make_proposer(method="mtp")
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(
            num_mtp_layers=2, layers=_nextn_layers(2, with_shared_head=True)
        )
    )
    with pytest.raises(NotImplementedError, match="num_nextn_predict_layers=2"):
        proposer._validate_mtp_layer_count()


def test_validate_mtp_layer_count_allows_multi_layer_single_head():
    """Qwen3.5-style: several nextn layers under one top-level lm_head and no
    indexer. Neither failure mode applies, so the count alone must not refuse
    it."""
    proposer = make_proposer(method="mtp")
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(
            num_mtp_layers=3, layers=_nextn_layers(3, with_shared_head=False)
        )
    )
    proposer._validate_mtp_layer_count()


def test_validate_mtp_layer_count_accepts_a_single_layer_checkpoint():
    proposer = make_proposer(method="mtp")
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(
            num_mtp_layers=1, layers=_nextn_layers(1, with_shared_head=True)
        )
    )
    proposer._validate_mtp_layer_count()


def test_validate_mtp_layer_count_is_a_noop_for_a_non_mtp_draft():
    """An eagle3 draft has no nextn layers to count."""
    proposer = make_proposer(method="eagle3")
    proposer.draft_model = SimpleNamespace(model=SimpleNamespace())
    proposer._validate_mtp_layer_count()


# --------------------------------------------------------------------------
# IndexShare's second compiled program (draft steps 1+)
# --------------------------------------------------------------------------


class _RecordingProgram:
    """Stands in for a compiled draft program and records every call."""

    def __init__(self, name, log):
        self.name = name
        self.log = log

    def __call__(self, **kwargs):
        self.log.append((self.name, kwargs["spec_step_idx"]))
        return kwargs["hidden_states"]


def _forward_draft_harness(monkeypatch):
    """A proposer whose real _forward_draft runs on plain CPU tensors, with
    contexts and attention metadata stubbed out as in the saved-draft-config
    test. Which program a step runs does not depend on the device."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.draft_vllm_config = object()
    proposer.runner = SimpleNamespace(
        mesh=object(),
        _dp_num_tokens_across_dp=lambda n: n,
        num_tokens_paddings=[2],
        num_reqs_paddings=[2],
        max_num_reqs=2,
        _token_padding_update=lambda *_a, **_k: None,
    )
    proposer._build_draft_attn_metadata = lambda **_kwargs: {}

    def null(*_args, **_kwargs):
        return contextlib.nullcontext()

    monkeypatch.setattr(e3, "set_model_tag", null)
    monkeypatch.setattr(e3, "set_forward_context", null)
    monkeypatch.setattr(e3, "set_vllm_model_wrapper_context", null)

    def run(step_idx):
        return proposer._forward_draft(
            chunk=SimpleNamespace(num_reqs=2, query_start_loc_np=np.array([0, 1, 2])),
            input_ids=torch.zeros(2, dtype=torch.int32),
            positions=torch.zeros(2, dtype=torch.int32),
            target_hidden_states=torch.zeros((2, 2)),
            step_idx=step_idx,
            seq_lens_delta=step_idx,
            num_rejected_np=None,
        )

    return proposer, run


def test_forward_draft_without_index_share_runs_the_draft_at_every_step(monkeypatch):
    """Every other drafter keeps exactly one compiled program: no second
    program is consulted and skip_topk is never touched."""
    proposer, run = _forward_draft_harness(monkeypatch)
    log = []
    draft = _RecordingProgram("draft", log)
    draft.model = mock.MagicMock()
    proposer.draft_model = draft

    for step in range(3):
        run(step)

    assert log == [("draft", 0), ("draft", 1), ("draft", 2)]
    draft.model.set_skip_topk.assert_not_called()


def test_forward_draft_routes_index_share_loop_steps_to_their_own_program(monkeypatch):
    """Step 0 runs the draft with the indexer on; steps 1+ run the loop-step
    program with it off. skip_topk is set before each call because a program
    bakes it in on its first run. That first run of the loop-step program is
    repeated once (compile, then run), and never again."""
    proposer, run = _forward_draft_harness(monkeypatch)
    log = []
    fake_mtp = _FakeMtpModel(torch.zeros(8, 4, dtype=torch.int32))
    skips = []
    set_skip = fake_mtp.set_skip_topk

    def record_skip(skip):
        skips.append(skip)
        set_skip(skip)

    fake_mtp.set_skip_topk = record_skip
    draft = _RecordingProgram("draft", log)
    draft.model = fake_mtp
    proposer.draft_model = draft
    proposer._share_mtp_indices = True
    proposer._mtp_loop_model = _RecordingProgram("loop", log)

    for _ in range(2):  # two propose rounds with K = 3
        for step in range(3):
            run(step)

    assert log == [
        ("draft", 0),
        ("loop", 1),
        ("loop", 1),
        ("loop", 2),
        ("draft", 0),
        ("loop", 1),
        ("loop", 2),
    ]
    assert skips == [False, True, True, False, True, True]
    assert fake_mtp.skip_topk is True


def test_loop_step_program_runs_the_drafts_own_forward():
    """With compilation off the program is plain Python, which isolates the
    delegation: the draft's own forward, on the draft object, with every
    argument passed through."""
    from vllm.config import CompilationMode

    from vllm_torchtpu.spec_decode.mtp_loop_model import MtpLoopStepModel

    seen = {}

    class _Mtp(torch.nn.Module):
        def forward(
            self,
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors=None,
            inputs_embeds=None,
            spec_step_idx=0,
        ):
            seen.update(
                self=self,
                positions=positions,
                intermediate=intermediate_tensors,
                embeds=inputs_embeds,
                step=spec_step_idx,
            )
            return hidden_states + 1

    mtp = _Mtp()
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE)
    )
    program = MtpLoopStepModel(
        vllm_config=config, prefix="mtp_index_share_loop", mtp=mtp
    )
    positions = torch.arange(2, dtype=torch.int32)

    out = program(
        input_ids=torch.zeros(2, dtype=torch.int32),
        positions=positions,
        hidden_states=torch.zeros(2, 3),
        spec_step_idx=2,
    )

    assert torch.equal(out, torch.ones(2, 3))
    assert seen["self"] is mtp and seen["positions"] is positions
    assert seen["intermediate"] is None and seen["embeds"] is None
    assert seen["step"] == 2
    assert program.prefix == "mtp_index_share_loop"


@pytest.mark.parametrize(
    "dims",
    [
        # Qwen3.5's MTP draft: positions [3, p] (MRoPE), dynamic on the last dim.
        {
            "input_ids": 0,
            "positions": -1,
            "hidden_states": 0,
            "intermediate_tensors": 0,
            "inputs_embeds": 0,
        },
        # DeepSeek-style drafts: dim 0 of every tensor argument.
        {
            "input_ids": 0,
            "positions": 0,
            "hidden_states": 0,
            "intermediate_tensors": 0,
            "inputs_embeds": 0,
        },
    ],
)
def test_loop_step_program_built_with_the_drafts_dims(monkeypatch, dims):
    """build_mtp_loop_step_model compiles a subclass of the IndexShare program
    with the draft's own dynamic dims. It runs the draft's own forward with
    every argument passed through, and its compile path marks the draft's dims
    (positions dim 1 of Qwen3.5's [3, p] positions), not the dim-0 dims of the
    class it subclasses."""
    import inspect

    from vllm.config import CompilationMode
    from vllm.config.compilation import DynamicShapesType

    from vllm_torchtpu.spec_decode.mtp_loop_model import build_mtp_loop_step_model

    seen = {}

    class _Mtp(torch.nn.Module):
        def forward(
            self,
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors=None,
            inputs_embeds=None,
            spec_step_idx=0,
        ):
            seen.update(
                self=self,
                input_ids=input_ids,
                positions=positions,
                intermediate=intermediate_tensors,
                embeds=inputs_embeds,
                step=spec_step_idx,
            )
            return hidden_states + 1

    mtp = _Mtp()
    program = build_mtp_loop_step_model(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(mode=CompilationMode.NONE)
        ),
        prefix="mtp_step_loop",
        mtp=mtp,
        dynamic_arg_dims=dims,
    )
    input_ids = torch.zeros(4, dtype=torch.int32)
    positions = torch.zeros((3, 4), dtype=torch.int32)
    hidden = torch.zeros(4, 3)

    out = program(
        input_ids=input_ids, positions=positions, hidden_states=hidden, spec_step_idx=1
    )

    assert torch.equal(out, torch.ones(4, 3))
    assert seen["self"] is mtp and seen["input_ids"] is input_ids
    assert seen["positions"] is positions
    assert seen["intermediate"] is None and seen["embeds"] is None
    assert seen["step"] == 1
    assert program.prefix == "mtp_step_loop"

    # The dims this class's compile path marks: its own __call__'s.
    mark_inputs = inspect.getclosurevars(type(program).__call__).nonlocals[
        "_mark_dynamic_inputs"
    ]
    assert inspect.getclosurevars(mark_inputs).nonlocals["dynamic_arg_dims"] == dims
    marked = {}
    monkeypatch.setattr(
        torch._dynamo, "mark_dynamic", lambda t, d: marked.setdefault(id(t), d)
    )
    mark_inputs(
        program,
        DynamicShapesType.BACKED,
        input_ids=input_ids,
        positions=positions,
        hidden_states=hidden,
    )
    assert marked[id(positions)] == [1 if dims["positions"] == -1 else 0]
    assert marked[id(input_ids)] == [0] and marked[id(hidden)] == [0]


def test_build_mtp_loop_model_uses_the_draft_config_and_its_own_prefix(monkeypatch):
    """Built like the draft itself: under the draft's config (the compile
    wrapper reads the current one), wrapping the draft, in a cache folder of
    its own."""
    import vllm_torchtpu.spec_decode.eagle3 as e3
    import vllm_torchtpu.spec_decode.mtp_loop_model as mlm

    proposer = _mtp_proposer_with_buffer(torch.zeros(8, 4, dtype=torch.int32))
    proposer.draft_model._dynamic_arg_dims = dict(mlm.MTP_DYNAMIC_ARG_DIMS)
    proposer.draft_vllm_config = object()
    current = []
    built = {}

    @contextlib.contextmanager
    def set_current(config):
        current.append(config)
        yield

    class _Program:
        def __init__(self, **kwargs):
            built.update(kwargs, current=list(current))

    def null(*_args, **_kwargs):
        return contextlib.nullcontext()

    monkeypatch.setattr(e3, "set_model_tag", null)
    monkeypatch.setattr(e3, "set_vllm_model_wrapper_context", null)
    monkeypatch.setattr(e3, "set_current_vllm_config", set_current)
    monkeypatch.setattr(mlm, "MtpLoopStepModel", _Program)

    proposer._build_mtp_loop_model()

    assert isinstance(proposer._mtp_loop_model, _Program)
    assert built["vllm_config"] is proposer.draft_vllm_config
    assert built["mtp"] is proposer.draft_model
    assert built["prefix"] == "mtp_index_share_loop"
    assert built["current"] == [proposer.draft_vllm_config]
    assert proposer._share_mtp_indices is True
    assert proposer._mtp_loop_model_warm is False


def test_index_share_turns_off_when_its_loop_step_program_cannot_be_built():
    """IndexShare is either fully on, with its second program, or off -- never
    left in place doing nothing. A draft whose compiled argument dims differ
    from the loop-step program's is one way the build can fail."""
    proposer = _mtp_proposer_with_buffer(torch.zeros(8, 4, dtype=torch.int32))
    assert proposer._share_mtp_indices is True
    proposer.draft_model._dynamic_arg_dims = {"input_ids": 0}

    proposer._build_mtp_loop_model()

    assert proposer._share_mtp_indices is False
    assert proposer._mtp_topk_buffers == []
    assert proposer._mtp_loop_model is None
    # With sharing off, the toggle no longer reaches the model.
    proposer._mtp_set_skip_topk(True)
    assert proposer.draft_model.model.skip_topk is None


def _fake_attn(with_impl: bool = True):
    return SimpleNamespace(
        kv_sharing_target_layer_name=None,
        impl=(
            SimpleNamespace(kv_sharing_target_layer_name=None) if with_impl else None
        ),
    )


def _draft_layer(
    is_shared: bool = True, with_impl: bool = True, with_attn: bool = True
):
    return SimpleNamespace(
        self_attn=SimpleNamespace(
            is_kv_shared_layer=is_shared,
            attn=_fake_attn(with_impl) if with_attn else None,
        )
    )


def _kv_sharing_proposer(
    monkeypatch,
    draft_layers,
    draft_layer_types=None,
    target_layer_types=("full_attention",),
    target_num_kv_shared=0,
    block_major=False,
    pcp_enabled=False,
):
    import vllm_torchtpu.spec_decode.eagle3 as e3

    monkeypatch.setattr(e3.envs, "VLLM_TPU_BLOCK_MAJOR_KV", block_major)
    monkeypatch.setattr(
        e3,
        "PcpStaticSupportValidator",
        SimpleNamespace(
            from_vllm_config=lambda _cfg: SimpleNamespace(enabled=pcp_enabled)
        ),
    )

    proposer = make_proposer(method="mtp")
    draft_text_config = SimpleNamespace(layer_types=list(draft_layer_types or []))
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(get_text_config=lambda: draft_text_config),
        model=SimpleNamespace(layers=draft_layers),
    )
    target_text_config = SimpleNamespace(
        layer_types=list(target_layer_types),
        num_kv_shared_layers=target_num_kv_shared,
    )
    target = SimpleNamespace(
        config=SimpleNamespace(get_text_config=lambda: target_text_config)
    )
    return proposer, target


def test_kv_sharing_wires_both_module_and_impl(monkeypatch):
    """The Pallas impl derives skip_kv_update from its own copy, so wiring
    only the module attr leaves the draft writing dummy K/V over the target."""
    layer = _draft_layer()
    proposer, target = _kv_sharing_proposer(monkeypatch, [layer])

    proposer._setup_gemma4_kv_sharing(target, {"model.layers.0.self_attn.attn"})

    attn = layer.self_attn.attn
    assert attn.kv_sharing_target_layer_name is not None
    assert attn.impl.kv_sharing_target_layer_name == (attn.kv_sharing_target_layer_name)


def test_kv_sharing_freezes_draft_positions(monkeypatch):
    """A Q-only draft writes no KV slots, so positions must stay fixed."""
    proposer, target = _kv_sharing_proposer(monkeypatch, [_draft_layer()])
    assert proposer.advance_draft_positions is True

    proposer._setup_gemma4_kv_sharing(target, {"model.layers.0.self_attn.attn"})

    assert proposer._draft_kv_shared is True
    assert proposer.advance_draft_positions is False


def test_kv_sharing_noop_when_draft_owns_kv_cache(monkeypatch):
    """DeepSeek-V4 MTP is also method='mtp' but owns its cache; method alone
    cannot distinguish it, so participation follows is_kv_shared_layer."""
    layer = _draft_layer(is_shared=False)
    proposer, target = _kv_sharing_proposer(monkeypatch, [layer])

    proposer._setup_gemma4_kv_sharing(target, {"model.layers.0.self_attn.attn"})

    assert layer.self_attn.attn.kv_sharing_target_layer_name is None
    assert layer.self_attn.attn.impl.kv_sharing_target_layer_name is None
    assert proposer._draft_kv_shared is False
    assert proposer.advance_draft_positions is True


def test_kv_sharing_targets_last_layer_of_matching_type(monkeypatch):
    """MTP shares the last target layer of its own attention type, excluding
    the trailing layers that are themselves KV-shared."""
    layer = _draft_layer()
    proposer, target = _kv_sharing_proposer(
        monkeypatch,
        [layer],
        draft_layer_types=["sliding_attention"],
        target_layer_types=[
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
        target_num_kv_shared=1,
    )

    proposer._setup_gemma4_kv_sharing(target, {"model.layers.0.self_attn.attn"})

    assert (
        layer.self_attn.attn.kv_sharing_target_layer_name
        == "model.layers.2.self_attn.attn"
    )


def test_kv_sharing_derives_target_prefix_from_registry(monkeypatch):
    """The prefix comes from the registered target names, not a hardcoded one."""
    layer = _draft_layer()
    proposer, target = _kv_sharing_proposer(monkeypatch, [layer])

    proposer._setup_gemma4_kv_sharing(
        target, {"language_model.model.layers.0.self_attn.attn"}
    )

    assert (
        layer.self_attn.attn.kv_sharing_target_layer_name
        == "language_model.model.layers.0.self_attn.attn"
    )


def test_kv_sharing_raises_when_no_matching_target_type(monkeypatch):
    # An unwired declaring layer would write dummy K/V into the target's
    # cache, so this must fail rather than warn.
    proposer, target = _kv_sharing_proposer(
        monkeypatch,
        [_draft_layer()],
        draft_layer_types=["sliding_attention"],
        target_layer_types=["full_attention"],
    )

    with pytest.raises(RuntimeError, match="No target layer of type"):
        proposer._setup_gemma4_kv_sharing(target, {"model.layers.0.self_attn.attn"})


def test_kv_sharing_raises_when_attn_has_no_impl(monkeypatch):
    proposer, target = _kv_sharing_proposer(
        monkeypatch, [_draft_layer(with_impl=False)]
    )

    with pytest.raises(RuntimeError, match="has no `impl`"):
        proposer._setup_gemma4_kv_sharing(target, {"model.layers.0.self_attn.attn"})


def test_kv_sharing_raises_when_layer_exposes_no_attn(monkeypatch):
    proposer, target = _kv_sharing_proposer(
        monkeypatch, [_draft_layer(with_attn=False)]
    )

    with pytest.raises(RuntimeError, match="exposes no self_attn.attn"):
        proposer._setup_gemma4_kv_sharing(target, {"model.layers.0.self_attn.attn"})


@pytest.mark.parametrize(
    "block_major,pcp_enabled,match",
    [
        (True, False, "block-major KV bundle"),
        (False, True, "PCP streaming attention"),
    ],
)
def test_kv_sharing_fails_closed_on_unsupported_backends(
    monkeypatch, block_major, pcp_enabled, match
):
    # Both paths reject skip_kv_update when the kernel is built; surface it at
    # startup instead of corrupting the target's cache mid-serving.
    layer = _draft_layer()
    proposer, target = _kv_sharing_proposer(
        monkeypatch, [layer], block_major=block_major, pcp_enabled=pcp_enabled
    )

    with pytest.raises(NotImplementedError, match=match):
        proposer._setup_gemma4_kv_sharing(target, {"model.layers.0.self_attn.attn"})

    assert layer.self_attn.attn.kv_sharing_target_layer_name is None
    assert proposer._draft_kv_shared is False


def test_static_shape_args_strips_dynamo_dynamic_marks():
    """A marked tensor must not reach a `dynamic=False` compiled region.

    `@support_torch_compile` calls `torch._dynamo.mark_dynamic` on the model's
    `positions`/`input_ids` on every forward, which stamps
    `_dynamo_dynamic_indices` onto the tensor object. The stamp outlives that
    forward and outranks `dynamic=False`, so passing the same object straight
    into one of the draft's static regions made dynamo lift a SymInt and
    torch-tpu reject the graph outright. Regression guard for that path.
    """

    seen: list[frozenset | None] = []

    @static_shape_args_owned
    def region(a, b, *, c):
        for t in (a, b, c):
            seen.append(getattr(t, "_dynamo_dynamic_indices", None))
        return a

    marked = torch.zeros(4, 8)
    torch._dynamo.mark_dynamic(marked, 0)
    plain = torch.zeros(4, 8)
    marked_kw = torch.zeros(4)
    torch._dynamo.mark_dynamic(marked_kw, 0)

    out = region(marked, plain, c=marked_kw)

    assert seen == [None, None, None], (
        f"a dynamic-dim mark reached the compiled region: {seen}"
    )
    # Aliased, not copied (the caller gets its own tensor back), and the
    # caller's own marks are left intact so the model's next forward still
    # sees what it marked.
    assert out is marked
    assert getattr(marked, "_dynamo_dynamic_indices", None) == {0}
    assert getattr(marked_kw, "_dynamo_dynamic_indices", None) == {0}


def test_static_shape_args_passes_non_tensors_through():
    """Ints, None and other non-tensor args must survive unchanged."""

    @static_shape_args_owned
    def region(t, step_idx, flag=None):
        return t, step_idx, flag

    t, step_idx, flag = region(torch.zeros(2), 3, flag=None)
    assert step_idx == 3 and flag is None and t.shape == (2,)


@pytest.mark.parametrize("own_lm_head", [False, True])
@pytest.mark.parametrize("head_style", ["lm_head", "shared_head"])
def test_mtp_draft_borrows_target_head_before_loading_weights(
    monkeypatch, own_lm_head, head_style
):
    """The target's embed_tokens and lm_head are bound before the draft's
    weights stream in, and only the checkpoint copies of borrowed modules are
    skipped: a draft that keeps its own lm_head still loads it. A
    DeepSeek-style draft keeps its head at ``model.layers.<N>.shared_head.head``
    and must not load that checkpoint copy over the borrowed target head."""
    import vllm.model_executor.model_loader.utils as loader_utils
    from vllm.model_executor.model_loader import base_loader

    import vllm_torchtpu.spec_decode.eagle3 as e3

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.runner = SimpleNamespace(mesh=object())
    proposer.vllm_config.load_config = SimpleNamespace(device=None)
    proposer.vllm_config.device_config = SimpleNamespace(device="cpu")
    proposer.vllm_config.compilation_config = SimpleNamespace(
        inductor_compile_config={}
    )
    proposer.speculative_config.draft_model_config = SimpleNamespace(
        runner_type=None, dtype=torch.bfloat16
    )
    proposer._draft_tp_matches_target = True
    proposer._draft_replicated = False

    target_embed = torch.nn.Embedding(4, 2)
    target_head = torch.nn.Linear(2, 4)
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=target_embed), lm_head=target_head
    )
    seen = {}

    class Draft(torch.nn.Module):
        has_own_embed_tokens = False
        has_own_lm_head = own_lm_head

        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(4, 2)
            if head_style == "lm_head":
                self.lm_head = torch.nn.Linear(2, 4)
            else:
                layer = torch.nn.Module()
                layer.shared_head = torch.nn.Module()
                layer.shared_head.head = torch.nn.Linear(2, 4)
                self.model.layers = torch.nn.ModuleDict({"92": layer})

        def _head(self):
            if head_style == "lm_head":
                return self.lm_head
            return self.model.layers["92"].shared_head.head

        def load_weights(self, weights):
            seen["names"] = [name for name, _ in weights]
            seen["embed_is_target"] = self.model.embed_tokens is target_embed
            seen["head_is_target"] = self._head() is target_head
            return set(seen["names"])

    head_name = (
        "lm_head.weight"
        if head_style == "lm_head"
        else "model.layers.92.shared_head.head.weight"
    )

    class _Loader:
        def load_weights(self, model, model_config):
            model.load_weights(
                [
                    ("model.embed_tokens.weight", 1),
                    (head_name, 2),
                    ("model.layers.92.mlp.gate.weight", 3),
                ]
            )

    processed = []
    monkeypatch.setattr(loader_utils, "initialize_model", lambda **kw: Draft())
    monkeypatch.setattr(base_loader, "_has_online_quant", lambda model: False)
    monkeypatch.setattr(
        base_loader,
        "process_weights_after_loading",
        lambda model, config, device: processed.append(model),
    )
    monkeypatch.setattr(e3, "get_model_loader", lambda _cfg: _Loader())
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(
        e3, "set_current_vllm_config", lambda _cfg: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        e3,
        "set_vllm_model_wrapper_context",
        lambda **kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(e3, "_force_draft_tp1", lambda: contextlib.nullcontext())

    proposer._load_draft_model(target)

    assert seen["embed_is_target"]
    assert seen["head_is_target"] is not own_lm_head
    expected = ["model.layers.92.mlp.gate.weight"]
    if own_lm_head:
        expected = [head_name] + expected
    assert seen["names"] == expected
    assert processed == [proposer.draft_model]
    assert "load_weights" not in proposer.draft_model.__dict__


def test_draft_async_prepare_inputs_padding_rows_report_no_rejections():
    """Rows past the last real request (pad_req_idx[-1]) report no rejected
    drafts, whatever their next-token and draft_lengths rows hold: the
    sampler's padded request width can exceed num_reqs, and a stale row must
    not shorten the draft's seq_lens."""
    proposer = make_proposer(draft_tp=1)
    invalid = -1
    # Two real requests and two padding rows (B = knr = 4). The padding rows
    # look like fully rejected requests: no valid token, three drafts.
    next_tokens = torch.tensor(
        [
            [11, 12, invalid, invalid],
            [21, invalid, invalid, invalid],
            [invalid] * 4,
            [invalid] * 4,
        ],
        dtype=torch.int32,
    )
    draft_lengths = torch.tensor([3, 3, 3, 3], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 4, 8, 8, 8], dtype=torch.int32)
    input_ids = torch.arange(8, dtype=torch.int32)
    pad_req_idx = torch.tensor([0, 1, 1, 1], dtype=torch.int64)

    _, _, num_rejected = (
        Eagle3Proposer._draft_async_prepare_inputs.__wrapped__.__wrapped__(
            proposer,
            input_ids,
            next_tokens,
            draft_lengths,
            query_start_loc,
            pad_req_idx,
        )
    )

    # Request 0 accepted one of its three drafts, request 1 none.
    assert num_rejected.tolist() == [2, 3, 0, 0]


@pytest.mark.parametrize("advance_pos", [True, False])
def test_draft_post_step0_fused_matches_unfused_carries_and_step1_inputs(advance_pos):
    """_draft_post_step0_fused must produce identical hidden_carry, pos_step1,
    and seq_lens_step1 to the unfused sequence, and _MtpFusedLoop must propose
    tok0 from hidden_carry."""
    from vllm_torchtpu.spec_decode.mtp_fused_loop import _MtpFusedLoop

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer._draft_kv_shared = not advance_pos
    proposer._draft_greedy_head_owner = None
    proposer.draft_model = SimpleNamespace(
        draft_id_to_target_id=None,
        compute_logits=lambda h: h,
    )

    hidden = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    positions = torch.tensor([10, 11, 12, 20, 21, 0, 0, 0], dtype=torch.int32)
    idx = torch.tensor([2, 4, 0, 0], dtype=torch.int64)
    base_seq_lens = torch.tensor([13, 22, 0, 0], dtype=torch.int32)
    rejected = torch.tensor([1, 0, 0, 0], dtype=torch.int32)

    h_ref, p_ref, lh_ref = Eagle3Proposer._draft_gather_rows.__wrapped__.__wrapped__(
        proposer, hidden, positions, hidden, idx
    )
    tok0_ref = Eagle3Proposer._draft_propose_token.__wrapped__.__wrapped__(
        proposer, lh_ref
    )
    pos1_ref = (
        Eagle3Proposer._draft_add_delta.__wrapped__.__wrapped__(proposer, p_ref, 1)
        if advance_pos
        else p_ref
    )
    seq1_ref = Eagle3Proposer._draft_loop_seq_lens.__wrapped__.__wrapped__(
        proposer, base_seq_lens, rejected, 1 if advance_pos else 0
    )

    h_f, pos1_f, seq1_f = (
        Eagle3Proposer._draft_post_step0_fused.__wrapped__.__wrapped__(
            proposer,
            hidden,
            positions,
            idx,
            base_seq_lens,
            rejected,
        )
    )
    assert torch.equal(h_f, h_ref)
    assert torch.equal(pos1_f, pos1_ref)
    assert torch.equal(seq1_f, seq1_ref)

    class _DummyMtp(torch.nn.Module):
        def forward(
            self,
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors=None,
            inputs_embeds=None,
            spec_step_idx=0,
        ):
            return hidden_states + 1.0

        def compute_logits(self, h):
            return h

    loop_mod = _MtpFusedLoop(
        vllm_config=SimpleNamespace(),
        prefix="mtp_fused_loop_k3",
        mtp=_DummyMtp(),
        num_steps=2,
        greedy_head_owner=None,
    )
    stacked = loop_mod(None, pos1_f.clone(), h_f.clone(), seq1_f.clone())
    assert stacked.shape == (4, 3)
    assert torch.equal(stacked[:, 0], tok0_ref)

    # When step0 post-attn gather outputs [max_loop_p, H], _MtpFusedLoop slices
    # hidden_states[:positions.shape[-1]] internally and produces identical tokens.
    h_padded = torch.cat([h_f.clone(), torch.full((12, 4), 99.0)], dim=0)
    stacked_from_padded = loop_mod(None, pos1_f.clone(), h_padded, seq1_f.clone())
    assert torch.equal(stacked_from_padded, stacked)

    # _draft_async_prepare_inputs with positions and base_seq_lens returns
    # identical pos_step1 and seq_lens_step1 without needing _draft_post_step0_fused.
    input_ids = torch.arange(8, dtype=torch.int32)
    next_tokens = torch.tensor(
        [[101, 102, 103, -1], [201, 202, 203, 204]], dtype=torch.int32
    )
    draft_lengths = torch.tensor([3, 3], dtype=torch.int32)
    qsl = torch.tensor([0, 4, 5, 5, 5], dtype=torch.int32)
    pad_req_idx = torch.tensor([0, 1, 1, 1], dtype=torch.int64)
    _, rej_a, s0_gi_a, pos1_a, seq1_a = (
        Eagle3Proposer._draft_async_prepare_inputs.__wrapped__.__wrapped__(
            proposer,
            input_ids,
            next_tokens,
            draft_lengths,
            qsl,
            pad_req_idx,
            None,
            16,
            positions,
            base_seq_lens,
        )
    )
    _, pos1_gi, seq1_gi = (
        Eagle3Proposer._draft_post_step0_fused.__wrapped__.__wrapped__(
            proposer,
            hidden,
            positions,
            s0_gi_a[:4],
            base_seq_lens,
            rej_a,
        )
    )
    assert torch.equal(rej_a, rejected)
    assert s0_gi_a.shape == (16,)
    assert torch.equal(pos1_a, pos1_gi)
    assert torch.equal(seq1_a, seq1_gi)


@pytest.mark.parametrize("hidden_rows", [4, 8])
@pytest.mark.parametrize("max_p", [0, 8])
def test_post_step0_carries_keep_the_gathered_rows(hidden_rows, max_p):
    """With the step-0 post-attention gather the step-0 forward already holds
    each request's row in order, so neither helper gathers again
    (step0_post_attn_gathered=True). _draft_gather_rows keeps the first p
    rows. The fused bridge keeps the forward's rows whole while the fused loop
    pads its carries to max_p (the loop slices them to p itself), else the
    first p rows; the loop's step-0 token is the same either way."""
    from vllm_torchtpu.spec_decode.mtp_fused_loop import _MtpFusedLoop

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer._draft_greedy_head_owner = None
    proposer._mtp_fused_loop_max_p = max_p
    hidden = torch.arange(hidden_rows * 4, dtype=torch.float32).reshape(hidden_rows, 4)
    last_hidden = hidden + 100
    positions = torch.arange(30, 30 + 3 * 8, dtype=torch.int32).reshape(3, 8)
    idx = torch.tensor([2, 4, 5, 5], dtype=torch.int64)
    base_seq_lens = torch.tensor([13, 22, 0, 0], dtype=torch.int32)
    rejected = torch.tensor([1, 0, 0, 0], dtype=torch.int32)
    p = idx.shape[0]

    gather = Eagle3Proposer._draft_gather_rows.__wrapped__.__wrapped__
    h, pos, lh = gather(proposer, hidden, positions, hidden, idx, True)
    assert torch.equal(h, hidden[:p])
    assert lh is h
    assert torch.equal(pos, positions[:, idx])
    _, _, lh = gather(proposer, hidden, positions, last_hidden, idx, True)
    assert torch.equal(lh, last_hidden[:p])

    bridge = Eagle3Proposer._draft_post_step0_fused.__wrapped__.__wrapped__
    carry, pos1, seq1 = bridge(
        proposer, hidden, positions, idx, base_seq_lens, rejected, True
    )
    keep_all = hidden_rows == p or max_p > 0
    assert torch.equal(carry, hidden if keep_all else hidden[:p])
    assert torch.equal(pos1, positions[:, idx] + 1)
    assert torch.equal(seq1, base_seq_lens + 1 - rejected)

    class _DummyMtp(torch.nn.Module):
        def forward(
            self,
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors=None,
            inputs_embeds=None,
            spec_step_idx=0,
        ):
            return hidden_states + 1.0

        def compute_logits(self, h):
            return h

    loop = _MtpFusedLoop(
        vllm_config=SimpleNamespace(),
        prefix="mtp_fused_loop_k3",
        mtp=_DummyMtp(),
        num_steps=2,
    )
    stacked = loop(None, pos1.clone(), carry.clone(), seq1.clone())
    assert stacked.shape == (p, 3)
    assert torch.equal(stacked[:, 0], hidden[:p].argmax(dim=-1).to(torch.int32))


def test_prepare_draft_inputs_device_seed_pure_partial_prefill_seeds_from_the_prompt(
    monkeypatch,
):
    """When every request in a chunk is a partial prefill (all indices in
    discard_sampled_tokens_req_indices), the on-device bootstrap still gathers
    from the whole device_seed, so its ops keep one shape for every step, and
    the host overrides replace every gathered seed with the request's next
    prompt token. The index and seed ops run at the loop bucket (4 here)."""
    device = torch.device("cpu")
    proposer = make_proposer(draft_tp=1)
    proposer.runner = _staged_runner(
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={
            "r0": SimpleNamespace(
                num_computed_tokens=0,
                get_token_id=lambda idx: [10, 11, 12, 13][idx],
            ),
            "r1": SimpleNamespace(
                num_computed_tokens=0,
                get_token_id=lambda idx: [20, 21, 22][idx],
            ),
        },
        num_tokens_paddings=[4, 8, 16],
        num_reqs_paddings=[2, 4, 8],
        _dp_lockstep_enabled=lambda: False,
    )
    chunk = _make_chunk(
        input_ids=torch.tensor(
            [10, 11, 12, 20, 21, 0, 0, 0], dtype=torch.int32, device=device
        ),
        position_ids=torch.tensor(
            [0, 1, 2, 0, 1, 0, 0, 0], dtype=torch.int32, device=device
        ),
        query_start_loc_np=np.array([0, 3, 5], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        device=device,
    )
    seed_calls = []
    orig_seed = Eagle3Proposer._draft_seed_input_ids.__wrapped__.__wrapped__
    monkeypatch.setattr(
        proposer,
        "_draft_seed_input_ids",
        lambda ids, lti, nxt: (
            seed_calls.append((tuple(lti.shape), tuple(nxt.shape))),
            orig_seed(proposer, ids, lti, nxt),
        )[1],
    )

    # The sampled tokens of a partial prefill are thrown away: none of these
    # values may reach the drafts.
    device_seed = torch.tensor([98, 99], dtype=torch.int64, device=device)
    draft_ids, _, last_idx, rej = proposer._prepare_draft_inputs(
        chunk=chunk,
        sampled_token_ids=[[], []],
        discard_sampled_tokens_req_indices=[0, 1],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={"r0": 3, "r1": 2}),
        device_seed=device_seed,
    )
    assert seed_calls == [((4,), (4,))]
    assert tuple(last_idx.shape) == (4,)
    assert last_idx[:2].tolist() == [2, 4]
    assert draft_ids[:5].tolist() == [11, 12, 13, 21, 22]
    assert rej.tolist() == [0, 0]
    assert device_seed.tolist() == [98, 99]


@pytest.mark.parametrize(
    ("draft_sp", "num_tokens", "gather", "expect_sliced"),
    [
        (False, 8, False, False),  # draft not admitted to sequence-parallel MoE
        (True, 8, False, True),  # at or above min_rows: rows sliced over TP
        (True, 2, False, False),  # below min_rows: rows replicated
        (True, 8, True, False),  # MTP step-0 post-attention gather: replicated
    ],
)
def test_forward_draft_records_sequence_parallel_row_form(
    monkeypatch, draft_sp, num_tokens, gather, expect_sliced
):
    """The MTP drafter runs under sequence-parallel MoE (main #1562), so every
    draft forward records its row form with sequence_parallel.set_active
    before the compiled call, by the same rule as the model's own row gating,
    and writes the padding mask for that form. A mismatch would all-reduce
    sliced rows in the MoE combine."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    proposer, _ = _forward_draft_harness(monkeypatch)
    proposer._draft_sequence_parallel = draft_sp
    monkeypatch.setattr(e3.sequence_parallel, "min_rows", lambda: 4)
    active = []
    monkeypatch.setattr(e3.sequence_parallel, "set_active", active.append)
    padding = []

    def token_padding_update(n, num_valid_tokens=None, rows_sliced=None):
        padding.append((n, rows_sliced))

    proposer.runner._token_padding_update = token_padding_update
    log = []
    proposer.draft_model = _RecordingProgram("draft", log)
    kwargs = {}
    if gather:
        kwargs["step0_gather_indices"] = torch.zeros(2, dtype=torch.int64)
    proposer._forward_draft(
        chunk=SimpleNamespace(num_reqs=2, query_start_loc_np=np.array([0, 1, 2])),
        input_ids=torch.zeros(num_tokens, dtype=torch.int32),
        positions=torch.zeros(num_tokens, dtype=torch.int32),
        target_hidden_states=torch.zeros((num_tokens, 2)),
        step_idx=0,
        seq_lens_delta=0,
        num_rejected_np=None,
        **kwargs,
    )

    assert active == [expect_sliced]
    assert padding == [(2 if gather else num_tokens, expect_sliced)]
    assert log == [("draft", 0)]


@pytest.mark.parametrize(("draft_sp", "expect_sliced"), [(False, False), (True, True)])
def test_run_mtp_fused_loop_records_row_form_and_proposes_step0(
    monkeypatch, draft_sp, expect_sliced
):
    """The fused loop runs every step at the chunk's loop bucket, so it
    records one row form for the program, and it is handed step 0's hidden
    carry with no token (the program proposes step 0's token itself)."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    proposer, _ = _forward_draft_harness(monkeypatch)
    proposer._draft_sequence_parallel = draft_sp
    proposer.runner.max_num_reqs = 8
    proposer._loop_bucket = lambda _num_reqs: 8
    proposer._padded_loop_bucket = lambda _num_reqs: 8
    monkeypatch.setattr(e3.sequence_parallel, "min_rows", lambda: 8)
    active = []
    monkeypatch.setattr(e3.sequence_parallel, "set_active", active.append)
    seq_lens = torch.tensor([5, 9, 0, 0], dtype=torch.int32)
    md = SimpleNamespace(seq_lens=seq_lens)
    proposer._build_draft_attn_metadata = lambda **_kwargs: {"a": md, "b": md}
    calls = []

    def fused_loop(input_ids, positions, hidden_states, seq_lens_arg):
        calls.append((input_ids, hidden_states.shape, seq_lens_arg))
        return torch.zeros((hidden_states.shape[0], 3), dtype=torch.int32)

    proposer._mtp_fused_loop = fused_loop
    proposer._mtp_fused_loop_warm = True

    out = proposer._run_mtp_fused_loop(
        chunk=SimpleNamespace(num_reqs=2),
        positions=torch.zeros(8, dtype=torch.int32),
        hidden_states=torch.zeros((8, 4)),
        num_rejected_np=None,
        num_rejected_dev=None,
        loop_query_start_loc=torch.zeros(9, dtype=torch.int32),
        loop_request_distribution=torch.zeros(3, dtype=torch.int32),
    )

    assert out.shape == (8, 3)
    assert active == [expect_sliced]
    assert len(calls) == 1
    input_ids, hidden_shape, seq_lens_arg = calls[0]
    assert input_ids is None
    assert hidden_shape == (8, 4)
    assert seq_lens_arg is seq_lens


@pytest.mark.parametrize("program", ["fused_loop", "loop_step"])
def test_loop_programs_trace_once_outside_the_warmup_with_one_row_form(
    monkeypatch, program
):
    """A loop program is traced by its first call, inside the spec warm-up's
    shape_variants.warmup() window, but as outside it
    (shape_variants.outside_warmup): no ladder retraces it, so a loop bucket
    its guards refused would stay a raising closure. Its one trace serves
    every loop bucket with the smallest one's row form: replicated here
    (loop buckets 8 to 16, min_rows 16), also for a chunk at 16, where a
    per-bucket form would hand a sliced padding mask to a replicated
    program."""
    import vllm_torchtpu.spec_decode.eagle3 as e3
    from vllm_torchtpu.compilation import shape_variants

    proposer, _ = _forward_draft_harness(monkeypatch)
    proposer._draft_sequence_parallel = True
    proposer.runner.max_num_reqs = 16
    proposer._padded_loop_bucket = lambda _num_reqs: 8
    proposer._loop_bucket = lambda _num_reqs: 16
    proposer._max_loop_bucket = lambda: 16
    monkeypatch.setattr(e3.sequence_parallel, "min_rows", lambda: 16)
    active = []
    monkeypatch.setattr(e3.sequence_parallel, "set_active", active.append)
    traced_in_window = []
    if program == "fused_loop":
        md = SimpleNamespace(seq_lens=torch.zeros(4, dtype=torch.int32))
        proposer._build_draft_attn_metadata = lambda **_kwargs: {"a": md}

        def fused_loop(input_ids, positions, hidden_states, seq_lens_arg):
            traced_in_window.append(shape_variants.in_warmup())
            return torch.zeros((hidden_states.shape[0], 3), dtype=torch.int32)

        proposer._mtp_fused_loop = fused_loop
        proposer._mtp_fused_loop_warm = False

        def run():
            proposer._run_mtp_fused_loop(
                chunk=SimpleNamespace(num_reqs=9),
                positions=torch.zeros(16, dtype=torch.int32),
                hidden_states=torch.zeros((16, 4)),
                num_rejected_np=None,
                num_rejected_dev=None,
                loop_query_start_loc=torch.zeros(17, dtype=torch.int32),
                loop_request_distribution=torch.zeros(3, dtype=torch.int32),
            )

    else:
        log = []
        proposer.draft_model = _RecordingProgram("draft", log)

        class _LoopStep(_RecordingProgram):
            def __call__(self, **kwargs):
                traced_in_window.append(shape_variants.in_warmup())
                return super().__call__(**kwargs)

        proposer._mtp_loop_model = _LoopStep("loop", log)
        proposer._mtp_loop_model_warm = False

        def run():
            proposer._forward_draft(
                chunk=SimpleNamespace(num_reqs=9),
                input_ids=torch.zeros(16, dtype=torch.int32),
                positions=torch.zeros(16, dtype=torch.int32),
                target_hidden_states=torch.zeros((16, 2)),
                step_idx=1,
                seq_lens_delta=1,
                num_rejected_np=None,
            )

    with shape_variants.warmup():
        run()
        run()
        assert shape_variants.in_warmup()

    # The first call traces outside the window, the compiled runs after it
    # inside; the form is the smallest loop bucket's (8 < 16) at every call.
    assert traced_in_window == [False, True, True]
    assert active == [False, False]


@pytest.mark.parametrize("rows", [8, 15, 16])
@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("program", ["fused_loop", "loop_step"])
def test_loop_programs_record_the_row_form_their_model_takes(
    monkeypatch, program, compiled, rows
):
    """The row form a loop program records must be the one its model's row
    gating takes, or the MoE combine all-reduces sliced rows. Loop buckets 8
    to 16, min_rows 16, a chunk at 8, 15 or 16 rows. Compiled, the program's
    one trace reads the recorded form (replicated: the smallest bucket's) at
    any row count. Uncompiled (vLLM's compile wrapper sets do_not_compile
    under enforce_eager), nothing is traced, so the gating slices by the row
    count: 16 rows are sliced and 8 or 15 rows are replicated, and the
    recorded form must say so. No warning about replicated rows then."""
    import vllm_torchtpu.spec_decode.eagle3 as e3
    from vllm_torchtpu.models.vllm.qwen3_next_patch import (
        _rows_are_sequence_parallel,
    )

    proposer, _ = _forward_draft_harness(monkeypatch)
    proposer._draft_sequence_parallel = True
    proposer.runner.max_num_reqs = 16
    proposer._padded_loop_bucket = lambda _num_reqs: 8
    proposer._loop_bucket = lambda _num_reqs: 16
    proposer._max_loop_bucket = lambda: 16
    monkeypatch.setattr(e3.sequence_parallel, "min_rows", lambda: 16)
    monkeypatch.setattr(e3.sequence_parallel, "_ACTIVE", True)
    warned = []
    monkeypatch.setattr(
        e3.logger, "warning_once", lambda msg, *args: warned.append(msg)
    )
    seen = []

    def record(num_tokens):
        # (recorded form, the model's row gating at this row count); a
        # compiled program's gating runs while Dynamo traces it.
        with mock.patch.object(torch.compiler, "is_compiling", return_value=compiled):
            gating = _rows_are_sequence_parallel(num_tokens)
        seen.append((e3.sequence_parallel.is_active(), gating))

    if program == "fused_loop":
        md = SimpleNamespace(seq_lens=torch.zeros(4, dtype=torch.int32))
        proposer._build_draft_attn_metadata = lambda **_kwargs: {"a": md}

        class _FusedLoop:
            do_not_compile = not compiled

            def __call__(self, input_ids, positions, hidden_states, seq_lens_arg):
                record(positions.shape[-1])
                return torch.zeros((hidden_states.shape[0], 3), dtype=torch.int32)

        proposer._mtp_fused_loop = _FusedLoop()
        proposer._mtp_fused_loop_warm = False

        def run():
            proposer._run_mtp_fused_loop(
                chunk=SimpleNamespace(num_reqs=9),
                positions=torch.zeros(rows, dtype=torch.int32),
                hidden_states=torch.zeros((rows, 4)),
                num_rejected_np=None,
                num_rejected_dev=None,
                loop_query_start_loc=torch.zeros(17, dtype=torch.int32),
                loop_request_distribution=torch.zeros(3, dtype=torch.int32),
            )

    else:
        log = []
        proposer.draft_model = _RecordingProgram("draft", log)

        class _LoopStep(_RecordingProgram):
            do_not_compile = not compiled

            def __call__(self, **kwargs):
                record(kwargs["positions"].shape[-1])
                return super().__call__(**kwargs)

        proposer._mtp_loop_model = _LoopStep("loop", log)
        proposer._mtp_loop_model_warm = False

        def run():
            proposer._forward_draft(
                chunk=SimpleNamespace(num_reqs=9),
                input_ids=torch.zeros(rows, dtype=torch.int32),
                positions=torch.zeros(rows, dtype=torch.int32),
                target_hidden_states=torch.zeros((rows, 2)),
                step_idx=1,
                seq_lens_delta=1,
                num_rejected_np=None,
            )

    run()
    run()

    # Three calls: the first run's call and its repeat, then the second run.
    if compiled:
        assert seen == [(False, False)] * 3
        assert len(warned) == 1
    else:
        sliced = rows >= 16
        assert seen == [(sliced, sliced)] * 3
        assert warned == []


def _check_prep_emits_padded_step0_gather_indices(
    proposer, device, seed_source, pad_len
):
    proposer.runner = _staged_runner(
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32, 64, 128],
        num_reqs_paddings=[16],
        _dp_lockstep_enabled=lambda: False,
    )
    chunk = _make_chunk(
        input_ids=torch.arange(8, dtype=torch.int32, device=device),
        position_ids=torch.arange(8, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 4, 8], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        device=device,
        draft_lengths=torch.tensor([3, 3], dtype=torch.int32, device=device),
        attn_ctx=SimpleNamespace(
            query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32, device=device)
        ),
    )
    if seed_source == "host":
        kwargs = dict(
            sampled_token_ids=[[201], [202]],
            num_rejected_tokens_np=np.array([1, 3], dtype=np.int32),
        )
    elif seed_source == "device_seed":
        kwargs = dict(
            sampled_token_ids=None,
            num_rejected_tokens_np=None,
            device_seed=torch.tensor([201, 202], dtype=torch.int32, device=device),
        )
    else:
        kwargs = dict(
            sampled_token_ids=None,
            num_rejected_tokens_np=None,
            next_tokens_device=torch.tensor(
                [[91, 92, 201, -1], [202, -1, -1, -1]], dtype=torch.int32, device=device
            ),
        )
    proposer._step0_pad_len = pad_len
    proposer._last_step0_gather_indices = None

    _, _, gather_indices, _ = proposer._prepare_draft_inputs(
        chunk,
        discard_sampled_tokens_req_indices=[],
        scheduler_output=SimpleNamespace(
            num_scheduled_tokens={}, scheduled_spec_decode_tokens={}
        ),
        **kwargs,
    )

    step0 = proposer._last_step0_gather_indices
    assert step0 is not None and step0.shape == (pad_len,)
    torch.testing.assert_close(
        step0.cpu(), _maybe_pad_dim0(gather_indices, pad_len).cpu()
    )
    if pad_len == gather_indices.shape[0] and seed_source != "next_tokens_device":
        # No second upload when the loop bucket is the chunk's own bucket.
        assert step0 is gather_indices


@pytest.mark.tpu_test
@pytest.mark.parametrize("seed_source", ["host", "device_seed", "next_tokens_device"])
@pytest.mark.parametrize("pad_len", [16, 32])
def test_prepare_draft_inputs_emits_padded_step0_gather_indices(
    device, seed_source, pad_len
):
    """Asked for them (`_step0_pad_len`), the prep also leaves the MTP step-0
    gather indices padded to the loop bucket: its gather indices zero-padded,
    as propose() would pad them itself, from the same program or upload."""
    proposer = make_proposer(draft_tp=1, method="mtp")
    _check_prep_emits_padded_step0_gather_indices(
        proposer, device, seed_source, pad_len
    )


@pytest.mark.parametrize("seed_source", ["host", "device_seed"])
@pytest.mark.parametrize("pad_len", [16, 32])
def test_prepare_draft_inputs_emits_padded_step0_gather_indices_cpu(
    seed_source, pad_len
):
    """The host-built step-0 indices, on CPU: the compiled seed scatter (TPU
    backend) is stubbed; it does not touch the gather indices."""
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer._draft_seed_input_ids = lambda input_ids, *_: input_ids
    _check_prep_emits_padded_step0_gather_indices(
        proposer, torch.device("cpu"), seed_source, pad_len
    )


@pytest.mark.parametrize("step0_pad_len", [0, 8])
@pytest.mark.parametrize("mrope", [False, True])
def test_draft_async_prepare_inputs_emits_step1_inputs(step0_pad_len, mrope):
    """Given the step's positions and seq_lens, the async prep also returns
    step 1's positions and seq_lens for the fused loop (each request's seed
    position + 1, and seq_lens + 1 - rejected drafts), and with a step-0 pad
    length the step-0 gather indices padded by repeating the last one."""
    proposer = make_proposer(draft_tp=1, method="mtp")
    invalid = -1
    next_tokens = torch.tensor(
        [[11, 12, invalid, invalid], [21, invalid, invalid, invalid]],
        dtype=torch.int32,
    )
    draft_lengths = torch.tensor([3, 3], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 4, 8], dtype=torch.int32)
    pad_req_idx = torch.tensor([0, 1, 1, 1], dtype=torch.int64)
    flat = torch.arange(100, 108, dtype=torch.int32)
    positions = torch.stack([flat, flat + 10, flat + 20]) if mrope else flat
    base_seq_lens = torch.tensor([40, 50], dtype=torch.int32)

    out = Eagle3Proposer._draft_async_prepare_inputs.__wrapped__.__wrapped__(
        proposer,
        torch.arange(8, dtype=torch.int32),
        next_tokens,
        draft_lengths,
        query_start_loc,
        pad_req_idx,
        None,
        step0_pad_len,
        positions,
        base_seq_lens,
    )

    # Request 0 accepted one of three drafts (seed at token 4 - 1 - 2 = 1),
    # request 1 none (seed at 8 - 1 - 3 = 4); the padded rows repeat request 1.
    seeds = torch.tensor([1, 4, 4, 4])
    pos_step1, seq_lens_step1 = out[-2], out[-1]
    want_pos = (positions[:, seeds] if mrope else positions[seeds]) + 1
    assert torch.equal(pos_step1, want_pos)
    assert seq_lens_step1.tolist() == [40 + 1 - 2, 50 + 1 - 3]
    if step0_pad_len:
        assert out[-3].tolist() == [1, 4, 4, 4, 4, 4, 4, 4]


@pytest.mark.parametrize("step0_pad_len", [0, 16])
def test_prepare_draft_inputs_hands_step1_inputs_to_the_fused_loop(step0_pad_len):
    """Asked for them (`_prep_step1_inputs`), the async prep leaves step 1's
    positions and seq_lens for propose (`_last_prep_step1`) and, with a step-0
    pad length, the padded step-0 gather indices. The compiled prep (TPU
    backend) runs its eager body."""
    import functools

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer._draft_async_prepare_inputs = functools.partial(
        Eagle3Proposer._draft_async_prepare_inputs.__wrapped__.__wrapped__, proposer
    )
    proposer.runner = _staged_runner(
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=torch.device("cpu"),
        requests={},
        num_tokens_paddings=[16, 32],
        num_reqs_paddings=[16],
        _dp_lockstep_enabled=lambda: False,
    )
    seq_lens = torch.tensor([40, 50], dtype=torch.int32)
    chunk = _make_chunk(
        input_ids=torch.arange(8, dtype=torch.int32),
        position_ids=torch.arange(100, 108, dtype=torch.int32),
        query_start_loc_np=np.array([0, 4, 8], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        device=torch.device("cpu"),
        draft_lengths=torch.tensor([3, 3], dtype=torch.int32),
        attn_ctx=SimpleNamespace(
            query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
            seq_lens=seq_lens,
        ),
    )
    proposer._step0_pad_len = step0_pad_len
    proposer._prep_step1_inputs = True
    proposer._last_step0_gather_indices = None
    proposer._last_prep_step1 = None

    proposer._prepare_draft_inputs(
        chunk,
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(
            num_scheduled_tokens={}, scheduled_spec_decode_tokens={}
        ),
        next_tokens_device=torch.tensor(
            [[91, 92, 201, -1], [202, -1, -1, -1]], dtype=torch.int32
        ),
    )

    assert proposer._last_prep_step1 is not None
    pos_step1, seq_lens_step1 = proposer._last_prep_step1
    # Request 0 accepted two of three drafts (seed at 4 - 1 - 1 = 2), request
    # 1 none (seed at 8 - 1 - 3 = 4); the loop bucket's 16 rows repeat it.
    assert pos_step1.tolist() == [103, 105] + [105] * 14
    assert seq_lens_step1.tolist() == [40 + 1 - 1, 50 + 1 - 3]
    if step0_pad_len:
        assert proposer._last_step0_gather_indices.tolist() == [2] + [4] * 15


def test_propose_takes_step0_gather_indices_from_the_prep():
    """propose() decides the MTP step-0 post-attn gather before the prep, from
    the fused-loop decision, has the prep emit the indices padded to the loop
    bucket, and hands exactly those to the step-0 forward (ALL layout)."""
    device = torch.device("cpu")
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 1
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=2, req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32],
        num_reqs_paddings=[16],
        max_num_reqs=20,
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: False,
    )
    chunk = _make_chunk(
        input_ids=torch.zeros(3, dtype=torch.int32, device=device),
        position_ids=torch.zeros(3, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 1, 2], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        hidden=1,
        device=device,
        hidden_states=torch.zeros((3, 1), device=device),
        attn_ctx=SimpleNamespace(use_max_model_len=True),
    )
    proposer.draft_chunks = [chunk]
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(use_aux_hidden_state=False)
    )
    decisions = []

    def use_step0_gather(_chunk, *, can_use_post_step0_fused):
        decisions.append(can_use_post_step0_fused)
        return True

    proposer._use_mtp_step0_post_attn_gather = use_step0_gather
    padded = torch.arange(32, dtype=torch.int64, device=device)

    def prepare(*_args, **_kwargs):
        assert proposer._step0_pad_len == 32  # the loop bucket of max_num_reqs
        proposer._last_step0_gather_indices = padded
        return (
            torch.zeros(3, dtype=torch.int32, device=device),
            chunk.position_ids,
            torch.tensor([0, 2], dtype=torch.int64, device=device),
            np.zeros(2, dtype=np.int32),
        )

    proposer._prepare_draft_inputs = prepare
    forwarded = {}

    def forward_draft(**kwargs):
        forwarded.update(kwargs)
        return (
            torch.tensor([[7.0], [20.0]], device=device),
            torch.zeros((2, 1), device=device),
        )

    proposer._forward_draft = forward_draft
    proposer._draft_gather_rows = lambda hidden, positions, last_hidden, *_: (
        hidden,
        positions[:2],
        last_hidden,
    )
    proposer._draft_propose_token = lambda last_hidden: last_hidden[:, 0].to(
        torch.int32
    )

    drafts = proposer.propose(
        sampled_token_ids=[[101], [202]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )

    # K=1 runs no fused loop.
    assert decisions == [False]
    assert forwarded["step0_gather_indices"] is padded
    assert proposer._step0_pad_len == 0
    assert proposer._last_step0_gather_indices is None
    assert drafts == [[7], [20]]


class _GreedyProcessor:
    """A logits processor whose get_top_tokens takes column 1 of the hidden
    rows as the token, and records each call."""

    def __init__(self):
        self.calls = []
        self.biases = []

    def get_top_tokens(self, lm_head, hidden, embedding_bias=None):
        self.calls.append((lm_head, tuple(hidden.shape)))
        self.biases.append(embedding_bias)
        return hidden[:, 1].to(torch.int64)


def _greedy_head_owner():
    return SimpleNamespace(
        logits_processor=_GreedyProcessor(),
        lm_head=SimpleNamespace(_quant_desc="bf16"),
    )


def _no_compute_logits(_hidden):
    raise AssertionError("the greedy head replaces compute_logits + argmax")


def test_draft_greedy_head_takes_the_resolved_owner(monkeypatch):
    """With greedy top tokens on, the draft's head is the owner the
    vocabulary-parallel argmax resolves for the draft model."""
    import vllm_torchtpu.spec_decode.eagle3 as e3
    from vllm_torchtpu.runner import greedy_top_tokens

    monkeypatch.setattr(e3.envs, "TPU_GREEDY_TOP_TOKENS", True)
    owner = _greedy_head_owner()
    seen = []

    def resolve(model, _dp_lockstep):
        seen.append(model)
        return owner

    monkeypatch.setattr(greedy_top_tokens, "resolve_head_owner", resolve)
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.draft_model = SimpleNamespace(draft_id_to_target_id=None)
    proposer.runner = SimpleNamespace(_dp_lockstep_enabled=lambda: False)

    proposer._init_draft_greedy_head()

    assert proposer._draft_greedy_head_owner is owner
    assert seen == [proposer.draft_model]


def test_draft_greedy_head_falls_back_with_a_warning(monkeypatch):
    """A draft the vocabulary-parallel argmax cannot serve keeps
    compute_logits + argmax, and says why once; a draft with a draft->target
    id map does not ask."""
    import vllm_torchtpu.spec_decode.eagle3 as e3
    from vllm_torchtpu.runner import greedy_top_tokens

    monkeypatch.setattr(e3.envs, "TPU_GREEDY_TOP_TOKENS", True)
    calls = []

    def resolve(model, _dp_lockstep):
        calls.append(model)
        raise NotImplementedError("no get_top_tokens on this head")

    warnings = []
    monkeypatch.setattr(greedy_top_tokens, "resolve_head_owner", resolve)
    monkeypatch.setattr(
        e3.logger, "warning_once", lambda msg, *args: warnings.append(msg % args)
    )
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.draft_model = SimpleNamespace(draft_id_to_target_id=None)
    proposer.runner = SimpleNamespace(_dp_lockstep_enabled=lambda: False)

    proposer._init_draft_greedy_head()

    assert proposer._draft_greedy_head_owner is None
    assert len(calls) == 1
    assert len(warnings) == 1 and "no get_top_tokens on this head" in warnings[0]

    proposer.draft_model = SimpleNamespace(draft_id_to_target_id=torch.zeros(3))
    proposer._init_draft_greedy_head()
    assert proposer._draft_greedy_head_owner is None
    assert len(calls) == 1


def test_draft_propose_token_takes_the_greedy_head():
    """With a greedy head, each draft token is its vocabulary-parallel argmax
    (get_top_tokens over the owner's lm_head), as int32."""
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.draft_model = SimpleNamespace(
        draft_id_to_target_id=None, compute_logits=_no_compute_logits
    )
    owner = _greedy_head_owner()
    proposer._draft_greedy_head_owner = owner
    hidden = torch.tensor([[0.0, 7.0], [0.0, 3.0]])

    tokens = Eagle3Proposer._draft_propose_token.__wrapped__.__wrapped__(
        proposer, hidden
    )

    assert tokens.dtype == torch.int32
    assert tokens.tolist() == [7, 3]
    assert owner.logits_processor.calls == [(owner.lm_head, (2, 2))]


def test_fused_loop_proposes_every_step_with_the_greedy_head():
    """The fused loop's tokens, step 0's included, come from the greedy head
    when one is set."""
    from vllm_torchtpu.spec_decode.mtp_fused_loop import _MtpFusedLoop

    class _Mtp(torch.nn.Module):
        def forward(
            self,
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors=None,
            inputs_embeds=None,
            spec_step_idx=0,
        ):
            return hidden_states + 1.0

        compute_logits = staticmethod(_no_compute_logits)

    owner = _greedy_head_owner()
    loop = _MtpFusedLoop(
        vllm_config=SimpleNamespace(),
        prefix="mtp_fused_loop_k3",
        mtp=_Mtp(),
        num_steps=2,
        greedy_head_owner=owner,
    )
    hidden = torch.tensor([[0.0, 7.0], [0.0, 3.0]])

    stacked = loop(
        None,
        torch.zeros(2, dtype=torch.int32),
        hidden,
        torch.zeros(2, dtype=torch.int32),
    )

    assert stacked.dtype == torch.int32
    assert stacked.tolist() == [[7, 8, 9], [3, 4, 5]]
    assert len(owner.logits_processor.calls) == 3


def _fused_loop_tokens(owner, hidden):
    from vllm_torchtpu.spec_decode.mtp_fused_loop import _MtpFusedLoop

    class _Mtp(torch.nn.Module):
        def forward(
            self,
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors=None,
            inputs_embeds=None,
            spec_step_idx=0,
        ):
            return hidden_states

        compute_logits = staticmethod(_no_compute_logits)

    loop = _MtpFusedLoop(
        vllm_config=SimpleNamespace(),
        prefix="mtp_fused_loop_k2",
        mtp=_Mtp(),
        num_steps=1,
        greedy_head_owner=owner,
    )
    rows = hidden.shape[0]
    zeros = torch.zeros(rows, dtype=torch.int32)
    return loop(None, zeros, hidden, zeros)


def _step_tokens(owner, hidden):
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.draft_model = SimpleNamespace(
        draft_id_to_target_id=None, compute_logits=_no_compute_logits
    )
    proposer._draft_greedy_head_owner = owner
    return Eagle3Proposer._draft_propose_token.__wrapped__.__wrapped__(proposer, hidden)


@pytest.mark.parametrize("path", ["per_step", "fused_loop"])
def test_draft_greedy_head_passes_the_head_bias(path):
    """The draft's greedy tokens take the head's bias, as the runner's
    greedy_top_tokens.top_tokens does, on the per-step programs and in the
    fused loop: resolve_head_owner admits a biased head."""
    owner = _greedy_head_owner()
    bias = torch.tensor([0.5, -0.5])
    owner.lm_head.bias = bias
    hidden = torch.tensor([[0.0, 7.0], [0.0, 3.0]])

    run = _step_tokens if path == "per_step" else _fused_loop_tokens
    tokens = run(owner, hidden)

    assert tokens.dtype == torch.int32
    assert owner.logits_processor.biases
    assert all(b is bias for b in owner.logits_processor.biases)


@pytest.mark.parametrize("path", ["per_step", "fused_loop"])
def test_draft_greedy_head_under_lora_takes_the_wrappers_logits(monkeypatch, path):
    """A LoRA logits processor has no get_top_tokens of its own (the call
    would reach the base layer and drop the head's LoRA delta), so the draft
    takes the argmax of the wrapper's logits, as the runner does."""
    from vllm_torchtpu.runner import greedy_top_tokens

    class _LoraProcessor:
        def __call__(self, lm_head, hidden, bias):
            # Logits whose argmax is column 0's value as an index.
            return torch.nn.functional.one_hot(hidden[:, 0].long(), 9).float()

        def get_top_tokens(self, *_a, **_k):
            raise AssertionError("the base layer drops the LoRA delta")

    monkeypatch.setattr(greedy_top_tokens, "LogitsProcessorWithLoRA", _LoraProcessor)
    owner = SimpleNamespace(
        logits_processor=_LoraProcessor(), lm_head=SimpleNamespace()
    )
    hidden = torch.tensor([[5.0, 7.0], [2.0, 3.0]])

    run = _step_tokens if path == "per_step" else _fused_loop_tokens
    tokens = run(owner, hidden)

    assert tokens.dtype == torch.int32
    assert tokens.reshape(2, -1)[:, 0].tolist() == [5, 2]


def _step0_loop_build_harness(monkeypatch, *, installed=True, build_raises=False):
    """Run the real _build_mtp_step0_gather_loop_model and _get_loop_vllm_config
    on a draft config whose compile_sizes straddle the loop bucket (16: 12
    requests over token buckets 8, 16, 32, 64); returns the proposer, the
    build calls and the warnings."""
    import vllm_torchtpu.models.vllm.qwen3_next_patch as qwen3_next_patch
    import vllm_torchtpu.spec_decode.eagle3 as e3
    import vllm_torchtpu.spec_decode.mtp_loop_model as mtp_loop_model

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[8, 16, 32, 64],
        num_reqs_paddings=[8],
        max_num_reqs=12,
        mesh=None,
    )
    draft_cc = SimpleNamespace(compile_sizes=[4, 8, 16, 32, 64])
    proposer.draft_vllm_config = SimpleNamespace(compilation_config=draft_cc)
    proposer.draft_model = SimpleNamespace(_dynamic_arg_dims={"positions": -1})
    monkeypatch.setattr(
        qwen3_next_patch, "is_step0_post_attn_gather_installed", lambda _m: installed
    )
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_k: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        e3, "set_current_vllm_config", lambda _c: contextlib.nullcontext()
    )
    builds = []
    program = object()

    def build(**kw):
        builds.append(kw)
        if build_raises:
            raise RuntimeError("trace failed")
        return program

    monkeypatch.setattr(mtp_loop_model, "build_mtp_loop_step_model", build)
    warnings = []
    monkeypatch.setattr(
        e3.logger, "warning", lambda msg, *a, **k: warnings.append(msg % a)
    )
    proposer._build_mtp_step0_gather_loop_model()
    return proposer, builds, warnings, program


def test_step0_loop_program_compiles_only_the_loop_buckets(monkeypatch):
    """The step-0 gather's loop-step program is built from a copy of the
    draft config whose compile_sizes stop at the largest loop bucket, with the
    draft's own dynamic dims; the draft's config is left as it was."""
    proposer, builds, warnings, program = _step0_loop_build_harness(monkeypatch)

    assert len(builds) == 1
    kw = builds[0]
    assert kw["vllm_config"].compilation_config.compile_sizes == [4, 8, 16]
    assert kw["mtp"] is proposer.draft_model
    assert kw["dynamic_arg_dims"] == {"positions": -1}
    assert kw["prefix"] == "mtp_step_loop"
    assert proposer.draft_vllm_config.compilation_config.compile_sizes == [
        4,
        8,
        16,
        32,
        64,
    ]
    assert proposer._mtp_loop_model is program
    assert proposer._mtp_loop_model_warm is False
    assert warnings == []


def test_step0_loop_program_falls_back_when_its_build_fails(monkeypatch):
    """A failed build leaves no loop-step program and says so."""
    proposer, builds, warnings, _ = _step0_loop_build_harness(
        monkeypatch, build_raises=True
    )

    assert len(builds) == 1
    assert proposer._mtp_loop_model is None
    assert len(warnings) == 1 and "step-0 gather" in warnings[0]


def test_step0_loop_program_is_not_built_without_the_gather(monkeypatch):
    proposer, builds, warnings, _ = _step0_loop_build_harness(
        monkeypatch, installed=False
    )

    assert builds == []
    assert proposer._mtp_loop_model is None
    assert warnings == []


class _TpuTypedTensor(torch.Tensor):
    """A CPU tensor whose ``device`` reads as a TPU device, so propose takes
    its TPU-only branches (the post-step-0 bridge) on CPU."""

    @property
    def device(self):
        return SimpleNamespace(type="tpu")


def _fused_loop_fallback(monkeypatch, *, loop_step_program):
    """propose() on one chunk whose fused loop program declines it, under the
    step-0 post-attention gather (max_p 32, the chunk's loop bucket p 16),
    with `loop_step_program` built at load for steps 1+. Returns the proposer,
    the drafts, and per draft step (rows, positions, carry rows, padded tokens,
    program run)."""
    import vllm_torchtpu.models.vllm.qwen3_next_patch as qwen3_next_patch

    monkeypatch.setattr(
        qwen3_next_patch, "is_step0_post_attn_gather_installed", lambda _m: True
    )
    p, max_p, hidden_size = 16, 32, 4
    proposer = make_proposer(draft_tp=2, target_tp=2, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.draft_model = SimpleNamespace()
    proposer._mtp_fused_loop = object()
    proposer._mtp_fused_loop_max_p = max_p
    proposer._mtp_loop_model = loop_step_program
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=3),
        max_num_reqs=max_p,
        num_reqs_paddings=[8, 16, 32],
        num_tokens_paddings=[p, max_p],
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=None,
        device=torch.device("cpu"),
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: False,
    )
    steps = []

    def prepare(self, chunk, *_args, **_kwargs):
        return (
            torch.zeros(p, dtype=torch.int32),
            torch.zeros(p, dtype=torch.int32),
            torch.zeros(p, dtype=torch.int64),
            torch.zeros(8, dtype=torch.int32),
        )

    def forward(self, *, input_ids, positions, step_idx, num_tokens_padded, **kw):
        rows = num_tokens_padded
        program = self._draft_model_for_step(step_idx)
        if step_idx == 0:
            rows = kw["step0_gather_indices"].shape[0]
        steps.append(
            (
                input_ids.shape[0],
                positions.shape[-1],
                kw["target_hidden_states"].shape[0],
                num_tokens_padded,
                program,
            )
        )
        hidden = torch.zeros((rows, hidden_size)).as_subclass(_TpuTypedTensor)
        return hidden, hidden

    def build_loop_step_program(self):
        raise AssertionError("propose() built a loop program")

    bridge = Eagle3Proposer._draft_post_step0_fused.__wrapped__.__wrapped__
    monkeypatch.setattr(Eagle3Proposer, "_prepare_draft_inputs", prepare)
    monkeypatch.setattr(Eagle3Proposer, "_forward_draft", forward)
    monkeypatch.setattr(Eagle3Proposer, "_draft_post_step0_fused", bridge)
    monkeypatch.setattr(Eagle3Proposer, "_run_mtp_fused_loop", lambda self, **_kw: None)
    monkeypatch.setattr(
        Eagle3Proposer, "_build_mtp_step0_gather_loop_model", build_loop_step_program
    )
    monkeypatch.setattr(
        Eagle3Proposer,
        "_draft_propose_token",
        lambda self, hidden: torch.zeros(hidden.shape[0], dtype=torch.int32),
    )
    proposer.draft_chunks = [
        _make_chunk(
            input_ids=torch.zeros(p, dtype=torch.int32),
            position_ids=torch.zeros(p, dtype=torch.int32),
            query_start_loc_np=np.arange(4, dtype=np.int32),
            start_index=0,
            num_reqs=3,
            device=torch.device("cpu"),
            hidden_states=torch.zeros((p, hidden_size)),
            attn_ctx=SimpleNamespace(
                use_max_model_len=True, seq_lens=torch.zeros(8, dtype=torch.int32)
            ),
        )
    ]

    drafts = proposer.propose(
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
        return_device=True,
        next_tokens_per_chunk=[torch.zeros((8, 4), dtype=torch.int32)],
    )
    return proposer, drafts, steps


def test_fused_loop_fallback_runs_the_steps_at_the_chunks_bucket(monkeypatch):
    """Under the step-0 post-attention gather the post-step-0 bridge keeps the
    gathered step-0 rows (max_p, the largest loop bucket) for the fused loop,
    which slices them. When the loop program declines the chunk, the separate
    steps must run at the chunk's own loop bucket p: step 0's token, the step
    inputs and the hidden carry all p rows. Step 0 runs the draft's own program,
    traced with the gather; steps 1+ run the loop-step program load_model built,
    traced without it; propose() builds nothing."""
    p = 16
    loop_step_program = object()
    proposer, drafts, steps = _fused_loop_fallback(
        monkeypatch, loop_step_program=loop_step_program
    )
    assert steps[0][4] is proposer.draft_model
    assert [s[:4] for s in steps[1:]] == [(p, p, p, p), (p, p, p, p)]
    assert all(s[4] is loop_step_program for s in steps[1:])
    assert tuple(drafts.shape) == (3, 3)


@pytest.mark.parametrize(
    "max_p, builds",
    [
        # The fused loop runs with the step-0 gather: a declined chunk's steps
        # 1+ need their own program, built at load.
        (32, "program"),
        # It cannot be built: the engine refuses to start.
        (32, "nothing"),
        # The fused loop runs without the gather: the draft runs every step.
        (0, None),
    ],
)
def test_the_declined_chunk_program_is_built_at_load(monkeypatch, max_p, builds):
    """_build_draft_loop_programs (load_model) builds the loop-step program a
    declined chunk's steps 1+ run whenever the fused loop runs with the step-0
    post-attention gather, so a draft that cannot have it fails at startup
    rather than on its first declined chunk while serving."""
    proposer = make_proposer(draft_tp=2, target_tp=2, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 3
    program = object()
    built = []

    def build_fused_loop(self):
        self._mtp_fused_loop = object()
        self._mtp_fused_loop_max_p = max_p

    def build_loop_step(self):
        built.append(True)
        self._mtp_loop_model = program if builds == "program" else None

    monkeypatch.setattr(Eagle3Proposer, "_build_mtp_fused_loop", build_fused_loop)
    monkeypatch.setattr(
        Eagle3Proposer, "_build_mtp_step0_gather_loop_model", build_loop_step
    )
    if builds == "nothing":
        with pytest.raises(NotImplementedError, match="no loop-step program"):
            proposer._build_draft_loop_programs()
        return
    proposer._build_draft_loop_programs()
    assert built == ([True] if builds else [])
    assert proposer._mtp_loop_model is (program if builds else None)


@pytest.mark.parametrize("draft_sp", [False, True])
@pytest.mark.parametrize("min_rows", [0, 4])
@pytest.mark.parametrize("gather", [False, True])
@pytest.mark.parametrize("max_loop_bucket", [4, 8])
def test_the_draft_trace_predicates_follow_the_row_form_and_the_gather(
    monkeypatch, draft_sp, min_rows, gather, max_loop_bucket
):
    """The real predicates the spec warm-up reads: the draft's form varies
    with its row count only for a sequence-parallel draft under a row
    threshold, and the draft needs one trace per side of its branch then, or
    when the step-0 post-attention gather is installed and the loop bucket
    goes above the gather's 4-row form."""
    import vllm_torchtpu.models.vllm.qwen3_next_patch as qwen3_next_patch
    import vllm_torchtpu.spec_decode.eagle3 as e3

    proposer = make_proposer(draft_tp=2, target_tp=2, method="mtp")
    proposer._draft_sequence_parallel = draft_sp
    proposer.draft_model = object()
    proposer.runner = SimpleNamespace(max_num_reqs=max_loop_bucket)
    monkeypatch.setattr(e3.sequence_parallel, "min_rows", lambda: min_rows)
    monkeypatch.setattr(
        qwen3_next_patch,
        "is_step0_post_attn_gather_installed",
        lambda m: gather and m is proposer.draft_model,
    )
    monkeypatch.setattr(proposer, "_padded_loop_bucket", lambda n: n)

    varies = draft_sp and min_rows > 0
    assert proposer.draft_form_varies_with_rows() is varies
    assert proposer.draft_needs_per_bucket_traces() is (
        varies or (gather and max_loop_bucket > 4)
    )


def _seed_precompile_pairs(monkeypatch, *, lockstep, dp_step_max_reqs):
    """Run _precompile_draft_seed with its compiled programs replaced by
    recorders, and return the (request bucket, loop bucket) pairs it warms the
    async draft-input prep at. Loop buckets: 1-2 requests -> 2, 3-4 -> 4,
    5-8 -> 8."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    proposer = make_proposer(draft_tp=1)
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[2, 4, 8, 16, 32],
        num_reqs_paddings=[2, 4, 8],
        max_num_reqs=8,
        num_reqs_max_model_len=8,
        most_model_len=None,
        uses_mrope=False,
        device=torch.device("cpu"),
        # No step has run at warm-up; _dp_coordinated_step has not set it.
        _dp_step_max_reqs=dp_step_max_reqs,
        _precompile_timed=lambda name: contextlib.nullcontext(),
    )
    monkeypatch.setattr(proposer, "_dp_lockstep_sharded", lambda: lockstep)
    monkeypatch.setattr(e3, "synchronize_tensors", lambda *a, **k: None)
    pairs = set()

    def async_prep(ids, next_tokens, draft_lengths, qsl, pad_req_idx, *rest):
        pairs.add((next_tokens.shape[0], pad_req_idx.shape[0]))
        return ()

    monkeypatch.setattr(proposer, "_draft_async_prepare_inputs", async_prep)
    for name in (
        "_draft_seed_input_ids",
        "_draft_loop_seq_lens",
        "_draft_add_delta",
        "_draft_stack_tokens",
    ):
        monkeypatch.setattr(proposer, name, lambda *a, **k: ())
    proposer._precompile_draft_seed()
    return pairs


class _OnTpu(torch.Tensor):
    """A CPU tensor that reports a TPU device, so the draft loop takes its
    compiled seq_lens program as it does on a TPU."""

    @property
    def device(self):  # pyrefly: ignore[bad-override]
        return SimpleNamespace(type="tpu")


@pytest.mark.parametrize("K", [2, 3, 4])
def test_dp_padding_chunk_loop_steps_compile_nothing_after_the_seed_warmup(
    monkeypatch, K
):
    """An EP-DP padding chunk has fixed positions, so its loop metadata is
    rebuilt at every step, and step s passes seq_lens_delta=s to the compiled
    seq_lens program. The delta is a static argument (dynamic=False), one
    graph per value, so the seed warm-up must compile every step's delta:
    otherwise the first lockstep step with a padding chunk compiles while
    serving. The program here is the real function compiled with a counting
    backend under the same options."""
    import torch._dynamo.testing

    import vllm_torchtpu.spec_decode.eagle3 as e3

    monkeypatch.setattr(e3, "synchronize_tensors", lambda *a, **k: None)
    counter = torch._dynamo.testing.CompileCounter()
    raw = Eagle3Proposer._draft_loop_seq_lens.__wrapped__.__wrapped__

    def seq_lens_fn(base, rejected, delta):
        return raw(None, base, rejected, delta)

    compiled = torch.compile(
        seq_lens_fn, backend=counter, fullgraph=True, dynamic=False
    )
    calls = []

    def loop_seq_lens(base, rejected, delta):
        calls.append((base.shape[0], delta))
        return compiled(base.as_subclass(torch.Tensor), rejected, delta)

    proposer = make_proposer(draft_tp=2, target_tp=2, method="qwen3_next_mtp")
    proposer.speculative_config.num_speculative_tokens = K
    names = {"draft.attn"}
    proposer._draft_attn_layer_names = names
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[2, 4, 8, 16, 32],
        num_reqs_paddings=[2, 4, 8],
        max_num_reqs=8,
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=None,
        most_model_len=None,
        uses_mrope=False,
        device=torch.device("cpu"),
        _dp_step_max_reqs=8,
        _dp_target_bucket=16,
        _hidden_states_dtype=torch.float32,
        _dp_lockstep_enabled=lambda: True,
        _precompile_timed=lambda name: contextlib.nullcontext(),
        # A hybrid model (Qwen3.5): rebuilt draft metadata is never cached.
        _has_mamba_state=True,
        _unified_kv_layout=False,
        _build_mamba_state_indices=lambda *a: None,
        _attn_metadata_builder_ctx=None,
        empty_slot_mappings=None,
        _build_attention_metadata=lambda **kw: (
            {n: SimpleNamespace() for n in names},
            None,
        ),
    )
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8),
        model=SimpleNamespace(use_aux_hidden_state=False),
    )
    monkeypatch.setattr(proposer, "_dp_lockstep_sharded", lambda: True)
    monkeypatch.setattr(proposer, "_draft_loop_seq_lens", loop_seq_lens)
    for name in (
        "_draft_async_prepare_inputs",
        "_draft_seed_input_ids",
        "_draft_add_delta",
        "_draft_stack_tokens",
    ):
        monkeypatch.setattr(proposer, name, lambda *a, **k: ())

    proposer._precompile_draft_seed()
    warmed = counter.frame_count
    assert warmed >= 1

    def run_draft_model(*, input_ids, **_):
        hidden = torch.zeros((input_ids.shape[0], 8))
        return hidden, hidden

    monkeypatch.setattr(proposer, "_run_draft_model", run_draft_model)
    monkeypatch.setattr(
        proposer,
        "_draft_propose_token",
        lambda h: torch.zeros(h.shape[0], dtype=torch.int32),
    )
    build_dummy = proposer._build_dp_dummy_draft

    def build_dummy_on_tpu():
        dummy = build_dummy()
        ctx = dummy.chunk.attn_ctx
        ctx.seq_lens = ctx.seq_lens.as_subclass(_OnTpu)
        return dummy

    monkeypatch.setattr(proposer, "_build_dp_dummy_draft", build_dummy_on_tpu)
    calls.clear()
    proposer.run_dp_dummy_draft(2)

    # Every loop step of both padding chunks rebuilt its seq_lens with its
    # own delta, and none of them compiled.
    assert calls == [(8, step) for step in range(1, K) for _ in range(2)]
    assert counter.frame_count == warmed


@pytest.mark.parametrize("dp_step_max_reqs", [0, 1])
def test_seed_precompile_under_lockstep_warms_every_reachable_loop_bucket(
    monkeypatch, dp_step_max_reqs
):
    """Under EP-DP lockstep a chunk's loop bucket follows the step's DP-wide
    largest chunk, so a chunk of r requests can take the bucket of any count
    from r to max_num_reqs. The warm-up runs before any step has set that
    bound, so it must list those buckets rather than ask _loop_bucket, whose
    per-step assert would refuse 2 requests against a bound of 1."""
    pairs = _seed_precompile_pairs(
        monkeypatch, lockstep=True, dp_step_max_reqs=dp_step_max_reqs
    )
    assert pairs == {(2, 2), (2, 4), (2, 8), (4, 4), (4, 8), (8, 8)}


def test_seed_precompile_off_lockstep_warms_each_count_at_its_loop_bucket(
    monkeypatch,
):
    pairs = _seed_precompile_pairs(monkeypatch, lockstep=False, dp_step_max_reqs=0)
    assert pairs == {(2, 2), (4, 4), (8, 8)}


def test_max_loop_bucket_is_static_under_lockstep():
    """The largest loop bucket does not depend on one step's DP bound, while
    _loop_bucket keeps main's per-step assert."""
    proposer = make_proposer(draft_tp=1)
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[2, 4, 8, 16, 32],
        num_reqs_paddings=[2, 4, 8],
        max_num_reqs=8,
        _dp_step_max_reqs=1,
    )
    proposer._dp_lockstep_sharded = lambda: True
    assert proposer._max_loop_bucket() == 8
    with pytest.raises(AssertionError, match="DP-coordinated per-chunk bound is 1"):
        proposer._loop_bucket(2)


def _loop_inputs_proposer():
    proposer = make_proposer(method="mtp")
    proposer.runner = SimpleNamespace(
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=4,
        device=torch.device("cpu"),
        num_tokens_paddings=[16, 32, 64, 128],
        num_reqs_paddings=[16],
        max_num_reqs=20,
    )
    return proposer


@pytest.mark.parametrize("use_max_model_len", [False, True])
@pytest.mark.parametrize("rejected", ["tensor", "array", "zeros", "none"])
def test_chunk_loop_inputs(use_max_model_len, rejected):
    """One query per request, padded to the chunk's kernel_num_reqs: the
    query_start_loc stops at num_reqs, and the rejected counts (device
    tensor or host array) are padded to kernel_num_reqs with zeros; an
    all-zero or missing count is None."""
    proposer = _loop_inputs_proposer()
    knr = 8 if use_max_model_len else 4
    chunk = SimpleNamespace(
        num_reqs=3, attn_ctx=SimpleNamespace(use_max_model_len=use_max_model_len)
    )
    num_rejected = {
        # Async: at the sampler's request-padding width, above knr.
        "tensor": torch.tensor([1, 0, 2] + [0] * 7, dtype=torch.int32),
        "array": np.array([1, 0, 2], dtype=np.int64),
        "zeros": np.zeros(3, dtype=np.int64),
        "none": None,
    }[rejected]
    inputs = proposer._chunk_loop_inputs(chunk, num_rejected)
    assert inputs.query_start_loc.tolist() == [min(i, 3) for i in range(knr + 1)]
    assert inputs.request_distribution.tolist() == [3, 3, 3]
    if rejected in ("zeros", "none"):
        assert inputs.rejected_dev is None
    else:
        assert inputs.rejected_dev.dtype == torch.int32
        assert inputs.rejected_dev.tolist() == [1, 0, 2] + [0] * (knr - 3)


def test_max_loop_bucket_is_the_padded_max_num_reqs():
    """The loop bucket p for max_num_reqs requests: the token padding that
    holds them, not max_num_reqs itself."""
    assert _loop_inputs_proposer()._max_loop_bucket() == 32


@pytest.mark.parametrize("path", ["fused_loop", "loop_step_program"])
def test_draft_loop_padding_state_holds_the_whole_step_mask(monkeypatch, path):
    """The draft loop's padding state is written like the runner's: the
    whole step's mask, with the runner state's sequence-parallel rank and size,
    so the MoE layer of a sliced step reads its rank's rows of it."""
    import vllm_torchtpu.spec_decode.eagle3 as e3
    from vllm_torchtpu.layers.adapter import token_padding

    proposer, _ = _forward_draft_harness(monkeypatch)
    proposer._draft_sequence_parallel = True
    proposer.runner.max_num_reqs = 8
    proposer.runner.device = torch.device("cpu")
    proposer.runner._token_padding_state = token_padding.TokenPaddingState.create(
        max_local_tokens=16,
        device=torch.device("cpu"),
        sequence_parallel_rank=1,
        sequence_parallel_size=2,
    )
    proposer._loop_bucket = lambda _num_reqs: 8
    # Every loop bucket reaches the row threshold, so the loop programs'
    # one form is sliced (Eagle3Proposer._loop_rows_sliced).
    proposer._padded_loop_bucket = lambda _num_reqs: 8
    monkeypatch.setattr(e3.sequence_parallel, "min_rows", lambda: 8)
    chunk = SimpleNamespace(num_reqs=3)
    if path == "fused_loop":
        md = SimpleNamespace(seq_lens=torch.zeros(4, dtype=torch.int32))
        proposer._build_draft_attn_metadata = lambda **_kwargs: {"a": md}
        proposer._mtp_fused_loop = lambda *_args: torch.zeros((8, 3), dtype=torch.int32)
        proposer._mtp_fused_loop_warm = True
        proposer._run_mtp_fused_loop(
            chunk=chunk,
            positions=torch.zeros(8, dtype=torch.int32),
            hidden_states=torch.zeros((8, 4)),
            num_rejected_np=None,
            num_rejected_dev=None,
            loop_query_start_loc=torch.zeros(9, dtype=torch.int32),
            loop_request_distribution=torch.zeros(3, dtype=torch.int32),
        )
    else:
        log = []
        proposer.draft_model = _RecordingProgram("draft", log)
        proposer._mtp_loop_model = _RecordingProgram("loop", log)
        proposer._forward_draft(
            chunk=chunk,
            input_ids=torch.zeros(8, dtype=torch.int32),
            positions=torch.zeros(8, dtype=torch.int32),
            target_hidden_states=torch.zeros((8, 2)),
            step_idx=1,
            seq_lens_delta=1,
            num_rejected_np=None,
        )
        assert log and set(log) == {("loop", 1)}
    state = proposer._loop_token_padding_state
    assert state.sequence_parallel_size == 2
    assert state.sequence_parallel_rank.tolist() == [1]
    # Three real rows of eight: the whole step's mask, not rank 1's count.
    assert state.local_padding_mask[:8].tolist() == [False] * 3 + [True] * 5
    # Rank 1's rows of the sliced step: 4 to 8.
    assert token_padding._local_padding_mask(state, 4, True).tolist() == [True] * 4
