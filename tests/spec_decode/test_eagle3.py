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
import sys
import types
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from model_features_test_utils import turn_on
from torch._dynamo.testing import CompileCounterWithBackend
from torch.utils._python_dispatch import TorchDispatchMode
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.deepseek_mtp import DeepSeekMultiTokenPredictor
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from vllm_torchtpu.compilation.owned_args import static_shape_args_owned
from vllm_torchtpu.layers.adapter.sample import (
    distributed_sampling as distributed_sampling_ops,
)
from vllm_torchtpu.runner.pcp.sharding_plan import PcpDraftLayout
from vllm_torchtpu.spec_decode import mtp_fused_loop
from vllm_torchtpu.spec_decode import utils as spec_decode_utils
from vllm_torchtpu.spec_decode.eagle3 import (
    DraftChunkInputs,
    _force_draft_tp1,
    _maybe_pad_dim0,
)

from .proposer_test_utils import make_proposer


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
        # load_model looks for a vocab-parallel LM head among these.
        modules=lambda: iter(()),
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


class _ShardHead(torch.nn.Module):
    """TP rank `rank` of a vocab-parallel LM head over `weight`'s rows, whose
    last shard ends in padding rows of 1e4, with the shard bounds the TPU
    VocabParallelEmbedding patch registers as buffers."""

    def __init__(self, weight: torch.Tensor, rank: int, tp_size: int) -> None:
        super().__init__()
        vocab, hidden = weight.shape
        per_rank = -(-vocab // tp_size)
        pad = torch.full((per_rank * tp_size - vocab, hidden), 1e4)
        start = rank * per_rank
        self.weight = torch.cat([weight, pad])[start : start + per_rank]
        self.tp_size = tp_size
        self.num_embeddings = self.org_vocab_size = vocab
        self.shard_indices = SimpleNamespace(num_added_elements=0)
        self.register_buffer(
            "org_vocab_start_index", torch.tensor(start), persistent=False
        )
        self.register_buffer(
            "num_org_vocab_padding",
            torch.tensor(max(0, start + per_rank - vocab)),
            persistent=False,
        )
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x, bias=None: x @ layer.weight.T
        )


class _PassthroughDraft(torch.nn.Module):
    """A draft whose compute_logits is its logits processor over its head,
    sharing the target's head and keeping its own embedding."""

    has_own_embed_tokens = True
    has_own_lm_head = False

    def __init__(self, head: torch.nn.Module, vocab: int) -> None:
        super().__init__()
        self.lm_head = head
        with mock.patch.object(
            lp_module,
            "get_current_vllm_config",
            return_value=SimpleNamespace(model_config=None),
        ):
            self.logits_processor = LogitsProcessor(vocab)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states)


def _forbid_logits_gathers(monkeypatch):
    def gather(*_args, **_kwargs):
        raise AssertionError("the draft gathered its logits")

    for name in ("tensor_model_parallel_all_gather", "tensor_model_parallel_gather"):
        monkeypatch.setattr(lp_module, name, gather)


@pytest.mark.parametrize("case", ["pairs", "replicated", "draft_vocab_map"])
def test_load_model_resolves_the_draft_greedy_head(case):
    """load_model hands _draft_propose_token the draft's head owner when the
    per-shard pairs can replace the logits gather: a passthrough head sharded
    over the TP group. A replicated draft, whose head lives on every rank
    whole, and a draft mapping its ids to the target's keep the logits."""
    draft_tp = 1 if case == "replicated" else 2
    proposer = make_proposer(draft_tp=draft_tp, target_tp=2, method="mtp")
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=None),
        lm_head=_ShardHead(torch.zeros(37, 8), 0, 2),
    )
    draft = _PassthroughDraft(_ShardHead(torch.zeros(37, 8), 0, draft_tp), 37)
    if case == "draft_vocab_map":
        draft.register_buffer("draft_id_to_target_id", torch.zeros(37))

    def load_draft_model(_target):
        proposer.draft_model = draft

    proposer._load_draft_model = load_draft_model
    with mock.patch(
        "vllm_torchtpu.spec_decode.eagle3.get_layers_from_vllm_config", return_value={}
    ):
        proposer.load_model(target)

    if case == "pairs":
        assert draft.lm_head is target.lm_head
        assert proposer._draft_greedy_owner is draft
    else:
        assert proposer._draft_greedy_owner is None


def test_draft_propose_token_gathers_shard_pairs_not_logits(monkeypatch):
    """With a greedy head, the draft LM head all-gathers one int32 (max, id)
    pair per row and rank over TP, never the logits, and returns the int32
    argmax over the vocabulary, skipping the padding that ends the last
    shard. Eager and compiled alike."""
    torch.manual_seed(0)
    vocab, tp_size, rank, rows = 37, 2, 1, 5
    weight = torch.randn(vocab, 8)
    proposer = make_proposer(draft_tp=tp_size, target_tp=tp_size, method="mtp")
    proposer.draft_model = _PassthroughDraft(_ShardHead(weight, rank, tp_size), vocab)
    proposer._draft_greedy_owner = proposer.draft_model
    gathers = []

    def gather(t, dim=-1):
        gathers.append((tuple(t.shape), t.dtype))
        # Every rank holds this rank's pair, so the first one, this rank's, wins.
        return torch.cat([t] * tp_size, dim=dim)

    monkeypatch.setattr(
        distributed_sampling_ops, "tensor_model_parallel_all_gather", gather
    )
    _forbid_logits_gathers(monkeypatch)
    # Positive rows give the 1e4 padding row of this shard the largest logit.
    hidden = torch.rand(rows, 8)
    start = rank * 19
    expected = ((hidden @ weight[start:].T).argmax(dim=-1) + start).to(torch.int32)

    raw = type(proposer)._draft_propose_token.__wrapped__.__wrapped__
    compiled = torch.compile(raw, backend="eager", fullgraph=True, dynamic=False)
    for propose_token in (raw, compiled):
        gathers.clear()
        tokens = propose_token(proposer, hidden)
        assert tokens.dtype == torch.int32
        assert torch.equal(tokens, expected)
        assert gathers == [((rows, 2), torch.int32)]


class _MtpPassthroughDraft(_PassthroughDraft):
    """An MTP draft over a passthrough head whose step `i` adds `i` to its
    hidden input, so each step picks other tokens."""

    _dynamic_arg_dims = {"input_ids": 0}

    def forward(
        self,
        input_ids,
        positions,
        hidden_states,
        intermediate_tensors=None,
        inputs_embeds=None,
        spec_step_idx=0,
    ):
        return hidden_states + spec_step_idx


def test_fused_mtp_loop_gathers_shard_pairs_not_logits(monkeypatch):
    """With a greedy head, the fused MTP loop load_model builds takes each of
    steps 1..K-1 from the per-shard pairs, as _draft_propose_token does: one
    [p, 2] int32 gather over TP per step, never the logits, and the argmax
    over the vocabulary. Eager, and compiled with a dynamic batch dim as
    support_torch_compile compiles it, where one trace serves two batch sizes."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    torch.manual_seed(0)
    vocab, tp_size, rank, rows, K = 37, 2, 1, 5, 3
    weight = torch.randn(vocab, 8)
    draft = _MtpPassthroughDraft(_ShardHead(weight, rank, tp_size), vocab)
    proposer = make_proposer(draft_tp=tp_size, target_tp=tp_size, method="mtp")
    proposer.draft_model = draft
    proposer._draft_greedy_owner = draft
    proposer.speculative_config.num_speculative_tokens = K
    proposer.draft_vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            compile_sizes=[2, 4, 8, 16, 64],
            compile_ranges_endpoints=[64],
            inductor_compile_config={"pre_grad_custom_pass": object(), "keep": 1},
        )
    )
    proposer.runner = SimpleNamespace(
        mesh=None,
        num_tokens_paddings=[2, 4, 8, 16, 64],
        max_num_reqs=7,
    )
    monkeypatch.setattr(e3.envs, "VLLM_TPU_FUSED_DRAFT_LOOP", True)
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(
        e3, "set_current_vllm_config", lambda _cfg: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_kw: contextlib.nullcontext()
    )
    # The loop module without support_torch_compile; compiled below.
    monkeypatch.setattr(
        mtp_fused_loop,
        "build_mtp_fused_loop",
        lambda *, dynamic_arg_dims, **kwargs: mtp_fused_loop._MtpFusedLoop(**kwargs),
    )
    gathers = []

    def gather(t, dim=-1):
        gathers.append((tuple(t.shape), t.dtype))
        # Every rank holds this rank's pair, so the first one, this rank's, wins.
        return torch.cat([t] * tp_size, dim=dim)

    monkeypatch.setattr(
        distributed_sampling_ops, "tensor_model_parallel_all_gather", gather
    )
    _forbid_logits_gathers(monkeypatch)

    proposer._build_mtp_fused_loop()
    assert proposer._mtp_fused_loop is not None
    assert proposer._mtp_fused_loop_config.compilation_config.compile_sizes == [
        2,
        4,
        8,
    ]
    assert (
        proposer._mtp_fused_loop_config.compilation_config.compile_ranges_endpoints
        == []
    )
    assert "pre_grad_custom_pass" not in (
        proposer._mtp_fused_loop_config.compilation_config.inductor_compile_config
    )
    start = rank * 19

    def check(loop, num_rows):
        gathers.clear()
        hidden = torch.rand(num_rows, 8)
        seq_lens = torch.zeros(num_rows, dtype=torch.int32)
        base_seq_lens = torch.full((num_rows,), 10, dtype=torch.int32)
        num_rejected = torch.full((num_rows,), 2, dtype=torch.int32)
        tokens = loop(
            hidden,
            torch.zeros(num_rows, dtype=torch.int64),
            hidden,
            seq_lens,
            base_seq_lens,
            num_rejected,
        )
        expected = [((hidden @ weight[start:].T).argmax(dim=-1) + start).int()]
        step_h = hidden
        for step in range(1, K):
            step_h = step_h + step
            expected.append(((step_h @ weight[start:].T).argmax(dim=-1) + start).int())
        assert tokens.shape == (num_rows, K)
        assert tokens.dtype == torch.int32
        for col, want in enumerate(expected):
            assert torch.equal(tokens[:, col], want)
        assert torch.equal(seq_lens, base_seq_lens + 1 - num_rejected + (K - 2))
        assert gathers == [((num_rows, 2), torch.int32)] * K

    check(proposer._mtp_fused_loop, rows)
    torch._dynamo.reset()
    counter = CompileCounterWithBackend("eager")
    compiled = torch.compile(
        proposer._mtp_fused_loop, backend=counter, fullgraph=True, dynamic=True
    )
    for num_rows in (rows, rows + 2):
        check(compiled, num_rows)
    assert counter.frame_count == 1


def test_fused_mtp_loop_registers_the_greedy_owner_once(monkeypatch):
    """The greedy owner is the MTP draft or one of its modules: the loop
    registers it only as `mtp`, so its parameters and state appear once,
    while every step still takes its token from the owner."""
    draft = _MtpPassthroughDraft(_ShardHead(torch.randn(37, 8), 0, 2), 37)
    # A parameter, so the loop's parameters and state show the head.
    draft.lm_head.weight = torch.nn.Parameter(draft.lm_head.weight, requires_grad=False)
    loop = mtp_fused_loop._MtpFusedLoop(
        vllm_config=None, mtp=draft, num_steps=2, greedy_owner=draft
    )
    params = [name for name, _ in loop.named_parameters(remove_duplicate=False)]
    assert params == [
        f"mtp.{name}" for name, _ in draft.named_parameters(remove_duplicate=False)
    ]
    assert "mtp.lm_head.weight" in params
    assert list(loop.state_dict()) == [f"mtp.{name}" for name in draft.state_dict()]
    modules = loop.named_modules(remove_duplicate=False)
    assert {name.split(".")[0] for name, _ in modules} == {"", "mtp"}

    owners = []

    def greedy(owner, hidden):
        owners.append(owner)
        return torch.zeros(hidden.shape[0], 1, dtype=torch.int64)

    monkeypatch.setattr(mtp_fused_loop, "greedy_tokens", greedy)
    rows = 3
    hidden = torch.rand(rows, 8)
    tokens = loop(
        hidden,
        torch.zeros(rows, dtype=torch.int64),
        hidden,
        torch.zeros(rows, dtype=torch.int32),
        torch.full((rows,), 5, dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int32),
    )
    assert tokens.shape == (rows, 3)
    assert len(owners) == 3
    assert all(owner is draft for owner in owners)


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
    pcp_draft_layout=None,
    aux_hidden_states=None,
):
    """Build a DraftChunkInputs for tests. aux/attn_ctx are only needed by
    paths that consume them; _prepare_draft_inputs does not touch attn_ctx, so
    it defaults to an inert placeholder. Pass a real attn_ctx for the propose
    loop, which reads attn_ctx.use_max_model_len. aux_hidden_states defaults
    to eagle3's three; an MTP chunk passes what its target returns."""
    padded_tokens = padded_tokens or input_ids.shape[0]
    if aux_hidden_states is None:
        # Eagle3 always exposes exactly 3 aux hidden states (the draft combine
        # consumes 3 * hidden); the compiled _draft_combine_hidden_states wrapper
        # takes them positionally, so provide 3.
        aux_hidden_states = [
            torch.zeros((padded_tokens, hidden), device=device) for _ in range(3)
        ]
    chunk = DraftChunkInputs(
        input_ids=input_ids,
        position_ids=position_ids,
        query_start_loc_np=query_start_loc_np,
        attn_ctx=attn_ctx,
        start_index=start_index,
        num_reqs=num_reqs,
        aux_hidden_states=aux_hidden_states,
        hidden_states=hidden_states,
        draft_lengths=draft_lengths,
    )
    if pcp_draft_layout is not None:
        chunk.pcp_draft_layout = pcp_draft_layout
    return chunk


def _rank0_pcp_draft_layout() -> PcpDraftLayout:
    return PcpDraftLayout(
        local_to_request_major=np.array([0, 2, 4], dtype=np.int64),
        padded_request_to_packed=np.array([0, 3, 1, 4, 2, -1], dtype=np.int64),
        local_start=0,
        local_end=3,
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
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32, 64, 128],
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
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(req_ids=["r0", "r1", "r2", "r3"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32, 64, 128],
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
    proposer.runner = SimpleNamespace(
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32],
        _dp_lockstep_enabled=lambda: False,
    )
    layout = _rank0_pcp_draft_layout()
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
        pcp_draft_layout=layout,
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
    proposer.runner = SimpleNamespace(
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32],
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
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={
            "r1": SimpleNamespace(num_computed_tokens=0, get_token_id=lambda i: 300 + i)
        },
        num_tokens_paddings=[16, 32],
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
    proposer.runner = SimpleNamespace(
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(req_ids=req_ids),
        device=device,
        requests={
            rid: SimpleNamespace(num_computed_tokens=0, get_token_id=lambda i: 300 + i)
            for rid in req_ids
        },
        num_tokens_paddings=[16, 32],
        _dp_lockstep_enabled=lambda: False,
    )
    proposer._draft_seed_input_ids = lambda input_ids, *_: input_ids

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
        pcp_draft_layout=_CarryAggregationAfterGatherPlan(events),
        aux_hidden_states=[],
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

    real_gather = type(proposer)._draft_gather_rows.__wrapped__.__wrapped__.__get__(
        proposer
    )

    def record_gather(hidden, positions, last_hidden, gather_indices):
        events.append("gather")
        # _draft_gather_rows clamps PCP -1 sentinels internally.
        assert gather_indices.cpu().tolist() == [-1, 2]
        return real_gather(hidden, positions, last_hidden, gather_indices)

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


def test_propose_multi_chunk_pcp_mtp_localizes_and_aggregates_per_chunk(monkeypatch):
    device = torch.device("cpu")
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 1
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=3, req_ids=["r0", "r1", "r2"]),
        device=device,
        requests={},
        num_tokens_paddings=[16],
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: False,
    )
    # Chunk 0 (2 reqs, 5 tokens): rank 0 owns req 1's last token (row 2), not req 0's.
    layout0 = _rank0_pcp_draft_layout()
    chunk0 = _make_chunk(
        input_ids=torch.tensor([10, 11, 20, 21, 22, 0], dtype=torch.int32),
        position_ids=torch.tensor([0, 2, 4], dtype=torch.int32),
        query_start_loc_np=np.array([0, 2, 5], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        hidden=1,
        device=device,
        padded_tokens=3,
        hidden_states=torch.zeros((3, 1), device=device),
        attn_ctx=SimpleNamespace(
            use_max_model_len=True,
            query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
        ),
        pcp_draft_layout=layout0,
        aux_hidden_states=[],
    )
    # Chunk 1 (1 req, 2 tokens): rank 0 owns req 2's last token at local row 1.
    layout1 = PcpDraftLayout(
        local_to_request_major=np.array([0, 1, -1], dtype=np.int64),
        padded_request_to_packed=np.array([0, 1, -1, -1, -1, -1], dtype=np.int64),
        local_start=0,
        local_end=3,
    )
    chunk1 = _make_chunk(
        input_ids=torch.tensor([30, 31, 0, 0, 0, 0], dtype=torch.int32),
        position_ids=torch.tensor([0, 1, 0], dtype=torch.int32),
        query_start_loc_np=np.array([0, 2], dtype=np.int32),
        start_index=2,
        num_reqs=1,
        hidden=1,
        device=device,
        padded_tokens=3,
        hidden_states=torch.zeros((3, 1), device=device),
        attn_ctx=SimpleNamespace(
            use_max_model_len=True,
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        ),
        pcp_draft_layout=layout1,
        aux_hidden_states=[],
    )
    proposer.draft_chunks = [chunk0, chunk1]
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(use_aux_hidden_state=False)
    )

    seen_draft_inputs: list[list[int]] = []

    def fake_forward_draft(*, input_ids, **_kw):
        seen_draft_inputs.append(input_ids.tolist())
        return input_ids.to(torch.float32).unsqueeze(-1), torch.zeros((3, 1))

    proposer._draft_seed_input_ids = type(
        proposer
    )._draft_seed_input_ids.__wrapped__.__wrapped__.__get__(proposer)
    proposer._forward_draft = fake_forward_draft
    proposer._draft_gather_rows = type(
        proposer
    )._draft_gather_rows.__wrapped__.__wrapped__.__get__(proposer)
    proposer._draft_propose_token = lambda last_h: last_h[:, 0].to(torch.int32)

    reduced_masks: list[list[float]] = []

    def fake_reduce(masked: torch.Tensor) -> torch.Tensor:
        reduced_masks.append(masked[:, 0].tolist())
        remote = torch.zeros_like(masked)
        if len(reduced_masks) == 1:
            remote[0, 0] = 101.0
        return masked + remote

    monkeypatch.setattr(
        "vllm_torchtpu.runner.pcp.sharding_plan.all_reduce_sum", fake_reduce
    )
    draft_tokens = proposer.propose(
        sampled_token_ids=[[101], [202], [303]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(
            num_scheduled_tokens={}, scheduled_spec_decode_tokens={}
        ),
    )

    assert seen_draft_inputs == [[11, 21, 202], [31, 303, 0]]
    assert reduced_masks == [
        [0.0, 202.0] + [0.0] * 14,
        [303.0] + [0.0] * 15,
    ]
    assert np.asarray(draft_tokens).tolist() == [[101], [202], [303]]


def test_precompile_draft_seed_uses_global_buckets_under_pcp_manager(monkeypatch):
    monkeypatch.setattr(
        "vllm_torchtpu.spec_decode.eagle3.synchronize_tensors", lambda *_args: None
    )

    def run_precompile(pcp_size: int | None) -> list[tuple[int, int]]:
        proposer = make_proposer(draft_tp=1, method="mtp")
        proposer.runner = SimpleNamespace(
            device=torch.device("cpu"),
            num_tokens_paddings=[16, 32],
            num_reqs_paddings=[8, 16, 32],
            max_num_reqs=32,
            pcp_manager=(
                SimpleNamespace(sharding_plan=SimpleNamespace(pcp_size=pcp_size))
                if pcp_size is not None
                else None
            ),
            _precompile_timed=lambda _name: contextlib.nullcontext(),
        )
        seen: list[tuple[int, int]] = []

        def record_seed(ids, lti, nti):
            assert lti.shape == nti.shape
            seen.append((int(ids.shape[0]), int(lti.shape[0])))
            return ids

        proposer._draft_seed_input_ids = record_seed
        proposer._precompile_draft_seed()
        return seen

    assert run_precompile(pcp_size=None) == [
        (16, 8),
        (16, 16),
        (32, 8),
        (32, 16),
        (32, 32),
    ]
    assert run_precompile(pcp_size=2) == [
        (32, 8),
        (32, 16),
        (32, 32),
        (64, 8),
        (64, 16),
        (64, 32),
    ]


@pytest.mark.parametrize(
    ("method", "uses_target_aux", "num_aux"),
    [
        ("mtp", True, 0),
        ("mtp", True, 1),
        ("mtp", True, 2),
        ("mtp", False, 0),
        ("mtp", False, 1),
        ("draft_model", True, 1),
    ],
)
def test_propose_starts_an_mtp_draft_from_the_aux_state_its_target_returns(
    method, uses_target_aux, num_aux
):
    """An MTP draft declaring uses_target_aux_hidden_states requires exactly one
    aux hidden state; other drafts keep the final hidden state."""
    device = torch.device("cpu")
    proposer = make_proposer(draft_tp=1, method=method)
    proposer.speculative_config.num_speculative_tokens = 1
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=2, req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32],
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: False,
    )
    final_hidden = torch.full((3, 2), 222.0, device=device)
    # Wider than the final hidden state, as residual streams are.
    aux = [torch.full((3, 8), 111.0 + i, device=device) for i in range(num_aux)]
    chunk = _make_chunk(
        input_ids=torch.zeros(3, dtype=torch.int32, device=device),
        position_ids=torch.zeros(3, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 1, 2], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        hidden=2,
        device=device,
        hidden_states=final_hidden,
        attn_ctx=SimpleNamespace(use_max_model_len=True),
        aux_hidden_states=aux,
    )
    proposer.draft_chunks = [chunk]
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(use_aux_hidden_state=False),
        uses_target_aux_hidden_states=uses_target_aux,
    )
    proposer._prepare_draft_inputs = lambda *_args, **_kwargs: (
        torch.zeros(3, dtype=torch.int32, device=device),
        chunk.position_ids,
        torch.tensor([0, 2], dtype=torch.int64, device=device),
        np.zeros(2, dtype=np.int32),
    )
    draft_inputs = []

    def forward_draft(*, target_hidden_states, **_kwargs):
        draft_inputs.append(target_hidden_states)
        return torch.zeros((3, 2), device=device), torch.zeros((3, 8), device=device)

    proposer._forward_draft = forward_draft
    proposer._draft_gather_rows = lambda hidden, positions, last, indices: (
        hidden[:2],
        positions[:2],
        last[indices],
    )
    proposer._draft_propose_token = lambda last: last[:, 0].to(torch.int32)

    def propose():
        proposer.propose(
            sampled_token_ids=[[101], [202]],
            discard_sampled_tokens_req_indices=[],
            num_rejected_tokens_np=None,
            scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
        )

    if method == "mtp" and uses_target_aux and num_aux != 1:
        with pytest.raises(
            ValueError,
            match="uses_target_aux_hidden_states expects exactly 1 aux hidden state",
        ):
            propose()
        return
    propose()
    assert len(draft_inputs) == 1
    starts_from_aux = method == "mtp" and uses_target_aux
    assert draft_inputs[0] is (aux[0] if starts_from_aux else final_hidden)


@pytest.mark.tpu_test
def test_prepare_draft_inputs_async_device(device):
    """Async device path derives the seed token, the seed *position*
    (last_token_indices) and the rejected count from the on-device rejection
    output — matching the host path fed the equivalent num_rejected."""
    proposer = make_proposer(draft_tp=1)
    proposer.runner = SimpleNamespace(
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32, 64, 128],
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
    proposer.runner = SimpleNamespace(
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={
            "r1": SimpleNamespace(num_computed_tokens=0, get_token_id=lambda _i: 777)
        },
        num_tokens_paddings=[16, 32, 64, 128],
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
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(num_reqs=num_reqs),
        max_num_reqs=16,
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=16,
        num_tokens_paddings=[16, 32, 64, 128],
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
    monkeypatch, method, K, num_chunks, num_real, greedy_owner=None
):
    """The draft programs one EP-DP lockstep rank emits in a step whose
    coordinated chunk bound is `num_chunks`: propose() with `num_real` real
    chunks, or the idle-rank replay when it has none. With `greedy_owner`, the
    LM head runs the real `_draft_propose_token` with that owner, and the
    trace records its TP gathers."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    monkeypatch.setattr(e3, "synchronize_tensors", lambda *a, **k: None)
    bucket, reqs = 64, 16
    proposer = make_proposer(draft_tp=1, method=method)
    proposer.speculative_config.num_speculative_tokens = K
    proposer._draft_has_moe_cache = True
    proposer.runner = SimpleNamespace(
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(num_reqs=num_real * reqs),
        _dp_target_bucket=bucket,
        _dp_step_max_reqs=reqs,
        _dp_step_num_chunks=num_chunks,
        num_reqs_max_model_len=reqs,
        num_reqs_most_model_len=None,
        max_num_reqs=reqs,
        num_tokens_paddings=[16, 32, 64],
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.float32,
        uses_mrope=False,
        pcp_manager=None,
        kv_cache_config=None,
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

    def forward(*, step_idx, num_tokens_padded, **_):
        trace.append(("forward", step_idx, num_tokens_padded))
        hidden = torch.zeros((num_tokens_padded, 8))
        return hidden, hidden

    raw_propose_token = type(proposer)._draft_propose_token.__wrapped__.__wrapped__

    def propose_token(hidden):
        trace.append(("lm_head", tuple(hidden.shape)))
        if greedy_owner is not None:
            return raw_propose_token(proposer, hidden)
        return torch.zeros(hidden.shape[0], dtype=torch.int32)

    if greedy_owner is not None:
        proposer._draft_greedy_owner = greedy_owner
        tp_size = greedy_owner.lm_head.tp_size

        def gather(t, dim=-1):
            trace.append(("gather", tuple(t.shape), t.dtype))
            return torch.cat([t] * tp_size, dim=dim)

        monkeypatch.setattr(
            distributed_sampling_ops, "tensor_model_parallel_all_gather", gather
        )

    proposer._draft_combine_hidden_states = combine
    proposer._forward_draft = forward
    proposer._draft_propose_token = propose_token
    proposer._draft_gather_rows = lambda h, pos, lh, _idx: (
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
            aux_hidden_states=[] if method == "mtp" else None,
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


@pytest.mark.parametrize("method", ["eagle3", "mtp"])
@pytest.mark.parametrize("K", [1, 3])
@pytest.mark.parametrize("num_chunks", [1, 2])
def test_dp_lockstep_draft_pair_gathers_match_on_padding_and_idle_ranks(
    monkeypatch, method, K, num_chunks
):
    """With the draft tokens taken from per-shard pairs, every LM-head call of
    a step, on real chunks, padding chunks and an idle rank's replay alike,
    gathers [p, 2] int32 pairs over TP and never the logits, so each rank's
    gathers pair with every other rank's."""
    _forbid_logits_gathers(monkeypatch)
    owner = _PassthroughDraft(_ShardHead(torch.randn(37, 8), 0, 2), 37)
    full = _lockstep_draft_trace(
        monkeypatch, method, K, num_chunks, num_chunks, greedy_owner=owner
    )
    lm_heads = [e for e in full if e[0] == "lm_head"]
    gathers = [e for e in full if e[0] == "gather"]
    assert len(lm_heads) == K * num_chunks
    assert gathers == [("gather", (16, 2), torch.int32)] * len(lm_heads)
    for num_real in range(num_chunks):
        padded = _lockstep_draft_trace(
            monkeypatch, method, K, num_chunks, num_real, greedy_owner=owner
        )
        assert padded == full, f"{num_real} of {num_chunks} chunks real"


def test_loop_bucket_follows_dp_step_max_reqs_under_sharded_lockstep():
    """Sharded EP-DP lockstep sizes the loop bucket from the step's DP-wide max
    per-chunk request count, not max_num_reqs; the replicated draft keeps the
    per-chunk bucket."""
    proposer = make_proposer(draft_tp=2, target_tp=2)
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=[16, 32, 64, 128],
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
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        _dp_target_bucket=64,
        _dp_step_max_reqs=16,
        num_reqs_max_model_len=16,
        max_num_reqs=16,
        num_tokens_paddings=[16, 32, 64],
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.float32,
        uses_mrope=False,
        pcp_manager=None,
        kv_cache_config=None,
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
    # Every row of a padding chunk is padding.
    assert [f["num_valid_tokens"] for f in fwd] == [0] * 6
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
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        _dp_target_bucket=64,
        _dp_step_max_reqs=16,
        num_reqs_max_model_len=16,
        max_num_reqs=16,
        num_tokens_paddings=[16, 32, 64],
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.float32,
        uses_mrope=False,
        pcp_manager=None,
        kv_cache_config=None,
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
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        _dp_target_bucket=64,
        _dp_step_max_reqs=5,
        num_reqs_max_model_len=64,
        max_num_reqs=64,
        num_tokens_paddings=[16, 32, 64],
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.float32,
        uses_mrope=False,
        pcp_manager=None,
        kv_cache_config=None,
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
@pytest.mark.parametrize("use_pcp_streaming", [False, True])
def test_run_dp_dummy_draft_positions_match_draft_graph_rank(
    monkeypatch, uses_mrope, use_pcp_streaming
):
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
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        _dp_target_bucket=64,
        _dp_step_max_reqs=16,
        num_reqs_max_model_len=16,
        max_num_reqs=16,
        num_tokens_paddings=[16, 32, 64],
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.float32,
        uses_mrope=uses_mrope,
        pcp_manager=(
            SimpleNamespace(uses_pcp_streaming=True) if use_pcp_streaming else None
        ),
        kv_cache_config=None,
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
    # The attn-metadata override stays 1-D either way and mirrors PCP streaming.
    assert first["chunk"].attn_ctx.position_ids_override.shape == (64,)
    assert first["chunk"].attn_ctx.use_pcp_streaming is use_pcp_streaming


@pytest.mark.tpu_test
def test_build_draft_attn_metadata_loop_cache(device):
    """Loop iterations >= 2 must reuse the step-1 metadata objects with only
    seq_lens swapped (advanced by +1), value-identical to a full rebuild."""
    import dataclasses as dc

    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

    proposer = make_proposer(draft_tp=1)
    proposer._draft_attn_layer_names = {"draft.attn.0"}
    runner = SimpleNamespace(
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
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
            use_pcp_streaming=False,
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
def test_build_draft_attn_metadata_propagates_chunk_use_pcp_streaming(device):
    """Rebuilding draft metadata must preserve the target chunk's PCP streaming
    flag; defaulting it to False selects an incompatible attention path."""
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

    proposer = make_proposer(draft_tp=1, method="mtp")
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
    captured_flags = []

    def fake_build_attention_metadata(**_kwargs):
        ctx = runner._attn_metadata_builder_ctx
        captured_flags.append(ctx.use_pcp_streaming)
        md = AttentionMetadata(
            input_positions=torch.zeros(3, device=device),
            block_tables=torch.zeros(1, dtype=torch.int32, device=device),
            seq_lens=ctx.seq_lens,
            query_start_loc=ctx.query_start_loc,
            request_distribution=ctx.request_distribution,
            use_pcp_streaming=ctx.use_pcp_streaming,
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
            use_pcp_streaming=True,
        ),
    )

    proposer._build_draft_attn_metadata(
        chunk,
        step_idx=0,
        seq_lens_delta=0,
        num_rejected_np=np.zeros(2, dtype=np.int32),
        num_tokens_padded=3,
    )

    assert captured_flags == [True]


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
            use_pcp_streaming=False,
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
    assert md0 == {"draft.attn.0": shared, "draft.attn.1": shared}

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
        chunk=SimpleNamespace(pcp_draft_layout=None),
        input_ids=torch.zeros(3, dtype=torch.int32, device=device),
        positions=torch.arange(3, dtype=torch.int32, device=device),
        target_hidden_states=hidden,
        step_idx=0,
        seq_lens_delta=0,
        num_rejected_np=None,
        num_valid_tokens=3,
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
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(num_reqs=4, req_ids=["r0", "r1", "r2", "r3"]),
        device=device,
        requests={},
        num_tokens_paddings=[2, 4, 8],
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
                aux_hidden_states=[],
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
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(num_reqs=2, req_ids=["r0", "r1"]),
        device=device,
        num_tokens_paddings=[2, 4, 8],
        max_num_reqs=2,
        uses_mrope=False,
        num_reqs_max_model_len=2,
        num_reqs_most_model_len=None,
        _hidden_states_dtype=torch.float32,
        pcp_manager=None,
        kv_cache_config=None,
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
        aux_hidden_states=[],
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
        mesh=object(), _dp_num_tokens_across_dp=lambda n: n, num_tokens_paddings=[2]
    )
    proposer._build_draft_attn_metadata = lambda **_kwargs: {}

    def null(*_args, **_kwargs):
        return contextlib.nullcontext()

    monkeypatch.setattr(e3, "set_model_tag", null)
    monkeypatch.setattr(e3, "set_forward_context", null)
    monkeypatch.setattr(e3, "set_vllm_model_wrapper_context", null)

    def run(step_idx):
        return proposer._forward_draft(
            chunk=SimpleNamespace(pcp_draft_layout=None),
            input_ids=torch.zeros(2, dtype=torch.int32),
            positions=torch.zeros(2, dtype=torch.int32),
            target_hidden_states=torch.zeros((2, 2)),
            step_idx=step_idx,
            seq_lens_delta=step_idx,
            num_rejected_np=None,
            num_valid_tokens=2,
        )

    return proposer, run


@pytest.mark.parametrize("with_exchange", [False, True])
def test_forward_draft_marks_padded_rows_before_the_draft_runs(
    monkeypatch, with_exchange
):
    """With a token padding state, every draft forward first writes its
    padding mask, with or without a model directory's MoE exchange (a module
    with no functions here): rows from num_valid_tokens on (all rows in a
    chunk with a PCP draft layout). A forward without the count is refused."""
    from vllm_torchtpu.layers.adapter import token_padding

    if with_exchange:
        stub = types.ModuleType("_eagle3_moe_exchange_stub")
        monkeypatch.setitem(sys.modules, stub.__name__, stub)
        turn_on(monkeypatch, moe_exchange_module=stub.__name__)
    proposer, _ = _forward_draft_harness(monkeypatch)
    log = []

    class _State:
        def update(self, valid, padded):
            log.append((valid, padded))

    monkeypatch.setattr(token_padding, "_padding_state", _State())

    class _Draft:
        def __call__(self, **kwargs):
            log.append("draft")
            return kwargs["hidden_states"]

    proposer.draft_model = _Draft()
    default = SimpleNamespace(pcp_draft_layout=None)
    pcp = SimpleNamespace(pcp_draft_layout=object())
    forward = dict(
        input_ids=torch.zeros(8, dtype=torch.int32),
        positions=torch.zeros(8, dtype=torch.int32),
        target_hidden_states=torch.zeros((8, 2)),
        step_idx=0,
        seq_lens_delta=0,
        num_rejected_np=None,
    )
    for chunk, valid in ((default, 3), (pcp, 3), (default, 0)):
        proposer._forward_draft(chunk=chunk, **forward, num_valid_tokens=valid)
    assert log == [(3, 8), "draft", (8, 8), "draft", (0, 8), "draft"]
    with pytest.raises(TypeError, match="num_valid_tokens"):
        proposer._forward_draft(chunk=default, **forward)
    assert len(log) == 6


def test_propose_marks_each_draft_forward_s_real_rows():
    """The first pass's real rows are the chunk's verify rows (several per
    request), each loop step's its requests (one per request)."""
    device = torch.device("cpu")
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=2, req_ids=["r0", "r1"]),
        device=device,
        requests={},
        max_num_reqs=16,
        num_reqs_max_model_len=16,
        num_reqs_most_model_len=16,
        num_tokens_paddings=[16, 32],
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: False,
    )
    # Two requests of four and three verify rows.
    chunk = _make_chunk(
        input_ids=torch.zeros(16, dtype=torch.int32, device=device),
        position_ids=torch.zeros(16, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 4, 7], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        hidden=1,
        device=device,
        hidden_states=torch.zeros((16, 1), device=device),
        attn_ctx=SimpleNamespace(use_max_model_len=True),
    )
    proposer.draft_chunks = [chunk]
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(use_aux_hidden_state=False)
    )
    # Each request's last row, padded to the loop bucket.
    last_rows = torch.tensor([3, 6] + [0] * 14, dtype=torch.int64, device=device)
    proposer._prepare_draft_inputs = lambda *_args, **_kwargs: (
        torch.zeros(16, dtype=torch.int32, device=device),
        chunk.position_ids,
        last_rows,
        np.zeros(2, dtype=np.int32),
    )
    proposer._chunk_loop_inputs = lambda *_args: SimpleNamespace(
        rejected_dev=None, query_start_loc=None, request_distribution=None
    )
    seen = []

    def forward(**kwargs):
        seen.append((kwargs["step_idx"], kwargs["num_valid_tokens"]))
        rows = kwargs["num_tokens_padded"]
        return torch.zeros((rows, 1)), torch.zeros((rows, 1))

    proposer._forward_draft = forward
    proposer._draft_gather_rows = lambda hidden, positions, last, idx: (
        hidden[idx],
        positions[idx],
        last[idx],
    )
    proposer._draft_propose_token = lambda last: torch.zeros(
        last.shape[0], dtype=torch.int32
    )
    proposer.propose(
        sampled_token_ids=[[101], [202]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )
    assert seen == [(0, 7), (1, 2), (2, 2)]


def test_mtp_fused_loop_marks_its_requests_before_it_runs(monkeypatch):
    """The fused loop's steps run one row per request: it marks the rows past
    the requests as padding before the program runs."""
    from vllm_torchtpu.layers.adapter import token_padding

    proposer, _ = _forward_draft_harness(monkeypatch)
    seq_lens = torch.zeros(16, dtype=torch.int32)
    proposer._build_draft_attn_metadata = lambda **_kwargs: {
        "layer": SimpleNamespace(seq_lens=seq_lens)
    }
    log = []

    class _State:
        def update(self, valid, padded):
            log.append((valid, padded))

    monkeypatch.setattr(token_padding, "_padding_state", _State())

    def fused_loop(*_args):
        log.append("loop")
        return (torch.zeros(16, dtype=torch.int32),)

    proposer._mtp_fused_loop = fused_loop
    proposer._mtp_fused_loop_warm = True
    chunk = SimpleNamespace(num_reqs=3, pcp_draft_layout=None)
    proposer._run_mtp_fused_loop(
        chunk=chunk,
        input_ids=torch.zeros(16, dtype=torch.int32),
        positions=torch.zeros(16, dtype=torch.int32),
        hidden_states=torch.zeros((16, 2)),
        num_rejected_np=None,
        num_rejected_dev=None,
        loop_query_start_loc=None,
        loop_request_distribution=None,
    )
    assert log == [(3, 16), "loop"]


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


def _loop_inputs_proposer():
    proposer = make_proposer(method="mtp")
    proposer.runner = SimpleNamespace(
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=4,
        device=torch.device("cpu"),
        num_tokens_paddings=[16, 32, 64, 128],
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


@pytest.mark.parametrize(
    "scenario",
    [
        lambda mp: test_chunk_loop_inputs(True, "tensor"),
        lambda mp: test_build_draft_attn_metadata_loop_cache(torch.device("cpu")),
        lambda mp: test_draft_seed_ops_ignore_request_count_and_partial_prefill(
            "device_seed"
        ),
        lambda mp: test_draft_seed_ops_ignore_request_count_and_partial_prefill(
            "next_tokens_device"
        ),
        lambda mp: test_run_dp_dummy_draft_sharded_replays_propose_trace(mp),
    ],
    ids=["loop", "loop_metadata", "device_seed", "async_seed", "dp_dummy"],
)
def test_draft_inputs_reach_device_without_blocking(scenario, monkeypatch, h2d_copies):
    """The drafter moves its per-step host-built inputs to the device through
    `stage_h2d_upload`, so the host does not wait for the device's queued
    work."""
    copies = h2d_copies("vllm_torchtpu/spec_decode/eagle3.py")
    scenario(monkeypatch)
    assert copies.blocking == []
    assert copies.non_blocking == []
    assert copies.staged


def test_max_loop_bucket_is_the_padded_max_num_reqs():
    """The loop bucket p for max_num_reqs requests: the token padding that
    holds them, not max_num_reqs itself."""
    assert _loop_inputs_proposer()._max_loop_bucket() == 32


def test_max_loop_bucket_clamps_to_largest_token_padding():
    """Interleaved PCP narrows num_tokens_paddings below max_num_reqs;
    _max_loop_bucket caps at the largest compiled padding instead of raising."""
    proposer = _loop_inputs_proposer()
    proposer.runner.num_tokens_paddings = [512]
    proposer.runner.max_num_reqs = 1024
    assert proposer._max_loop_bucket() == 512


def test_propose_marks_loop_padding_once_per_chunk_shape(monkeypatch):
    """Loop steps run with the loop's own MoE padding (rows past the chunk's
    requests), marked on the device before the first loop forward of each
    chunk shape and not again for later steps; step 0 keeps the target's."""
    from vllm_torchtpu.layers.adapter import token_padding

    device = torch.device("cpu")
    K = 3
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = K
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=3, req_ids=["r0", "r1", "r2"]),
        device=device,
        requests={},
        num_tokens_paddings=[2, 4, 8],
        max_num_reqs=4,
        uses_mrope=False,
        num_reqs_max_model_len=4,
        num_reqs_most_model_len=None,
        _dp_lockstep_enabled=lambda: False,
    )
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(use_aux_hidden_state=False)
    )
    chunk = _make_chunk(
        input_ids=torch.zeros(3, dtype=torch.int32, device=device),
        position_ids=torch.zeros(3, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 1, 2, 3], dtype=np.int32),
        start_index=0,
        num_reqs=3,
        hidden=1,
        device=device,
        hidden_states=torch.zeros((3, 1), device=device),
        attn_ctx=SimpleNamespace(use_max_model_len=True),
    )
    proposer.draft_chunks = [chunk]
    proposer._prepare_draft_inputs = lambda *_a, **_k: (
        torch.zeros(3, dtype=torch.int32, device=device),
        torch.zeros(3, dtype=torch.int32, device=device),
        torch.tensor([0, 1, 2, 2], dtype=torch.int64, device=device),
        np.zeros(3, dtype=np.int32),
    )
    proposer._loop_bucket = lambda n: 4
    events = []
    monkeypatch.setattr(
        "vllm_torchtpu.spec_decode.eagle3.stage_h2d_upload",
        lambda _runner, tensor: tensor,
    )
    monkeypatch.setattr(
        token_padding,
        "mark_padding_on_device",
        lambda valid, padded: events.append(("mark", valid, padded)),
    )

    def fake_forward(*, step_idx, **_k):
        events.append(("forward", step_idx))
        return (torch.zeros((4, 1), device=device), torch.zeros((4, 1), device=device))

    proposer._forward_draft = fake_forward
    proposer._draft_gather_rows = lambda h, p, lh, gi: (h[:4], p[:4], lh[:4])
    proposer._draft_propose_token = lambda lh: torch.zeros(
        4, dtype=torch.int32, device=device
    )

    proposer.propose(
        sampled_token_ids=[[1], [2], [3]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )

    assert events == [
        ("forward", 0),
        ("mark", 3, 4),
        ("forward", 1),
        ("forward", 2),
    ]


def test_fused_loop_metadata_reuses_seq_lens_buffer_for_target_md():
    """With target metadata available, _fused_loop_metadata reuses one seq_lens
    buffer per (shape, dtype) instead of allocating each step."""
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        num_reqs_max_model_len=4,
        num_reqs_most_model_len=None,
    )
    base_seq_lens = torch.tensor([5, 6, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32)
    req_dist = torch.tensor([2, 2, 2], dtype=torch.int32)
    rejected = torch.tensor([1, 0, 0, 0], dtype=torch.int32)
    import dataclasses as _dc

    @_dc.dataclass
    class _Md:
        seq_lens: torch.Tensor
        query_start_loc: torch.Tensor
        request_distribution: torch.Tensor

    target_md = {
        "layer0": _Md(
            seq_lens=base_seq_lens, query_start_loc=qsl, request_distribution=req_dist
        )
    }
    proposer._target_draft_attn_metadata = lambda _chunk: target_md
    chunk = SimpleNamespace(
        num_reqs=2,
        attn_ctx=SimpleNamespace(use_max_model_len=True, seq_lens=base_seq_lens),
    )
    md1 = proposer._fused_loop_metadata(chunk, None, rejected, qsl, req_dist)
    md2 = proposer._fused_loop_metadata(chunk, None, rejected, qsl, req_dist)
    assert md1 is not None and md2 is not None
    assert md1.seq_lens is md2.seq_lens
    assert md1.seq_lens is not base_seq_lens
    assert md1.base_seq_lens is base_seq_lens
    assert md1.num_rejected is rejected


@pytest.mark.parametrize("bucketed", [True, False])
def test_propose_with_fused_loop_coexists_with_bucketed_drafts(monkeypatch, bucketed):
    """Fused draft loop returns [p, K] for bucketed_drafts and [total_num_reqs, K]
    when unbucketed, skipping step-0 lm-head."""
    from vllm_torchtpu.layers.adapter import token_padding

    device = torch.device("cpu")
    K = 3
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = K
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=3, req_ids=["r0", "r1", "r2"]),
        device=device,
        requests={},
        num_tokens_paddings=[2, 4, 8],
        max_num_reqs=4,
        uses_mrope=False,
        num_reqs_max_model_len=4,
        num_reqs_most_model_len=None,
        _dp_lockstep_enabled=lambda: False,
        _mtp_prefill_only=False,
        pcp_manager=None,
        most_model_len=None,
    )
    monkeypatch.setattr(
        type(proposer),
        "bucketed_drafts",
        property(lambda _self: bucketed),
        raising=False,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.spec_decode.eagle3.stage_h2d_upload", lambda _r, t: t
    )
    marks = []
    monkeypatch.setattr(
        token_padding, "mark_padding_on_device", lambda v, p: marks.append((v, p))
    )
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(use_aux_hidden_state=False)
    )
    proposer._mtp_fused_loop = object()
    chunk = _make_chunk(
        input_ids=torch.zeros(3, dtype=torch.int32, device=device),
        position_ids=torch.zeros(3, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 1, 2, 3], dtype=np.int32),
        start_index=0,
        num_reqs=3,
        hidden=1,
        device=device,
        hidden_states=torch.zeros((3, 1), device=device),
        attn_ctx=SimpleNamespace(use_max_model_len=True),
    )
    proposer.draft_chunks = [chunk]
    proposer._prepare_draft_inputs = lambda *_a, **_k: (
        torch.zeros(3, dtype=torch.int32, device=device),
        torch.zeros(3, dtype=torch.int32, device=device),
        torch.tensor([0, 1, 2, 2], dtype=torch.int64, device=device),
        np.zeros(3, dtype=np.int32),
    )
    proposer._loop_bucket = lambda _n: 4
    proposer._forward_draft = lambda **_k: (
        torch.zeros((4, 1), device=device),
        torch.zeros((4, 1), device=device),
    )
    proposer._draft_gather_rows = lambda h, p, lh, gi: (h[:4], p[:4], lh[:4])
    proposer._draft_propose_token = lambda _lh: pytest.fail(
        "step-0 lm-head must be folded into the fused loop"
    )
    fake_md = SimpleNamespace(attn_metadata={})
    proposer._fused_loop_metadata = lambda *_a, **_k: fake_md
    expected = torch.arange(12, dtype=torch.int32, device=device).reshape(4, K)
    proposer._call_mtp_fused_loop = lambda _md, _lh, _pos, _h, **_k: expected

    out = proposer.propose(
        sampled_token_ids=[[1], [2], [3]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
        return_device=True,
    )
    assert marks == [(3, 4)]
    # On the stacked base branch (before list-of-chunks bucketed_drafts),
    # return_device=True returns the concatenated [total_reqs, K] tensor.
    if bucketed:
        assert isinstance(out, torch.Tensor)
        assert torch.equal(out, expected[:3])
    else:
        assert isinstance(out, torch.Tensor)
        assert torch.equal(out, expected[:3])


def test_precompile_mtp_fused_loop_uses_distinct_hidden_inputs(monkeypatch):
    """_precompile_mtp_fused_loop runs warmup_pass over loop buckets with
    distinct last_hidden and hidden tensors."""
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer._mtp_fused_loop = object()
    proposer._mtp_fused_loop_config = SimpleNamespace(
        compilation_config=SimpleNamespace(compile_sizes=[16, 8])
    )
    proposer.runner = SimpleNamespace(
        _mtp_prefill_only=False,
        pcp_manager=None,
        uses_mrope=False,
        _hidden_states_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        _precompile_timed=lambda _name: contextlib.nullcontext(),
    )
    proposer._draft_hidden_size = lambda: 4
    proposer._draft_target_hidden_size = lambda: 8
    proposer._build_dp_dummy_draft = lambda n: SimpleNamespace(
        chunk=object(),
        loop_query_start_loc=torch.zeros(n + 1, dtype=torch.int32),
        loop_request_distribution=torch.zeros(3, dtype=torch.int32),
    )
    proposer._fused_loop_metadata = lambda *_a, **_k: object()
    seen = []
    proposer._call_mtp_fused_loop = (
        lambda _md, lh, pos, h, *, keep_padding_mask=False: (
            seen.append(
                (lh.shape, pos.shape[0], h.shape, lh is not h, keep_padding_mask)
            )
            or torch.zeros(1)
        )
    )
    monkeypatch.setattr(
        "vllm_torchtpu.spec_decode.eagle3.synchronize_tensors", lambda _x: None
    )
    monkeypatch.setattr(
        "vllm_torchtpu.compilation.shape_variants.warmup_pass",
        lambda _mod, _cfg, sizes, run_bucket: [run_bucket(s) for s in sizes],
    )
    proposer._precompile_mtp_fused_loop()
    assert proposer._mtp_fused_loop_warm is True
    assert seen == [
        ((8, 4), 8, (8, 8), True, True),
        ((16, 4), 16, (16, 8), True, True),
    ]


def test_draft_target_hidden_size_and_dp_dummy_width(monkeypatch):
    """Multi-stream drafts expose target_hidden_size != hidden_size; dummy
    builder uses target_hidden_size for target_hidden_states and loop_hidden
    while keeping first_pass_carry at _draft_hidden_size()."""
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.draft_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=4),
        target_hidden_size=12,
    )
    assert proposer._draft_hidden_size() == 4
    assert proposer._draft_target_hidden_size() == 12
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        num_reqs_max_model_len=4,
        uses_mrope=False,
        _hidden_states_dtype=torch.bfloat16,
        pcp_manager=None,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.spec_decode.eagle3.stage_h2d_upload", lambda _r, t: t
    )
    proposer._loop_bucket = lambda _n: 8
    dummy = proposer._build_dp_dummy_draft(bucket=8)
    assert dummy.target_hidden_states.shape == (8, 12)
    assert dummy.loop_hidden.shape == (8, 12)
    assert dummy.first_pass_carry.shape == (8, 4)


def test_run_mtp_fused_loop_compat_and_suspend_padding_mask(monkeypatch):
    """_run_mtp_fused_loop remains callable for external callers/tests without
    chunk.attn_ctx or runner.num_tokens_paddings and enters
    token_padding.suspend_padding_mask when available."""
    import contextlib

    import vllm_torchtpu.spec_decode.eagle3 as e3
    from vllm_torchtpu.layers.adapter import token_padding

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.draft_vllm_config = object()
    proposer.runner = SimpleNamespace(
        mesh=object(), _dp_num_tokens_across_dp=lambda n: n
    )
    seq_lens = torch.tensor([3, 5], dtype=torch.int32)
    proposer._build_draft_attn_metadata = lambda **_kwargs: {
        "layer0": SimpleNamespace(seq_lens=seq_lens)
    }
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(
        e3, "set_forward_context", lambda *_args, **_kw: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_kw: contextlib.nullcontext()
    )

    events: list[str] = []

    @contextlib.contextmanager
    def _fake_suspend():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    monkeypatch.setattr(
        token_padding, "suspend_padding_mask", _fake_suspend, raising=False
    )

    def _fused_loop(input_ids, _positions, _hidden_states, sl):
        sl.add_(1)
        events.append("call")
        return (input_ids,)

    proposer._mtp_fused_loop = _fused_loop
    proposer._mtp_fused_loop_warm = False
    chunk = SimpleNamespace(num_reqs=2, pcp_draft_layout=None)
    toks = proposer._run_mtp_fused_loop(
        chunk=chunk,
        input_ids=torch.zeros(4, dtype=torch.int32),
        positions=torch.zeros(4, dtype=torch.int32),
        hidden_states=torch.zeros((4, 2)),
        num_rejected_np=None,
        num_rejected_dev=None,
        loop_query_start_loc=torch.zeros(3, dtype=torch.int32),
        loop_request_distribution=torch.zeros(3, dtype=torch.int32),
    )
    assert toks is not None
    assert len(toks) == 1
    assert proposer._mtp_fused_loop_warm is True
    assert events == ["enter", "call", "call", "exit"]
    # Warmup cloned step-1 seq_lens before repeating, then the real call bumped +1.
    assert seq_lens.tolist() == [4, 6]


def test_loop_padding_not_wiped_by_suspend_padding_mask(monkeypatch):
    """MTP loop steps keep mark_loop_padding intact across _run_draft_model and
    _call_mtp_fused_loop, while step 0 and _draft_kv_shared suspend target
    padding."""
    import contextlib

    import vllm_torchtpu.spec_decode.eagle3 as e3
    from vllm_torchtpu.layers.adapter import token_padding

    suspend_active = False
    events: list[str] = []

    @contextlib.contextmanager
    def _fake_suspend():
        nonlocal suspend_active
        prev = suspend_active
        suspend_active = True
        events.append("suspend_enter")
        try:
            yield
        finally:
            suspend_active = prev
            events.append("suspend_exit")

    monkeypatch.setattr(
        token_padding, "suspend_padding_mask", _fake_suspend, raising=False
    )
    monkeypatch.setattr(
        token_padding,
        "mark_padding_on_device",
        lambda valid, padded: events.append(f"mark:{valid}:{padded}"),
    )
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(
        e3, "set_forward_context", lambda *_args, **_kw: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_kw: contextlib.nullcontext()
    )
    monkeypatch.setattr(e3, "stage_h2d_upload", lambda _r, t: t)

    device = torch.device("cpu")

    def _make_run_proposer(*, fused: bool, kv_shared: bool):
        proposer = make_proposer(draft_tp=1, method="mtp")
        proposer.speculative_config.num_speculative_tokens = 2
        proposer._draft_kv_shared = kv_shared
        proposer.draft_vllm_config = object()
        proposer.runner = SimpleNamespace(
            input_batch=SimpleNamespace(num_reqs=2, req_ids=["r0", "r1"]),
            device=device,
            mesh=object(),
            requests={},
            num_tokens_paddings=[2, 4],
            max_num_reqs=4,
            uses_mrope=False,
            num_reqs_max_model_len=4,
            num_reqs_most_model_len=None,
            _dp_lockstep_enabled=lambda: False,
            _dp_num_tokens_across_dp=lambda n: n,
            _mtp_prefill_only=False,
            pcp_manager=None,
            most_model_len=None,
        )
        proposer.draft_model = SimpleNamespace(
            model=SimpleNamespace(use_aux_hidden_state=False)
        )
        proposer._draft_moe_ctx = lambda: contextlib.nullcontext()
        chunk = _make_chunk(
            input_ids=torch.zeros(2, dtype=torch.int32, device=device),
            position_ids=torch.zeros(2, dtype=torch.int32, device=device),
            query_start_loc_np=np.array([0, 1, 2], dtype=np.int32),
            start_index=0,
            num_reqs=2,
            hidden=2,
            device=device,
            hidden_states=torch.zeros((2, 2), device=device),
            attn_ctx=SimpleNamespace(use_max_model_len=True),
        )
        proposer.draft_chunks = [chunk]
        proposer._prepare_draft_inputs = lambda *_a, **_k: (
            torch.zeros(2, dtype=torch.int32, device=device),
            torch.zeros(2, dtype=torch.int32, device=device),
            torch.tensor([0, 1, 1], dtype=torch.int64, device=device),
            np.zeros(2, dtype=np.int32),
        )
        proposer._loop_bucket = lambda _n: 4
        proposer._build_draft_attn_metadata = lambda **_k: {
            "layer0": SimpleNamespace(seq_lens=torch.ones(2, dtype=torch.int32))
        }
        proposer._draft_gather_rows = lambda h, p, lh, gi: (h[:2], p[:2], lh[:2])
        proposer._draft_propose_token = lambda lh: torch.zeros(
            lh.shape[0], dtype=torch.int32, device=device
        )

        def _draft_call(**kw):
            events.append(f"draft_step{kw['spec_step_idx']}:suspended={suspend_active}")
            return (
                torch.zeros((kw["input_ids"].shape[0], 2), device=device),
                torch.zeros((kw["input_ids"].shape[0], 2), device=device),
            )

        proposer._draft_model_for_step = lambda _s: _draft_call
        if fused:
            proposer._mtp_fused_loop_config = object()
            proposer._mtp_fused_loop_warm = True
            proposer._fused_loop_metadata = lambda *_a, **_k: SimpleNamespace(
                attn_metadata={},
                seq_lens=torch.ones(2, dtype=torch.int32),
                base_seq_lens=torch.ones(2, dtype=torch.int32),
                num_rejected=torch.zeros(2, dtype=torch.int32),
            )

            def _fused_call(*_a):
                events.append(f"fused_loop:suspended={suspend_active}")
                return torch.zeros((4, 2), dtype=torch.int32, device=device)

            proposer._mtp_fused_loop = _fused_call
        return proposer

    # 1. Per-step loop without _draft_kv_shared: step 0 suspends, step 1 keeps mark.
    events.clear()
    _make_run_proposer(fused=False, kv_shared=False).propose(
        sampled_token_ids=[[1], [2]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )
    assert events == [
        "suspend_enter",
        "draft_step0:suspended=True",
        "suspend_exit",
        "mark:2:4",
        "draft_step1:suspended=False",
    ]

    # 2. Fused loop without _draft_kv_shared: step 0 suspends, fused loop keeps mark.
    events.clear()
    _make_run_proposer(fused=True, kv_shared=False).propose(
        sampled_token_ids=[[1], [2]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
        return_device=True,
    )
    assert events == [
        "suspend_enter",
        "draft_step0:suspended=True",
        "suspend_exit",
        "mark:2:4",
        "fused_loop:suspended=False",
    ]

    # 3. Fused loop with _draft_kv_shared=True skips mark_padding and suspends.
    events.clear()
    _make_run_proposer(fused=True, kv_shared=True).propose(
        sampled_token_ids=[[1], [2]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
        return_device=True,
    )
    assert events == [
        "suspend_enter",
        "draft_step0:suspended=True",
        "suspend_exit",
        "suspend_enter",
        "fused_loop:suspended=True",
        "suspend_exit",
    ]


def test_prepare_draft_inputs_async_plain_chunk_uses_int32_num_draft(monkeypatch):
    """Verify and plain (draft_lengths=None) chunks both pass int32 num_draft
    into _async_seed_rows so mixed spec steps never recompile on int64."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    device = torch.device("cpu")
    proposer = make_proposer(draft_tp=1)
    proposer.runner = SimpleNamespace(
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32],
        _dp_lockstep_enabled=lambda: False,
    )
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={}, scheduled_spec_decode_tokens={}
    )
    seen_num_draft: list[tuple[torch.dtype, tuple[int, ...], list[int]]] = []
    real_async_seed_rows = e3._async_seed_rows

    def record_seed_rows(
        next_tokens, num_draft, query_start_loc, overrides, num_reqs, gather_rows
    ):
        seen_num_draft.append(
            (num_draft.dtype, tuple(num_draft.shape), num_draft.tolist())
        )
        return real_async_seed_rows(
            next_tokens, num_draft, query_start_loc, overrides, num_reqs, gather_rows
        )

    monkeypatch.setattr(e3, "_async_seed_rows", record_seed_rows)
    next_tokens = torch.tensor(
        [[91, 92, 201, -1], [202, -1, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        dtype=torch.int32,
        device=device,
    )
    verify_chunk = _make_chunk(
        input_ids=torch.arange(8, dtype=torch.int32, device=device),
        position_ids=torch.arange(8, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 4, 8], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        device=device,
        draft_lengths=torch.tensor([3, 3, 3, 3], dtype=torch.int32, device=device),
        attn_ctx=SimpleNamespace(
            query_start_loc=torch.tensor([0, 4, 8, 8, 8], dtype=torch.int32)
        ),
    )
    plain_chunk = _make_chunk(
        input_ids=torch.arange(8, dtype=torch.int32, device=device),
        position_ids=torch.arange(8, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 4, 8], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        device=device,
        draft_lengths=None,
        attn_ctx=SimpleNamespace(
            query_start_loc=torch.tensor([0, 4, 8, 8, 8], dtype=torch.int32)
        ),
    )
    proposer._prepare_draft_inputs(
        verify_chunk,
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=scheduler_output,
        next_tokens_device=next_tokens,
    )
    _, _, _, plain_rej = proposer._prepare_draft_inputs(
        plain_chunk,
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=scheduler_output,
        next_tokens_device=next_tokens,
    )
    assert seen_num_draft == [
        (torch.int32, (4,), [3, 3, 3, 3]),
        (torch.int32, (4,), [0, 0, 0, 0]),
    ]
    assert plain_rej.tolist() == [0, 0, 0, 0]


@pytest.mark.parametrize("dp_lockstep", [False, True])
def test_precompile_async_seed_rows_covers_reachable_shapes(monkeypatch, dp_lockstep):
    """_precompile_async_seed_rows sweeps every (width, K+1, qsl_len, p) shape
    that _prepare_draft_inputs can pass to _async_seed_rows."""
    import vllm_torchtpu.spec_decode.eagle3 as e3

    monkeypatch.setattr(e3, "synchronize_tensors", lambda *_args: None)
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 3
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    runner_ns = SimpleNamespace(
        device=torch.device("cpu"),
        num_reqs_paddings=[8, 16, 32],
        num_tokens_paddings=[16, 32, 64],
        max_num_reqs=20,
        most_model_len=1024,
        num_reqs_max_model_len=20,
        num_reqs_most_model_len=8,
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        _dp_lockstep_enabled=lambda: dp_lockstep,
    )
    runner_ns._chunk_request_capacities = (
        TPUModelRunner._chunk_request_capacities.__get__(runner_ns)
    )
    proposer.runner = runner_ns
    proposer._dp_lockstep_sharded = lambda: dp_lockstep

    seen: set[tuple[int, int, int, int]] = set()
    real_async_seed_rows = e3._async_seed_rows

    def record_seed_rows(
        next_tokens, num_draft, query_start_loc, overrides, num_reqs, gather_rows
    ):
        assert next_tokens.dtype == torch.int32
        assert num_draft.dtype == torch.int32
        assert query_start_loc.dtype == torch.int32
        assert overrides.dtype == torch.int32
        assert num_reqs.dtype == torch.int64
        seen.add(
            (
                int(next_tokens.shape[0]),
                int(next_tokens.shape[1]),
                int(query_start_loc.shape[0]),
                gather_rows,
            )
        )
        return real_async_seed_rows(
            next_tokens, num_draft, query_start_loc, overrides, num_reqs, gather_rows
        )

    monkeypatch.setattr(e3, "_async_seed_rows", record_seed_rows)
    proposer._precompile_async_seed_rows()

    expected_base = {
        (8, 4, 9, 16),
        (8, 4, 21, 16),
        (16, 4, 9, 16),
        (16, 4, 21, 16),
        (32, 4, 9, 32),
        (32, 4, 21, 32),
    }
    if dp_lockstep:
        expected = expected_base | {
            (8, 4, 9, 32),
            (8, 4, 21, 32),
            (16, 4, 9, 32),
            (16, 4, 21, 32),
        }
    else:
        expected = expected_base
    assert seen == expected


def test_forward_draft_skips_mark_draft_padding_when_keep_padding_mask(monkeypatch):
    """Loop steps using mark_padding_on_device skip host _mark_draft_padding."""
    proposer, _ = _forward_draft_harness(monkeypatch)
    marks: list[tuple[int, int]] = []
    proposer._mark_draft_padding = lambda _chunk, num_tokens, num_valid: marks.append(
        (num_tokens, num_valid)
    )
    run_keep_flags: list[bool] = []

    def _recording_run(**kwargs):
        run_keep_flags.append(bool(kwargs.get("keep_padding_mask", False)))
        return torch.zeros((8, 2)), torch.zeros((8, 2))

    proposer._run_draft_model = _recording_run
    chunk = SimpleNamespace(num_reqs=2, pcp_draft_layout=None)
    input_ids = torch.zeros(8, dtype=torch.int32)
    positions = torch.zeros(8, dtype=torch.int32)
    hidden = torch.zeros((8, 2))

    proposer._forward_draft(
        chunk=chunk,
        input_ids=input_ids,
        positions=positions,
        target_hidden_states=hidden,
        step_idx=1,
        seq_lens_delta=0,
        num_rejected_np=None,
        num_valid_tokens=2,
        keep_padding_mask=True,
    )
    assert marks == []
    assert run_keep_flags == [True]

    proposer._forward_draft(
        chunk=chunk,
        input_ids=input_ids,
        positions=positions,
        target_hidden_states=hidden,
        step_idx=1,
        seq_lens_delta=0,
        num_rejected_np=None,
        num_valid_tokens=2,
        keep_padding_mask=False,
    )
    assert marks == [(8, 2)]
    assert run_keep_flags == [True, False]


def test_mtp_sharded_collectives_skips_precompile_and_suspends_padding_mask(
    monkeypatch,
):
    """Under TPU_MTP_SHARDED_COLLECTIVES=1 (PR #5246), #5254 skips
    _precompile_mtp_forward when _draft_sv_session is set, skips
    mark_loop_padding, disables keep_padding_mask in _precompile_mtp_fused_loop,
    and suspends the padding mask in _forward_draft / _call_mtp_fused_loop."""
    import vllm_torchtpu.spec_decode.eagle3 as e3
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter import token_padding

    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", True, raising=False)
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(
        e3, "set_forward_context", lambda *_a, **_k: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_k: contextlib.nullcontext()
    )

    events: list[str] = []

    @contextlib.contextmanager
    def _fake_suspend():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    monkeypatch.setattr(
        token_padding, "suspend_padding_mask", _fake_suspend, raising=False
    )

    # 1. _precompile_mtp_forward returns early when _draft_sv_session is set.
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer._mtp_loop_model = None
    proposer._draft_sv_session = object()
    proposer.draft_model = object()
    proposer.runner = SimpleNamespace(
        _mtp_prefill_only=False,
        pcp_manager=None,
        uses_mrope=False,
        _hidden_states_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        mesh=object(),
        _dp_num_tokens_across_dp=lambda n: n,
        _precompile_timed=lambda _name: contextlib.nullcontext(),
    )
    warmup_called = False

    def _fail_warmup(*_a, **_k):
        nonlocal warmup_called
        warmup_called = True

    monkeypatch.setattr(
        "vllm_torchtpu.compilation.shape_variants.warmup_pass", _fail_warmup
    )
    proposer._precompile_mtp_forward()
    assert not warmup_called

    # 2. _forward_draft skips _mark_draft_padding and suspends padding mask.
    proposer, _ = _forward_draft_harness(monkeypatch)
    proposer._draft_moe_ctx = lambda: contextlib.nullcontext()
    marks: list[tuple[int, int]] = []
    proposer._mark_draft_padding = lambda _c, nt, nv: marks.append((nt, nv))
    proposer.draft_model = lambda **_k: (
        events.append("draft") or (torch.zeros((8, 2)), torch.zeros((8, 2)))
    )
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(
        e3, "set_forward_context", lambda *_a, **_k: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_k: contextlib.nullcontext()
    )
    proposer._forward_draft(
        chunk=SimpleNamespace(num_reqs=2, pcp_draft_layout=None),
        input_ids=torch.zeros(8, dtype=torch.int32),
        positions=torch.zeros(8, dtype=torch.int32),
        target_hidden_states=torch.zeros((8, 2)),
        step_idx=1,
        seq_lens_delta=0,
        num_rejected_np=None,
        num_valid_tokens=2,
        keep_padding_mask=True,
    )
    assert marks == []
    assert events == ["enter", "draft", "exit"]

    # 3. _call_mtp_fused_loop suspends padding mask even with
    # keep_padding_mask=True, and _precompile_mtp_fused_loop passes False.
    events.clear()
    proposer._mtp_fused_loop_config = SimpleNamespace(
        compilation_config=SimpleNamespace(compile_sizes=[8])
    )
    proposer._mtp_fused_loop = lambda *_a: (events.append("fused") or torch.zeros(1))
    proposer._mtp_fused_loop_warm = True
    md = SimpleNamespace(
        attn_metadata={},
        seq_lens=torch.zeros(8, dtype=torch.int32),
        base_seq_lens=torch.zeros(8, dtype=torch.int32),
        num_rejected=torch.zeros(8, dtype=torch.int32),
    )
    proposer._call_mtp_fused_loop(
        md,
        torch.zeros((8, 2)),
        torch.zeros(8, dtype=torch.int32),
        torch.zeros((8, 2)),
        keep_padding_mask=True,
    )
    assert events == ["enter", "fused", "exit"]

    seen_keep: list[bool] = []
    proposer._draft_hidden_size = lambda: 4
    proposer._draft_target_hidden_size = lambda: 8
    proposer._build_dp_dummy_draft = lambda n: SimpleNamespace(
        chunk=object(),
        loop_query_start_loc=torch.zeros(n + 1, dtype=torch.int32),
        loop_request_distribution=torch.zeros(3, dtype=torch.int32),
    )
    proposer._fused_loop_metadata = lambda *_a, **_k: object()
    proposer._call_mtp_fused_loop = (
        lambda _md, _lh, _pos, _h, *, keep_padding_mask=False: (
            seen_keep.append(keep_padding_mask) or torch.zeros(1)
        )
    )
    proposer.runner._mtp_prefill_only = False
    proposer.runner.pcp_manager = None
    proposer.runner.uses_mrope = False
    proposer.runner._hidden_states_dtype = torch.bfloat16
    proposer.runner.device = torch.device("cpu")
    proposer.runner._precompile_timed = lambda _n: contextlib.nullcontext()
    monkeypatch.setattr(e3, "synchronize_tensors", lambda _x: None)
    monkeypatch.setattr(
        "vllm_torchtpu.compilation.shape_variants.warmup_pass",
        lambda _mod, _cfg, sizes, run_bucket: [run_bucket(s) for s in sizes],
    )
    proposer._precompile_mtp_fused_loop()
    assert seen_keep == [False]

    # 4. propose() skips mark_padding_on_device and passes keep_padding_mask=False.
    device = torch.device("cpu")
    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.speculative_config.num_speculative_tokens = 2
    proposer.runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=3, req_ids=["r0", "r1", "r2"]),
        device=device,
        requests={},
        num_tokens_paddings=[2, 4, 8],
        max_num_reqs=4,
        uses_mrope=False,
        num_reqs_max_model_len=4,
        num_reqs_most_model_len=None,
        _dp_lockstep_enabled=lambda: False,
    )
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(use_aux_hidden_state=False)
    )
    proposer.draft_chunks = [
        _make_chunk(
            input_ids=torch.zeros(3, dtype=torch.int32, device=device),
            position_ids=torch.zeros(3, dtype=torch.int32, device=device),
            query_start_loc_np=np.array([0, 1, 2, 3], dtype=np.int32),
            start_index=0,
            num_reqs=3,
            hidden=1,
            device=device,
            hidden_states=torch.zeros((3, 1), device=device),
            attn_ctx=SimpleNamespace(use_max_model_len=True),
        )
    ]
    proposer._prepare_draft_inputs = lambda *_a, **_k: (
        torch.zeros(3, dtype=torch.int32, device=device),
        torch.zeros(3, dtype=torch.int32, device=device),
        torch.tensor([0, 1, 2, 2], dtype=torch.int64, device=device),
        np.zeros(3, dtype=np.int32),
    )
    proposer._loop_bucket = lambda _n: 4
    propose_events: list[tuple[object, ...]] = []
    monkeypatch.setattr(e3, "stage_h2d_upload", lambda _r, t: t)
    monkeypatch.setattr(
        token_padding,
        "mark_padding_on_device",
        lambda valid, padded: propose_events.append(("mark", valid, padded)),
    )
    proposer._forward_draft = lambda *, step_idx, keep_padding_mask=False, **_k: (
        propose_events.append(("forward", step_idx, keep_padding_mask))
        or (torch.zeros((4, 1), device=device), torch.zeros((4, 1), device=device))
    )
    proposer._draft_gather_rows = lambda h, p, lh, _gi: (h[:4], p[:4], lh[:4])
    proposer._draft_propose_token = lambda _lh: torch.zeros(
        4, dtype=torch.int32, device=device
    )
    proposer.propose(
        sampled_token_ids=[[1], [2], [3]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={}),
    )
    assert propose_events == [
        ("forward", 0, False),
        ("forward", 1, False),
    ]


def test_call_mtp_fused_loop_populates_forward_context_is_padding(monkeypatch):
    """When TPU_MTP_SHARDED_COLLECTIVES=False and keep_padding_mask=True,
    _call_mtp_fused_loop must build and pass ForwardContext.is_padding instead
    of leaving it None under an active TokenPaddingState."""
    from vllm.forward_context import get_forward_context

    import vllm_torchtpu.envs as envs
    import vllm_torchtpu.spec_decode.eagle3 as e3
    from vllm_torchtpu.layers.adapter import token_padding

    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", False, raising=False)
    monkeypatch.setattr(e3, "set_model_tag", lambda _tag: contextlib.nullcontext())
    monkeypatch.setattr(
        e3, "set_vllm_model_wrapper_context", lambda **_kw: contextlib.nullcontext()
    )

    events: list[str] = []

    @contextlib.contextmanager
    def _suspend():
        events.append("suspend")
        yield

    monkeypatch.setattr(token_padding, "suspend_padding_mask", _suspend, raising=False)

    expected_mask = torch.tensor(
        [False, False, True, True, True, True, True, True], dtype=torch.bool
    )
    state = object()
    build_calls: list[tuple[object, int, object]] = []

    def _build_mask(attn_metadata, num_tokens, *, state):
        build_calls.append((attn_metadata, num_tokens, state))
        return expected_mask

    monkeypatch.setattr(
        token_padding, "build_device_padding_mask", _build_mask, raising=False
    )

    proposer = make_proposer(draft_tp=1, method="mtp")
    proposer.draft_vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.float32),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            use_sequence_parallel_moe=False,
            is_moe_model=False,
        ),
        compilation_config=SimpleNamespace(
            fast_moe_cold_start=False,
            static_forward_context={},
        ),
    )
    proposer.runner = SimpleNamespace(
        mesh=object(),
        _dp_num_tokens_across_dp=lambda n: n,
        _token_padding_state=state,
    )
    proposer._draft_moe_ctx = lambda: contextlib.nullcontext()
    proposer._mtp_fused_loop_config = SimpleNamespace(
        compilation_config=SimpleNamespace(compile_sizes=[8])
    )
    proposer._mtp_fused_loop_warm = True

    observed_masks: list[torch.Tensor | None] = []

    def _fused_loop(*_args):
        observed_masks.append(get_forward_context().is_padding)
        return torch.zeros((8, 1), dtype=torch.int32)

    proposer._mtp_fused_loop = _fused_loop
    attn_md = {"layer0": SimpleNamespace()}
    md = SimpleNamespace(
        attn_metadata=attn_md,
        seq_lens=torch.zeros(8, dtype=torch.int32),
        base_seq_lens=torch.zeros(8, dtype=torch.int32),
        num_rejected=torch.zeros(8, dtype=torch.int32),
    )

    proposer._call_mtp_fused_loop(
        md,
        torch.zeros((8, 2)),
        torch.zeros(8, dtype=torch.int32),
        torch.zeros((8, 2)),
        keep_padding_mask=True,
    )
    assert build_calls == [(attn_md, 8, state)]
    assert events == []
    assert len(observed_masks) == 1
    assert observed_masks[0] is expected_mask

    proposer._call_mtp_fused_loop(
        md,
        torch.zeros((8, 2)),
        torch.zeros(8, dtype=torch.int32),
        torch.zeros((8, 2)),
        keep_padding_mask=False,
    )
    assert build_calls == [(attn_md, 8, state)]
    assert events == ["suspend"]
    assert observed_masks[1] is None
