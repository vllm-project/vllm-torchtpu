# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 v2 CED with prefix caching through SWA bounded replay.

The scheduler resumes a prefix hit at its replay start (the hit minus the SWA
window). The model must bound SWA visibility by that start and leave the
prefix-cached KV of the replayed tokens untouched; the runner keeps the start
per request.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.models.vllm.deepseek_v41.v2 import attention as v2_attn
from vllm_torchtpu.models.vllm.deepseek_v41.v2.ced import (
    decoder_buckets,
    plan_decoder_replay,
    prefix_replay_enabled,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

WINDOW = 128


@pytest.mark.parametrize("local_rows,peer_rows", [(0, 128), (128, 0), (0, 0)])
def test_dp_decoder_bucket_preserves_empty_local_plan(
    monkeypatch, local_rows, peer_rows
):
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import ced

    group = SimpleNamespace(world_size=8, cpu_group=object())
    monkeypatch.setattr(ced, "get_dp_group", lambda: group)

    def reduce(count, op, group, async_op):
        assert async_op
        count.fill_(max(local_rows, peer_rows))
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    plan = ced.DecoderReplayPlan(
        tuple(range(local_rows)), (0, local_rows), (65536,), local_rows
    )
    coordinated = ced.start_decoder_replay_coordination(plan, 8192)()
    assert coordinated.padded_num_tokens == max(local_rows, peer_rows)
    assert coordinated.indices == plan.indices
    assert coordinated.query_start_loc == plan.query_start_loc


@pytest.mark.parametrize(
    "local_vote,peer_vote,peer_tokens,expected",
    [
        (True, True, 16, True),  # every rank fuses at the same token bucket
        (True, False, 16, False),  # a peer vetoes
        (False, True, 16, False),  # this rank vetoes
        (True, True, 32, False),  # a peer runs another token bucket
    ],
)
def test_dp_fused_decode_needs_every_vote_and_one_bucket(
    monkeypatch, local_vote, peer_vote, peer_tokens, expected
):
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import ced

    group = SimpleNamespace(world_size=8, cpu_group=object())
    monkeypatch.setattr(ced, "get_dp_group", lambda: group)

    def reduce(count, op, group, async_op):
        peer = torch.tensor(
            [peer_tokens, int(not peer_vote), peer_tokens, -peer_tokens]
        )
        count.copy_(torch.maximum(count, peer))
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    plan = ced.DecoderReplayPlan(tuple(range(6)), (0, 6), (0,), 16)
    coordinated = ced.start_decoder_replay_coordination(plan, 16, fuse=local_vote)()
    assert coordinated.fused is expected
    assert coordinated.padded_num_tokens == max(16, peer_tokens)


@pytest.mark.parametrize(
    "decode_only_rows,num_tokens,expected,fused",
    [
        (6, 16, 16, True),  # steady decode: the token bucket is the decoder's
        (40, 64, 64, True),
        (6, 64, 16, False),  # decoder bucket below the token bucket
        (40, 128, 64, False),  # token bucket the fused program has no size for
        (0, 16, 0, False),  # no rank decodes
    ],
)
def test_dp_decoder_bucket_from_decode_only_rows(
    monkeypatch, decode_only_rows, num_tokens, expected, fused
):
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import ced

    group = SimpleNamespace(world_size=8, cpu_group=object())
    monkeypatch.setattr(ced, "get_dp_group", lambda: group)

    def reduce(*args, **kwargs):
        raise AssertionError("a decode-only step needs no decoder-bucket all-reduce")

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    plan = ced.DecoderReplayPlan((0, 1, 2, 3, 4, 5), (0, 6), (0,), 16)
    coordinated = ced.start_decoder_replay_coordination(
        plan,
        num_tokens,
        fuse=True,
        compile_sizes=(16, 32, 64, 128),
        fused_sizes=(16, 32, 64),
        decode_only_rows=decode_only_rows,
    )()
    assert coordinated.padded_num_tokens == expected
    assert coordinated.fused is fused
    assert coordinated.indices == plan.indices
    with pytest.raises(ValueError, match="replay plan"):
        ced.start_decoder_replay_coordination(
            None, 64, compile_sizes=(16,), decode_only_rows=6
        )
    # Without identity replay no rank votes to fuse and no size is offered.
    split = ced.start_decoder_replay_coordination(
        plan,
        16,
        fuse=False,
        compile_sizes=(16,),
        fused_sizes=(),
        decode_only_rows=6,
    )()
    assert split.padded_num_tokens == 16 and not split.fused
    with pytest.raises(RuntimeError, match="in place"):
        ced.start_decoder_replay_coordination(
            plan,
            16,
            fuse=False,
            compile_sizes=(16,),
            fused_sizes=(16,),
            decode_only_rows=6,
        )


def _plan_metadata(bounds, lengths, prompts, hits=None):
    return SimpleNamespace(
        query_start_loc_cpu=tuple(bounds),
        seq_lens_cpu=tuple(lengths),
        prompt_lens_cpu=tuple(prompts),
        replay_starts_cpu=None if hits is None else tuple(hits),
    )


def test_plan_without_hits_keeps_prompt_tail():
    # One 1024-token prompt in one chunk: the decoder runs the last window.
    plan = plan_decoder_replay(
        _plan_metadata([0, 1024], [1024], [1024]), WINDOW, 1024, ()
    )
    assert plan.replay_starts == (1024 - WINDOW,)
    assert plan.indices == tuple(range(1024 - WINDOW, 1024))


def test_plan_fresh_hit_resumes_inside_the_scheduled_chunk():
    # A 1024-token prompt hit at 640 resumes at 512. The decoder still starts
    # at the prompt tail, which the scheduled chunk [512, 1024) covers.
    metadata = _plan_metadata([0, 512], [1024], [1024], hits=[512])
    plan = plan_decoder_replay(metadata, WINDOW, 512, ())
    assert plan.replay_starts == (1024 - WINDOW,)
    assert plan.indices == tuple(range(512 - WINDOW, 512))


def test_plan_resumed_hit_past_the_prompt_bounds_the_decoder():
    # A preempted request (prompt 256, 1000 tokens so far) resumes at 768:
    # no decoder SWA row exists below it.
    metadata = _plan_metadata([0, 232], [1000], [256], hits=[768])
    plan = plan_decoder_replay(metadata, WINDOW, 256, ())
    assert plan.replay_starts == (768,)
    assert plan.indices == tuple(range(232))


@pytest.mark.parametrize("num_tokens", [16, 144, 512, 1024])
def test_plan_picks_a_warmed_decoder_bucket(num_tokens):
    # Warmup compiles the replay glue for decoder_buckets(num_tokens) only.
    sizes = (16, 32, 64, 128, 144, 256, 512, 1024, 2048)
    buckets = decoder_buckets(num_tokens, sizes)
    assert buckets == [n for n in sizes if n <= num_tokens]
    for kept in range(1, num_tokens + 1):
        metadata = _plan_metadata([0, kept], [kept], [kept])
        plan = plan_decoder_replay(metadata, kept, num_tokens, sizes)
        assert len(plan.indices) == kept
        assert plan.padded_num_tokens == min(n for n in buckets if n >= kept)


def test_plan_rejects_mismatched_hits():
    metadata = _plan_metadata([0, 4, 8], [4, 8], [4, 8], hits=[0])
    with pytest.raises(ValueError, match="Invalid decoder replay"):
        plan_decoder_replay(metadata, WINDOW, 8, ())


def test_replayed_marks_only_the_hit_window():
    # Two requests: the first resumes at 256 (tokens 256..300 scheduled),
    # the second has no hit (replay start 0).
    positions = torch.cat((torch.arange(256, 400), torch.arange(0, 16)))
    metadata = SimpleNamespace(query_start_loc=torch.tensor([0, 144, 160]))
    replayed = v2_attn._replayed(metadata, positions, torch.tensor([256, 0]), WINDOW)
    expected = torch.cat(
        (
            torch.arange(256, 400) < 256 + WINDOW,
            torch.zeros(16, dtype=torch.bool),
        )
    )
    assert torch.equal(replayed, expected)


@pytest.mark.parametrize(
    "ced,caching,bounded,pcp,expected",
    [
        (True, True, True, 1, True),
        (False, True, True, 1, True),
        (True, False, True, 1, False),
        (True, True, False, 1, False),
        (True, True, True, 2, False),
    ],
)
def test_prefix_replay_enabled(monkeypatch, ced, caching, bounded, pcp, expected):
    monkeypatch.setattr(envs, "TPU_DEEPSEEK_V41_CED", ced, raising=False)
    config = SimpleNamespace(
        additional_config={},
        engram_config=None,
        cache_config=SimpleNamespace(
            enable_prefix_caching=caching, swa_bounded_replay=bounded
        ),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
    )
    assert prefix_replay_enabled(config) is expected


def _runner(replay_tokens=WINDOW):
    runner = object.__new__(TPUModelRunner)
    spec = SimpleNamespace(prefix_replay_tokens=replay_tokens)
    runner.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]
    )
    runner._replay_starts = {}
    return runner


def _scheduler_output(new=(), cached=(), resumed=()):
    return SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(req_id=r, replay_start=s, num_computed_tokens=s)
            for r, s in new
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[r for r, _ in cached],
            num_computed_tokens=[n for _, n in cached],
            resumed_req_ids=set(resumed),
        ),
    )


def test_record_replay_starts_for_new_and_resumed_requests():
    runner = _runner()
    output = _scheduler_output(
        new=[("hit", 512), ("cold", 0)],
        cached=[("running", 900), ("resumed", 768), ("resumed_cold", 0)],
        resumed=["resumed", "resumed_cold"],
    )
    runner._record_replay_starts(output)
    assert runner._replay_starts == {"hit": 512, "resumed": 768}


def test_record_replay_starts_is_off_without_a_replay_group():
    runner = _runner(replay_tokens=0)
    runner._record_replay_starts(_scheduler_output(new=[("hit", 512)]))
    assert runner._replay_starts == {}


def test_prefix_replay_tokens_follow_the_kv_cache_config():
    runner = _runner()
    assert runner._prefix_replay_tokens() == WINDOW
    assert runner._prefix_replay_tokens() == WINDOW
    runner.kv_cache_config = _runner(replay_tokens=0).kv_cache_config
    assert runner._prefix_replay_tokens() == 0


class _Buffer:
    def __init__(self, rows, depth):
        self.np = np.zeros((rows, depth), dtype=np.int64)


def test_lookback_reads_committed_tokens_on_a_replayed_admission():
    runner = _runner()
    runner.device = torch.device("cpu")
    runner._unfenced_h2d_sources = []
    runner._registered_h2d_sources = set()
    runner.lookback_token_ids = _Buffer(rows=3, depth=2)
    tokens = np.arange(1000, dtype=np.int64)[None, :].repeat(3, axis=0)
    runner.input_batch = SimpleNamespace(
        req_ids=["resumed", "later", "fresh"],
        num_computed_tokens_cpu=np.array([768, 800, 512]),
        num_prompt_tokens=np.array([256, 256, 1024]),
        num_tokens_no_spec=np.array([1000, 1000, 1024]),
        token_ids_cpu=tokens,
    )
    # "later" resumed at 768 earlier, so this step is not its admission.
    runner._replay_starts = {"resumed": 768, "later": 768, "fresh": 512}
    ids = runner._prepare_lookback_token_ids(3)
    assert ids[0].tolist() == [767, 766]
    # Generated positions on later steps may hold async placeholders.
    assert ids[1].tolist() == [-1, -1]
    assert ids[2].tolist() == [511, 510]


def test_lookback_decode_batch_reuses_the_cleared_table():
    runner = _runner()
    runner.device = torch.device("cpu")
    runner._unfenced_h2d_sources = []
    runner._registered_h2d_sources = set()
    runner.lookback_token_ids = _Buffer(rows=3, depth=2)
    computed = np.array([300, 258, 0])
    runner.input_batch = SimpleNamespace(
        req_ids=["a", "b"],
        num_computed_tokens_cpu=computed,
        num_prompt_tokens=np.array([256, 256, 0]),
        num_tokens_no_spec=np.array([301, 259, 0]),
        token_ids_cpu=np.arange(1000, dtype=np.int64)[None, :].repeat(3, axis=0),
    )
    runner._replay_starts = {"a": 0}
    cleared = runner._prepare_lookback_token_ids(2)
    assert cleared.tolist() == [[-1, -1]] * 3
    assert runner._prepare_lookback_token_ids(2) is cleared
    # One token earlier, "b"'s window reaches the last prompt token.
    computed[1] = 257
    assert runner._prepare_lookback_token_ids(2).tolist() == [
        [-1, -1],
        [-1, 255],
        [-1, -1],
    ]
    computed[1] = 258
    again = runner._prepare_lookback_token_ids(2)
    assert again is not cleared and again.tolist() == [[-1, -1]] * 3
    # A replayed admission step reads its committed tokens.
    runner._replay_starts["a"] = 300
    assert runner._prepare_lookback_token_ids(2)[0].tolist() == [299, 298]


def test_replay_plan_tensors_upload_once_per_plan():
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import model as v2_model
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.ced import DecoderReplayPlan

    positions = torch.arange(16, dtype=torch.int64)
    decode = DecoderReplayPlan((0, 1, 2, 3, 4, 5), (0, 6), (65536,), 16)
    reuse: dict = {}
    placement, gather = v2_model._replay_rows(decode, positions, reuse)
    assert placement.tolist() == [0, 1, 2, 3, 4, 5] + [16] * 10
    assert gather.tolist() == [0, 1, 2, 3, 4, 5] + [15] * 10
    bounds, starts, padding = v2_model._replay_bounds(decode, positions, reuse)
    assert bounds.dtype == torch.int32 and bounds.tolist() == [0, 6]
    assert starts.dtype == positions.dtype and starts.tolist() == [65536]
    assert padding.tolist() == [False] * 6 + [True] * 10

    # The next step of the same batch reuses every tensor.
    again = DecoderReplayPlan((0, 1, 2, 3, 4, 5), (0, 6), (65536,), 16)
    assert v2_model._replay_rows(again, positions, reuse)[0] is placement
    assert v2_model._replay_bounds(again, positions, reuse)[0] is bounds

    # A changed plan uploads its own.
    grown = DecoderReplayPlan(tuple(range(12)), (0, 6, 12), (65536, 0), 16)
    assert v2_model._replay_rows(grown, positions, reuse)[0] is not placement
    bounds2, starts2, padding2 = v2_model._replay_bounds(grown, positions, reuse)
    assert bounds2.tolist() == [0, 6, 12] and starts2.tolist() == [65536, 0]
    assert padding2.tolist() == [False] * 12 + [True] * 4


def test_plan_ignores_empty_padded_request_slots():
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import ced

    live = _plan_metadata((0, 6, 7), (100006, 501), (90000, 600))
    padded = _plan_metadata(
        (0, 6, 7) + (7,) * 61, (100006, 501) + (0,) * 61, (90000, 600) + (0,) * 61
    )
    short = ced.plan_decoder_replay(live, 128, 16, (16, 32))
    plan = ced.plan_decoder_replay(padded, 128, 16, (16, 32))
    assert plan.indices == short.indices == (0, 1, 2, 3, 4, 5, 6)
    assert plan.query_start_loc == short.query_start_loc + (7,) * 61
    assert plan.replay_starts == short.replay_starts + (0,) * 61
    assert plan.padded_num_tokens == short.padded_num_tokens == 16


@dataclass(frozen=True)
class _Context:
    additional_kwargs: dict


def _fused_head_owner(with_head=True):
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.model import DeepseekV41Model

    head_stage = SimpleNamespace(target_heads=object(), verify_draft_tokens=5)
    owner = SimpleNamespace(
        encoder_tail_decoder_head_stage=head_stage if with_head else None,
        _fused_decode_sizes=frozenset({16, 32}),
        _zero_target_head_inputs={},
    )
    for name in (
        "_fused_target_head_inputs",
        "_warmup_target_head_inputs",
        "fused_target_head_sizes",
        "_fused_target_head_buckets",
        "set_target_heads",
    ):
        setattr(owner, name, getattr(DeepseekV41Model, name).__get__(owner))
    return owner


def test_fused_target_head_serves_the_runner_inputs_only():
    """A serving step runs the fused head program only with the runner's
    FUSED_TARGET_HEAD_KEY inputs (else the plain program); warmup compiles it
    on cached zero rows."""
    from vllm_torchtpu.platforms.tpu_platform import FUSED_TARGET_HEAD_KEY

    owner = _fused_head_owner()
    positions = torch.zeros(16, dtype=torch.int64)
    runner_inputs = (torch.zeros(16), torch.zeros(2, 16), torch.zeros(16), None)
    context = _Context({FUSED_TARGET_HEAD_KEY: runner_inputs, "x": 1})
    assert owner._fused_target_head_inputs(context, positions) is runner_inputs
    with pytest.raises(ValueError):
        owner._fused_target_head_inputs(context, torch.zeros(32))
    bare = _Context({"x": 1})
    assert owner._fused_target_head_inputs(bare, positions) is None
    zeros = owner._warmup_target_head_inputs(positions)
    shapes = [
        (16,),
        (2, 16),
        (16,),
        (1, 2),
        (8,),
        (16,),
        (8,),
        (16,),
        (16,),
        (4,),
        (5,),
    ]
    assert [tuple(t.shape) for t in zeros] == shapes
    assert zeros[7].dtype == torch.int64 and zeros[10].dtype == torch.float32
    assert not any(t.any() for t in zeros) and len({id(t) for t in zeros}) == 11
    assert owner._warmup_target_head_inputs(positions) is zeros
    plain = _fused_head_owner(with_head=False)
    with pytest.raises(RuntimeError):
        plain._fused_target_head_inputs(context, positions)


def test_fused_target_head_needs_built_heads_for_every_fused_bucket():
    owner = _fused_head_owner()
    stage = owner.encoder_tail_decoder_head_stage
    stage.target_heads = None
    assert owner.fused_target_head_sizes() == frozenset()
    heads = SimpleNamespace(world=8, supports_target_rows=lambda rows: rows <= 32)
    owner.set_target_heads(heads)
    assert stage.target_heads is heads
    # The smallest fused bucket only: one head executable.
    assert owner.fused_target_head_sizes() == frozenset({16})
    # Only the head's bucket must be supported.
    owner = _fused_head_owner()
    owner._fused_decode_sizes = frozenset({16, 32, 64})
    owner.set_target_heads(heads)
    assert owner.fused_target_head_sizes() == frozenset({16})
    owner = _fused_head_owner()
    narrow = SimpleNamespace(world=8, supports_target_rows=lambda rows: rows < 16)
    owner.set_target_heads(narrow)
    assert owner.encoder_tail_decoder_head_stage is None
    assert owner.fused_target_head_sizes() == frozenset()


def test_target_row_samples_skip_each_rows_draft():
    """The rows the fused head samples are the selected rows, unpadded; a
    row's excluded token is its draft slot's token."""
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.vocab_parallel import (
        VocabParallelHeads,
    )

    seen = {}

    def target_samples(selected, params, state):
        seen.update(selected=selected, params=params)
        return torch.arange(selected.shape[0], dtype=torch.int32)[
            :, None
        ] + 50, state + 1

    heads = SimpleNamespace(target_samples=target_samples)
    hidden = torch.arange(8, dtype=torch.float32)[:, None].repeat(1, 3)
    indices = torch.tensor([6, 4, 2], dtype=torch.int32)
    temperature_bits = torch.tensor([1.0, 0.5, 0.0]).view(torch.int32)
    row_params = torch.stack([temperature_bits, torch.tensor([1, -1, 0])]).int()
    drafts = torch.tensor([90, 91, 92], dtype=torch.int32)
    state = torch.zeros(1, 2, dtype=torch.int32)
    tokens, next_state = VocabParallelHeads.target_row_samples(
        heads, hidden, indices, row_params, drafts, state
    )
    assert tokens.tolist() == [50, 51, 52] and next_state.tolist() == [[1, 1]]
    assert seen["selected"][:, 0].tolist() == [6.0, 4.0, 2.0]
    assert seen["params"][:, 1].tolist() == [91, -1, 90]
    assert seen["params"][:, 0].tolist() == temperature_bits.tolist()


def test_fused_head_program_traces_one_graph_for_every_bucket():
    """The head's row inputs are stage arguments whose row dims the stage
    wrapper marks dynamic: one trace with the token count's symbol serves
    every bucket, nothing specializes it, and each bucket samples its own
    rows (a forward-context input would bake the first bucket's rows)."""
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.model import (
        DeepseekV41EncoderTailDecoderHeadStage,
    )
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.vocab_parallel import (
        VocabParallelHeads,
    )
    from vllm_torchtpu.platforms.tpu_platform import zero_target_head_inputs

    def target_samples(selected, params, state):
        return selected[:, :1].to(torch.int32) + params[:, :1], state + 1

    heads = SimpleNamespace(target_samples=target_samples)
    heads.target_row_samples = lambda *a: VocabParallelHeads.target_row_samples(
        heads, *a
    )

    def forward_stage(input_ids, positions, _, embeds, **kwargs):
        if kwargs["stage"] == "encoder_tail":
            return embeds + 1, kwargs["encoder_pre_mix"]
        return embeds * 2

    stage = SimpleNamespace(
        owner=SimpleNamespace(
            _forward_stage=forward_stage,
            _write_draft_context_kv=lambda output, positions: None,
        ),
        target_heads=heads,
        verify_draft_tokens=5,
    )
    forward = DeepseekV41EncoderTailDecoderHeadStage.forward.__get__(stage)
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(forward, backend=backend, fullgraph=True)
    row_dims = {7: 0, 8: 1, 9: 0, 12: 0, 14: 0, 15: 0}

    def call(n):
        hidden = torch.arange(n * 4, dtype=torch.float32).view(n, 4)
        tail = [torch.zeros(n, dtype=torch.int64)] * 2 + [hidden] * 5
        head = list(zero_target_head_inputs(n, 5, "cpu"))
        head[0] = torch.arange(n, dtype=torch.int32).flip(0)
        args = [t[:] for t in tail + head]
        for i in (0, 1, 2, 3, 4, 5, 6):
            torch._dynamo.mark_dynamic(args[i], 0)
        for i, dim in row_dims.items():
            torch._dynamo.mark_dynamic(args[i], dim)
        return compiled(*args)

    for n in (16, 32, 64):
        output, tokens, state, selected, verify_state = call(n)
        assert tokens.shape == (n,) and selected.shape == (8, 6)
        # Row i samples hidden row n-1-i: (2 * (4 * (n-1-i) + 1)).
        assert tokens.tolist() == [8 * (n - 1 - i) + 2 for i in range(n)]
    assert len(graphs) == 1


def _context_kv_owner(fused_sizes=frozenset({16, 32})):
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.model import DeepseekV41Model

    owner = SimpleNamespace(
        _fused_decode_sizes=fused_sizes,
        _draft_context_kv=None,
        _draft_context_kv_written=False,
    )
    for name in (
        "set_draft_context_kv",
        "_write_draft_context_kv",
        "take_draft_context_kv_written",
    ):
        setattr(owner, name, getattr(DeepseekV41Model, name).__get__(owner))
    return owner


def test_fused_program_writes_the_draft_context_kv_from_its_aux_states(monkeypatch):
    """The fused stages hand the drafter's write their aux hidden states, their
    positions and the step's metadata of the draft KV layers, in order."""
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import model as v2_model

    monkeypatch.setattr(
        v2_model.upstream, "get_tensor_model_parallel_world_size", lambda: 1
    )
    owner = _context_kv_owner()
    calls = []
    assert owner.set_draft_context_kv(
        lambda *args: calls.append(args), ["draft.1", "draft.0"]
    )
    metadata = {"draft.0": "md0", "draft.1": "md1", "target.0": "mdt"}
    monkeypatch.setattr(
        v2_model.upstream,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=metadata),
    )
    aux = [torch.ones(16, 2)]
    positions = torch.arange(16)
    owner._write_draft_context_kv((torch.zeros(16, 4), aux), positions)
    assert calls == [(aux, positions, ("md1", "md0"))]
    with pytest.raises(AssertionError, match="aux hidden states"):
        owner._write_draft_context_kv(torch.zeros(16, 4), positions)
    del metadata["draft.0"]
    with pytest.raises(RuntimeError, match="draft.0"):
        owner._write_draft_context_kv((torch.zeros(16, 4), aux), positions)
    # The flag is read once.
    owner._draft_context_kv_written = True
    assert owner.take_draft_context_kv_written()
    assert not owner.take_draft_context_kv_written()


def test_fused_program_declines_the_context_kv_without_a_plain_tp1_fused_stage(
    monkeypatch,
):
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import model as v2_model

    monkeypatch.setattr(
        v2_model.upstream, "get_tensor_model_parallel_world_size", lambda: 1
    )
    owner = _context_kv_owner(fused_sizes=frozenset())
    assert not owner.set_draft_context_kv(lambda *a: None, ["d"])
    owner = _context_kv_owner()
    monkeypatch.setattr(
        envs, "TPU_DEEPSEEK_V41_FUSED_DRAFT_CONTEXT_KV", False, raising=False
    )
    assert not owner.set_draft_context_kv(lambda *a: None, ["d"])
    monkeypatch.setattr(
        envs, "TPU_DEEPSEEK_V41_FUSED_DRAFT_CONTEXT_KV", True, raising=False
    )
    monkeypatch.setattr(
        v2_model.upstream, "get_tensor_model_parallel_world_size", lambda: 2
    )
    assert not owner.set_draft_context_kv(lambda *a: None, ["d"])
    monkeypatch.setattr(
        v2_model.upstream, "get_tensor_model_parallel_world_size", lambda: 1
    )
    assert not owner.set_draft_context_kv(lambda *a: None, ["d", None])
    assert owner._draft_context_kv is None
    owner._write_draft_context_kv((None, []), torch.zeros(1))  # no write: no-op
