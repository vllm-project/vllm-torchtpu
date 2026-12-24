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
"""Unit tests for OPT-D6: MTP5 T=8 loop bucket, fused loop, and FP8 draft lm_head."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter import dp_vocab_parallel
from vllm_torchtpu.spec_decode import draft_lm_head, eagle3, mtp_fused_loop


def _make_mtp_proposer(
    *,
    method: str = "mtp",
    draft_tp: int = 2,
    target_tp: int = 2,
    num_tokens_paddings: list[int] | None = None,
    num_reqs_paddings: list[int] | None = None,
    max_num_reqs: int = 8,
    pcp_mult: int = 1,
    num_speculative_tokens: int = 5,
) -> eagle3.Eagle3Proposer:
    proposer = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    proposer.speculative_config = SimpleNamespace(
        method=method,
        num_speculative_tokens=num_speculative_tokens,
        draft_tensor_parallel_size=draft_tp,
    )
    proposer.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=target_tp),
        compilation_config=SimpleNamespace(
            compile_sizes=list(num_tokens_paddings or [48, 512]),
            inductor_compile_config={},
        ),
    )
    proposer.draft_vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            compile_sizes=list(num_tokens_paddings or [48, 512]),
            inductor_compile_config={},
        ),
    )
    proposer._draft_replicated = draft_tp == 1
    proposer._draft_tp_matches_target = draft_tp == target_tp
    proposer._draft_has_moe_cache = True
    proposer._share_mtp_indices = True
    proposer._mtp_topk_buffers = []
    proposer._mtp_loop_model = None
    proposer._mtp_loop_model_warm = False
    proposer._mtp_fused_loop = None
    proposer._mtp_fused_loop_warm = False
    proposer._mtp_fused_loop_fuses_step0 = False
    proposer._draft_kv_shared = False
    proposer._draft_md_cache = {}
    proposer.draft_model = None
    pcp_mgr = (
        SimpleNamespace(local_compile_token_multiple=pcp_mult) if pcp_mult > 1 else None
    )
    proposer.runner = SimpleNamespace(
        num_tokens_paddings=list(num_tokens_paddings or [48, 512]),
        num_reqs_paddings=list(num_reqs_paddings or [8]),
        max_num_reqs=max_num_reqs,
        pcp_manager=pcp_mgr,
        mesh=None,
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.bfloat16,
        uses_mrope=False,
        _dp_lockstep_enabled=lambda: False,
        _dp_step_max_reqs=max_num_reqs,
        _dp_num_tokens_across_dp=lambda n: n,
    )
    return proposer


def test_mtp_draft_loop_paddings_adds_request_bucket_below_target():
    """With target compile_sizes=[48, 512] and max_num_seqs=8, MTP adds T=8
    for draft loop steps without touching target num_tokens_paddings."""
    proposer = _make_mtp_proposer(
        num_tokens_paddings=[48, 512],
        num_reqs_paddings=[8],
        max_num_reqs=8,
        draft_tp=2,
        target_tp=2,
    )
    assert proposer._draft_loop_paddings() == [8, 48, 512]
    assert proposer._max_loop_bucket() == 8
    assert proposer._loop_bucket(1) == 8
    assert proposer._loop_bucket(8) == 8
    # Target buckets remain untouched.
    assert proposer.runner.num_tokens_paddings == [48, 512]

    loop_cfg = proposer._mtp_loop_vllm_config()
    assert loop_cfg.compilation_config.compile_sizes == [8]
    assert proposer.draft_vllm_config.compilation_config.compile_sizes == [48, 512]


def test_mtp_draft_loop_paddings_respects_alignment_and_method():
    """Unaligned request buckets (odd for TP2, non-multiple for PCP) and
    non-MTP drafts do not add dedicated draft buckets."""
    odd_tp2 = _make_mtp_proposer(
        num_tokens_paddings=[48, 512],
        num_reqs_paddings=[5, 8],
        max_num_reqs=8,
        draft_tp=2,
        target_tp=2,
    )
    assert odd_tp2._draft_loop_paddings() == [8, 48, 512]

    pcp_unaligned = _make_mtp_proposer(
        num_tokens_paddings=[64, 512],
        num_reqs_paddings=[8, 16],
        max_num_reqs=16,
        pcp_mult=16,
    )
    assert pcp_unaligned._draft_loop_paddings() == [16, 64, 512]

    eagle = _make_mtp_proposer(
        method="eagle3",
        num_tokens_paddings=[48, 512],
        num_reqs_paddings=[8],
        max_num_reqs=8,
    )
    assert eagle._draft_loop_paddings() == [48, 512]
    assert eagle._max_loop_bucket() == 48


def test_fused_5step_loop_matches_unfused_exact_parity():
    """_MtpFusedLoop(num_steps=4, fuse_step0_head=True) produces bit-exact
    [p, 5] tokens and identical positions/seq_lens progression vs unfused 5-step."""
    torch.manual_seed(42)
    p, hidden, vocab = 8, 16, 32
    W_emb = torch.randn(vocab, hidden)
    W_step = torch.randn(hidden, hidden) * 0.25
    W_head = torch.randn(vocab, hidden)

    class _ToyMtp(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen_positions: list[torch.Tensor] = []
            self.seen_seq_lens: list[torch.Tensor] = []
            self.seen_step_idx: list[int] = []
            self._active_seq_lens: torch.Tensor | None = None

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            intermediate_tensors=None,
            inputs_embeds=None,
            spec_step_idx: int = 0,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            self.seen_positions.append(positions.clone())
            assert self._active_seq_lens is not None
            self.seen_seq_lens.append(self._active_seq_lens.clone())
            self.seen_step_idx.append(spec_step_idx)
            emb = W_emb[input_ids.long()]
            pos_bias = positions.to(torch.float32).unsqueeze(-1) * 0.01
            sl_bias = self._active_seq_lens.to(torch.float32).unsqueeze(-1) * 0.005
            nxt = torch.tanh(emb + hidden_states @ W_step + pos_bias + sl_bias)
            return nxt, nxt * 0.9

        def compute_logits(self, last_hidden: torch.Tensor) -> torch.Tensor:
            return last_hidden @ W_head.t()

    step0_last_hidden = torch.randn(p, hidden)
    step0_carry_hidden = torch.randn(p, hidden)
    step0_positions = torch.arange(10, 10 + p, dtype=torch.int32)
    step1_seq_lens = torch.arange(20, 20 + p, dtype=torch.int32)

    # Reference unfused 5-step execution.
    ref_mtp = _ToyMtp()
    ref_toks = [
        ref_mtp.compute_logits(step0_last_hidden).argmax(dim=-1).to(torch.int32)
    ]
    cur_pos = step0_positions.clone()
    cur_hidden = step0_carry_hidden.clone()
    cur_sl = step1_seq_lens.clone()
    for step in range(1, 5):
        cur_pos = cur_pos + 1
        if step > 1:
            cur_sl = cur_sl + 1
        ref_mtp._active_seq_lens = cur_sl
        last_h, cur_hidden = ref_mtp.forward(
            ref_toks[-1], cur_pos, cur_hidden, spec_step_idx=step
        )
        ref_toks.append(ref_mtp.compute_logits(last_h).argmax(dim=-1).to(torch.int32))
    expected = torch.stack(ref_toks, dim=1)

    # Fused 5-step loop (step-0 head + steps 1..4 + stack in one program).
    fused_mtp = _ToyMtp()
    fused_sl = step1_seq_lens.clone()
    fused_mtp._active_seq_lens = fused_sl
    fused_loop = mtp_fused_loop._MtpFusedLoop(
        vllm_config=SimpleNamespace(),  # type: ignore[arg-type]
        prefix="test_fused",
        mtp=fused_mtp,
        num_steps=4,
        fuse_step0_head=True,
    )
    actual = fused_loop.forward(
        step0_last_hidden, step0_positions.clone(), step0_carry_hidden.clone(), fused_sl
    )
    assert isinstance(actual, torch.Tensor)
    assert actual.shape == (p, 5)
    assert actual.dtype == torch.int32
    assert torch.equal(actual, expected)
    assert fused_mtp.seen_step_idx == [1, 2, 3, 4]
    for i in range(4):
        assert torch.equal(fused_mtp.seen_positions[i], ref_mtp.seen_positions[i])
        assert torch.equal(fused_mtp.seen_seq_lens[i], ref_mtp.seen_seq_lens[i])

    # Backwards-compatible fuse_step0_head=False mode still returns K-1 tuple.
    legacy_mtp = _ToyMtp()
    legacy_sl = step1_seq_lens.clone()
    legacy_mtp._active_seq_lens = legacy_sl
    legacy_loop = mtp_fused_loop._MtpFusedLoop(
        vllm_config=SimpleNamespace(),  # type: ignore[arg-type]
        prefix="test_legacy",
        mtp=legacy_mtp,
        num_steps=4,
        fuse_step0_head=False,
    )
    legacy_out = legacy_loop.forward(
        ref_toks[0], step0_positions + 1, step0_carry_hidden.clone(), legacy_sl
    )
    assert isinstance(legacy_out, tuple) and len(legacy_out) == 4
    assert torch.equal(torch.stack(list(legacy_out), dim=1), expected[:, 1:])


def test_call_mtp_fused_loop_restores_skip_topk_on_error(monkeypatch):
    """_call_mtp_fused_loop always restores skip_topk=False in finally."""
    proposer = _make_mtp_proposer()
    skip_history: list[bool] = []
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(set_skip_topk=lambda flag: skip_history.append(flag))
    )

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated error")

    proposer._mtp_fused_loop = _boom  # type: ignore[assignment]
    proposer._mtp_fused_loop_warm = True

    def null(*_a, **_k):
        return contextlib.nullcontext()

    monkeypatch.setattr(eagle3, "set_model_tag", null)
    monkeypatch.setattr(eagle3, "set_forward_context", null)
    monkeypatch.setattr(eagle3, "set_vllm_model_wrapper_context", null)
    monkeypatch.setattr(proposer, "_draft_moe_ctx", null)

    with pytest.raises(RuntimeError, match="simulated error"):
        proposer._call_mtp_fused_loop(
            {},
            torch.zeros(8, 16),
            torch.zeros(8, dtype=torch.int32),
            torch.zeros(8, 16),
            torch.ones(8, dtype=torch.int32),
        )
    assert skip_history == [True, False]


class _FakeHead(torch.nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        *,
        org_vocab_size: int,
        vocab_start: int,
        vocab_end: int,
        tp_size: int = 1,
        dp_vocab: bool = False,
        parallel_group=None,
    ) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.bias = None
        self.org_vocab_size = org_vocab_size
        self.num_embeddings = org_vocab_size
        self.tp_size = tp_size
        self.parallel_group = parallel_group
        self.register_buffer(
            "org_vocab_start_index",
            torch.tensor(vocab_start, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "org_vocab_end_index",
            torch.tensor(vocab_end, dtype=torch.int64),
            persistent=False,
        )
        if dp_vocab:
            setattr(self, dp_vocab_parallel.DP_VOCAB_ATTR, True)


class _FakeLogitsProcessor:
    def __init__(self, org_vocab_size: int, scale: float = 1.0) -> None:
        self.org_vocab_size = org_vocab_size
        self.scale = scale
        self.soft_cap = None
        self.logits_as_input = False

    def _apply_head(self, head, hidden, bias):
        out = torch.matmul(hidden, head.weight.t())
        return out + bias if bias is not None else out


def _make_deepseek_like_draft(head: _FakeHead, lp: _FakeLogitsProcessor):
    shared_head = SimpleNamespace(head=head)

    # Callable RMSNorm-like identity with slight scaling.
    class _SharedHead(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = head

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 0.5

    mtp_layer = torch.nn.Module()
    mtp_layer.shared_head = _SharedHead()
    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleDict({"78": mtp_layer})
    inner.num_mtp_layers = 1
    inner.mtp_start_layer_idx = 78
    inner.logits_processor = lp  # type: ignore[assignment]
    draft = torch.nn.Module()
    draft.model = inner
    del shared_head
    return draft


def test_maybe_quantize_draft_lm_head_leaves_target_bf16_untouched(monkeypatch):
    """FP8 draft lm_head stores a private K-major float8_e4m3fn shard on the
    draft model while keeping the shared target lm_head weight untouched BF16."""
    torch.manual_seed(0)
    target_w = torch.randn(64, 32, dtype=torch.bfloat16)
    target_w[0].zero_()  # All-zero row must not produce NaN.
    target_w_orig = target_w.clone()
    head = _FakeHead(target_w, org_vocab_size=64, vocab_start=0, vocab_end=64)
    draft = _make_deepseek_like_draft(head, _FakeLogitsProcessor(64))

    monkeypatch.setattr(draft_lm_head.envs, "TPU_DRAFT_FP8_LM_HEAD", False)
    assert draft_lm_head.maybe_quantize_draft_lm_head(draft) is False
    assert not hasattr(draft, draft_lm_head.DRAFT_FP8_LM_HEAD_ATTR)

    monkeypatch.setattr(draft_lm_head.envs, "TPU_DRAFT_FP8_LM_HEAD", True)
    assert draft_lm_head.maybe_quantize_draft_lm_head(draft) is True
    fp8 = getattr(draft, draft_lm_head.DRAFT_FP8_LM_HEAD_ATTR)
    assert fp8.weight_kn.shape == (32, 64)
    assert fp8.weight_kn.dtype == torch.float8_e4m3fn
    assert fp8.weight_scale.shape == (64,)
    assert fp8.weight_scale.dtype == torch.float32
    assert not torch.isnan(fp8.weight_kn.to(torch.float32)).any()
    assert not torch.isnan(fp8.weight_scale).any()
    # Target head weight is 100% unchanged BF16.
    assert head.weight.dtype == torch.bfloat16
    assert torch.equal(head.weight, target_w_orig)


def test_fp8_draft_lm_head_numerical_and_argmax_parity(monkeypatch):
    """Per-channel FP8 W8A16 draft lm_head achieves high cosine similarity and
    matches BF16 greedy argmax."""
    torch.manual_seed(7)
    rows, hidden, vocab = 8, 256, 512
    w_bf16 = torch.randn(vocab, hidden, dtype=torch.bfloat16) * 0.1
    x = torch.randn(rows, hidden, dtype=torch.bfloat16)
    # Give each row a clear winner so BF16 and FP8 agree on top-1.
    winners = torch.tensor([3, 17, 128, 255, 256, 300, 411, 510], dtype=torch.int32)
    for r, tok in enumerate(winners.tolist()):
        w_bf16[tok] = x[r] * 0.5

    head = _FakeHead(w_bf16, org_vocab_size=vocab, vocab_start=0, vocab_end=vocab)
    lp = _FakeLogitsProcessor(vocab)
    draft = _make_deepseek_like_draft(head, lp)
    monkeypatch.setattr(draft_lm_head.envs, "TPU_DRAFT_FP8_LM_HEAD", True)
    assert draft_lm_head.maybe_quantize_draft_lm_head(draft) is True

    fp8 = getattr(draft, draft_lm_head.DRAFT_FP8_LM_HEAD_ATTR)
    ref_logits = (x * 0.5).to(torch.float32) @ w_bf16.to(torch.float32).t()
    fp8_logits = draft_lm_head._project_draft_head(lp, x * 0.5, head, None, fp8).to(
        torch.float32
    )
    cos = torch.nn.functional.cosine_similarity(
        ref_logits.flatten(), fp8_logits.flatten(), dim=0
    )
    assert cos.item() > 0.998

    top = draft_lm_head.draft_top_tokens(draft, x)
    assert top is not None
    assert top.dtype == torch.int32
    assert torch.equal(top, winners)


@pytest.mark.parametrize("use_fp8", [False, True])
def test_tp_vocab_parallel_draft_top_tokens_matches_full_argmax_and_ties(
    monkeypatch, use_fp8
):
    """TP=2 vocab-parallel draft argmax matches full-vocab argmax including
    padding masking and lowest-id tie breaking for both BF16 and FP8 heads."""
    import vllm.distributed as vdist

    torch.manual_seed(11)
    org_vocab, shard_size, hidden, rows = 30, 16, 64, 6
    # Full weight [32, hidden] where rows 30, 31 are huge padding values that
    # must be masked out.
    w_full = torch.randn(32, hidden, dtype=torch.bfloat16) * 0.05
    w_full[30:] = 100.0
    x = torch.randn(rows, hidden, dtype=torch.bfloat16)
    # Row 0: clear winner on rank 0 (id 4). Row 1: clear winner on rank 1 (id 22).
    # Row 2: exact tie between rank 0 (id 5) and rank 1 (id 21) -> must pick 5.
    w_full[4] = x[0]
    w_full[22] = x[1]
    w_full[5] = x[2]
    w_full[21] = x[2]

    lp = _FakeLogitsProcessor(org_vocab)
    head0 = _FakeHead(
        w_full[:shard_size].clone(),
        org_vocab_size=org_vocab,
        vocab_start=0,
        vocab_end=shard_size,
        tp_size=2,
    )
    head1 = _FakeHead(
        w_full[shard_size:].clone(),
        org_vocab_size=org_vocab,
        vocab_start=shard_size,
        vocab_end=org_vocab,
        tp_size=2,
    )
    draft0 = _make_deepseek_like_draft(head0, lp)
    draft1 = _make_deepseek_like_draft(head1, lp)
    monkeypatch.setattr(draft_lm_head.envs, "TPU_DRAFT_FP8_LM_HEAD", use_fp8)
    draft_lm_head.maybe_quantize_draft_lm_head(draft0)
    draft_lm_head.maybe_quantize_draft_lm_head(draft1)

    # Simulate 2-rank TP all-gather by running each rank's local shard first.
    captured_pairs: list[torch.Tensor] = []

    def _run_two_ranks() -> tuple[torch.Tensor, torch.Tensor]:
        def _fake_ag_record(pair: torch.Tensor, dim: int = -1) -> torch.Tensor:
            captured_pairs.append(pair.clone())
            # Placeholder until both ranks' pairs are collected.
            return torch.cat([pair, pair], dim=dim)

        monkeypatch.setattr(vdist, "tensor_model_parallel_all_gather", _fake_ag_record)
        draft_lm_head.draft_top_tokens(draft0, x)
        draft_lm_head.draft_top_tokens(draft1, x)
        gathered = torch.cat(captured_pairs, dim=-1)
        monkeypatch.setattr(
            vdist, "tensor_model_parallel_all_gather", lambda _p, dim=-1: gathered
        )
        out0 = draft_lm_head.draft_top_tokens(draft0, x)
        out1 = draft_lm_head.draft_top_tokens(draft1, x)
        assert out0 is not None and out1 is not None
        return out0, out1

    out0, out1 = _run_two_ranks()
    assert torch.equal(out0, out1)
    assert out0[0].item() == 4
    assert out0[1].item() == 22
    assert out0[2].item() == 5  # Lowest id wins tie!
    assert (out0 < org_vocab).all()  # Padding cols 30, 31 masked out!
    if not use_fp8:
        ref_logits = (x * 0.5) @ w_full[:org_vocab].t()
        expected = ref_logits.argmax(dim=-1).to(torch.int32)
        assert torch.equal(out0, expected)


def test_dp_vocab_parallel_allows_language_model_only():
    """dp_vocab_parallel admits multimodal checkpoints served with
    --language-model-only (e.g. GlmLoopForConditionalGeneration)."""
    pc = SimpleNamespace(
        data_parallel_size=4,
        enable_expert_parallel=True,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=2,
    )
    cfg_mm = SimpleNamespace(
        parallel_config=pc,
        lora_config=None,
        model_config=SimpleNamespace(
            runner_type="generate",
            is_multimodal_model=True,
            multimodal_config=SimpleNamespace(language_model_only=False),
        ),
    )
    assert dp_vocab_parallel._ineligible_reason(cfg_mm) is not None  # type: ignore[arg-type]

    cfg_lm_only = SimpleNamespace(
        parallel_config=pc,
        lora_config=None,
        model_config=SimpleNamespace(
            runner_type="generate",
            is_multimodal_model=True,
            multimodal_config=SimpleNamespace(language_model_only=True),
        ),
    )
    assert dp_vocab_parallel._ineligible_reason(cfg_lm_only) is None  # type: ignore[arg-type]


def test_async_scheduling_with_fused_5step_loop_and_cached_h2d():
    """OPT-D3 (async scheduling + H2D reuse cache) composes cleanly with
    OPT-D6 (T=8 loop bucket + fuse_step0_head 5-step loop)."""
    proposer = _make_mtp_proposer(
        num_tokens_paddings=[48, 512],
        num_reqs_paddings=[8],
        max_num_reqs=8,
        num_speculative_tokens=5,
    )
    runner = proposer.runner
    runner.num_reqs_max_model_len = 8
    runner.num_reqs_most_model_len = 8
    runner._h2d_reuse = {}
    upload_calls: list[str] = []

    def _upload_unless_unchanged(
        name: str, host: torch.Tensor, *, non_blocking: bool = True
    ) -> torch.Tensor:
        key = (host.dtype, tuple(host.shape), host.numpy().tobytes())
        prev = runner._h2d_reuse.get(name)
        if prev is not None and prev[0] == key:
            return prev[1]
        upload_calls.append(name)
        dev = host.clone()
        runner._h2d_reuse[name] = (key, dev)
        return dev

    runner._upload_unless_unchanged = _upload_unless_unchanged

    chunk = SimpleNamespace(
        num_reqs=6,
        attn_ctx=SimpleNamespace(use_max_model_len=True),
    )
    # Async scheduling passes a device tensor for num_rejected (shape [8]).
    rejected_dev = torch.tensor([1, 0, 2, 0, 1, 0, 0, 0], dtype=torch.int32)
    li1 = proposer._chunk_loop_inputs(chunk, rejected_dev)  # type: ignore[arg-type]
    li2 = proposer._chunk_loop_inputs(chunk, rejected_dev)  # type: ignore[arg-type]
    assert li1.rejected_dev is not None
    assert torch.equal(li1.rejected_dev, rejected_dev)
    assert li1.query_start_loc is li2.query_start_loc
    assert li1.request_distribution is li2.request_distribution
    assert upload_calls == ["eagle3_loop_qsl", "eagle3_loop_req_dist"]

    # _seed_overrides with empty discard_set hits the H2D cache on repeat calls.
    rows = torch.arange(8).numpy()
    ov1 = proposer._seed_overrides(None, [], 0, rows, set())
    ov2 = proposer._seed_overrides(None, [], 0, rows, set())
    assert ov1 is ov2
    assert upload_calls == [
        "eagle3_loop_qsl",
        "eagle3_loop_req_dist",
        "eagle3_seed_overrides",
    ]
