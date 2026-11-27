# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_DRAFT_VOCAB_K: the Qwen4Exp MTP draft scores K target-vocab rows and maps
its greedy pick to the target id. NOT bitwise by design (draft tokens only). Checks:
flag off binds nothing; the target head/logits stay bit-identical; draft tokens are
always valid target ids inside the K set and equal the restricted argmax (TP-sharded
vocab-shard argmax included); the carry path maps; stacks with the FP8 head; the
packaged ranking; compile key; traced shapes unchanged."""

import gzip
import types
from types import SimpleNamespace as NS
from unittest.mock import patch

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
import torch
import vllm.distributed as vd
from torch import nn
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul
from vllm_torchtpu.models.vllm.qwen4_exp import draft_lm_head as dlh
from vllm_torchtpu.models.vllm.qwen4_exp import draft_vocab as dv
from vllm_torchtpu.spec_decode import shard_argmax

H, V, K, TP = 256, 4096, 1024, 4


def _processor(vocab=V):
    with patch.object(lp_module, "get_current_vllm_config", return_value=NS(model_config=None)):
        return LogitsProcessor(vocab)


class _Head(nn.Module):
    def __init__(self, weight, tp=1, rank=0):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = None
        self.tp_size, self.tp_rank = tp, rank
        self.org_vocab_size = self.org_vocab_size_padded = V
        self.num_embeddings = self.num_embeddings_padded = V
        self.num_embeddings_per_partition, self.embedding_dim = V // tp, H
        self.shard_indices = NS(org_vocab_start_index=rank * (V // tp))
        self.quant_method = UnquantizedEmbeddingMethod()


class _Draft(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.lm_head = head
        self.logits_processor = _processor()

    def compute_logits(self, h):
        return self.logits_processor(self.lm_head, h)


def _write_rank(tmp_path, seed=0):
    g = np.random.default_rng(seed)
    rank = g.permutation(V).astype("<u4")
    p = tmp_path / "rank.u32.gz"
    with gzip.open(p, "wb") as f:
        f.write(rank.tobytes())
    return str(p), rank.astype(np.int64)


@pytest.fixture
def env(monkeypatch, tmp_path):
    path, rank = _write_rank(tmp_path)
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_VOCAB_MAP", path)
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_SHARD_ARGMAX", True)
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_CARRY_SHARD_ARGMAX", True)
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_LMHEAD_FP8", False)
    g = torch.Generator().manual_seed(0)
    w = (torch.randn(V, H, generator=g) * 0.05).to(torch.bfloat16)
    hidden = torch.randn(64, H, generator=g).to(torch.bfloat16)
    return NS(w=w, hidden=hidden, kept=np.sort(rank[:K]))


def _bind(monkeypatch, draft, k):
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_VOCAB_K", k)
    from vllm_torchtpu.models.vllm.qwen4_exp.mtp import Qwen4ExpMTP

    return Qwen4ExpMTP.bind_draft_lm_head(draft)


def _restricted_ref(w, hidden, kept):
    sub = torch.nn.functional.linear(hidden, w[torch.as_tensor(kept)]).float()
    return torch.as_tensor(kept)[sub.argmax(-1)].to(torch.int32)


def test_off_by_default():
    assert envs.environment_variables["VLLM_TPU_DRAFT_VOCAB_K"]() == 0
    assert envs.environment_variables["VLLM_TPU_DRAFT_VOCAB_MAP"]() == ""


def test_flag_off_binds_nothing_bitwise(monkeypatch, env):
    target = _Head(env.w)
    draft = _Draft(target)
    base = shard_argmax.greedy_draft_token(draft, env.hidden)
    logits = draft.compute_logits(env.hidden)
    assert _bind(monkeypatch, draft, 0) is False
    assert draft.lm_head is target and getattr(draft, "draft_vocab_map", None) is None
    assert torch.equal(draft.compute_logits(env.hidden), logits)
    assert torch.equal(shard_argmax.greedy_draft_token(draft, env.hidden), base)


def test_flag_on_target_untouched_tokens_valid(monkeypatch, env):
    target = _Head(env.w)
    draft = _Draft(target)
    lp_target = _processor()
    t0, w0 = lp_target(target, env.hidden), target.weight.detach().clone()
    assert _bind(monkeypatch, draft, K) is True
    assert isinstance(draft.lm_head, dv.TruncatedDraftLMHead)
    assert draft.bf16_lm_head is target and dlh.bf16_lm_head(draft) is target
    assert torch.equal(target.weight, w0) and torch.equal(lp_target(target, env.hidden), t0)
    assert draft.logits_processor.org_vocab_size == K
    assert torch.equal(draft.lm_head.weight, env.w[torch.as_tensor(env.kept)])
    assert torch.equal(draft.draft_vocab_map, torch.as_tensor(env.kept, dtype=torch.int32))
    tok = shard_argmax.greedy_draft_token(draft, env.hidden)
    assert tok.dtype == torch.int32 and tok.shape == (len(env.hidden),)
    assert ((tok >= 0) & (tok < V)).all()
    assert np.isin(tok.numpy(), env.kept).all()
    assert torch.equal(tok, _restricted_ref(env.w, env.hidden, env.kept))


@pytest.mark.parametrize("rank", range(TP))
def test_tp_sharded_shard_argmax_maps_to_restricted_argmax(monkeypatch, env, rank):
    """TP=4: each rank gathers the full head once and keeps its K/4 draft rows; the
    vocab-shard argmax over the K rows + map = the argmax over the K target ids."""
    monkeypatch.setattr(vd, "tensor_model_parallel_all_gather", lambda t, dim: env.w)
    drafts = []
    for r in range(TP):
        d = _Draft(_Head(env.w[r * V // TP:(r + 1) * V // TP], tp=TP, rank=r))
        _bind(monkeypatch, d, K)
        drafts.append(d)
    s = K // TP
    for r, d in enumerate(drafts):
        assert torch.equal(d.lm_head.weight, env.w[torch.as_tensor(env.kept[r * s:(r + 1) * s])])
    cands = []
    for r, d in enumerate(drafts):
        local = d.logits_processor._get_logits(env.hidden, d.lm_head, None, skip_gather=True)
        cands.append(shard_argmax.local_candidates(local, r, K))
    monkeypatch.setattr(shard_argmax, "tensor_model_parallel_all_gather",
                        lambda c, dim: torch.cat(cands, dim=-1))
    monkeypatch.setattr(shard_argmax, "get_tensor_model_parallel_world_size", lambda: TP)
    tok = shard_argmax.greedy_draft_token(drafts[rank], env.hidden)
    assert torch.equal(tok, _restricted_ref(env.w, env.hidden, env.kept))


def test_carry_body_maps_even_without_carry_flag(monkeypatch, env):
    from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

    draft = _Draft(_Head(env.w))
    _bind(monkeypatch, draft, K)
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_CARRY_SHARD_ARGMAX", False)
    me = types.SimpleNamespace(draft_model=draft)
    _, tok = Eagle3Proposer._carry_and_token_body(
        me, torch.arange(80), torch.arange(len(env.hidden)), env.hidden
    )
    assert np.isin(tok.numpy(), env.kept).all()
    assert torch.equal(tok, _restricted_ref(env.w, env.hidden, env.kept))


def test_full_logits_branch_maps(monkeypatch, env):
    """Without the vocab-shard argmax the full (K-wide) logits argmax is mapped too."""
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_SHARD_ARGMAX", False)
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_CARRY_SHARD_ARGMAX", False)
    draft = _Draft(_Head(env.w))
    _bind(monkeypatch, draft, K)
    tok = shard_argmax.greedy_draft_token(draft, env.hidden)
    assert torch.equal(tok, _restricted_ref(env.w, env.hidden, env.kept))


def test_k_must_divide_tp(monkeypatch, env):
    with pytest.raises(ValueError, match="multiple of tp"):
        dv.kept_ids(1001, V, 4, envs.VLLM_TPU_DRAFT_VOCAB_MAP)


def _to_jax(t):
    if t.dtype == torch.float8_e4m3fn:
        return jnp.asarray(t.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn))
    if t.dtype == torch.bfloat16:
        return jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)
    return jnp.asarray(t.numpy())


def _xla_qmm(x, w_q, w_s):
    out = xla_quantized_matmul(_to_jax(x), _to_jax(w_q), _to_jax(w_s))
    return torch.from_numpy(np.asarray(out.astype(jnp.float32))).to(x.dtype)


def test_stacks_with_fp8(monkeypatch, env):
    monkeypatch.setattr(dlh, "quantized_matmul", _xla_qmm)
    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_LMHEAD_FP8", True)
    target = _Head(env.w)
    draft = _Draft(target)
    assert _bind(monkeypatch, draft, K) is True
    assert isinstance(draft.lm_head, dlh.Fp8DraftLMHead)
    assert draft.lm_head.w_q.shape == (H, K)
    assert draft.bf16_lm_head is target  # the MK draft keeps the full bf16 head
    tok = shard_argmax.greedy_draft_token(draft, env.hidden)
    assert np.isin(tok.numpy(), env.kept).all()
    agree = (tok == _restricted_ref(env.w, env.hidden, env.kept)).float().mean().item()
    assert agree >= 0.85


def test_packaged_ranking():
    rank = dv.load_rank()
    assert len(rank) >= 98304 and len(np.unique(rank)) == len(rank)
    assert rank.min() >= 0 and rank.max() < 248320
    for k in (65536, 98304):
        kept = dv.kept_ids(k, 248320, 8)
        assert len(kept) == k and (np.diff(kept) > 0).all()


@pytest.mark.parametrize("rows", [4, 8, 16, 32, 64])
def test_traced_shapes_unchanged(monkeypatch, env, rows):
    """Warmup keys follow the draft programs' input shapes; the greedy pick stays
    int32 [rows], so no compile key is added or removed."""
    draft = _Draft(_Head(env.w))
    ref = shard_argmax.greedy_draft_token(draft, env.hidden[:rows])
    _bind(monkeypatch, draft, K)
    got = shard_argmax.greedy_draft_token(draft, env.hidden[:rows])
    assert (got.shape, got.dtype) == (ref.shape, ref.dtype)


def test_flags_in_compile_key(monkeypatch):
    from vllm_torchtpu.compilation import tpu_compiler

    for name in ("VLLM_TPU_DRAFT_VOCAB_K", "VLLM_TPU_DRAFT_VOCAB_MAP"):
        assert name not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    monkeypatch.delenv("VLLM_TPU_DRAFT_VOCAB_K", raising=False)
    off = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv("VLLM_TPU_DRAFT_VOCAB_K", "65536")
    on = tpu_compiler._tpu_compile_env_factors()
    assert off["VLLM_TPU_DRAFT_VOCAB_K"] == 0 and on["VLLM_TPU_DRAFT_VOCAB_K"] == 65536
    assert {k for k in on if on[k] != off.get(k)} == {"VLLM_TPU_DRAFT_VOCAB_K"}
