# SPDX-License-Identifier: Apache-2.0
"""MK draft head options (VLLM_TPU_MK_DRAFT_HEAD_FP8 / VLLM_TPU_MK_DRAFT_HEAD_VOCAB).

Flags off: the draft kernel packs the shared full-vocab bf16 head, the tail spec has no
FP8 head and the greedy gather is the base program. Flags on: the FP8 head adds its
per-column scales to the smalls; the K-row head maps the kernel's pick to a target id;
the greedy pick gathers only the (max, index) lanes (same tokens).
Run: JAX_PLATFORMS=cpu pytest <this>
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

from types import SimpleNamespace as NS  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402
from torch import nn  # noqa: E402

from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.megakernel.models import qwen38  # noqa: E402
from vllm_torchtpu.megakernel.wholestep.tail import LM_SCALE, GreedyHead  # noqa: E402
from vllm_torchtpu.megakernel_runtime import qwen38_draft as qd  # noqa: E402


def _greedy_head(spec) -> GreedyHead:
    for slot in spec.layer_type.slots:
        for b in (slot, getattr(slot, "inner", None)):
            if isinstance(b, GreedyHead):
                return b
    raise AssertionError("no GreedyHead slot")


def _smalls_names(spec, B=16):
    from vllm_torchtpu.megakernel.exec_spec import ExecSpec
    from vllm_torchtpu.megakernel_runtime.qwen38_wholestep_call import wholestep_tiles

    ex = ExecSpec(R=2, B=B, T=1, ctx=128, tiles=wholestep_tiles(B, 2048))
    return [f.name for f in _greedy_head(spec).smalls(qwen38.FULL, ex)]


def test_draft_spec_head_off_is_bf16_and_on_is_fp8():
    G = qwen38.FULL
    base = qd.draft_spec(G, 2, budget=64, max_groups=2048, vocab_shard=1024)
    same = qd.draft_spec(G, 2, budget=64, max_groups=2048, vocab_shard=1024, head_fp8=False)
    fp8 = qd.draft_spec(G, 2, budget=64, max_groups=2048, vocab_shard=1024, head_fp8=True)
    assert _greedy_head(base).fp8 is False and _greedy_head(same).fp8 is False
    assert _greedy_head(fp8).fp8 is True
    assert LM_SCALE not in _smalls_names(base)
    assert LM_SCALE in _smalls_names(fp8)


def test_pair_lanes_greedy_matches_full_rows():
    R, M = 8, 16
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    rng = np.random.default_rng(1)
    top = rng.standard_normal((R * M, 128)).astype(np.float32)
    top[:, 0] = rng.integers(0, 4, R * M)  # ties across ranks: lower rank wins
    top[:, 1] = np.arange(R * M) % 997
    x = jax.device_put(jnp.asarray(top), NamedSharding(mesh, P("tp")))
    full = jax.jit(qd.make_draft_greedy(mesh))
    pair = jax.jit(qd.make_draft_greedy(mesh, pair_lanes=True))
    np.testing.assert_array_equal(np.asarray(full(x)), np.asarray(pair(x)))
    assert "partition-id" not in pair.lower(x).compile().as_text()


def _draft(trunc=True):
    full = NS(weight=torch.randn(64, 32).to(torch.bfloat16))
    d = NS(lm_head=full)
    if trunc:
        t = NS(weight=torch.randn(16, 32).to(torch.bfloat16))
        object.__setattr__(d, "bf16_lm_head", full)
        d.lm_head = NS(name="fp8 copy")
        d.truncated_head = t
        d.draft_vocab_map = torch.arange(16, dtype=torch.int32) * 3
    return d, full


def test_mk_draft_head_flags_off_is_the_shared_bf16_head(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_TPU_MK_DRAFT_HEAD_FP8", False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_DRAFT_HEAD_VOCAB", False)
    for trunc in (False, True):
        d, full = _draft(trunc)
        lm, vmap, fp8 = qd.mk_draft_head(d)
        assert lm is full and vmap is None and fp8 is False


def test_mk_draft_head_vocab_and_fp8(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_TPU_MK_DRAFT_HEAD_FP8", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_DRAFT_HEAD_VOCAB", True)
    d, _ = _draft(True)
    lm, vmap, fp8 = qd.mk_draft_head(d)
    assert lm is d.truncated_head and vmap is d.draft_vocab_map and fp8 is True
    monkeypatch.setattr(envs, "VLLM_TPU_MK_DRAFT_HEAD_FP8", False)
    lm, vmap, fp8 = qd.mk_draft_head(d)
    assert lm is d.truncated_head and fp8 is False


def test_mk_draft_head_vocab_needs_draft_vocab(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_TPU_MK_DRAFT_HEAD_VOCAB", True)
    d, _ = _draft(False)
    with pytest.raises(ValueError, match="DRAFT_VOCAB_K"):
        qd.mk_draft_head(d)


def test_truncated_head_kept_only_for_the_mk_draft(monkeypatch):
    """d2t keeps the K-row bf16 head on the draft only under MK_DRAFT_HEAD_VOCAB (no
    extra HBM when the FP8 copy replaces it otherwise)."""
    from vllm_torchtpu.models.vllm.qwen4_exp import draft_vocab

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(64, 8), requires_grad=False)
            self.embedding_dim = 8

    monkeypatch.setattr(envs, "VLLM_TPU_DRAFT_VOCAB_K", 16)
    monkeypatch.setattr(draft_vocab, "kept_ids", lambda k, v, tp, path="": np.arange(k) * 2)
    for flag in (False, True):
        monkeypatch.setattr(envs, "VLLM_TPU_MK_DRAFT_HEAD_VOCAB", flag)
        d = nn.Module()
        d.lm_head = Head()
        d.logits_processor = NS(org_vocab_size=64, vocab_size=64)
        assert draft_vocab.maybe_truncate_draft_vocab(d)
        got = draft_vocab.truncated_lm_head(d)
        if flag:
            assert got is d.lm_head
        else:
            assert got is None


class _Step(nn.Module):
    """`MkDraft.step`'s token map, with a fake kernel op (no TPU)."""

    def __init__(self, vocab_map):
        super().__init__()
        self.register_buffer("vocab_map", vocab_map, persistent=False)

    def forward(self, tokens):
        if self.vocab_map is not None:
            tokens = self.vocab_map[tokens]
        return tokens


@pytest.mark.parametrize("mapped", [False, True])
def test_step_token_map_fullgraph(mapped):
    """The map MkDraft.step applies is traceable in one graph (the draft programs run
    under torch.compile) and gives the map's target ids; without a map, tokens pass."""
    import inspect

    src = inspect.getsource(qd.MkDraft.step)
    assert "self.vocab_map[tokens]" in src  # the same expression as _Step
    vmap = torch.arange(32, dtype=torch.int32) * 7 if mapped else None
    m = _Step(vmap)
    tok = torch.tensor([0, 5, 31, 2], dtype=torch.int32)
    want = vmap[tok] if mapped else tok
    got = torch.compile(m, fullgraph=True, backend="eager")(tok)
    torch.testing.assert_close(got, want)
