# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_HOST_LEAN: the padding mask and the shard-verify eligibility equal the plain path's."""

import random
import types

import numpy as np
import torch

from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.runner import vocab_shard_verify


def _plain(length, valid, padded):
    m = torch.zeros(length, dtype=torch.bool)
    m[valid:padded] = True
    return m


def test_lean_mask_equals_plain_and_skips_held(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "1")
    state = TokenPaddingState(local_padding_mask=torch.zeros(9, dtype=torch.bool))
    copies = []
    orig = state.local_padding_mask.copy_

    def counting_copy(src):
        copies.append(1)
        return orig(src)

    state.local_padding_mask.copy_ = counting_copy
    rng = random.Random(0)
    for _ in range(200):
        padded = rng.randint(0, 8)
        valid = rng.randint(0, padded)
        before = len(copies)
        held = state.held
        state.update(valid, padded)
        assert torch.equal(state.local_padding_mask, _plain(9, valid, padded))
        assert len(copies) - before == (0 if held == (valid, padded) else 1)
    assert len(state.masks) <= 45


def test_plain_write_forgets_the_held_key(monkeypatch):
    state = TokenPaddingState(local_padding_mask=torch.zeros(8, dtype=torch.bool))
    monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "1")
    state.update(3, 6)
    assert state.held == (3, 6)
    monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "0")
    state.update(2, 4)
    assert state.held is None
    monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "1")
    state.update(3, 6)
    assert torch.equal(state.local_padding_mask, _plain(8, 3, 6))


def _batch(rng, n, cap=64):
    temps = torch.zeros(cap)
    top_k = torch.zeros(cap, dtype=torch.int32)
    for i in range(n):
        temps[i] = rng.choice([0.0, 0.6, 1.0])
        top_k[i] = rng.choice([-1, 0, 1, 5, 31, 32, 50])
    ids = [f"r{i}" for i in range(n)]
    ib = types.SimpleNamespace(
        all_greedy=bool((temps[:n] == 0).all()),
        max_num_logprobs=None,
        num_reqs=n,
        temperature_cpu_tensor=temps,
        top_k_cpu_tensor=top_k,
        temperature_cpu=temps.numpy(),
        top_k_cpu=top_k.numpy(),
        req_ids=ids,
    )
    reqs = {
        r: types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(
                structured_outputs=object() if rng.random() < 0.02 else None
            )
        )
        for r in ids
    }
    return ib, reqs


def test_lean_step_eligible_equals_plain(monkeypatch):
    rng = random.Random(1)
    for _ in range(300):
        ib, reqs = _batch(rng, rng.randint(1, 64))
        monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "0")
        plain = vocab_shard_verify.step_eligible(ib, reqs, 32)
        monkeypatch.setenv("VLLM_TPU_HOST_LEAN", "1")
        assert vocab_shard_verify.step_eligible(ib, reqs, 32) == plain
    assert np.dtype(ib.top_k_cpu.dtype) == np.int32
