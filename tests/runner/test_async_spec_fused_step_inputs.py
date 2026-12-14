# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""CPU checks of TPU_ASYNC_SPEC_FUSED_STEP_INPUTS: the fused program computes
what the rejected-count subtraction, the placeholder substitution and the
draft extraction compute as three programs."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.runner.tpu_runner import (
    TPUModelRunner,
    _extract_draft_tokens_impl,
    _substitute_placeholder_token_impl,
    _subtract_num_rejected_impl,
)


def _inputs(seed: int, num_reqs: int, k: int, pad_tokens: int, knr: int):
    g = torch.Generator().manual_seed(seed)
    n = num_reqs * (1 + k)
    t = n + pad_tokens
    seq_lens = torch.randint(50, 100, (knr,), generator=g, dtype=torch.int32)
    positions = torch.randint(0, 100, (t,), generator=g, dtype=torch.int32)
    num_rejected = torch.randint(0, k + 1, (knr,), generator=g, dtype=torch.int32)
    seq_idx = torch.full((knr,), -1, dtype=torch.int32)
    seq_idx[:num_reqs] = torch.randperm(num_reqs, generator=g).to(torch.int32)
    pos_idx = torch.full((t,), -1, dtype=torch.int32)
    pos_idx[:n] = seq_idx[:num_reqs].repeat_interleave(1 + k)
    input_ids = torch.full((t,), -1, dtype=torch.int32)
    # the runner's padding scheme (_cached_substitution_indices)
    cur = torch.cat((torch.arange(n), torch.arange(n, t))).to(torch.int32)
    pre = torch.cat((torch.randperm(n, generator=g), torch.full((pad_tokens,), -1))).to(
        torch.int32
    )
    next_tokens = torch.randint(0, 150000, (knr * (1 + k),), generator=g).to(
        torch.int32
    )
    logits_indices = torch.arange(n, dtype=torch.int32)
    target_logits_indices = torch.cat(
        [torch.arange(r * (1 + k), r * (1 + k) + k) for r in range(num_reqs)]
    ).to(torch.int32)
    return (
        seq_lens,
        positions,
        num_rejected,
        seq_idx,
        pos_idx,
        input_ids,
        cur,
        pre,
        next_tokens,
        logits_indices,
        target_logits_indices,
    )


@pytest.mark.parametrize(
    "num_reqs,k,pad_tokens,knr", [(23, 3, 4, 24), (19, 3, 4, 24), (24, 3, 0, 24)]
)
def test_fused_equals_three_programs(num_reqs, k, pad_tokens, knr):
    args = _inputs(num_reqs, num_reqs, k, pad_tokens, knr)
    (sl, pos, rej, sidx, pidx, ids, cur, pre, nt, li, tli) = args
    ref_sl, ref_pos = _subtract_num_rejected_impl(sl, pos, rej, sidx, pidx)
    ref_ids = _substitute_placeholder_token_impl(ids.clone(), cur, pre, nt)
    ref_drafts = _extract_draft_tokens_impl(ref_ids, li, tli)

    fused_ids = ids.clone()
    # the program's body, run eagerly
    out = TPUModelRunner._tpu_async_spec_step_inputs.__wrapped__(
        None, sl, pos, rej, sidx, pidx, fused_ids, cur, pre, nt, li, tli
    )
    for got, want in zip(out, (ref_sl, ref_pos, ref_ids, ref_drafts)):
        assert torch.equal(got, want)
    # The substitution writes into the input_ids it is given, as the
    # standalone program does.
    assert torch.equal(fused_ids, ref_ids)
    # Fault check: the drafts are read from the substituted ids.
    assert not torch.equal(
        out[3],
        _extract_draft_tokens_impl(ids, li, tli),
    )


def test_off_by_default_and_needs_spec_metadata(monkeypatch):
    monkeypatch.delenv("TPU_ASYNC_SPEC_FUSED_STEP_INPUTS", raising=False)
    assert envs.TPU_ASYNC_SPEC_FUSED_STEP_INPUTS is False
    monkeypatch.setenv("TPU_ASYNC_SPEC_FUSED_STEP_INPUTS", "1")
    assert envs.TPU_ASYNC_SPEC_FUSED_STEP_INPUTS is True
    runner = SimpleNamespace(_fast_token_substitution=True)
    out = TPUModelRunner._fused_async_spec_step_inputs(
        runner, 0, 1, np.array([4], dtype=np.int32), None, None, None, None
    )
    assert out is None
