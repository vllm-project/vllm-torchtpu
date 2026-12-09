# SPDX-License-Identifier: Apache-2.0
"""TPU_SPEC_FULL_VERIFY_KERNEL gating at the c16 serving case: top-p only
sampling, greedy drafting (no draft_probs), full vocabulary (no top-k
candidates). It must arm there and nowhere else; flag off never arms."""

import pytest
import torch

from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.layers.adapter.sample import top_p_sample

C16_ROWS = 24  # 3 requests x (K = 7 drafts + bonus), under MIN_ROWS 32
VOCAB = 256


@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setenv("TPU_SAMPLER_TOP_P_KERNEL", "1")
    monkeypatch.setattr(top_p_sample, "full_armed", lambda: True)
    monkeypatch.setattr(top_p_sample, "applies", lambda logits: True)
    return monkeypatch


def _applies(topk_candidates=0, apply_topk_topp=True, draft_probs=None, apply_top_k=False):
    return rs._full_verify_kernel_applies(
        torch.zeros(C16_ROWS, VOCAB), topk_candidates, apply_topk_topp, draft_probs, apply_top_k
    )


def test_c16_case_arms(armed):
    armed.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "1")
    assert _applies()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"apply_top_k": True},  # top-k sampling
        {"draft_probs": torch.ones(C16_ROWS, VOCAB)},  # probabilistic drafter
        {"topk_candidates": 8},  # candidate-restricted verify
    ],
)
def test_other_cases_do_not_arm(armed, kwargs):
    armed.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "1")
    assert not _applies(**kwargs)


def test_flag_off_never_arms(armed):
    """Negative control: the c16 case with the flag off stays on XLA."""
    armed.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "0")
    assert not _applies()
