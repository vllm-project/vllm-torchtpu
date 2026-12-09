# SPDX-License-Identifier: Apache-2.0
"""The TPU_SPEC_FULL_VERIFY_KERNEL proof line on the keyed verify
(TPU_SAMPLER_KEYED_RNG, the c16 recipe's path). The keyed program decides the
kernel at trace time with `_full_verify_kernel_applies`; the host proof must
evaluate that gate on the same inputs the program receives, and log
``path=keyed``. Flag off logs nothing (negative control)."""

from types import SimpleNamespace
from unittest import mock

import torch

from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

ROWS = 24  # 3 requests x (K = 7 drafts + bonus)
VOCAB = 256
TOPK = 0


def _runner(calls):
    r = SimpleNamespace(
        _spec_glue_logged=set(),
        rejection_sampler=SimpleNamespace(
            synthetic_mode=True,
            verify_row_split=(0, 8),
            synthetic_conditional_rates=torch.ones(8),
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
        _log_spec_glue_once=lambda name: None,
        _padded_sampling_params=lambda *a: (None, None, None),
        _get_synthetic_rng_counter=lambda: 0,
        _sampler_applies_topk_topp=lambda: True,
        _sampler_applies_top_k=lambda: False,
        _keyed_row_split_args=lambda logits, rows: (),
        _verify_rows_split=lambda rows: True,
    )
    topk_calls = []

    def topk(*a):
        topk_calls.append(a)
        return TOPK

    r._sampler_topk_candidates = topk
    r.topk_calls = topk_calls

    def compiled(name, fn, *args):
        calls.append(args)
        return torch.zeros(1), 1

    r._compiled_call = compiled
    r._log_full_verify_kernel_once = (
        lambda *a: TPUModelRunner._log_full_verify_kernel_once(r, *a)
    )
    r.reset = lambda: TPUModelRunner.reset_serving_proof_lines(r)
    r.verify = lambda logits: TPUModelRunner._sample_real_verify_keyed(
        r,
        torch.zeros(3, VOCAB),
        logits,
        SimpleNamespace(
            draft_token_ids=torch.zeros(ROWS, dtype=torch.int32),
            bonus_logits_indices=torch.zeros(3, dtype=torch.int32),
            draft_lengths=None,
            segment_ids=None,
            group_indices=None,
        ),
        None,
        0,
        3,
    )
    return r


def _proof(log):
    return [c.args for c in log.info.call_args_list
            if c.args[0].startswith("TPU_SPEC_FULL_VERIFY_KERNEL: verify")]


def test_keyed_verify_logs_the_proof(monkeypatch):
    monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "1")
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    gate_args = []

    def gate(*a):
        gate_args.append(a)
        return True

    monkeypatch.setattr(rs, "_full_verify_kernel_applies", gate)
    calls = []
    r = _runner(calls)
    block = torch.zeros(ROWS // 8, VOCAB)  # ROW_SPLIT_HEAD: this rank's block
    with mock.patch.object(tpu_runner, "logger") as log:
        r.verify(block)
    (line,) = _proof(log)
    rows, synthetic, kernel, split, tp, per_rank, path = line[1:]
    assert (rows, kernel, split, tp, per_rank, path) == (ROWS, True, True, 8, 3, "keyed")
    # The gate saw exactly what the compiled program got.
    (g,) = gate_args
    assert g[0] is block and g[1] == TOPK and g[3] is None
    (args,) = calls
    assert args[1] is block
    assert args[13] == TOPK  # topk_candidates passed to the keyed program
    assert len(r.topk_calls) == 1  # computed once, shared by proof and program


def test_keyed_proof_follows_the_gate(monkeypatch):
    monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "1")
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setattr(rs, "_full_verify_kernel_applies", lambda *a: False)
    r = _runner([])
    with mock.patch.object(tpu_runner, "logger") as log:
        r.verify(torch.zeros(ROWS // 8, VOCAB))
    (line,) = _proof(log)
    assert line[3] is False  # kernel=False: the program stays on XLA


def test_keyed_proof_logs_again_after_warmup_reset(monkeypatch):
    monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "1")
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setattr(rs, "_full_verify_kernel_applies", lambda *a: True)
    r = _runner([])
    with mock.patch.object(tpu_runner, "logger") as log:
        r.verify(torch.zeros(3, VOCAB))  # warmup
        r.verify(torch.zeros(3, VOCAB))
        assert len(_proof(log)) == 1
        r.reset()
        r.verify(torch.zeros(3, VOCAB))  # served traffic
        assert len(_proof(log)) == 2


def test_flag_off_keyed_verify_logs_nothing(monkeypatch):
    """Negative control: flag off, no proof line and the gate is not asked."""
    monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "0")
    asked = []
    monkeypatch.setattr(rs, "_full_verify_kernel_applies", lambda *a: asked.append(a))
    calls = []
    r = _runner(calls)
    with mock.patch.object(tpu_runner, "logger") as log:
        r.verify(torch.zeros(3, VOCAB))
    assert _proof(log) == [] and asked == []
    assert len(calls) == 1  # the keyed program still runs
