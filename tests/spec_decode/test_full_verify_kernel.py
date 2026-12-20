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
"""TPU_SPEC_FULL_VERIFY_KERNEL: the full verify sampler on the dense-row
top-p kernel (interpret mode), unsplit and per block under
TPU_SPEC_VERIFY_ROW_SPLIT (emulated TP ranks), against the naive XLA full
verify on fixed uniforms.
"""

import contextlib
from unittest import mock

import numpy as np
import pytest
import torch

jnp = pytest.importorskip("jax.numpy")

from vllm_torchtpu.kernels import top_p_sample as kernel  # noqa: E402
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs  # noqa: E402
from vllm_torchtpu.layers.adapter.sample import top_p_sample  # noqa: E402

VOCAB = 5 * 128 + 128


def _interpret_recover_full(logits, drafts, temps, top_p, u, top_p_marks=None):
    """`top_p_sample.recover_full` with the kernel in interpret mode."""
    rows, vocab = logits.shape
    temps = temps.float().view(rows)
    top_p = torch.ones(rows) if top_p is None else top_p.float().view(rows)
    tokens, argmax, p_draft = [], [], []
    for lo in range(0, rows, kernel.ROWS):
        hi = min(lo + kernel.ROWS, rows)
        n = hi - lo
        shape = (n, vocab // 128, 128)
        out = np.asarray(
            kernel.top_p_rows(
                jnp.asarray(logits[lo:hi].float().numpy().reshape(shape)).astype(
                    jnp.bfloat16
                ),
                jnp.asarray(u[lo:hi].numpy().astype(np.int32))
                if u.dim() == 1  # TPU_SAMPLER_KEYED_RNG: one stream key per row
                else jnp.asarray(u[lo:hi].numpy().reshape(shape)),
                jnp.asarray(
                    np.stack([temps[lo:hi].numpy(), top_p[lo:hi].numpy()]).astype(
                        np.float32
                    )
                ),
                jnp.asarray(drafts[lo:hi].numpy().astype(np.int32)),
                interpret=True,
                full=True,
            )
        )[:n, :3].copy()
        tokens.append(torch.from_numpy(out[:, 0]))
        argmax.append(torch.from_numpy(out[:, 1]))
        p_draft.append(torch.from_numpy(out[:, 2].view(np.float32)))
    return torch.cat(tokens), torch.cat(argmax), torch.cat(p_draft)


def _batch(rows: int, seed: int, top_p_on: bool = True):
    g = torch.Generator().manual_seed(seed)
    k = 4  # 1 + K verify rows per request
    counts = [k] * (rows // k)
    seg = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    grp = torch.arange(rows) - torch.repeat_interleave(
        torch.arange(0, rows, k), torch.tensor(counts)
    )
    draft = torch.randint(0, VOCAB, (rows,), generator=g, dtype=torch.int32)
    draft[3::7] = -1  # placeholder draft slots
    # bf16-representable logits: the kernel reads bf16, the XLA path f32.
    logits = (torch.randn(rows, VOCAB, generator=g) * 3).bfloat16().float()
    # Make some drafts the argmax so accept tests see large p(draft).
    hot = torch.arange(0, rows, 5)
    logits[hot, draft[hot].clamp(min=0).long()] = 30.0
    per_req_t = torch.tensor([1.0, 0.0, 0.7, 1.3])[torch.arange(len(counts)) % 4]
    per_req_p = torch.tensor([0.95, 1.0, 0.8, 0.5])[torch.arange(len(counts)) % 4]
    if not top_p_on:
        per_req_p = torch.ones_like(per_req_p)
    return dict(
        draft_token_ids=draft,
        target_logits=logits,
        num_draft_tokens=torch.tensor(counts, dtype=torch.int32),
        bonus_token_ids=torch.randint(
            0, VOCAB, (len(counts),), generator=g, dtype=torch.int32
        ),
        segment_ids=seg,
        group_indices=grp,
        max_draft_tokens=k,
        temperatures=per_req_t[seg].view(-1, 1),
        top_k=torch.zeros(rows, 1, dtype=torch.int32),
        top_p=per_req_p[seg].view(-1, 1),
        accept_u=torch.rand(rows, generator=g),
        recover_u=torch.rand(rows, VOCAB, generator=g),
        synthetic_conditional_rates=torch.tensor([0.8, 0.6, 0.4, 0.2]),
        synthetic_mode=True,
        topk_candidates=0,
        apply_topk_topp=top_p_on,
        apply_top_k=False,
    )


def _naive(batch, monkeypatch):
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "0")
    return rs._random_rejection_sample_with_segment_impl(**batch)


@pytest.mark.parametrize("rows,seed", [(8, 0), (16, 1), (24, 2), (64, 3)])
def test_kernel_full_verify_matches_naive(monkeypatch, rows, seed):
    """No split: tokens equal the naive full path's on fixed uniforms."""
    batch = _batch(rows, seed)
    want = _naive(batch, monkeypatch)
    monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "1")
    with mock.patch.object(
        rs, "_full_verify_kernel_applies", lambda *a, **k: True
    ), mock.patch.object(top_p_sample, "recover_full", _interpret_recover_full):
        got = rs._random_rejection_sample_with_segment_impl(**batch)
    assert torch.equal(got, want), (got, want)


@pytest.mark.parametrize("top_p_on", [True, False])
@pytest.mark.parametrize("rows,seed", [(16, 4), (64, 5)])
def test_row_split_matches_naive(monkeypatch, rows, seed, top_p_on):
    """8 emulated ranks: each runs the kernel on its block of rows; the
    gather concatenates every rank's block. Every rank's selected tokens equal
    the naive full path's, and each rank computes only its own rows."""
    tp = 8
    batch = _batch(rows, seed, top_p_on)
    want = _naive(batch, monkeypatch)
    monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "1")
    per_rank = rows // tp
    # Every rank's block, computed once: what the all-gather returns.
    full_tok, full_am, full_p = _interpret_recover_full(
        batch["target_logits"],
        batch["draft_token_ids"],
        batch["temperatures"],
        batch["top_p"] if top_p_on else None,
        batch["recover_u"],
    )
    # `_split_verify_rows` gathers int32 words (argmax, token, p bits).
    gathered = torch.stack([full_am, full_tok, full_p.view(torch.int32)], dim=1)
    # Naive argmax and p(draft): the kernel's per-row work is the same work.
    probs = rs._target_probs(
        batch["target_logits"],
        batch["temperatures"],
        batch["top_k"],
        batch["top_p"],
        0,
        top_p_on,
        False,
    )
    p_want = probs.gather(
        -1, batch["draft_token_ids"].long().clamp(min=0).unsqueeze(-1)
    ).squeeze(-1)
    assert torch.equal(full_am, torch.argmax(batch["target_logits"], -1).int())
    torch.testing.assert_close(full_p, p_want, rtol=1e-5, atol=1e-7)
    for rank in range(tp):
        seen = {}

        def fake_gather(x, dim=0, rank=rank, seen=seen):
            seen["local"] = x.clone()
            return gathered

        def spy_recover(logits, *a, seen=seen, **k):
            seen["rows"] = logits.shape[0]
            return _interpret_recover_full(logits, *a, **k)

        with mock.patch.object(
            rs, "_full_verify_kernel_applies", lambda *a, **k: True
        ), mock.patch.object(top_p_sample, "recover_full", spy_recover), mock.patch(
            "vllm_torchtpu.distributed.pallas_all_reduce.tp_all_gather", fake_gather
        ):
            got = rs._random_rejection_sample_with_segment_impl(
                **batch,
                row_split_rank=torch.tensor([rank], dtype=torch.int32),
                row_split_tp=tp,
            )
        assert seen["rows"] == per_rank
        lo = rank * per_rank
        assert torch.equal(seen["local"], gathered[lo : lo + per_rank])
        assert torch.equal(got, want), (rank, got, want)


def test_unsplit_runs_every_row(monkeypatch):
    """Without the row split (small buckets below
    TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS) the kernel runs every row."""
    batch = _batch(12, 6)
    want = _naive(batch, monkeypatch)
    monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "1")
    seen = {}

    def spy_recover(logits, *a, **k):
        seen["rows"] = logits.shape[0]
        return _interpret_recover_full(logits, *a, **k)

    with mock.patch.object(
        rs, "_full_verify_kernel_applies", lambda *a, **k: True
    ), mock.patch.object(top_p_sample, "recover_full", spy_recover):
        got = rs._random_rejection_sample_with_segment_impl(**batch)
    assert seen["rows"] == 12
    assert torch.equal(got, want)


def test_split_without_kernel_keeps_xla_block(monkeypatch):
    """Flag on but the kernel does not apply (e.g. top-k on): the row split
    keeps its XLA block path and never calls the kernel."""
    batch = _batch(16, 10)
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "1")

    def boom(*a, **k):
        raise AssertionError("kernel called")

    with mock.patch.object(
        rs, "_full_verify_kernel_applies", lambda *a, **k: False
    ), mock.patch.object(top_p_sample, "recover_full", boom), mock.patch(
        "vllm_torchtpu.distributed.pallas_all_reduce.tp_all_gather",
        lambda x, dim=0: torch.cat([x] * 8),
    ):
        rs._random_rejection_sample_with_segment_impl(
            **batch, row_split_rank=torch.tensor([0], dtype=torch.int32), row_split_tp=8
        )


def test_flag_off_by_default(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_SPEC_FULL_VERIFY_KERNEL", raising=False)
    assert envs.TPU_SPEC_FULL_VERIFY_KERNEL is False
    assert not rs._full_verify_kernel_applies(torch.zeros(8, 256), 0, True, None, False)


def test_kernel_default_output_unchanged():
    """Without ``full`` every lane of a row's sublane is the token (the
    served TPU_SAMPLER_TOP_P_KERNEL output layout)."""
    g = torch.Generator().manual_seed(7)
    rows = 5
    logits = (torch.randn(rows, VOCAB, generator=g) * 3).bfloat16()
    shape = (rows, VOCAB // 128, 128)
    u = torch.rand(rows, VOCAB, generator=g)
    params = np.stack(
        [np.array([1.0, 0.0, 0.7, 1.3, 1.0]), np.array([0.95, 1.0, 0.8, 0.5, 1.0])]
    ).astype(np.float32)
    drafts = np.array([3, -1, 100, 7, 0], np.int32)
    args = (
        jnp.asarray(logits.float().numpy().reshape(shape)).astype(jnp.bfloat16),
        jnp.asarray(u.numpy().reshape(shape)),
        jnp.asarray(params),
        jnp.asarray(drafts),
    )
    base = np.asarray(kernel.top_p_rows(*args, interpret=True))
    full = np.asarray(kernel.top_p_rows(*args, interpret=True, full=True))
    assert (base[:rows] == base[:rows, :1]).all()
    assert (full[:rows, 0] == base[:rows, 0]).all()


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("rows,seed", [(16, 8), (64, 9)])
def test_real_verify_matches_naive(monkeypatch, rows, seed, split):
    """Real (non-synthetic) verify: the kernel's argmax and p(x) make the
    accept test; tokens equal the naive path's on fixed uniforms."""
    batch = _batch(rows, seed)
    batch.update(synthetic_conditional_rates=None, synthetic_mode=False)
    monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "0")
    want = rs._random_rejection_sample_with_segment_impl(**batch)
    monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "1")
    tp = 8
    extra = {}
    patches = [
        mock.patch.object(rs, "_full_verify_kernel_applies", lambda *a, **k: True),
        mock.patch.object(top_p_sample, "recover_full", _interpret_recover_full),
    ]
    if split:
        tok, am, p = _interpret_recover_full(
            batch["target_logits"],
            batch["draft_token_ids"],
            batch["temperatures"],
            batch["top_p"],
            batch["recover_u"],
        )
        gathered = torch.stack([am, tok, p.view(torch.int32)], dim=1)
        patches.append(
            mock.patch(
                "vllm_torchtpu.distributed.pallas_all_reduce.tp_all_gather",
                lambda x, dim=0: gathered,
            )
        )
        extra = dict(row_split_rank=torch.tensor([5], dtype=torch.int32), row_split_tp=tp)
    with patches[0], patches[1]:
        if split:
            with patches[2]:
                got = rs._random_rejection_sample_with_segment_impl(**batch, **extra)
        else:
            got = rs._random_rejection_sample_with_segment_impl(**batch)
    assert torch.equal(got, want), (got, want)


def test_runner_proof_line_once_per_row_count(monkeypatch, caplog):
    """The runner's proof line (`_log_full_verify_kernel_once`) reports the
    kernel and the VERIFY_ROW_SPLIT block size, once per verify row count."""
    import types

    from vllm_torchtpu.runner import tpu_runner

    monkeypatch.setattr(tpu_runner.envs, "TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", True)
    monkeypatch.setattr(rs, "_full_verify_kernel_applies", lambda *a, **k: True)
    sampler = types.SimpleNamespace(
        synthetic_mode=True, verify_row_split=(torch.tensor([0]), 8)
    )
    stub = types.SimpleNamespace(
        _spec_glue_logged=set(),
        rejection_sampler=sampler,
        _sampler_applies_topk_topp=lambda: True,
        _sampler_applies_top_k=lambda: False,
        _verify_rows_split=lambda rows: rows >= 32 and rows % 8 == 0,
    )
    lines = []
    monkeypatch.setattr(tpu_runner.logger, "info", lambda msg, *a: lines.append(msg % a))
    fn = tpu_runner.TPUModelRunner._log_full_verify_kernel_once
    fn(stub, torch.zeros(64, 256), 0, 64)
    fn(stub, torch.zeros(64, 256), 0, 64)
    fn(stub, torch.zeros(16, 256), 0, 16)
    assert len(lines) == 2
    assert "rows=64" in lines[0] and "row_split=True" in lines[0] and "8 rows/rank" in lines[0]
    assert "rows=16" in lines[1] and "row_split=False" in lines[1]


def _keyed_batch(rows: int, seed: int):
    b = _batch(rows, seed)
    nreq = b["num_draft_tokens"].shape[0]
    g = torch.Generator().manual_seed(seed + 100)
    return dict(
        draft_token_ids=b["draft_token_ids"],
        target_logits=b["target_logits"],
        bonus_logits=(torch.randn(nreq, VOCAB, generator=g) * 3).bfloat16().float(),
        num_draft_tokens=b["num_draft_tokens"],
        segment_ids=b["segment_ids"],
        group_indices=b["group_indices"],
        max_draft_tokens=b["max_draft_tokens"],
        req_temperatures=torch.tensor([1.0, 0.0, 0.7, 1.3])[torch.arange(nreq) % 4].view(-1, 1),
        req_top_k=torch.zeros(nreq, 1, dtype=torch.int32),
        req_top_p=torch.tensor([0.95, 1.0, 0.8, 0.5])[torch.arange(nreq) % 4].view(-1, 1),
        rng_counter=torch.tensor(seed * 7 + 3, dtype=torch.int32),
        synthetic_conditional_rates=None,
        synthetic_mode=False,
        topk_candidates=0,
        apply_topk_topp=True,
        apply_top_k=False,
    )


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("rows,seed", [(16, 21), (64, 22)])
def test_keyed_real_verify_takes_kernel(monkeypatch, rows, seed, split):
    """TPU_SAMPLER_KEYED_RNG (+ KEYED_ROW_SPLIT): the keyed real verify runs
    every verify row on the kernel (keyed uniforms made in-kernel) and its
    output equals the keyed XLA path's, unsplit and per block."""
    batch = _keyed_batch(rows, seed)
    tp = 8
    calls = []

    def spy(logits, drafts, temps, top_p, u, top_p_marks=None):
        assert u.dim() == 1 and u.dtype == torch.int32  # keys, no [rows, V] draw
        calls.append(logits.shape[0])
        return _interpret_recover_full(logits, drafts, temps, top_p, u, top_p_marks)

    def run(kernel_on):
        monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "1" if kernel_on else "0")
        extra = {}
        patches = []
        if kernel_on:
            patches += [
                mock.patch.object(rs, "_full_verify_kernel_applies", lambda *a, **k: True),
                mock.patch.object(top_p_sample, "recover_full", spy),
            ]
        if split:
            block = rs._verify_rows_block
            seen = {}

            def rec(*a, **k):
                seen["args"] = a
                return block(*a, **k)

            def gather(x, dim=0):
                a = list(seen["args"])
                out = []
                for r in range(tp):
                    a[6] = torch.tensor([r], dtype=torch.int32)
                    out.append(block(*a))
                return torch.cat(out)

            patches += [
                mock.patch.object(rs, "_verify_rows_block", rec),
                mock.patch(
                    "vllm_torchtpu.distributed.pallas_all_reduce.tp_all_gather", gather
                ),
            ]
            extra = dict(row_split_rank=torch.tensor([3], dtype=torch.int32), row_split_tp=tp)
        with contextlib.ExitStack() as st:
            for p_ in patches:
                st.enter_context(p_)
            return rs._random_rejection_sample_keyed_impl(**batch, **extra)

    want = run(False)
    got = run(True)
    assert calls and sum(calls) >= rows // (tp if split else 1)
    for w, g_ in zip(want, got):
        assert torch.equal(g_, w), (g_, w)


# TPU_SPEC_FULL_VERIFY_KERNEL_MAX_ROWS: steps above the cap keep the XLA verify.


def _armed(monkeypatch, max_rows):
    """The real `_full_verify_kernel_applies` with the kernel registered."""
    monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL", "1")
    if max_rows is None:
        monkeypatch.delenv("TPU_SPEC_FULL_VERIFY_KERNEL_MAX_ROWS", raising=False)
    else:
        monkeypatch.setenv("TPU_SPEC_FULL_VERIFY_KERNEL_MAX_ROWS", str(max_rows))
    monkeypatch.setattr(top_p_sample, "full_armed", lambda: True)
    monkeypatch.setattr(top_p_sample, "applies", lambda logits: True)


def test_max_rows_default_off(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_SPEC_FULL_VERIFY_KERNEL_MAX_ROWS", raising=False)
    assert envs.TPU_SPEC_FULL_VERIFY_KERNEL_MAX_ROWS == 0


@pytest.mark.parametrize(
    "max_rows,rows,want",
    [(None, 64, True), (0, 512, True), (32, 8, True), (32, 32, True),
     (32, 40, False), (32, 64, False), (16, 24, False)],
)
def test_max_rows_gate(monkeypatch, max_rows, rows, want):
    _armed(monkeypatch, max_rows)
    logits = torch.zeros(rows, 256)
    assert rs._full_verify_kernel_applies(logits, 0, True, None, False, rows) is want
    # the other conditions still apply below the cap
    assert not rs._full_verify_kernel_applies(logits, 4, True, None, False, rows)


def test_max_rows_unsplit_large_step_keeps_xla(monkeypatch):
    """An unsplit 40-row step above MAX_ROWS=32 never calls the kernel and
    returns the naive tokens."""
    batch = _batch(40, 7)
    want = _naive(batch, monkeypatch)
    _armed(monkeypatch, 32)

    def boom(*a, **k):
        raise AssertionError("kernel called")

    with mock.patch.object(top_p_sample, "recover_full", boom):
        got = rs._random_rejection_sample_with_segment_impl(**batch)
    assert torch.equal(got, want)


def test_max_rows_unsplit_small_step_takes_kernel(monkeypatch):
    batch = _batch(8, 8)
    want = _naive(batch, monkeypatch)
    _armed(monkeypatch, 32)
    seen = {}

    def spy(logits, *a, **k):
        seen["rows"] = logits.shape[0]
        return _interpret_recover_full(logits, *a, **k)

    with mock.patch.object(top_p_sample, "recover_full", spy):
        got = rs._random_rejection_sample_with_segment_impl(**batch)
    assert seen["rows"] == 8
    assert torch.equal(got, want)


@pytest.mark.parametrize("rows,kernel", [(16, True), (32, True), (48, False), (64, False)])
def test_max_rows_split_uses_step_rows(monkeypatch, rows, kernel):
    """Under the row split the gate reads the step's rows, not the rank's
    block (48 rows = 6 per rank stays on XLA with MAX_ROWS=32)."""
    batch = _batch(rows, 9)
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    _armed(monkeypatch, 32)
    seen = {"calls": 0}

    def spy(logits, *a, **k):
        seen["calls"] += 1
        return _interpret_recover_full(logits, *a, **k)

    with mock.patch.object(top_p_sample, "recover_full", spy), mock.patch(
        "vllm_torchtpu.distributed.pallas_all_reduce.tp_all_gather",
        lambda x, dim=0: torch.cat([x] * 8),
    ):
        rs._random_rejection_sample_with_segment_impl(
            **batch, row_split_rank=torch.tensor([0], dtype=torch.int32), row_split_tp=8
        )
    assert (seen["calls"] > 0) is kernel
