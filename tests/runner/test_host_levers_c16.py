# SPDX-License-Identifier: Apache-2.0
"""The three host levers (TPU_HOST_ASYNC_PARSE_ONCE,
TPU_HOST_PIECEWISE_SHAPE_CACHE, TPU_HOST_DFLASH_CACHES) at the c16 serving
shapes: 16 requests, K = 7 verify rows (8 wide) and the c16 token buckets.
Each lever must give the flag-off result; flag off must keep today's
dispatch (negative control)."""

import random

import pytest
import torch

import vllm_torchtpu
from tests.runner.test_host_superstack_port import (
    X,
    _Backend,
    _Entry,
    _output,
    _proposer,
)

C16_REQS = 16
VERIFY_WIDTH = 8  # K = 7 drafts + bonus
# c16 recipe TPU_TOKEN_BUCKET_EXTRA plus the power-of-two ladder to mnbt.
C16_BUCKETS = sorted(
    {4, 8, 24, 40, 48, 80, 96, 384, 1536, 2560, 3072}
    | {2**i for i in range(4, 15)}
)


def _verify_rows(rng: random.Random):
    rows = []
    for _ in range(C16_REQS):
        accepted = rng.randint(0, VERIFY_WIDTH)
        row = [rng.randint(0, 200_000) for _ in range(accepted)]
        rows.append(row + [X] * (VERIFY_WIDTH - accepted))
    discard = sorted(rng.sample(range(C16_REQS), rng.randint(0, 3)))
    return rows, discard


@pytest.mark.parametrize("seed", range(20))
def test_parse_once_matches_at_c16_verify_rows(seed, monkeypatch):
    rows, discard = _verify_rows(random.Random(seed))
    want = _output(rows, discard, monkeypatch, parse_once=False)
    got = _output(rows, discard, monkeypatch, parse_once=True)
    assert got == want
    assert all(X not in r for r in got)
    assert all(got[i] == [] for i in discard)


def _install(monkeypatch, flag: str):
    from vllm.compilation.piecewise_backend import PiecewiseBackend

    monkeypatch.setenv("TPU_HOST_PIECEWISE_SHAPE_CACHE", flag)
    # A fresh, unpatched __call__ so the installer runs; restored on teardown.
    monkeypatch.setattr(PiecewiseBackend, "__call__", lambda self, *a, **k: None)
    vllm_torchtpu._patch_vllm_piecewise_backend()
    return PiecewiseBackend.__call__


@pytest.mark.parametrize(("flag", "lookups"), [("0", 6), ("1", 3)])
def test_installer_follows_the_flag(flag, lookups, monkeypatch):
    """Flag off (negative control): every call scans the ranges, no cache
    attribute appears. Flag on: one scan per distinct token count."""
    call = _install(monkeypatch, flag)
    entries = {b: _Entry(f"b{b}") for b in C16_BUCKETS}
    backend = _Backend(entries)
    shapes = [16 * 8, 16 * 8, 40, 16 * 8, 2000, 40]
    names = [call(backend, n) for n in shapes]
    assert names == ["b128", "b128", "b40", "b128", "b2048", "b40"]
    assert backend.lookups == lookups
    assert ("_tpu_shape_cache" in backend.__dict__) is (flag == "1")


@pytest.mark.parametrize("step", ["0", "16"])
def test_dflash_caches_at_c16_buckets(step, monkeypatch):
    monkeypatch.setenv("TPU_DRAFT_BUCKET_STEP", step)
    monkeypatch.setenv("TPU_HOST_DFLASH_CACHES", "0")
    ref = _proposer(C16_BUCKETS, C16_REQS)
    buckets = ref._draft_token_paddings()
    lens = range(1, buckets[-1] + 1)
    want = (buckets, [ref._get_padded_len(n) for n in lens])
    monkeypatch.setenv("TPU_HOST_DFLASH_CACHES", "1")
    got = _proposer(C16_BUCKETS, C16_REQS)
    assert (got._draft_token_paddings(), [got._get_padded_len(n) for n in lens]) == want
