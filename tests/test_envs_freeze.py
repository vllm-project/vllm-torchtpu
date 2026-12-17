# SPDX-License-Identifier: Apache-2.0
"""TPU_HOST_ENVS_FREEZE: after `freeze_envs`, a variable's first read stores
its immutable value as a module global (later reads skip `__getattr__`);
mutable values are not stored; `unittest.mock.patch.object` still works;
`unfreeze_envs` restores live reads. Also the rejected-token subtraction's
direct call (TPU_HOST_DYNAMO_DIRECT) gives the compiled function's results."""

from unittest import mock

import torch

from vllm_torchtpu import envs


def test_off_by_default_reads_live(monkeypatch):
    assert envs.TPU_HOST_ENVS_FREEZE is False
    monkeypatch.setenv("TPU_HOST_DEFER_PREV_RESULTS", "1")
    assert envs.TPU_HOST_DEFER_PREV_RESULTS is True
    monkeypatch.setenv("TPU_HOST_DEFER_PREV_RESULTS", "0")
    assert envs.TPU_HOST_DEFER_PREV_RESULTS is False
    assert "TPU_HOST_DEFER_PREV_RESULTS" not in vars(envs)


def test_freeze_stores_first_read(monkeypatch):
    monkeypatch.setenv("TPU_HOST_DEFER_PREV_RESULTS", "1")
    monkeypatch.setenv("TPU_HOST_FWD_DIRECT", "2")
    monkeypatch.setenv("TPU_TOKEN_BUCKET_EXTRA", "4,8")
    envs.freeze_envs()
    try:
        assert envs.TPU_HOST_DEFER_PREV_RESULTS is True
        assert envs.TPU_HOST_FWD_DIRECT == 2
        assert vars(envs)["TPU_HOST_DEFER_PREV_RESULTS"] is True
        # Later os.environ changes are not seen once stored.
        monkeypatch.setenv("TPU_HOST_DEFER_PREV_RESULTS", "0")
        assert envs.TPU_HOST_DEFER_PREV_RESULTS is True
        # Mutable values keep being parsed per read (no shared list).
        a = envs.TPU_TOKEN_BUCKET_EXTRA
        assert "TPU_TOKEN_BUCKET_EXTRA" not in vars(envs)
        assert envs.TPU_TOKEN_BUCKET_EXTRA is not a
        # patch.object still overrides and restores a stored value.
        with mock.patch.object(envs, "TPU_HOST_DEFER_PREV_RESULTS", False):
            assert envs.TPU_HOST_DEFER_PREV_RESULTS is False
        assert envs.TPU_HOST_DEFER_PREV_RESULTS is True
    finally:
        envs.unfreeze_envs()
    assert "TPU_HOST_DEFER_PREV_RESULTS" not in vars(envs)
    assert envs.TPU_HOST_DEFER_PREV_RESULTS is False


def test_patch_object_on_unread_variable_while_frozen():
    envs.freeze_envs()
    try:
        with mock.patch.object(envs, "TPU_HOST_PIECEWISE_SHAPE_CACHE", True):
            assert envs.TPU_HOST_PIECEWISE_SHAPE_CACHE is True
        assert envs.TPU_HOST_PIECEWISE_SHAPE_CACHE is False
    finally:
        envs.unfreeze_envs()


def test_subtract_direct_matches_compiled():
    from vllm_torchtpu.runner import dynamo_direct as D
    from vllm_torchtpu.runner.tpu_runner_async_output import (
        subtract_num_rejected_tokens,
    )

    compiled = torch.compile(
        backend=lambda gm, ex: gm.forward, fullgraph=True, dynamic=False
    )(subtract_num_rejected_tokens)
    dc = D.direct_function(compiled)
    g = torch.Generator().manual_seed(0)
    for _ in range(3):
        for reqs, toks in ((8, 64), (16, 128)):
            seq = torch.randint(100, 200, (reqs,), dtype=torch.int32, generator=g)
            pos = torch.randint(100, 200, (toks,), dtype=torch.int32, generator=g)
            rej = torch.randint(0, 7, (reqs,), dtype=torch.int32, generator=g)
            si = torch.randint(-1, reqs, (reqs,), dtype=torch.int32, generator=g)
            pi = torch.randint(-1, reqs, (toks,), dtype=torch.int32, generator=g)
            want = subtract_num_rejected_tokens(seq, pos, rej, si, pi)
            got = dc(seq, pos, rej, si, pi)
            assert all(torch.equal(a, b) for a, b in zip(want, got))
    assert D.COUNTS["direct"] > 0
