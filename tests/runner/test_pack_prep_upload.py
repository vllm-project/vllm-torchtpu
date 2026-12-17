# SPDX-License-Identifier: Apache-2.0
"""TPU_HOST_PACK_PREP_UPLOAD on CPU: the packed host buffer + `subtract_packed`
give the same input_ids / seq_lens / positions as the three uploads + the
rejected-token subtraction, with one staged H2D source; fault controls catch a
swapped segment and a stale index."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import tpu_runner_async_output as A
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

T, R, MAXT = 64, 16, 256


def _runner(req_index):
    g = torch.Generator().manual_seed(1)
    r = SimpleNamespace()
    r.device = "cpu"
    r.input_ids_cpu = torch.randint(0, 1000, (MAXT,), dtype=torch.int32, generator=g)
    r.positions_cpu = torch.randint(100, 900, (MAXT,), dtype=torch.int32, generator=g)
    r.seq_lens_cpu = torch.randint(100, 900, (MAXT,), dtype=torch.int32, generator=g)
    r._registered_h2d_sources = set()
    r._unfenced_h2d_sources = []
    r._free_h2d_sources = {}
    r._spec_glue_logged = set()
    r._log_spec_glue_once = lambda flag: None
    r.input_batch = SimpleNamespace(req_ids=[f"r{i}" for i in range(R)])
    rej = torch.randint(0, 8, (R,), dtype=torch.int32, generator=g)
    r._pre_async_results = SimpleNamespace(
        req_id_to_index_copy=req_index, spec_decode_num_rejected_tokens=rej
    )
    r._rejected_subtract_indices = (
        lambda *a: TPUModelRunner._rejected_subtract_indices(r, *a)
    )
    return r


def _reference(r, sl, seq_idx, pos_idx):
    seq, pos = A.subtract_num_rejected_tokens(
        r.seq_lens_cpu[:R].clone(),
        r.positions_cpu[sl].clone(),
        r._pre_async_results.spec_decode_num_rejected_tokens,
        torch.from_numpy(seq_idx),
        torch.from_numpy(pos_idx),
    )
    return r.input_ids_cpu[sl].clone(), seq, pos


@pytest.fixture(autouse=True)
def eager_packed(monkeypatch):
    monkeypatch.setattr(A, "subtract_packed", A._subtract_packed_impl)


def _inputs():
    # 12 of 16 live requests, 4 tokens each; a few unmapped (-1).
    index = {f"r{i}": (i * 5) % R for i in range(12) if i not in (3, 7)}
    per_req = np.full(12, 4, dtype=np.int32)
    return index, per_req


def test_packed_equals_unpacked():
    index, per_req = _inputs()
    r = _runner(index)
    seq_idx, pos_idx = TPUModelRunner._rejected_subtract_indices(r, R, T, 12, 0, per_req)
    assert (seq_idx[[3, 7]] == -1).all() and (seq_idx[12:] == -1).all()
    sl = slice(0, T)
    want = _reference(r, sl, seq_idx, pos_idx)
    got = TPUModelRunner._packed_prep_upload(r, sl, R, seq_idx, pos_idx)
    for w, g_ in zip(want, got):
        assert w.dtype == g_.dtype and torch.equal(w, g_)
    # One staged source (registered, recyclable), not three to five.
    assert len(r._unfenced_h2d_sources) == 1
    host, _ = r._unfenced_h2d_sources[0]
    assert host.numel() == 3 * T + 2 * R and id(host) in r._registered_h2d_sources


def test_fault_controls_differ():
    index, per_req = _inputs()
    r = _runner(index)
    seq_idx, pos_idx = TPUModelRunner._rejected_subtract_indices(r, R, T, 12, 0, per_req)
    sl = slice(0, T)
    want = _reference(r, sl, seq_idx, pos_idx)
    # Stale positions index (all -1): positions must differ.
    got = TPUModelRunner._packed_prep_upload(r, sl, R, seq_idx, np.full_like(pos_idx, -1))
    assert not torch.equal(want[2], got[2])
    # Swapped positions / seq_lens segments in the device split: differs.
    orig = A._subtract_packed_impl

    def swapped(packed, num_rejected, t, rr):
        p = packed.clone()
        p[t : 2 * t], p[:t] = packed[:t].clone(), packed[t : 2 * t].clone()
        return orig(p, num_rejected, t, rr)

    A.subtract_packed = swapped
    got = TPUModelRunner._packed_prep_upload(r, sl, R, seq_idx, pos_idx)
    assert not torch.equal(want[0], got[0])


def test_compiled_matches_eager():
    compiled = torch.compile(
        backend=lambda gm, ex: gm.forward, fullgraph=True, dynamic=False
    )(A._subtract_packed_impl)
    g = torch.Generator().manual_seed(2)
    packed = torch.randint(-1, R, (3 * T + 2 * R,), dtype=torch.int32, generator=g)
    rej = torch.randint(0, 8, (R,), dtype=torch.int32, generator=g)
    want = A._subtract_packed_impl(packed, rej, T, R)
    got = compiled(packed, rej, T, R)
    assert all(torch.equal(a, b) for a, b in zip(want, got))
    # input_ids is a fresh tensor, not a view of the packed buffer.
    assert got[0].data_ptr() != packed.data_ptr()


def test_flag_off_by_default():
    from vllm_torchtpu import envs

    assert envs.TPU_HOST_PACK_PREP_UPLOAD is False
