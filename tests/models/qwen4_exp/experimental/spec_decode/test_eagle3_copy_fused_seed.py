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
"""Exactness tests for the fused async draft seed of the model-owned proposer.

`_async_seed_inputs_impl` / `_async_seed_inputs_compiled` (seed, input
shift/scatter and loop-bucket gather pad in one program) against the separate
seed, scatter and pad programs, and the proposer's async draft inputs (fused
and unfused) against the shared `Eagle3Proposer`'s.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
from tests.models.qwen4_exp.experimental.spec_decode.eagle3_copy_utils import (
    make_chunk,
    make_proposer,
)
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
    _async_draft_seed_compiled,
    _async_draft_seed_impl,
    _async_seed_inputs_compiled,
    _async_seed_inputs_impl,
    _maybe_pad_dim0,
)

_tpu_compile = torch.compile(backend="tpu", fullgraph=True, dynamic=False)


def _seed_scatter_impl(input_ids, last_token_indices, next_token_ids):
    shifted = input_ids
    if input_ids.shape[0] > 1:
        shifted = torch.cat((input_ids[1:], input_ids[-1:]), dim=0)
    return shifted.index_put((last_token_indices,), next_token_ids.to(input_ids.dtype))


_seed_scatter = _tpu_compile(_seed_scatter_impl)


def check_seed(device, seeds: int, *, compiled: bool = True) -> int:
    """Fused async draft seed vs the separate seed / scatter / pad programs."""
    k = 3
    fail = 0
    seed_fn = _async_draft_seed_compiled if compiled else _async_draft_seed_impl
    scatter_fn = _seed_scatter if compiled else _seed_scatter_impl
    fused_fn = _async_seed_inputs_compiled if compiled else _async_seed_inputs_impl
    for width, total_tokens, qsl_len in (
        (4, 16, 33),
        (8, 32, 33),
        (16, 64, 33),
        (24, 128, 33),
    ):
        for seed in range(seeds):
            g = torch.Generator().manual_seed(seed)
            n = int(torch.randint(1, width + 1, (1,), generator=g))
            d = torch.randint(0, k + 1, (width,), generator=g)
            d[n:] = 0
            nt = torch.full((width, k + 1), -1, dtype=torch.int32)
            for r in range(n):
                acc = int(torch.randint(0, int(d[r]) + 1, (1,), generator=g))
                nt[r, : acc + 1] = torch.randint(
                    0, 1000, (acc + 1,), generator=g, dtype=torch.int32
                )
            q = torch.cumsum(
                torch.cat([torch.zeros(1, dtype=torch.int64), (d + 1).to(torch.int64)]),
                0,
            )
            qsl = torch.full((qsl_len,), int(q[n]), dtype=torch.int32)
            qsl[: n + 1] = q[: n + 1].to(torch.int32)
            ids = torch.randint(
                0, 1000, (total_tokens,), generator=g, dtype=torch.int32
            )
            num_reqs = torch.tensor(n, dtype=torch.int64)
            p = max(16, 1 << (n - 1).bit_length())
            args = (
                nt.to(device),
                d.to(torch.int32).to(device),
                qsl.to(device),
                num_reqs.to(device),
            )
            lti, nti, nrej = seed_fn(*args)
            ref_ids = scatter_fn(ids.to(device), lti, nti)
            ref_g = _maybe_pad_dim0(lti[:p], p)
            out_ids, out_g, out_nrej = fused_fn(*args, ids.to(device), p)
            ok = (
                torch.equal(ref_ids.cpu(), out_ids.cpu())
                and torch.equal(ref_g.cpu(), out_g.cpu())
                and torch.equal(nrej.cpu(), out_nrej.cpu())
            )
            if not ok:
                fail += 1
                if fail <= 10:
                    print(
                        f"SEED MISMATCH width={width} T={total_tokens} "
                        f"n={n} seed={seed}"
                    )
    return fail


@pytest.fixture
def tpu_device():
    dev = torch.device("tpu")
    probe = torch.tensor([17], dtype=torch.int32, device=dev)
    assert probe.cpu().tolist() == [17]
    return dev


def test_async_seed_inputs_impl_matches_separate_cpu():
    assert check_seed(torch.device("cpu"), seeds=5, compiled=False) == 0


@pytest.mark.tpu_test
def test_draft_seed_fused_compiled_matches_separate_tpu(tpu_device):
    assert check_seed(tpu_device, seeds=4, compiled=True) == 0


def test_copy_is_a_drop_in_for_the_shared_proposer():
    """The runner type-checks its drafter against the shared class."""
    from vllm_torchtpu.spec_decode import eagle3 as shared

    proposer = make_proposer()
    assert isinstance(proposer, shared.Eagle3Proposer)
    assert type(proposer).__module__.startswith(
        "vllm_torchtpu.models.qwen4_exp.experimental."
    )


@pytest.mark.parametrize("rows", [[], [0], [1], [2], [0, 2]])
def test_seed_override_matches_eager_overrides(rows):
    """VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL: the fused seed with the override
    vector equals the eager seed with the partial-prefill overrides applied
    (padding rows copy the last real request's override too)."""
    from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
        _async_draft_seed_eager,
    )

    g = torch.Generator().manual_seed(0)
    width, num_reqs, k = 4, 3, 3
    nt = torch.randint(0, 100, (width, k + 1), generator=g, dtype=torch.int32)
    nt[1, 2:] = -1
    num_draft = torch.full((width,), k, dtype=torch.int32)
    qsl = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32)
    overrides = {r: 500 + r for r in rows}
    override = torch.full((width,), -1, dtype=torch.int32)
    for r, tok in overrides.items():
        override[r] = tok
    got = _async_draft_seed_impl(
        nt, num_draft, qsl, torch.tensor(num_reqs, dtype=torch.int64), override
    )
    want = _async_draft_seed_eager(nt, num_draft, qsl, num_reqs, overrides)
    for a, b in zip(got, want):
        assert torch.equal(a, b)


def _seed_runner(device, num_reqs: int) -> SimpleNamespace:
    return SimpleNamespace(
        input_batch=SimpleNamespace(req_ids=[f"r{i}" for i in range(num_reqs)]),
        device=device,
        # The last request in partial prefill seeds from its next prompt token.
        requests={
            f"r{num_reqs - 1}": SimpleNamespace(
                num_computed_tokens=0, get_token_id=lambda _i: 777
            )
        },
        num_tokens_paddings=[16, 32, 64, 128],
        _dp_lockstep_enabled=lambda: False,
        _pcp_enabled=False,
        _mtp_enabled=True,
        _mtp_prefill_only=False,
        # The shared attention metadata path tracks its staged H2D host buffers.
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
    )


def _seed_chunk(device, width: int):
    """Three requests with K=3 verify spans (qsl [0, 4, 8, 12]) in a request
    padding of `width`; the padded qsl and draft-count rows repeat the last."""
    qsl = [0, 4, 8, 12] + [12] * (width - 3)
    return make_chunk(
        input_ids=torch.arange(100, 132, dtype=torch.int32, device=device),
        position_ids=torch.arange(32, dtype=torch.int32, device=device),
        query_start_loc_np=np.array(qsl[:4], dtype=np.int32),
        start_index=0,
        num_reqs=3,
        device=device,
        draft_lengths=torch.full((width,), 3, dtype=torch.int32, device=device),
        attn_ctx=SimpleNamespace(
            query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=device)
        ),
    )


def _prepare(proposer, chunk, next_tokens, discard):
    return proposer._prepare_draft_inputs(
        chunk,
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=discard,
        num_rejected_tokens_np=None,
        scheduler_output=SimpleNamespace(num_scheduled_tokens={"r2": 4}),
        next_tokens_device=next_tokens,
    )


@pytest.mark.parametrize("width", [3, 4, 8])
@pytest.mark.parametrize("discard", [[], [2]], ids=["sampled", "partial-prefill"])
@pytest.mark.parametrize("fused", [True, False], ids=["fused", "unfused"])
def test_async_seed_matches_the_shared_proposer(monkeypatch, width, discard, fused):
    """The async draft inputs of this directory's proposer (the fused seed
    program, or the separate seed + scatter + pad with
    VLLM_TPU_DRAFT_SEED_FUSED off) equal the shared Eagle3Proposer's for the
    same chunk: draft input ids, gather index and rejected counts.

    The fused program runs uncompiled here (`_async_seed_inputs_impl`; the
    tpu backend cannot trace CPU tensors, and the compiled program is checked
    against it on TPU above), so its device gate is opened for CPU."""
    from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode import (
        eagle3 as folder,
    )
    from vllm_torchtpu.spec_decode import eagle3 as shared

    set_features(
        monkeypatch,
        VLLM_TPU_DRAFT_SEED_FUSED=fused,
        VLLM_TPU_FUSED_DRAFT_SEED_PARTIAL=fused,
        VLLM_TPU_DRAFT_SEED_EXTRAS=False,
    )
    fused_calls = []

    def fused_program(*args, **kwargs):
        fused_calls.append(args)
        return folder._async_seed_inputs_impl(*args, **kwargs)

    monkeypatch.setattr(folder, "_async_seed_inputs_compiled", fused_program)
    monkeypatch.setattr(
        folder,
        "_use_fused_async_draft_seed",
        lambda nt, overrides: bool(
            folder.VLLM_TPU_FUSED_ASYNC_DRAFT_SEED
            and folder.plan.value("VLLM_TPU_DRAFT_SEED_FUSED")
            and not overrides
        ),
    )
    # The shared proposer's seed scatter is a tpu_compile program; run this
    # file's own eager scatter instead, so the reference does not reuse the
    # folder's `_draft_seed_input_ids_impl` (the code under test).
    monkeypatch.setattr(
        shared.Eagle3Proposer,
        "_draft_seed_input_ids",
        lambda self, ids, lti, nti: _seed_scatter_impl(ids, lti, nti),
    )
    device = torch.device("cpu")
    # Request 0 accepts 2 of 3 drafts, request 1 none, request 2 all three;
    # padding rows carry no valid token.
    next_tokens = torch.full((width, 4), -1, dtype=torch.int32)
    next_tokens[0, :3] = torch.tensor([91, 92, 201])
    next_tokens[1, :1] = 202
    next_tokens[2, :4] = torch.tensor([93, 94, 95, 203])

    got = []
    for cls in (folder.Eagle3Proposer, shared.Eagle3Proposer):
        proposer = cls(_seed_runner(device, 3), make_proposer().vllm_config)
        got.append(_prepare(proposer, _seed_chunk(device, width), next_tokens, discard))

    assert len(fused_calls) == int(fused)
    (ids, pos, gather, rejected), (ref_ids, ref_pos, ref_gather, ref_rejected) = got
    assert torch.equal(ids, ref_ids)
    assert torch.equal(pos, ref_pos)
    assert torch.equal(gather, ref_gather)
    assert torch.equal(rejected, ref_rejected)
    # The seeds land where the accepted prefixes end: the bonus tokens, or the
    # partial-prefill request's next prompt token.
    assert ids[[2, 4, 11]].tolist() == [201, 202, 777 if discard else 203]
    assert rejected[:3].tolist() == [1, 3, 0]
