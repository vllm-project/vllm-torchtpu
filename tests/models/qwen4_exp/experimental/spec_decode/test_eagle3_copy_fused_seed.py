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
seed, scatter and pad programs.
"""

import pytest
import torch

# TODO(DRZDONG): drop this guard once #2608, #2627, #3221, #3380, #3566, #4192 are on
# main. Until then the shared code this module needs is missing there and the module is
# skipped.
try:
    from vllm_torchtpu.compilation.graph_fingerprint import (
        mark_rank_dependent,  # noqa: F401
    )
    from vllm_torchtpu.compilation.tpu_compiler import (
        register_compile_cache_key,  # noqa: F401
    )
    from vllm_torchtpu.runner.model_adapters import ModelHooks  # noqa: F401
    from vllm_torchtpu.spec_decode import proposer_registry  # noqa: F401
    from vllm_torchtpu.spec_decode.utils import DraftColumns  # noqa: F401
    from vllm_torchtpu.worker import cpu_pinning  # noqa: F401
except ImportError:
    pytest.skip(
        "needs #2608, #2627, #3221, #3380, #3566, #4192 (not on main yet)",
        allow_module_level=True,
    )

from tests.models.qwen4_exp.experimental.spec_decode.eagle3_copy_utils import (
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
    from vllm_torchtpu.models.qwen4_exp.experimental import hooks
    from vllm_torchtpu.spec_decode import eagle3 as shared

    proposer = make_proposer()
    assert isinstance(proposer, shared.Eagle3Proposer)
    assert type(proposer).__module__.startswith(
        "vllm_torchtpu.models.qwen4_exp.experimental."
    )
    built = hooks._make_draft_proposer(proposer.runner, proposer.vllm_config)
    assert type(built) is type(proposer)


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
