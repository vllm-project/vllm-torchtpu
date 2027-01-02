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
"""TPU_SAMPLER_TOP_P_KERNEL: the dense-row top-p recovery kernel (interpret
mode) against `rejection_sampler._recover_tokens`'s XLA path."""

import numpy as np
import pytest
import torch

jnp = pytest.importorskip("jax.numpy")

from vllm_torchtpu.models.minimax_m3.experimental import settings  # noqa: E402
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (  # noqa: E402
    top_p_sample as kernel,
)
from vllm_torchtpu.models.minimax_m3.experimental.sample import (  # noqa: E402
    rejection_sampler as rs,
)


def _kernel_tokens(logits, drafts, temps, top_p, u):
    rows, vocab = logits.shape
    shape = (rows, vocab // 128, 128)
    params = np.stack([temps.numpy(), top_p.numpy()]).astype(np.float32)
    out = kernel.top_p_rows(
        jnp.asarray(logits.float().numpy().reshape(shape)).astype(jnp.bfloat16),
        jnp.asarray(u.numpy().reshape(shape)),
        jnp.asarray(params),
        jnp.asarray(drafts.numpy().astype(np.int32)),
        interpret=True,
    )
    return torch.from_numpy(np.asarray(out)[:rows, 0].copy())


@pytest.mark.parametrize("rows", [1, 5, 8])
def test_kernel_matches_xla_recovery(rows):
    torch.manual_seed(rows)
    vocab = 4 * 128 + 128
    logits = (torch.randn(rows, vocab) * 3).bfloat16()
    drafts = torch.randint(-1, vocab, (rows,))
    temps = torch.tensor([0.0, 0.7, 1.0, 1.3, 0.5, 2.0, 0.9, 1.1][:rows])
    top_p = torch.tensor([1.0, 0.9, 0.95, 0.5, 1.0, 0.8, 0.99, 0.7][:rows])
    u = torch.rand(rows, vocab)
    want = rs._recover_tokens(
        logits.float(),
        drafts,
        temps.view(-1, 1),
        torch.zeros(rows, 1, dtype=torch.int32),
        top_p.view(-1, 1),
        u,
        0,
        True,
        None,
        apply_top_k=False,
    ).to(torch.int32)
    got = _kernel_tokens(logits, drafts, temps, top_p, u)
    assert torch.equal(got, want.view(-1)), (got, want)


def _xla_tokens(logits, drafts, temps, top_p, u):
    rows = logits.shape[0]
    return (
        rs._recover_tokens(
            logits.float(),
            drafts,
            temps.view(-1, 1),
            torch.zeros(rows, 1, dtype=torch.int32),
            top_p.view(-1, 1),
            u,
            0,
            True,
            None,
            apply_top_k=False,
        )
        .to(torch.int32)
        .view(-1)
    )


def test_draft_exclusion_and_no_mass_fallback():
    """Row 0: the draft is the top logit at a low temperature, so it holds
    most of the mass and must be excluded (no top-p, so other tokens keep
    mass). Row 1: top_p is so small that only the draft survives, so no mass
    is left and the row falls back to the target argmax (the draft itself)."""
    torch.manual_seed(7)
    rows, vocab = 2, 4 * 128 + 128
    logits = (torch.randn(rows, vocab) * 3).bfloat16()
    logits[:, 37] = logits.float().max() + 1.0
    argmax = logits.float().argmax(-1)
    drafts = argmax.clone()
    temps = torch.tensor([0.3, 0.7])
    top_p = torch.tensor([1.0, 0.01])
    u = torch.rand(rows, vocab)
    want = _xla_tokens(logits, drafts, temps, top_p, u)
    got = _kernel_tokens(logits, drafts, temps, top_p, u)
    assert torch.equal(got, want), (got, want)
    assert got[0] != argmax[0]
    assert got[1] == argmax[1]


def test_dispatch_off_by_default(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental import envs
    from vllm_torchtpu.models.minimax_m3.experimental.sample import top_p_sample

    monkeypatch.delitem(settings.ACTIVE, "TPU_SAMPLER_TOP_P_KERNEL", raising=False)
    assert envs.TPU_SAMPLER_TOP_P_KERNEL is False
    assert top_p_sample.arm() is False
    assert not top_p_sample.applies(torch.zeros(2, 256))


@pytest.mark.parametrize("rows", [1, 8])
def test_top_p_rows_compiles_for_tpu7x(rows):
    """Mosaic lowering of the SMEM scalars, the full-slab VMEM inputs, the
    (8, 128) output and the bisection loop at the served vocab (200064 =
    1563 x 128 lanes; deviceless AOT compile)."""
    from tests.models.minimax_m3.experimental.tpu7x_aot import compile_for_tpu7x

    groups, lanes = 200064 // 128, 128
    compiled = compile_for_tpu7x(
        kernel.top_p_rows,
        ((rows, groups, lanes), jnp.bfloat16),
        ((rows, groups, lanes), jnp.float32),
        ((2, rows), jnp.float32),
        ((rows,), jnp.int32),
    )
    assert compiled.out_info.shape == (kernel.ROWS, 128)
