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

from vllm_torchtpu.kernels import top_p_sample as kernel  # noqa: E402
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs  # noqa: E402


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


def test_dispatch_off_by_default(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter.sample import top_p_sample

    monkeypatch.delenv("TPU_SAMPLER_TOP_P_KERNEL", raising=False)
    assert envs.TPU_SAMPLER_TOP_P_KERNEL is False
    assert top_p_sample.arm() is False
    assert not top_p_sample.applies(torch.zeros(2, 256))


@pytest.mark.parametrize("rows", [3, 8])
def test_looped_full_verify_matches_straight_line(rows):
    """The served full-verify variant (keyed, logit search, gathered p(draft))
    runs `_looped_kernel` from `_LOOP_MIN_ROWS` rows; each row must match the
    same row through the straight-line kernel (one-row calls). The slab's
    last vreg block is partial (G = 131) and the rows cover greedy, no top-p,
    a padding row, draft -1 and a draft in the last rows. Interpret mode's
    CPU sums may associate differently from Mosaic's, so p(draft) is compared
    to 1e-6; the bitwise equality is a TPU property (checked on tpu7x)."""
    rng = np.random.default_rng(rows)
    groups = 131
    logits = (rng.standard_normal((rows, groups, 128)) * 3).astype(np.float32)
    logits[0, groups - 1, 5] = logits[0].max() + 5
    keys = rng.integers(-(2**31), 2**31 - 1, rows).astype(np.int32)
    temps = np.array([0.0, 1.0, 0.7, 1.0, 1.3, 1.0, 0.9, 1.0][:rows], np.float32)
    top_p = np.array([0.95, 1.0, 0.9, kernel.PAD_TOP_P, 0.8, 0.95, 0.5, 0.99][:rows])
    draft = rng.integers(0, groups * 128, rows).astype(np.int32)
    draft[1] = -1
    draft[-1] = groups * 128 - 3
    params = np.stack([temps, top_p.astype(np.float32)])

    def run(lo, hi):
        out = kernel.top_p_rows(
            jnp.asarray(logits[lo:hi]).astype(jnp.bfloat16),
            jnp.asarray(keys[lo:hi]),
            jnp.asarray(params[:, lo:hi]),
            jnp.asarray(draft[lo:hi]),
            interpret=True,
            skip_pad=True,
            full=True,
            logit_search=True,
            gather_draft=True,
        )
        return np.asarray(out)[: hi - lo, :3]

    looped = run(0, rows)
    single = np.concatenate([run(r, r + 1) for r in range(rows)])
    np.testing.assert_array_equal(looped[:, :2], single[:, :2])
    np.testing.assert_allclose(
        looped[:, 2].view(np.float32), single[:, 2].view(np.float32), rtol=1e-6
    )
