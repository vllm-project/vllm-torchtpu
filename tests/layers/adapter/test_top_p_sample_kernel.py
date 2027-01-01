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


@pytest.mark.parametrize("all_pad", [False, True])
def test_lockstep_skip_pad_and_keyed_bits(all_pad):
    """Lockstep top_p_rows with skip_pad: all-pad calls return 0; mixed calls
    zero padding rows and match non-skip_pad bit-for-bit on real rows."""
    torch.manual_seed(17 + int(all_pad))
    rows, vocab = 8, 4 * 128
    shape = (rows, vocab // 128, 128)
    logits = jnp.asarray((torch.randn(rows, vocab) * 3).numpy().reshape(shape)).astype(
        jnp.bfloat16
    )
    keys = jnp.asarray(np.arange(10, 10 + rows, dtype=np.int32))
    drafts = jnp.asarray(np.array([-1, 0, 5, 17, 128, 255, 300, 400], dtype=np.int32))
    temps = np.array([0.0, 0.7, 1.0, 1.3, 0.5, 2.0, 0.9, 1.1], dtype=np.float32)
    top_p = np.array([1.0, 0.9, 0.95, 0.5, 1.0, 0.8, 0.99, 0.7], dtype=np.float32)
    ref = kernel.top_p_rows(
        logits, keys, jnp.asarray(np.stack([temps, top_p])), drafts, interpret=True
    )
    pad_top_p = top_p.copy()
    if all_pad:
        pad_top_p[:] = kernel.PAD_TOP_P
    else:
        pad_top_p[[2, 5, 7]] = kernel.PAD_TOP_P
    got = kernel.top_p_rows(
        logits,
        keys,
        jnp.asarray(np.stack([temps, pad_top_p])),
        drafts,
        interpret=True,
        skip_pad=True,
    )
    got_tok = np.asarray(got)[:rows, 0]
    ref_tok = np.asarray(ref)[:rows, 0]
    if all_pad:
        assert np.all(got_tok == 0)
    else:
        assert np.all(got_tok[[2, 5, 7]] == 0)
        np.testing.assert_array_equal(
            got_tok[[0, 1, 3, 4, 6]], ref_tok[[0, 1, 3, 4, 6]]
        )
