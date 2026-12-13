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
"""kernels.bf16_lm_head in interpret mode: the XLA dot's logits, a partial last
vocab tile included."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import bf16_lm_head as k


@pytest.mark.parametrize("rows", [1, 7, 14, 32, 154])
def test_bf16_lm_head_matches_dot(monkeypatch, rows):
    monkeypatch.setattr(k, "BLOCK_V", 256)
    rng = np.random.default_rng(rows)
    hidden, vocab = 512, 1000  # 4 tiles, the last one 232 rows
    x = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((vocab, hidden)) * 0.05, jnp.bfloat16)
    got = k.bf16_lm_head(x, w, interpret=True)
    want = jax.lax.dot_general(
        x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    assert got.shape == (rows, vocab) and got.dtype == jnp.bfloat16
    np.testing.assert_allclose(
        np.asarray(got, np.float32), np.asarray(want, np.float32), rtol=1e-2, atol=1e-2
    )


# --- arming (TPU_LM_HEAD_PALLAS_MAX_ROWS): which heads take the call ---------


def _head(dtype=None, method=None):
    import torch
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    h = torch.nn.Module()
    h.weight = torch.nn.Parameter(
        torch.zeros(8, 4, dtype=dtype or torch.bfloat16), requires_grad=False
    )
    h.quant_method = method if method is not None else UnquantizedEmbeddingMethod()
    return h


def _owner(head):
    import torch

    m = torch.nn.Module()
    m.lm_head = head
    m.logits_processor = None
    return m


@pytest.fixture
def lmp(monkeypatch):
    lmp = pytest.importorskip("vllm_torchtpu.layers.adapter.lm_head_pallas")
    monkeypatch.setattr(lmp, "_logits", lambda: None)
    return lmp


def test_arm_skips_target_e4m3_head_and_arms_draft(lmp):
    """TARGET_FP8 first: the target's head is the e4m3 copy, the draft keeps
    the bf16 module: only the draft head is armed."""
    target = _head(method=object())  # stands in for Fp8LMHeadMethod
    draft = _head()
    assert lmp.arm(_owner(target), _owner(draft)) == ["draft"]
    assert type(draft.quant_method) is lmp.PallasLMHeadMethod
    assert type(target.quant_method) is object


def test_arm_shared_head_once(lmp):
    head = _head()
    assert lmp.arm(_owner(head), _owner(head)) == ["target+draft"]
    assert type(head.quant_method) is lmp.PallasLMHeadMethod


def test_arm_none_when_no_bf16_head(lmp):
    import torch

    assert lmp.arm(_owner(_head(dtype=torch.float32)), None) == []


def test_apply_routes_by_rows(lmp, monkeypatch):
    """Rows above the cap, a bias, or a non-bf16 input keep the parent's
    unquantized matmul; calls at or under it take the op."""
    import torch

    monkeypatch.setattr(lmp.envs, "TPU_LM_HEAD_PALLAS_MAX_ROWS", 16)
    calls = []

    def fake_op(x, w):
        calls.append(tuple(x.shape))
        return torch.nn.functional.linear(x, w)

    head = _head()
    torch.nn.init.normal_(head.weight)
    method = lmp.PallasLMHeadMethod()
    method._op = fake_op
    x = torch.randn(2, 7, 4, dtype=torch.bfloat16)
    want = torch.nn.functional.linear(x, head.weight)
    torch.testing.assert_close(method.apply(head, x), want)
    assert calls == [(14, 4)]
    big = torch.randn(17, 4, dtype=torch.bfloat16)
    torch.testing.assert_close(
        method.apply(head, big), torch.nn.functional.linear(big, head.weight)
    )
    method.apply(head, x[0], bias=torch.zeros(8, dtype=torch.bfloat16))
    assert calls == [(14, 4)]


def test_flag_off_default(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_LM_HEAD_PALLAS_MAX_ROWS", raising=False)
    assert envs.environment_variables["TPU_LM_HEAD_PALLAS_MAX_ROWS"]() == 0
