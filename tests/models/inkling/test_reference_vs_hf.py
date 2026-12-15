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
"""Cross-checks the float64 oracles in reference.py against transformers'
Inkling modules on tiny shapes: the whole attention module (projections,
q/k norms, short convs, relative bias, log scaling, masks) and the short
convolution. Skipped where transformers has no ``models/inkling``."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.models.inkling import reference

hf = pytest.importorskip("transformers.models.inkling.modeling_inkling")
masking_utils = pytest.importorskip("transformers.masking_utils")
InklingTextConfig = pytest.importorskip(
    "transformers.models.inkling.configuration_inkling"
).InklingTextConfig

_ATOL = 1e-6


def _randomize(module: torch.nn.Module, seed: int) -> torch.nn.Module:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.3)
    return module.double().eval()


@pytest.mark.parametrize("sliding", [True, False], ids=["sliding", "global"])
def test_attention_oracle_matches_hf(sliding: bool) -> None:
    """Sliding: window 5 = bias extent; global: extent 6 with log scaling
    from position 4 on, over 13 tokens."""
    config = InklingTextConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=5,
        d_rel=4,
        rel_extent=6,
        log_scaling_n_floor=4,
        log_scaling_alpha=0.3,
        local_layer_ids=[0],
    )
    config._attn_implementation = "eager"
    layer = 0 if sliding else 1
    attn = _randomize(hf.InklingAttention(config, layer), layer)
    num_tokens = 13
    hidden = torch.randn(
        1, num_tokens, 32, generator=torch.Generator().manual_seed(9)
    ).double()
    positions = torch.arange(num_tokens)
    mask_fn = (
        masking_utils.sliding_window_causal_mask_function(5)
        if sliding
        else masking_utils.causal_mask_function
    )
    allowed = mask_fn(0, 0, positions[:, None], positions[None, :])
    mask = torch.zeros(allowed.shape, dtype=torch.float64).masked_fill(
        ~allowed, torch.finfo(torch.float64).min
    )
    with torch.no_grad():
        expected, _ = attn(hidden, mask[None, None])
        x = hidden[0]
        q = attn.q_norm(attn.q_proj(x).view(num_tokens, 4, 8))
        k = attn.k_norm(attn.k_sconv(attn.k_proj(hidden))[0].view(num_tokens, -1, 8))
        v = attn.v_sconv(attn.v_proj(hidden))[0].view(num_tokens, -1, 8)
        rel = attn.r_proj(x).view(num_tokens, 4, 4)
        out = reference.attention(
            q.numpy(),
            k.numpy(),
            v.numpy(),
            rel.numpy(),
            attn.rel_logits_proj.proj.numpy(),
            positions.numpy(),
            scale=1 / 8,
            window=5 if sliding else None,
            log_scaling=None if sliding else (4.0, 0.3),
        )
        actual = attn.o_proj(torch.from_numpy(out).reshape(num_tokens, -1))
    np.testing.assert_allclose(actual.numpy(), expected[0].numpy(), atol=_ATOL)


def test_short_conv_oracle_matches_hf() -> None:
    conv = _randomize(hf.InklingShortConvolution(16, 4, 0, 0), 2)
    x = torch.randn(1, 11, 16, generator=torch.Generator().manual_seed(3)).double()
    with torch.no_grad():
        expected = conv(x)[0].numpy()
    taps = conv.conv1d.weight.detach()[:, 0, :].numpy()[:, ::-1].T
    np.testing.assert_allclose(
        reference.short_conv(x[0].numpy(), taps), expected, atol=_ATOL
    )
