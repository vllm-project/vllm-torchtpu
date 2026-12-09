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
"""Cross-checks the float64 oracles in reference.py against HF transformers'
Inkling2 modules on tiny shapes.

Skipped unless the installed transformers ships ``models/inkling2`` (newer than
the pinned one); run it with such an environment, e.g.
``PYTHONPATH=. <python> -m pytest tests/models/inkling2_mini/test_reference_vs_hf.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.models.inkling2_mini import reference

hf = pytest.importorskip("transformers.models.inkling2.modeling_inkling2")
masking_utils = pytest.importorskip("transformers.masking_utils")
Inkling2TextConfig = pytest.importorskip(
    "transformers.models.inkling2.configuration_inkling2"
).Inkling2TextConfig

_ATOL = 1e-5


def _config(**overrides: object) -> object:
    params = dict(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        d_rel=4,
        rel_extent=6,
        sliding_window_size=8,
        num_hidden_layers=2,
        log_scaling_n_floor=4,
    )
    params.update(overrides)
    return Inkling2TextConfig(**params)


def _randomize(module: torch.nn.Module, seed: int) -> torch.nn.Module:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype))
    return module.double().eval()


@pytest.mark.parametrize("window", [None, 5])
@pytest.mark.parametrize("q_offset", [0, 9])
def test_attention_oracle_matches_hf(window: int | None, q_offset: int) -> None:
    """Bias extent, sink column, GQA map, causal and window masks match HF."""
    config = _config()
    heads, kv_heads, head_dim, d_rel = 4, 2, 8, 4
    q_len = 7
    kv_len = q_offset + q_len
    gen = torch.Generator().manual_seed(0)
    hidden = torch.randn(1, q_len, config.hidden_size, generator=gen).double()
    q = torch.randn(1, heads, q_len, head_dim, generator=gen).double()
    k = torch.randn(1, kv_heads, kv_len, head_dim, generator=gen).double()
    v = torch.randn(1, kv_heads, kv_len, head_dim, generator=gen).double()
    sinks = torch.randn(1, heads, q_len, 1, generator=gen).double()
    positions = torch.arange(q_offset, kv_len)

    bias_module = _randomize(
        hf.Inkling2RelativePositionBias(config, heads, config.rel_extent, True), 1
    )
    distance = positions[:, None] - torch.arange(kv_len)[None, :]
    position_bias = bias_module(hidden, distance, positions[None])
    mask_fn = (
        masking_utils.causal_mask_function
        if window is None
        else masking_utils.sliding_window_causal_mask_function(window)
    )
    allowed = mask_fn(0, 0, positions[:, None], torch.arange(kv_len)[None, :])
    mask = torch.zeros(allowed.shape, dtype=torch.float64).masked_fill(
        ~allowed, torch.finfo(torch.float64).min
    )
    module = SimpleNamespace(num_key_value_groups=heads // kv_heads, training=False)
    expected, _ = hf.eager_attention_forward(
        module,
        q,
        k,
        v,
        mask[None, None],
        scaling=head_dim**-0.5,
        position_bias=position_bias,
        sinks=sinks,
    )

    with torch.no_grad():
        rel_states = bias_module.norm(
            bias_module.linear(hidden).view(1, q_len, heads, d_rel), positions[None]
        )
    actual = reference.attention(
        q[0].transpose(0, 1).numpy(),
        k[0].transpose(0, 1).numpy(),
        v[0].transpose(0, 1).numpy(),
        rel_states[0].numpy(),
        bias_module.proj.detach().numpy(),
        sinks[0, :, :, 0].T.numpy(),
        positions.numpy(),
        scale=head_dim**-0.5,
        window=window,
    )
    np.testing.assert_allclose(actual, expected[0].detach().numpy(), atol=_ATOL)


def test_static_conv_oracle_matches_hf() -> None:
    conv = _randomize(hf.Inkling2ShortConvolution(16, 4, 0, 0), 2)
    x = torch.randn(1, 11, 16, generator=torch.Generator().manual_seed(3)).double()
    with torch.no_grad():
        expected = conv(x)[0].numpy()
    taps = conv.conv1d.weight.detach()[:, 0, :].numpy()[:, ::-1].T
    np.testing.assert_allclose(
        reference.short_conv(x[0].numpy(), taps), expected, atol=_ATOL
    )


def test_dynamic_conv_oracle_matches_hf() -> None:
    conv = _randomize(hf.Inkling2DynamicShortConvolution(16, 12, 2, 4, 0, 0), 4)
    gen = torch.Generator().manual_seed(5)
    x = torch.randn(1, 11, 16, generator=gen).double()
    dyn_in = torch.randn(1, 11, 12, generator=gen).double()
    with torch.no_grad():
        expected = conv(x, dyn_in)[0].numpy()
        dyn_taps = conv.weight_proj(dyn_in)[0].view(11, 2, 4).numpy()
    actual = reference.short_conv(
        x[0].numpy(), conv.static_weight.detach().numpy(), dyn_taps
    )
    np.testing.assert_allclose(actual, expected, atol=_ATOL)


@pytest.mark.parametrize("num_queries", [1, 3])
def test_block_attn_res_oracle_matches_hf(num_queries: int) -> None:
    config = _config()
    module = _randomize(hf.Inkling2BlockAttentionResidual(config, num_queries), 6)
    gen = torch.Generator().manual_seed(7)
    blocks = torch.randn(1, 5, 3, 32, generator=gen).double()
    partial = torch.randn(1, 5, 32, generator=gen).double()
    with torch.no_grad():
        expected = np.stack([o[0].numpy() for o in module(blocks, partial)])
    sources = [*blocks[0].unbind(1), partial[0]]
    actual = reference.block_attn_res(
        [s.numpy() for s in sources], module.query.detach().numpy()
    )
    np.testing.assert_allclose(actual, expected, atol=_ATOL)
