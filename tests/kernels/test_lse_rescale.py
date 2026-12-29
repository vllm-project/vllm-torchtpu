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
"""Pallas `lse_rescale_head_major` and `lse_rescale_quantize` vs the XLA
expressions they replace."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import lse_rescale as lse_rescale_mod
from vllm_torchtpu.kernels.lse_rescale import (
    lse_rescale_head_major,
    lse_rescale_quantize,
)
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor


def _reference(output, lse, merged_lse, out_dtype):
    weight = jnp.exp(lse - merged_lse)[..., None]
    weighted = jnp.where(weight > 0, output.astype(jnp.float32) * weight, 0.0)
    return jnp.swapaxes(weighted.astype(out_dtype), 0, 1)


def _partial(tokens, heads, dim, in_dtype="bfloat16", ranks=4):
    """Rank 0's partial, lse and the merged lse. Rank 0 owns none of every
    third token: its lse is -inf there and its partial NaN."""
    rng = np.random.default_rng(tokens * heads + dim)
    output = rng.standard_normal((tokens, heads, dim)).astype(np.float32)
    lses = (rng.standard_normal((ranks, tokens, heads)) * 4).astype(np.float32)
    empty = np.arange(tokens) % 3 == 0
    lses[0, empty] = -np.inf
    output[empty] = np.nan
    merged = jax.nn.logsumexp(jnp.asarray(lses), axis=0)
    return jnp.asarray(output, jnp.dtype(in_dtype)), jnp.asarray(lses[0]), merged


@pytest.mark.tpu_test
@pytest.mark.parametrize("in_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("out_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("heads,dim", [(64, 512), (8, 128)])
@pytest.mark.parametrize("tokens", [16, 200, 4096])
def test_matches_reference(tokens, heads, dim, in_dtype, out_dtype):
    output, lse, merged = _partial(tokens, heads, dim, in_dtype=in_dtype)
    got = np.asarray(lse_rescale_head_major(output, lse, merged, out_dtype), np.float32)
    want = np.asarray(_reference(output, lse, merged, out_dtype), np.float32)
    assert got.shape == (heads, tokens, dim)
    assert not np.isnan(got).any()
    rtol = 1e-2 if out_dtype == "bfloat16" else 1e-5
    np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-6)


@pytest.mark.tpu_test
@pytest.mark.parametrize("in_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("heads,dim", [(64, 256), (8, 128)])
@pytest.mark.parametrize("tokens", [16, 200, 2304])
def test_quantized_matches_reference(tokens, heads, dim, in_dtype):
    output, lse, merged = _partial(tokens, heads, dim, in_dtype=in_dtype)
    head_major = jnp.swapaxes(output, 0, 1)
    chunk = 1024
    q, scale = [], []
    for start in range(0, tokens, chunk):
        stop = min(start + chunk, tokens)
        q_c, s_c = lse_rescale_quantize(
            head_major, lse[start:stop], merged[start:stop], start, "float8_e4m3fn"
        )
        assert q_c.shape == (stop - start, heads * dim)
        assert s_c.shape == (stop - start, 1)
        q.append(q_c)
        scale.append(s_c)
    q, scale = jnp.concatenate(q), jnp.concatenate(scale)
    weighted = jnp.swapaxes(_reference(output, lse, merged, "float32"), 0, 1)
    want_q, want_scale = quantize_tensor(
        weighted.reshape(tokens, -1), jnp.float8_e4m3fn
    )
    np.testing.assert_allclose(scale, want_scale, rtol=1e-6)
    got = np.asarray(q.astype(jnp.float32) * scale)
    want = np.asarray(want_q.astype(jnp.float32) * want_scale)
    assert not np.isnan(got).any()
    np.testing.assert_array_equal(got[::3], 0.0)
    np.testing.assert_array_less(
        np.abs(got - want), np.abs(want) / 8 + np.asarray(scale) / 256
    )


def test_lse_rescale_quantize_bounds_vmem_limit(monkeypatch):
    seen: list[tuple[int, int]] = []

    def fake_pallas_call(_fn, *, grid, in_specs, out_specs, out_shape, compiler_params):
        del grid, out_specs, out_shape
        seen.append((in_specs[0].block_shape[0], compiler_params.vmem_limit_bytes))
        return lambda *_a: (None, None)

    monkeypatch.setattr(lse_rescale_mod.pl, "pallas_call", fake_pallas_call)
    output = jnp.zeros((64, 512, 256), dtype=jnp.bfloat16)
    lse = jnp.zeros((512, 64), dtype=jnp.float32)

    # 64 MiB chip keeps block=128; 16 MiB chip shrinks block so VMEM fits.
    for vmem_mib, want_block, want_limit in (
        (64, 128, 28 << 20),
        (16, 32, 10 << 20),
    ):
        seen.clear()
        vmem_bytes = vmem_mib << 20
        monkeypatch.setattr(
            lse_rescale_mod.pltpu,
            "get_tpu_info",
            lambda v=vmem_bytes: SimpleNamespace(vmem_capacity_bytes=v),
        )
        lse_rescale_quantize(output, lse, lse, 0, "float8_e4m3fn")
        block, limit = seen[-1]
        assert block == want_block
        assert limit == want_limit
        assert limit <= vmem_bytes * 3 // 4
        with pytest.raises(ValueError, match="not a multiple of"):
            lse_rescale_quantize(output, lse, lse, block // 2, "float8_e4m3fn")

    # Even block=8 exceeds a tiny VMEM cap -> ValueError.
    monkeypatch.setattr(
        lse_rescale_mod.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(vmem_capacity_bytes=6 << 20),
    )
    with pytest.raises(ValueError, match="exceeds TPU VMEM budget"):
        lse_rescale_quantize(output, lse, lse, 0, "float8_e4m3fn")
