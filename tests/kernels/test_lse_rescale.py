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
"""Pallas `lse_rescale_head_major`, `lse_rescale_quantize` and
`quantize_head_major_rows` vs the XLA expressions they replace."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.lse_rescale import (
    lse_rescale_head_major,
    lse_rescale_quantize,
    quantize_head_major_rows,
)
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_prequantized_matmul,
)


def _reference(output, lse, merged_lse, out_dtype):
    weight = jnp.exp(lse - merged_lse)[..., None]
    weighted = jnp.where(weight > 0, output.astype(jnp.float32) * weight, 0.0)
    return jnp.swapaxes(weighted.astype(out_dtype), 0, 1)


def _partial(tokens, heads, dim, ranks=4):
    """Rank 0's partial, lse and the merged lse. Rank 0 owns none of every
    third token: its lse is -inf there and its partial NaN."""
    rng = np.random.default_rng(tokens * heads + dim)
    output = rng.standard_normal((tokens, heads, dim)).astype(np.float32)
    lses = (rng.standard_normal((ranks, tokens, heads)) * 4).astype(np.float32)
    empty = np.arange(tokens) % 3 == 0
    lses[0, empty] = -np.inf
    output[empty] = np.nan
    merged = jax.nn.logsumexp(jnp.asarray(lses), axis=0)
    return jnp.asarray(output, jnp.bfloat16), jnp.asarray(lses[0]), merged


@pytest.mark.tpu_test
@pytest.mark.parametrize("out_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("heads,dim", [(64, 512), (16, 128), (8, 128), (4, 64)])
@pytest.mark.parametrize("tokens", [1, 4, 16, 200, 4096])
def test_matches_reference(tokens, heads, dim, out_dtype):
    output, lse, merged = _partial(tokens, heads, dim)
    got = np.asarray(lse_rescale_head_major(output, lse, merged, out_dtype), np.float32)
    want = np.asarray(_reference(output, lse, merged, out_dtype), np.float32)
    assert got.shape == (heads, tokens, dim)
    assert not np.isnan(got).any()
    # Mosaic's exp and XLA's differ by an ulp; bf16 can round either way.
    rtol = 1e-2 if out_dtype == "bfloat16" else 1e-5
    np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-6)


@pytest.mark.tpu_test
@pytest.mark.parametrize("heads,dim", [(64, 256), (8, 128)])
@pytest.mark.parametrize("tokens", [1, 200, 2304, 4096])
def test_quantized_matches_reference(tokens, heads, dim):
    output, lse, merged = _partial(tokens, heads, dim)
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
    # The weighted partial, quantized per token as XLA's quantized matmul does.
    weighted = jnp.swapaxes(_reference(output, lse, merged, "float32"), 0, 1)
    want_q, want_scale = quantize_tensor(
        weighted.reshape(tokens, -1), jnp.float8_e4m3fn
    )
    np.testing.assert_allclose(scale, want_scale, rtol=1e-6)
    got = np.asarray(q.astype(jnp.float32) * scale)
    want = np.asarray(want_q.astype(jnp.float32) * want_scale)
    assert not np.isnan(got).any()
    np.testing.assert_array_equal(got[::3], 0.0)  # rank 0 owns none of these
    # Mosaic's exp and XLA's differ by an ulp, which can tip a value to the
    # next FP8 step: an eighth of it, or the subnormal step, scale / 512.
    np.testing.assert_array_less(
        np.abs(got - want), np.abs(want) / 8 + np.asarray(scale) / 256
    )


def _merged_chunks(chunks, heads, rows, dim):
    """Head-major reduce-scatter outputs of a c4k merge, one chunk scaled up
    per chunk; one token all zero (scale 1)."""
    rng = np.random.default_rng(chunks * rows + heads)
    parts = [
        jnp.asarray(rng.standard_normal((heads, rows, dim)) * (0.01 + c), jnp.bfloat16)
        for c in range(chunks)
    ]
    parts[1] = parts[1].at[:, 7, :].set(0)
    return parts


def _quantize_chunks(parts, **kw):
    total = sum(p.shape[1] for p in parts)
    q = scale = None
    start = 0
    for p in parts:
        q, scale = quantize_head_major_rows(
            p, start, total, "float8_e4m3fn", q, scale, **kw
        )
        start += p.shape[1]
    return q, scale


def _assert_quant_bit_exact(parts, q, scale):
    rows = jnp.concatenate([jnp.swapaxes(p, 0, 1) for p in parts])
    want_q, want_s = quantize_tensor(rows.reshape(rows.shape[0], -1), jnp.float8_e4m3fn)
    np.testing.assert_array_equal(
        np.asarray(q).view(np.uint8), np.asarray(want_q).view(np.uint8)
    )
    np.testing.assert_array_equal(
        np.asarray(scale).view(np.uint32), np.asarray(want_s).view(np.uint32)
    )


@pytest.mark.parametrize("chunks,rows", [(8, 512), (2, 256)])
def test_quantize_head_major_rows_interpret_is_quantize_tensor(chunks, rows):
    parts = _merged_chunks(chunks, 32, rows, 256)
    _assert_quant_bit_exact(parts, *_quantize_chunks(parts, interpret=True))


@pytest.mark.tpu_test
@pytest.mark.parametrize("chunks,rows", [(8, 512), (2, 1024)])
def test_quantize_head_major_rows_is_quantize_tensor(chunks, rows):
    parts = _merged_chunks(chunks, 32, rows, 256)
    _assert_quant_bit_exact(parts, *jax.jit(_quantize_chunks)(parts))


def test_quantize_head_major_rows_feeds_the_matmul_without_a_copy(monkeypatch):
    """Eight c4k chunks quantized into one buffer feed o_proj's fp8 matmul
    directly: the only temporaries are that fp8 buffer and its lane-padded
    scales (no assembled bf16 rows, no relayout copy: 129 MiB left to XLA)."""
    from jax._src import tpu_custom_call
    from jax.experimental import topologies

    monkeypatch.setattr(tpu_custom_call, "ir_version_override", lambda: 16)
    topo = topologies.get_topology_desc(
        platform="tpu",
        topology_name="tpu7x:2x2x1",
        chip_config_name="megachip",
        num_slices=1,
    )
    heads, rows, dim, chunks, n_out = 32, 512, 256, 8, 6144

    def project(parts, w, w_s):
        q, scale = _quantize_chunks(parts)
        return xla_prequantized_matmul(q, scale, w, w_s)

    with jax.default_device(topo.devices[0]):
        comp = (
            jax.jit(project)
            .lower(
                [jax.ShapeDtypeStruct((heads, rows, dim), jnp.bfloat16)] * chunks,
                jax.ShapeDtypeStruct((heads * dim, n_out), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((n_out,), jnp.float32),
            )
            .compile()
        )
    fp8_rows = chunks * rows * heads * dim
    assert comp.memory_analysis().temp_size_in_bytes < fp8_rows + (4 << 20)
