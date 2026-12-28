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
`quantize_head_major_pieces` vs the XLA expressions they replace."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.lse_rescale import (
    lse_rescale_head_major,
    lse_rescale_quantize,
    quantize_head_major_pieces,
)
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor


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


@pytest.mark.parametrize(
    "interpret", [True, pytest.param(False, marks=pytest.mark.tpu_test)]
)
@pytest.mark.parametrize(
    ("pieces", "heads", "rows", "dim"),
    [(8, 32, 512, 256), (2, 32, 1024, 256), (3, 16, 48, 128)],
)
def test_pieces_quantize_is_o_proj_quant_bit_for_bit(
    pieces, heads, rows, dim, interpret
):
    """The head-major merge pieces, quantized per token in one pass, are
    bitwise `quantize_tensor` of their token-major concatenation (an all-zero
    token included); a piece out of order is not."""
    rng = np.random.default_rng(pieces * rows + heads)
    parts = [
        jnp.array(
            rng.standard_normal((heads, rows, dim))
            * np.exp(rng.standard_normal((1, rows, 1))),
            jnp.bfloat16,
        )
        for _ in range(pieces)
    ]
    parts[0] = parts[0].at[:, 5, :].set(0)
    q, scale = quantize_head_major_pieces(
        tuple(parts), "float8_e4m3fn", interpret=interpret
    )
    tokens_major = jnp.concatenate([p.transpose(1, 0, 2) for p in parts])
    ref_q, ref_scale = quantize_tensor(
        tokens_major.reshape(pieces * rows, heads * dim), jnp.float8_e4m3fn
    )
    np.testing.assert_array_equal(
        np.asarray(q).view(np.uint8), np.asarray(ref_q).view(np.uint8)
    )
    np.testing.assert_array_equal(
        np.asarray(scale).view(np.uint32), np.asarray(ref_scale).view(np.uint32)
    )
    swapped, _ = quantize_head_major_pieces(
        (parts[1], parts[0], *parts[2:]), "float8_e4m3fn", interpret=interpret
    )
    assert not np.array_equal(
        np.asarray(swapped).view(np.uint8), np.asarray(ref_q).view(np.uint8)
    )


@pytest.mark.parametrize(
    "interpret", [True, pytest.param(False, marks=pytest.mark.tpu_test)]
)
@pytest.mark.parametrize("parts", [2, 4, 8])
def test_pieces_quantize_by_runs_is_the_one_pass_quant(parts, interpret):
    """TPU_PREFILL_OPROJ_AR_CHUNKS: each run of consecutive pieces, quantized
    on its own, is bitwise its rows of the one-pass quant of every piece."""
    pieces, heads, rows, dim = 8, 16, 64, 128
    rng = np.random.default_rng(parts)
    chunks = [
        jnp.array(
            rng.standard_normal((heads, rows, dim))
            * np.exp(rng.standard_normal((1, rows, 1))),
            jnp.bfloat16,
        )
        for _ in range(pieces)
    ]
    q, scale = quantize_head_major_pieces(
        tuple(chunks), "float8_e4m3fn", interpret=interpret
    )
    per = pieces // parts
    for i in range(parts):
        q_i, scale_i = quantize_head_major_pieces(
            tuple(chunks[i * per : (i + 1) * per]), "float8_e4m3fn", interpret=interpret
        )
        own = slice(i * per * rows, (i + 1) * per * rows)
        np.testing.assert_array_equal(
            np.asarray(q_i).view(np.uint8), np.asarray(q[own]).view(np.uint8)
        )
        np.testing.assert_array_equal(
            np.asarray(scale_i).view(np.uint32), np.asarray(scale[own]).view(np.uint32)
        )
