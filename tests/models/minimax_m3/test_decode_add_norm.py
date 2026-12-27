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
"""decode_add_norm.add_norm (TPU_MINIMAX_M3_DECODE_ADD_NORM) in interpret mode
against the `tpu` IR provider's fused_add_rms_norm rounding points
(layers/adapter/ir_ops.py). The kernel module is loaded by path: importing the
package pulls in torch, which this CPU test does not need."""

import importlib.util
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_PATH = (
    pathlib.Path(__file__).parents[3]
    / "src/vllm_torchtpu/models/minimax_m3/kernels/decode_add_norm.py"
)
_spec = importlib.util.spec_from_file_location("decode_add_norm", _PATH)
decode_add_norm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(decode_add_norm)

EPS = 1e-6


def _case(rows, hidden, seed):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((rows, hidden)) * 0.3, jnp.bfloat16)
    r = jnp.asarray(rng.standard_normal((rows, hidden)) * 2.0, jnp.bfloat16)
    w = jnp.asarray(1.0 + 0.1 * rng.standard_normal(hidden), jnp.float32)
    return x, r, w


def _reference(x, r, w, eps=EPS):
    res = (x.astype(jnp.float32) + r.astype(jnp.float32)).astype(jnp.bfloat16)
    xf = res.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv * w).astype(jnp.bfloat16), res


def _ulps(a, b):
    a, b = np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
    ulp = np.abs(np.asarray(jnp.asarray(b, jnp.bfloat16).astype(jnp.float32))) * 2.0**-7
    return np.abs(a - b) / np.maximum(ulp, 1e-30)


@pytest.mark.parametrize("res_hbm", [False, True])
@pytest.mark.parametrize("rows", [16, 96, 128, 352, 512])
def test_matches_ir_provider(rows, res_hbm):
    x, r, w = _case(rows, 6144, rows)
    normed, res = decode_add_norm.add_norm(
        x, r, w, eps=EPS, residual_to_hbm=res_hbm, interpret=True
    )
    ref_normed, ref_res = _reference(x, r, w)
    np.testing.assert_array_equal(np.asarray(res), np.asarray(ref_res))
    # Only the mean square's sum order differs from XLA's reduce: at most one bf16 step.
    assert _ulps(normed, ref_normed).max() <= 1.0


def test_fault_wrong_weight_is_caught():
    """Positive control: the norm without its Gemma weight must fail the same check."""
    x, r, w = _case(96, 6144, 7)
    normed, _ = decode_add_norm.add_norm(
        x, r, jnp.ones_like(w), eps=EPS, interpret=True
    )
    ref_normed, _ = _reference(x, r, w)
    assert _ulps(normed, ref_normed).max() > 1.0


def test_applies_only_to_whole_tiles():
    assert decode_add_norm.applies(96, 6144)
    assert not decode_add_norm.applies(8, 6144)
    assert not decode_add_norm.applies(96, 6000)
    assert decode_add_norm.applies(512, 6144)  # four 128-row grid blocks
    assert decode_add_norm.applies(448, 6144)  # four 112-row grid blocks
    assert not decode_add_norm.applies(520, 6144)
    assert not decode_add_norm.applies(8192, 6144)


def test_parse_spec():
    spec = "post_attention_layernorm@65-128; input_layernorm@64-128,"
    assert decode_add_norm.parse_spec(spec) == {
        "post_attention_layernorm": ((65, 128),),
        "input_layernorm": ((64, 128),),
    }
    spec = "post_attention_layernorm@16-64;post_attention_layernorm@481-512"
    assert decode_add_norm.parse_spec(spec) == {
        "post_attention_layernorm": ((16, 64), (481, 512)),
    }
    assert decode_add_norm.parse_spec("") == {}
    bad_specs = (
        "post_attention_layernorm",
        "post_attention_layernorm@96",
        "post_attention_layernorm@a-b",
        "post_attn_layernorm@96-96",
        "input_layernorm@96-64",
        "input_layernorm@96-96",
        "input_layernorm@96-1024",
        "@1-2",
    )
    for bad in bad_specs:
        with pytest.raises(ValueError):
            decode_add_norm.parse_spec(bad)
