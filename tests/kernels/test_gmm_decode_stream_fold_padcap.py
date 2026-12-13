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
"""CPU (Pallas interpret) tests: the folded decode MoE kernel on buckets whose
T * topk routes are not whole 128-slot blocks, with the routed-row cap rounded
up (TPU_MOE_DECODE_STREAM_FOLD_PAD_CAP), against the three steps run apart."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.test_gmm_decode_stream_fold import CHUNK, K, _routing, _unfolded, _weights
from vllm_torchtpu.kernels.megablox import gmm_decode_stream as S


def test_fold_rcap_pad_caps():
    # T=48, topk 4: 192 routes. Off: no fold. On: cap 256 (next 128 block).
    assert S.fold_rcap(48, 4, K, 512, K, CHUNK, 3, ragged=True) is None
    assert S.fold_rcap(48, 4, K, 512, K, CHUNK, 3, ragged=True, pad_caps=True) == 256
    assert S.fold_rcap(16, 4, K, 512, K, CHUNK, 3, ragged=True, pad_caps=True) == 128
    assert S.fold_rcap(80, 4, K, 512, K, CHUNK, 3, ragged=True, pad_caps=True) == 384
    # whole-block buckets are unchanged
    for t in (32, 64, 96, 128):
        assert S.fold_rcap(t, 4, K, 512, K, CHUNK, 3, ragged=True, pad_caps=True) == S.fold_rcap(
            t, 4, K, 512, K, CHUNK, 3, ragged=True
        )
    # the max cap still applies
    assert S.fold_rcap(80, 4, K, 512, K, CHUNK, 3, max_rcap=256, ragged=True, pad_caps=True) == 256


@pytest.mark.parametrize(
    "num_tokens,share,rcap,nan_row",
    [
        (48, 0.3, 256, None),  # 192 routes, cap 256
        (48, 1.0, 256, 7),  # every route local (192 valid rows); a NaN token
        (16, 0.5, 128, None),  # 64 routes, cap 128
        (80, 0.2, 384, None),  # 320 routes, cap 384
        (48, 0.0, 256, None),  # no local route: zeros
    ],
)
@pytest.mark.parametrize("overlap", ["", "comb+hid+mask"])
def test_fold_pad_cap_matches_unfolded(num_tokens, share, rcap, nan_row, overlap):
    wts = _weights()
    revert, gs, valid, w, order = _routing(num_tokens, 4, 13, share)
    assert valid <= num_tokens * 4 < rcap
    hidden = jax.random.uniform(
        jax.random.key(5), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)
    if nan_row is not None:
        hidden = hidden.at[nan_row, 3].set(jnp.nan)
    ref = _unfolded(hidden, revert, w, gs, valid, order, wts, 3)
    w1, w2, s1, s2 = wts
    out = S.gmm_decode_stream_fold(
        hidden, jnp.asarray(revert), jnp.asarray(w), jnp.asarray([valid], jnp.int32),
        w1, w2, jnp.asarray(gs), s1, s2, jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai", chunk_rows=CHUNK, slots=3, rcap=rcap,
        interpret=True, overlap=overlap,
    )
    out = np.asarray(out.astype(jnp.float32))
    np.testing.assert_array_equal(out, ref)
    if share == 0:
        assert not out.any()


def test_fold_pad_cap_positive_control():
    """The comparison can fail: one valid routed row dropped differs."""
    wts = _weights()
    revert, gs, valid, w, order = _routing(48, 4, 13, 0.3)
    hidden = jax.random.uniform(jax.random.key(5), (48, K), jnp.float32, -1, 1).astype(jnp.bfloat16)
    ref = _unfolded(hidden, revert, w, gs, valid, order, wts, 3)
    w1, w2, s1, s2 = wts
    out = S.gmm_decode_stream_fold(
        hidden, jnp.asarray(revert), jnp.asarray(w), jnp.asarray([valid - 1], jnp.int32),
        w1, w2, jnp.asarray(gs), s1, s2, jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai", chunk_rows=CHUNK, slots=3, rcap=256, interpret=True,
    )
    assert not np.array_equal(np.asarray(out.astype(jnp.float32)), ref)


def test_pad_cap_env_reaches_fold_rcap(monkeypatch):
    import vllm_torchtpu.envs as envs
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    assert envs.TPU_MOE_DECODE_STREAM_FOLD_PAD_CAP is False
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_PAD_CAP", "1")
    assert envs.TPU_MOE_DECODE_STREAM_FOLD_PAD_CAP is True
    seen = {}
    real = S.fold_rcap

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)

    monkeypatch.setattr(S, "fold_rcap", spy)
    src = open(M.__file__).read()
    assert "pad_caps=envs.TPU_MOE_DECODE_STREAM_FOLD_PAD_CAP" in src
