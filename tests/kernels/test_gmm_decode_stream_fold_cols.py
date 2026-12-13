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
"""CPU (Pallas interpret) tests: the folded decode MoE kernel's combine
epilogue at other output-column steps (TPU_MOE_DECODE_STREAM_FOLD_COMBINE_COLS)
gives the same bits as the default step."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.test_gmm_decode_stream_fold import CHUNK, K, _routing, _weights
from vllm_torchtpu.kernels.megablox import gmm_decode_stream as S


def _fold(num_tokens, share, rcap, combine_cols, overlap="", nan_row=None):
    wts = _weights()
    revert, gs, valid, w, _ = _routing(num_tokens, 4, 11, share)
    assert valid <= rcap
    hidden = jax.random.uniform(
        jax.random.key(9), (num_tokens, K), jnp.float32, -1, 1
    ).astype(jnp.bfloat16)
    if nan_row is not None:
        hidden = hidden.at[nan_row, 7].set(jnp.nan)
    w1, w2, s1, s2 = wts
    out = S.gmm_decode_stream_fold(
        hidden, jnp.asarray(revert), jnp.asarray(w), jnp.asarray([valid], jnp.int32),
        w1, w2, jnp.asarray(gs), s1, s2, jnp.zeros((1,), jnp.int32),
        fuse_act="swigluoai", chunk_rows=CHUNK, slots=3, rcap=rcap,
        interpret=True, overlap=overlap, combine_cols=combine_cols,
    )
    return np.asarray(out.astype(jnp.float32)).view(np.uint32)


def test_fold_combine_cols_rule():
    # default: gcd(chunk, 512)
    assert S.fold_combine_cols(1536) == 512
    assert S.fold_combine_cols(256) == 256
    assert S.fold_combine_cols(1536, 1536) == 1536
    assert S.fold_combine_cols(1536, 768) == 768
    assert S.fold_combine_cols(256, 128) == 128
    # must divide the chunk and be whole lanes, else the default
    assert S.fold_combine_cols(1536, 1024) == 512
    assert S.fold_combine_cols(1536, 3072) == 512
    assert S.fold_combine_cols(1536, 96) == 512


@pytest.mark.parametrize(
    "num_tokens,share,rcap,nan_row",
    [
        (128, 0.2, 512, None),  # all rows in VMEM, one 128-slot block or more
        (128, 0.2, 128, 5),  # one 128-row cap; a NaN token
        (256, 0.15, 512, None),  # 2 token blocks
        (128, 0.0, 256, None),  # no local route: zeros
    ],
)
@pytest.mark.parametrize("overlap", ["", "comb+hid+mask"])
def test_fold_combine_cols_same_bits(num_tokens, share, rcap, nan_row, overlap):
    ref = _fold(num_tokens, share, rcap, 0, overlap, nan_row)
    out = _fold(num_tokens, share, rcap, 128, overlap, nan_row)
    np.testing.assert_array_equal(out, ref)


def test_fold_combine_cols_positive_control(monkeypatch):
    """The test can fail: a combine that drops the last column step differs."""
    ref = _fold(128, 0.2, 512, 0)
    orig = S._fold_combine

    def short(fold, out_hbm, osem, chunk, cols):
        # Same epilogue over one column step fewer: the last block is never written.
        n = out_hbm.shape[1]
        return orig(fold, out_hbm.at[:, : n - cols], osem, chunk, cols)

    monkeypatch.setattr(S, "_fold_combine", short)
    out = _fold(128, 0.2, 512, 128)
    assert not np.array_equal(out, ref)


def test_fold_rcap_counts_the_wider_stage():
    """A wider output stage needs more VMEM; fold_rcap sees it."""
    base = S.fold_vmem_bytes(128, 6144, 3072, 6144, 1536, 3, 128, 512)
    wide = S.fold_vmem_bytes(128, 6144, 3072, 6144, 1536, 3, 128, 512, combine_cols=1536)
    assert wide - base == 2 * 128 * (1536 - 512) * 2
    assert S.fold_rcap(32, 4, K, 512, K, CHUNK, 3, combine_cols=128) == S.fold_rcap(
        32, 4, K, 512, K, CHUNK, 3
    )


def test_combine_cols_env_reaches_the_kernel(monkeypatch):
    """TPU_MOE_DECODE_STREAM_FOLD_COMBINE_COLS is passed to the folded kernel."""

    import vllm_torchtpu.envs as envs
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE_COLS", "768")
    assert envs.TPU_MOE_DECODE_STREAM_FOLD_COMBINE_COLS == 768
    seen = {}

    def fake(*a, **k):
        seen.update(k)
        return jnp.zeros((a[0].shape[0], a[0].shape[1]), a[0].dtype)

    monkeypatch.setattr(S, "gmm_decode_stream_fold", fake)
    hidden = jnp.zeros((32, K), jnp.bfloat16)
    M._stream_fold_moe(
        (CHUNK, 3, 128), hidden, None, None, None, None, jnp.zeros((6,), jnp.int32),
        jnp.zeros((128,), jnp.int32), jnp.zeros((128,), jnp.bfloat16),
        jnp.ones((128,), bool), None, jnp.zeros((1,), jnp.int32),
        activation="swigluoai", num_tokens=32, topk=4, use_ep=True,
        use_sparse_core=True, onehot_moe_permute_threshold=2048, rhs_quant_dtype=None,
    )
    assert seen.get("combine_cols") == 768
    monkeypatch.delenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE_COLS")
    assert envs.TPU_MOE_DECODE_STREAM_FOLD_COMBINE_COLS == 0
