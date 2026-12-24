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
"""`ragged_paged_attention(init_lse=False)` on CPU, with the kernels stubbed:
the kernels get a fresh LSE output instead of a -inf-filled buffer, and the
returned LSE is -inf exactly on the rows no kernel reaches (sequences with no
KV to attend, on this CP rank or at all, and padding tokens), the kernels'
data everywhere else."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402

from vllm_torchtpu.kernels.experimental.batched_rpa import (  # noqa: E402
    configs,
    kernel,
    schedule,
    utils,
    wrapper,
)

T, H, D, PAGE, CP = 64, 16, 256, 128, 8
MAX_SEQS, PAGES_PER_SEQ = 12, 8
WRITTEN = 7.0  # what the stub kernel leaves in every row of its LSE output


@pytest.fixture(autouse=True)
def _stub_kernels(monkeypatch):
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(wrapper.pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(schedule, "generate_rpa_metadata", lambda *a, **k: None)
    calls = []

    def rpa_kernel(*args, phases, computer_cls, page_writes=None, distribution=None):
        q_hbm, kv_cache_hbm, lse_hbm = args[5], args[7], args[8]
        calls.append(type(lse_hbm))
        if isinstance(lse_hbm, jax.ShapeDtypeStruct):
            lse_hbm = jnp.full(lse_hbm.shape, WRITTEN, lse_hbm.dtype)
        return q_hbm, kv_cache_hbm, lse_hbm

    monkeypatch.setattr(kernel, "rpa_kernel", rpa_kernel)
    # The stubs act at trace time: no cached trace may skip them.
    wrapper.ragged_paged_attention.clear_cache()
    yield calls
    wrapper.ragged_paged_attention.clear_cache()


def _run(q_lens, kv_lens, rank, init_lse):
    n = len(q_lens)
    cu = np.zeros(MAX_SEQS + 1, np.int32)
    cu[1 : n + 1] = np.cumsum(q_lens)
    cu[n + 1 :] = cu[n]
    lens = np.zeros(MAX_SEQS, np.int32)
    lens[:n] = kv_lens
    kv_shape = wrapper.get_kv_cache_shape(
        16, PAGE, 1, D, jnp.float8_e4m3fn, configs.KVLayout.SEQ_ALONG_LANE
    )
    _, _, lse = wrapper.ragged_paged_attention(
        queries=jnp.zeros((T, H, D), jnp.bfloat16),
        keys=jnp.zeros((T, 1, D), jnp.float8_e4m3fn),
        values=jnp.zeros((T, 1, D), jnp.float8_e4m3fn),
        kv_cache=jnp.zeros(kv_shape, jnp.float8_e4m3fn),
        kv_lens=jnp.asarray(lens),
        page_indices=jnp.zeros(MAX_SEQS * PAGES_PER_SEQ, jnp.int32),
        cu_q_lens=jnp.asarray(cu),
        distribution=jnp.asarray([n, n, n], jnp.int32),
        sm_scale=D**-0.5,
        k_scale=1.0,
        v_scale=1.0,
        cp_group_size=CP,
        cp_rank=jnp.asarray([rank], jnp.int32),
        attention_scope=configs.AttentionScope.CACHE_ONLY,
        decode_query_size=4,
        return_lse=True,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        init_lse=init_lse,
    )
    return np.asarray(lse, np.float32), cu, lens


# (q_lens, kv_lens): rank 3 owns no cached token of a sequence whose cache
# ends before its first page (cached <= 3 * PAGE).
CASES = [
    ([4] * 5, [100_004, 4, 3 * PAGE + 4, 3 * PAGE + 5, 9_000]),
    ([4, 4, 20, 1], [3 * PAGE + 4, 50_004, 60_020, 1]),
    ([], []),
]


@pytest.mark.parametrize("case", range(len(CASES)))
def test_unreached_rows_are_neg_inf(case, _stub_kernels):
    q_lens, kv_lens = CASES[case]
    rank = 3
    lse, cu, lens = _run(q_lens, kv_lens, rank, init_lse=False)
    # The one kernel (the decode and the mixed phase) gets the fresh output.
    assert [c is jax.ShapeDtypeStruct for c in _stub_kernels] == [True]
    want = np.full((T, H), -np.inf, np.float32)
    for s, q_len in enumerate(q_lens):
        cached = lens[s] - q_len
        if int(utils.cp_local_cache_len(cached, CP, rank, PAGE)) > 0:
            want[cu[s] : cu[s + 1]] = WRITTEN
    np.testing.assert_array_equal(lse, want)


def test_init_lse_fills_the_kernel_buffer(_stub_kernels):
    """Default: the kernels get the -inf-filled buffer (the stub writes no
    row), so every row comes back -inf."""
    lse, _, _ = _run(*CASES[0], rank=3, init_lse=True)
    assert jax.ShapeDtypeStruct not in _stub_kernels
    np.testing.assert_array_equal(lse, np.full((T, H), -np.inf, np.float32))
