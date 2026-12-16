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
"""Fixtures for the main-KV DCP-2 equality harness (CPU, Pallas interpret)."""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL_TESTS = os.path.abspath(os.path.join(HERE, "..", ".."))
for path in (HERE, KERNEL_TESTS):
    if path not in sys.path:
        sys.path.insert(0, path)


ON_TPU = os.environ.get("DCP2_HARNESS_DEVICE", "cpu").lower() == "tpu"


@pytest.fixture(autouse=True)
def cpu_device(request):
    """CPU mode runs on the CPU backend even on a TPU host (the pod pytest
    recipe sets JAX_PLATFORMS=tpu,cpu): default-precision TPU matmuls round
    through bf16, far outside the 2-ulp bar the CPU oracles are held to.

    The TPU lane test only starts a child pytest, and must leave the TPU
    closed in this process: jax.devices("cpu") brings up every platform in
    JAX_PLATFORMS, TPU included, so the child (and every later test in the
    session that opens the TPU) would find the device busy."""
    if ON_TPU or request.node.get_closest_marker("spawns_tpu_workers"):
        yield
        return
    import jax

    with jax.default_device(jax.devices("cpu")[0]):
        yield


@pytest.fixture
def interpret(monkeypatch):
    """Pallas kernels in the legacy interpret evaluator on CPU (TPU7x info);
    a no-op under DCP2_HARNESS_DEVICE=tpu (real Mosaic kernels)."""
    if ON_TPU:
        return
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    original = pl.pallas_call
    monkeypatch.setattr(
        pl,
        "pallas_call",
        lambda *args, **kwargs: original(*args, **{**kwargs, "interpret": True}),
    )
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)


def reference_rpa_lse(
    queries,
    keys,
    values,
    kv_cache,
    kv_lens,
    page_indices,
    cu_q_lens,
    distribution,
    *,
    sm_scale,
    k_scale,
    v_scale,
    out_dtype,
    kv_layout,
    skip_kv_update,
    return_lse=False,
    **_,
):
    """Decode-only HEAD_ALONG_SUBLANE reference for batched RPA.

    Combined cache head 2h is K and 2h + 1 is V. Each sequence's single query
    row (``cu_q_lens[seq]``) attends that sequence's first ``kv_lens[seq]``
    cached tokens; the cache is returned unchanged. Returns ``(out, kv_cache)``,
    or ``(out, kv_cache, lse)`` with ``lse`` [rows, heads] (natural log) when
    ``return_lse=True``."""
    import jax
    import jax.numpy as jnp

    assert skip_kv_update
    kv_heads = keys.shape[1]
    per_kv = queries.shape[1] // kv_heads
    pages_per_seq = len(page_indices) // len(kv_lens)
    page_size = kv_cache.shape[1]
    combined = kv_cache.reshape(*kv_cache.shape[:2], -1, kv_cache.shape[-1])
    out = jnp.zeros(queries.shape, jnp.float32)
    lse_out = jnp.full(queries.shape[:2], -jnp.inf, jnp.float32)
    for seq in range(len(kv_lens)):
        pages = page_indices[seq * pages_per_seq : (seq + 1) * pages_per_seq]
        cache = combined[pages].reshape(
            pages_per_seq * page_size, -1, combined.shape[-1]
        )
        key = cache[:, 0 : 2 * kv_heads : 2].astype(jnp.float32) * k_scale
        value = cache[:, 1 : 2 * kv_heads : 2].astype(jnp.float32) * v_scale
        visible = jnp.arange(len(cache)) < kv_lens[seq]
        row = jnp.minimum(cu_q_lens[seq], len(queries) - 1)
        q = queries[row].astype(jnp.float32).reshape(kv_heads, per_kv, -1)
        score = jnp.einsum("hqd,thd->hqt", q, key) * sm_scale
        score = jnp.where(visible[None, None], score, -jnp.inf)
        prob = jax.nn.softmax(score, axis=-1)
        prob = jnp.where(jnp.isnan(prob), 0, prob)
        result = jnp.einsum("hqt,thd->hqd", prob, value).reshape(-1, q.shape[-1])
        lse = jax.nn.logsumexp(score, axis=-1).reshape(-1)
        live = cu_q_lens[seq + 1] > cu_q_lens[seq]
        out = out.at[row].set(jnp.where(live, result, out[row]))
        lse_out = lse_out.at[row].set(jnp.where(live, lse, lse_out[row]))
    if return_lse:
        return out.astype(out_dtype), kv_cache, lse_out
    return out.astype(out_dtype), kv_cache


@pytest.fixture
def rpa_stand_in(monkeypatch):
    """Batched RPA cannot run in interpret mode: replace the model-owned
    ``wrapper.ragged_paged_attention`` with ``reference_rpa_lse``, which
    returns ``(out, cache)``, or ``(out, cache, lse)`` with
    ``return_lse=True``."""
    if ON_TPU:
        return
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.batched_rpa import (
        wrapper,
    )

    monkeypatch.setattr(wrapper, "ragged_paged_attention", reference_rpa_lse)
