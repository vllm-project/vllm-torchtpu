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
"""Unit tests verifying bitwise parity for block-major RPA entries
(`_pallas_rpa_kernel_default` and `_pallas_rpa_kernel_batched` with
`block_major=True`) against layer-major RPA (`block_major=False`).

Tests confirm that:
  - Numerical Parity: Outputs and updated cache states match the layer-major
    baseline bit-for-bit across `FLASH_ATTN` (`_pallas_rpa_kernel_default`) and
    `CUSTOM` (`_pallas_rpa_kernel_batched`, both `HEAD_ALONG_SUBLANE` and
    `SEQ_ALONG_LANE`).
  - Zero-Copy Isolation: Updating layer L in the 6D block-major bundle leaves
    all other layer slots (i != L) intact.
  - Sequential Donation Chaining: Chaining across all model layers correctly
    threads JAX buffer donation through `kernel_view` and `reshape`.
  - Attention Interface Compliance: Custom scaling, logits soft-capping, and
    causal masking flags are honored.
  - Live Rows: passing only the request rows a step's tokens can hold gives the
    full-row output and cache bit-for-bit, for RPA v3 and its hd64 kernel.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.block_major_pool import flat_kernel_ids
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    wrapper as batched_rpa_wrapper,
)
from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel_hd64
from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import (
    get_kv_cache_shape,
    ragged_paged_attention,
)
from vllm_torchtpu.layers.adapter.attention import (
    _pallas_rpa_kernel_batched,
    _pallas_rpa_kernel_default,
)
from vllm_torchtpu.layers.core import attention_interface

pytestmark = pytest.mark.tpu_test

_KERNEL_CASES = [
    pytest.param("default", None, id="default_nhd"),
    pytest.param(
        "batched",
        batched_rpa_configs.KVLayout.HEAD_ALONG_SUBLANE,
        id="batched_nhd",
    ),
    pytest.param(
        "batched",
        batched_rpa_configs.KVLayout.SEQ_ALONG_LANE,
        id="batched_hnd",
    ),
]


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {backend}.")


def _single_device_mesh() -> jax.sharding.Mesh:
    return jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("model",))


# ---------------------------------------------------------------------------
# Workload + shape helpers
# ---------------------------------------------------------------------------


def _cfg(mode: str = "default"):
    if mode == "batched":
        return dict(
            num_layers=4,
            num_blocks=32,
            page_size=128,
            num_kv_heads=4,
            head_dim=128,
            num_q_heads=16,
            kv_dtype=jnp.bfloat16,
        )
    return dict(
        num_layers=6,
        num_blocks=128,
        page_size=16,
        num_kv_heads=4,
        head_dim=128,
        num_q_heads=16,
        kv_dtype=jnp.bfloat16,
    )


def _per_layer_shape(c, kv_layout: batched_rpa_configs.KVLayout | None = None):
    if kv_layout is not None:
        return batched_rpa_wrapper.get_kv_cache_shape(
            c["num_blocks"],
            c["page_size"],
            c["num_kv_heads"],
            c["head_dim"],
            c["kv_dtype"],
            kv_layout=kv_layout,
        )
    return get_kv_cache_shape(
        c["num_blocks"], c["page_size"], c["num_kv_heads"], c["head_dim"], c["kv_dtype"]
    )


def _workload(c, scenario, seed=0):
    page_size, num_blocks = c["page_size"], c["num_blocks"]
    num_kv_heads, num_q_heads, head_dim = (
        c["num_kv_heads"],
        c["num_q_heads"],
        c["head_dim"],
    )
    if scenario == "decode":
        q_lens = [1, 1, 1, 1, 1, 1, 1, 1]
        kv_lens_l = [max(128, 2 * page_size)] * 8
        distribution = np.array([8, 8, 8], dtype=np.int32)
    elif scenario == "prefill":
        q_lens = [64, 0, 0, 0, 0, 0, 0, 0]
        kv_lens_l = [64] + [0] * 7
        distribution = np.array([0, 0, 1], dtype=np.int32)
    elif scenario == "mixed":
        q_lens = [1, 1, 1, 1, 32, 32, 32, 32]
        long_kv = max(192, 2 * page_size)
        short_kv = max(128, page_size)
        kv_lens_l = [short_kv] * 4 + [long_kv] * 4
        distribution = np.array([4, 4, 8], dtype=np.int32)
    else:
        raise ValueError(scenario)
    max_num_seqs = len(q_lens)
    cu = np.cumsum([0] + q_lens, dtype=np.int32)
    max_tokens = max(int(cu[-1]), 16)
    cu = np.pad(cu, (0, max_num_seqs + 1 - len(cu)), mode="edge").astype(np.int32)
    pages_per_seq = max(int(np.ceil(max(kv_lens_l) / page_size)), 1)
    assert max_num_seqs * pages_per_seq <= num_blocks, "page table past the pool"
    pool = np.arange(num_blocks, dtype=np.int32)
    np.random.default_rng(seed).shuffle(pool)
    page_indices = pool[: max_num_seqs * pages_per_seq].astype(np.int32)
    rng = np.random.default_rng(seed)
    return dict(
        q=rng.standard_normal((max_tokens, num_q_heads, head_dim), dtype=np.float32),
        k=rng.standard_normal((max_tokens, num_kv_heads, head_dim), dtype=np.float32),
        v=rng.standard_normal((max_tokens, num_kv_heads, head_dim), dtype=np.float32),
        kv_lens=np.asarray(kv_lens_l, dtype=np.int32),
        page_indices=page_indices,
        cu_q_lens=cu,
        distribution=distribution,
    )


def _to_jax_workload(
    wl_np, dtype, *, layer_idx: int | None = None, num_layers: int = 1
):
    page_indices = wl_np["page_indices"]
    if layer_idx is not None:
        remapped = flat_kernel_ids(
            torch.from_numpy(page_indices), layer_idx, num_layers, split=1
        )
        page_indices = remapped.numpy()
    return dict(
        q=jnp.asarray(wl_np["q"], dtype=dtype),
        k=jnp.asarray(wl_np["k"], dtype=dtype),
        v=jnp.asarray(wl_np["v"], dtype=dtype),
        kv_lens=jnp.asarray(wl_np["kv_lens"]),
        page_indices=jnp.asarray(page_indices),
        cu_q_lens=jnp.asarray(wl_np["cu_q_lens"]),
        distribution=jnp.asarray(wl_np["distribution"]),
    )


# ---------------------------------------------------------------------------
# Reference (block_major=False) + bundled (block_major=True) callers
# ---------------------------------------------------------------------------


@functools.partial(
    jax.jit,
    donate_argnums=(0,),
    static_argnames=(
        "mode",
        "mesh",
        "kv_layout",
        "block_major",
        "sm_scale",
        "soft_cap",
        "use_causal_mask",
    ),
)
def _run_rpa_entry(
    kv_cache,
    q,
    k,
    v,
    kv_lens,
    page_indices,
    cu_q_lens,
    distribution,
    *,
    mode: str,
    mesh: jax.sharding.Mesh,
    kv_layout: batched_rpa_configs.KVLayout | None,
    block_major: bool,
    sm_scale: float,
    soft_cap: float | None = None,
    use_causal_mask: bool = True,
):
    if mode == "batched":
        assert kv_layout is not None
        return _pallas_rpa_kernel_batched(
            kv_cache,
            q,
            k,
            v,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            None,
            None,
            None,
            None,
            mesh=mesh,
            sliding_window=None,
            sm_scale=sm_scale,
            soft_cap=soft_cap,
            skip_kv_update=False,
            use_causal_mask=use_causal_mask,
            kv_layout=kv_layout,
            block_major=block_major,
        )
    return _pallas_rpa_kernel_default(
        kv_cache,
        q,
        k,
        v,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        None,
        None,
        None,
        None,
        mesh=mesh,
        sliding_window=None,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        skip_kv_update=False,
        use_causal_mask=use_causal_mask,
        block_major=block_major,
    )


@jax.jit
def _rpa_layer(kv, q, k, v, kv_lens, page_indices, cu_q_lens, distribution):
    return ragged_paged_attention(
        q,
        k,
        v,
        kv,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=1.0 / (q.shape[-1] ** 0.5),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("mode", "kv_layout"), _KERNEL_CASES)
@pytest.mark.parametrize("scenario", ["decode", "prefill", "mixed"])
def test_bundled_matches_layer_major(mode, kv_layout, scenario):
    """Verifies bitwise output and KV cache update parity against layer-major RPA
    across scenarios and backends (`_pallas_rpa_kernel_default` and
    `_pallas_rpa_kernel_batched`).
    """
    _require_tpu()
    c = _cfg(mode)
    mesh = _single_device_mesh()
    pls = _per_layer_shape(c, kv_layout)
    init_np = (
        np.random.default_rng(0)
        .standard_normal((c["num_layers"],) + pls)
        .astype(np.float32)
    )
    wl_np = _workload(c, scenario, seed=1)
    sm_scale = 1.0 / (c["head_dim"] ** 0.5)

    for layer in range(c["num_layers"]):
        # Layer-major reference: fresh per-layer 5D tensor + fresh inputs.
        kv_ref = jnp.asarray(init_np[layer], dtype=c["kv_dtype"])
        w_ref = _to_jax_workload(wl_np, c["kv_dtype"])
        new_kv_ref, out_ref = _run_rpa_entry(
            kv_ref,
            w_ref["q"],
            w_ref["k"],
            w_ref["v"],
            w_ref["kv_lens"],
            w_ref["page_indices"],
            w_ref["cu_q_lens"],
            w_ref["distribution"],
            mode=mode,
            mesh=mesh,
            kv_layout=kv_layout,
            block_major=False,
            sm_scale=sm_scale,
        )

        # Bundled: fresh 6D bundle `(num_blocks, num_layers, *page)` + remapped IDs.
        bundle = jnp.asarray(init_np, dtype=c["kv_dtype"]).swapaxes(0, 1)
        w_b = _to_jax_workload(
            wl_np, c["kv_dtype"], layer_idx=layer, num_layers=c["num_layers"]
        )
        new_bundle, out_b = _run_rpa_entry(
            bundle,
            w_b["q"],
            w_b["k"],
            w_b["v"],
            w_b["kv_lens"],
            w_b["page_indices"],
            w_b["cu_q_lens"],
            w_b["distribution"],
            mode=mode,
            mesh=mesh,
            kv_layout=kv_layout,
            block_major=True,
            sm_scale=sm_scale,
        )

        np.testing.assert_array_equal(
            np.asarray(out_ref),
            np.asarray(out_b),
            err_msg=f"output differs at layer {layer} ({mode}/{kv_layout}/{scenario})",
        )
        np.testing.assert_array_equal(
            np.asarray(new_kv_ref),
            np.asarray(new_bundle[:, layer, ...]),
            err_msg=(
                f"per-layer kv differs at layer {layer} ({mode}/{kv_layout}/{scenario})"
            ),
        )


@pytest.mark.parametrize(("mode", "kv_layout"), _KERNEL_CASES)
def test_bundled_donation_chain(mode, kv_layout):
    """Verifies that sequentially chaining `block_major=True` attention calls
    across layers preserves in-place donation and layer-major parity.
    """
    _require_tpu()
    c = _cfg(mode)
    mesh = _single_device_mesh()
    pls = _per_layer_shape(c, kv_layout)
    init_np = (
        np.random.default_rng(7)
        .standard_normal((c["num_layers"],) + pls)
        .astype(np.float32)
    )
    wl_np = _workload(c, "mixed", seed=2)
    sm_scale = 1.0 / (c["head_dim"] ** 0.5)

    bundle = jnp.asarray(init_np, dtype=c["kv_dtype"]).swapaxes(0, 1)
    # Chain — each call consumes the prior bundle (donated) and returns
    # the updated 6D bundle. This is the production access pattern.
    for layer in range(c["num_layers"]):
        w = _to_jax_workload(
            wl_np, c["kv_dtype"], layer_idx=layer, num_layers=c["num_layers"]
        )
        bundle, _ = _run_rpa_entry(
            bundle,
            w["q"],
            w["k"],
            w["v"],
            w["kv_lens"],
            w["page_indices"],
            w["cu_q_lens"],
            w["distribution"],
            mode=mode,
            mesh=mesh,
            kv_layout=kv_layout,
            block_major=True,
            sm_scale=sm_scale,
        )
    jax.tree_util.tree_map(lambda x: x.block_until_ready(), bundle)

    # Reference for each layer using a fresh per-layer call from the same
    # initial state.
    for layer in range(c["num_layers"]):
        kv_ref = jnp.asarray(init_np[layer], dtype=c["kv_dtype"])
        w_ref = _to_jax_workload(wl_np, c["kv_dtype"])
        new_kv_ref, _ = _run_rpa_entry(
            kv_ref,
            w_ref["q"],
            w_ref["k"],
            w_ref["v"],
            w_ref["kv_lens"],
            w_ref["page_indices"],
            w_ref["cu_q_lens"],
            w_ref["distribution"],
            mode=mode,
            mesh=mesh,
            kv_layout=kv_layout,
            block_major=False,
            sm_scale=sm_scale,
        )
        np.testing.assert_array_equal(
            np.asarray(new_kv_ref),
            np.asarray(bundle[:, layer, ...]),
            err_msg=(
                f"chained donation: layer {layer} bundle slot diverged "
                f"({mode}/{kv_layout})"
            ),
        )


@pytest.mark.parametrize(("mode", "kv_layout"), _KERNEL_CASES)
def test_bundled_does_not_touch_other_layers(mode, kv_layout):
    """Verifies that an update to layer L preserves all untouched layer slots
    (i != L) in the 6D bundle.
    """
    _require_tpu()
    c = _cfg(mode)
    mesh = _single_device_mesh()
    pls = _per_layer_shape(c, kv_layout)
    init_np = (
        np.random.default_rng(11)
        .standard_normal((c["num_layers"],) + pls)
        .astype(np.float32)
    )
    wl_np = _workload(c, "mixed", seed=3)
    sm_scale = 1.0 / (c["head_dim"] ** 0.5)

    target = c["num_layers"] // 2
    bundle = jnp.asarray(init_np, dtype=c["kv_dtype"]).swapaxes(0, 1)
    w = _to_jax_workload(
        wl_np, c["kv_dtype"], layer_idx=target, num_layers=c["num_layers"]
    )
    new_bundle, _ = _run_rpa_entry(
        bundle,
        w["q"],
        w["k"],
        w["v"],
        w["kv_lens"],
        w["page_indices"],
        w["cu_q_lens"],
        w["distribution"],
        mode=mode,
        mesh=mesh,
        kv_layout=kv_layout,
        block_major=True,
        sm_scale=sm_scale,
    )
    for layer in range(c["num_layers"]):
        if layer == target:
            continue
        # Layers other than the target must equal their initial state.
        np.testing.assert_array_equal(
            np.asarray(new_bundle[:, layer, ...]),
            np.asarray(jnp.asarray(init_np[layer], dtype=c["kv_dtype"])),
            err_msg=(
                f"bundled call touched untargeted layer {layer} ({mode}/{kv_layout})"
            ),
        )


# ---------------------------------------------------------------------------
# attention-interface parity: non-default scale / soft-cap / causal mask
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("mode", "kv_layout"), _KERNEL_CASES)
def test_bundled_interface_forwards_scale_softcap_causal(mode, kv_layout):
    """Verifies that `block_major=True` RPA entries forward non-default
    `sm_scale`, `soft_cap`, and `use_causal_mask` flags identically to
    `block_major=False`.
    """
    _require_tpu()
    c = _cfg(mode)
    mesh = _single_device_mesh()
    pls = _per_layer_shape(c, kv_layout)
    init_np = (
        np.random.default_rng(5)
        .standard_normal((c["num_layers"],) + pls)
        .astype(np.float32)
    )
    wl_np = _workload(c, "mixed", seed=6)

    sm_scale = 0.5  # deliberately != head_dim**-0.5
    soft_cap = 30.0
    use_causal_mask = False

    layer = 1
    kv_ref = jnp.asarray(init_np[layer], dtype=c["kv_dtype"])
    w_ref = _to_jax_workload(wl_np, c["kv_dtype"])
    new_kv_ref, out_ref = _run_rpa_entry(
        kv_ref,
        w_ref["q"],
        w_ref["k"],
        w_ref["v"],
        w_ref["kv_lens"],
        w_ref["page_indices"],
        w_ref["cu_q_lens"],
        w_ref["distribution"],
        mode=mode,
        mesh=mesh,
        kv_layout=kv_layout,
        block_major=False,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        use_causal_mask=use_causal_mask,
    )

    bundle = jnp.asarray(init_np, dtype=c["kv_dtype"]).swapaxes(0, 1)
    w_b = _to_jax_workload(
        wl_np, c["kv_dtype"], layer_idx=layer, num_layers=c["num_layers"]
    )
    new_bundle, out_b = _run_rpa_entry(
        bundle,
        w_b["q"],
        w_b["k"],
        w_b["v"],
        w_b["kv_lens"],
        w_b["page_indices"],
        w_b["cu_q_lens"],
        w_b["distribution"],
        mode=mode,
        mesh=mesh,
        kv_layout=kv_layout,
        block_major=True,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        use_causal_mask=use_causal_mask,
    )
    np.testing.assert_array_equal(
        np.asarray(out_ref),
        np.asarray(out_b),
        err_msg=(
            f"non-default-param output differs from layer-major ({mode}/{kv_layout})"
        ),
    )
    np.testing.assert_array_equal(
        np.asarray(new_kv_ref),
        np.asarray(new_bundle[:, layer, ...]),
        err_msg=(
            f"non-default-param kv update differs from layer-major ({mode}/{kv_layout})"
        ),
    )

    # Parameter sensitivity check: verify that non-default attention parameters alter
    # the computed output rather than silently falling back to default values.
    bundle_default = jnp.asarray(init_np, dtype=c["kv_dtype"]).swapaxes(0, 1)
    w_d = _to_jax_workload(
        wl_np, c["kv_dtype"], layer_idx=layer, num_layers=c["num_layers"]
    )
    _, out_default = _run_rpa_entry(
        bundle_default,
        w_d["q"],
        w_d["k"],
        w_d["v"],
        w_d["kv_lens"],
        w_d["page_indices"],
        w_d["cu_q_lens"],
        w_d["distribution"],
        mode=mode,
        mesh=mesh,
        kv_layout=kv_layout,
        block_major=True,
        sm_scale=1.0 / (c["head_dim"] ** 0.5),
    )
    assert not np.array_equal(np.asarray(out_default), np.asarray(out_b)), (
        "non-default sm_scale/soft_cap produced the default-param output — "
        "the bundled interface dropped attention parameters"
    )


@jax.jit
def _rpa_hd64_layer(kv, q, k, v, kv_lens, page_indices, cu_q_lens, distribution):
    return kernel_hd64.ragged_paged_attention_hd64(
        q,
        k,
        v,
        kv,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=1.0 / (q.shape[-1] ** 0.5),
    )


@pytest.mark.parametrize("head_dim", [128, 64], ids=["v3", "hd64"])
@pytest.mark.parametrize(
    "q_lens, kv_lens_live, distribution",
    [
        ([1, 1, 1], [40, 17, 64], (3, 3, 3)),  # decode
        ([1, 1, 4], [40, 17, 64], (2, 2, 3)),  # mixed
        ([1, 1, 1], [40, 17, 64], (12, 12, 12)),  # names rows past the tokens
    ],
    ids=["decode", "mixed", "past_tokens"],
)
def test_live_rows_match_all_rows(head_dim, q_lens, kv_lens_live, distribution):
    """`_live_rows` keeps the rows an 8-token bucket can hold out of 16 and
    clamps the distribution to them: the zero-token rows 3-7 stay, rows 8-15
    go, and output and cache are bit-exact against passing every row."""
    _require_tpu()
    c = {**_cfg(), "head_dim": head_dim}
    if head_dim == 64:
        layer = _rpa_hd64_layer
        cache_shape = kernel_hd64.get_kv_cache_shape(
            c["num_blocks"], c["page_size"], c["num_kv_heads"], 64, c["kv_dtype"]
        )
    else:
        layer, cache_shape = _rpa_layer, _per_layer_shape(c)
    max_num_seqs, num_tokens, pages_per_seq = 16, 8, 4
    rng = np.random.default_rng(2)
    init_np = rng.standard_normal(cache_shape).astype(np.float32)
    cu = np.cumsum([0] + q_lens, dtype=np.int32)
    cu = np.pad(cu, (0, max_num_seqs + 1 - len(cu)), mode="edge")
    kv_lens = np.zeros(max_num_seqs, np.int32)
    kv_lens[: len(kv_lens_live)] = kv_lens_live
    pool = np.arange(c["num_blocks"], dtype=np.int32)
    rng.shuffle(pool)
    shape = (num_tokens, c["num_kv_heads"], head_dim)
    q, k, v = (
        rng.standard_normal((num_tokens, c["num_q_heads"], head_dim)),
        rng.standard_normal(shape),
        rng.standard_normal(shape),
    )

    def run(trim):
        meta = (
            jnp.asarray(kv_lens),
            jnp.asarray(pool[: max_num_seqs * pages_per_seq]),
            jnp.asarray(cu),
            jnp.asarray(distribution, jnp.int32),
        )
        if trim:
            meta = attention_interface._live_rows(num_tokens, *meta)
            assert meta[0].shape == (num_tokens,)
            assert int(meta[3].max()) <= num_tokens
        out, kv = layer(
            jnp.asarray(init_np, c["kv_dtype"]),
            *(jnp.asarray(x, c["kv_dtype"]) for x in (q, k, v)),
            *meta,
        )
        return np.asarray(out), np.asarray(kv)

    full_out, full_kv = run(trim=False)
    live_out, live_kv = run(trim=True)
    # Output rows past the last live token are padding either way.
    np.testing.assert_array_equal(live_out[: cu[-1]], full_out[: cu[-1]])
    np.testing.assert_array_equal(live_kv, full_kv)
