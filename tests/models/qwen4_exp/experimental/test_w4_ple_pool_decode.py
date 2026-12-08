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
"""Pure-CPU unit tests for 0-ULP PLE owned-gather compaction & uniform-window DMA."""

from __future__ import annotations

import ast
import pathlib

import jax
import jax.numpy as jnp
import pytest

import vllm_torchtpu.envs as top_envs
from vllm_torchtpu.env_validation import (
    PACKAGE_WRITTEN_ENV_VARS,
    find_unread_env_vars,
)
from vllm_torchtpu.models.qwen4_exp.experimental import (
    envs as exp_envs,
)
from vllm_torchtpu.models.qwen4_exp.experimental import (
    plan,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
    ple,
    pool,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src" / "vllm_torchtpu"

TURN2_ENV_KEYS = (
    "VLLM_TPU_PLE_OWNED_GATHER_PCT",
    "VLLM_TPU_PLE_WINDOW_WRITE",
    "VLLM_TPU_ROUTER_TOPK_FAST",
)


@pytest.fixture(autouse=True)
def _clean_turn2_envs(monkeypatch):
    for key in TURN2_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    yield
    for key in TURN2_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_w1_turn2_flags_default_off_registered_and_compile_keys(monkeypatch):
    """Verify Turn-2 PLE/Pool/Router flags default-off & compile keys."""
    for key in ("VLLM_TPU_PLE_WINDOW_WRITE", "VLLM_TPU_ROUTER_TOPK_FAST"):
        monkeypatch.delenv(key, raising=False)
        assert getattr(top_envs, key) is False
        assert getattr(exp_envs, key) is False
    monkeypatch.delenv("VLLM_TPU_PLE_OWNED_GATHER_PCT", raising=False)
    assert top_envs.VLLM_TPU_PLE_OWNED_GATHER_PCT == 0
    assert exp_envs.VLLM_TPU_PLE_OWNED_GATHER_PCT == 0
    assert pool.window_write_enabled() is False

    known = set(top_envs.environment_variables) | PACKAGE_WRITTEN_ENV_VARS
    assert (
        find_unread_env_vars(
            set(TURN2_ENV_KEYS),
            known,
            vllm_names=set(),
        )
        == []
    )

    monkeypatch.setenv("VLLM_TPU_PLE_OWNED_GATHER_PCT", "25")
    monkeypatch.setenv("VLLM_TPU_PLE_WINDOW_WRITE", "1")
    monkeypatch.setenv("VLLM_TPU_ROUTER_TOPK_FAST", "1")
    factors = plan.compile_key_factors()
    assert factors["VLLM_TPU_PLE_OWNED_GATHER_PCT"] == 25
    assert factors["VLLM_TPU_PLE_WINDOW_WRITE"] is True
    assert factors["VLLM_TPU_ROUTER_TOPK_FAST"] is True


@pytest.mark.parametrize("token_count", [64, 256])
def test_ple_owned_gather_pct25_bit_exact_and_shape_invariant(token_count):
    """Verify owned_pct=25 unique-scatter compaction is 0-ULP across [64, 256]."""
    import numpy as np

    rng = np.random.default_rng(100 + token_count)
    table = jnp.asarray(rng.integers(-128, 127, size=(2048, 128), dtype=np.int8))
    vocab_start = 1024
    local_rows = 1024
    head_dim = 96

    fn_ref = jax.jit(
        lambda t, q, vs: ple.resident_lookup_raw(
            t,
            q,
            vs,
            local_rows=local_rows,
            head_dim=head_dim,
            chunk_tokens=512,
            owned_pct=0,
        )
    )
    fn_opt = jax.jit(
        lambda t, q, vs: ple.resident_lookup_raw(
            t,
            q,
            vs,
            local_rows=local_rows,
            head_dim=head_dim,
            chunk_tokens=512,
            owned_pct=25,
        )
    )

    # Test 0%, ~12.5% (TP=8), ~24% (near cap), and ~90% (fallback) owned IDs.
    cases = [
        jnp.asarray(rng.integers(0, 1024, size=(token_count, 8), dtype=np.int32)),
        jnp.asarray(rng.integers(0, 8192, size=(token_count, 8), dtype=np.int32)),
        jnp.asarray(
            np.where(
                rng.random((token_count, 8)) < 0.24,
                rng.integers(1024, 2048, size=(token_count, 8)),
                rng.integers(0, 1024, size=(token_count, 8)),
            ),
            dtype=jnp.int32,
        ),
        jnp.asarray(
            np.where(
                rng.random((token_count, 8)) < 0.90,
                rng.integers(1024, 2048, size=(token_count, 8)),
                rng.integers(0, 1024, size=(token_count, 8)),
            ),
            dtype=jnp.int32,
        ),
    ]
    vs = jnp.asarray(vocab_start, dtype=jnp.int32)
    for ids in cases:
        ref = fn_ref(table, ids, vs)
        got = fn_opt(table, ids, vs)
        assert jnp.array_equal(ref, got)
    # Single trace per bucket across all owned densities (no recompilation).
    assert fn_opt._cache_size() == 1


@pytest.mark.parametrize("token_count", [64, 256])
def test_ple_owned_gather_unique_indices_jaxpr_no_drop_scatter(token_count):
    """Verify gather_owned traces unique_indices=True with zero DROP scatters."""
    jpr = jax.make_jaxpr(
        lambda t, q, vs: ple.resident_lookup_raw(
            t,
            q,
            vs,
            local_rows=1024,
            head_dim=96,
            chunk_tokens=512,
            owned_pct=25,
        )
    )(
        jax.ShapeDtypeStruct((2048, 128), jnp.int8),
        jax.ShapeDtypeStruct((token_count, 8), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
    )
    jpr_s = str(jpr)
    assert "unique_indices=True" in jpr_s
    assert "GatherScatterMode.DROP" not in jpr_s


@pytest.mark.parametrize("token_count", [64, 256])
def test_pool_write_region_window_0_ulp_and_uniform_cond_jaxpr(
    token_count, monkeypatch
):
    """Verify write_region_window 0-ULP pool bytes + uniform_cond Jaxpr elimination."""
    import numpy as np
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels import typed_ldst

    monkeypatch.setattr(pool, "_note_uniform", lambda *a, **kw: None)

    rng = np.random.default_rng(200 + token_count)
    window = 4
    rows_req = token_count // window
    state_len = 9
    dilation = 3
    taps = 4
    channels = 2048  # ch_rows = 8 (multiple of 8 sublanes)

    x = jnp.asarray(rng.normal(size=(token_count, channels)), dtype=jnp.bfloat16)
    weight = jnp.asarray(rng.normal(size=(channels, taps)), dtype=jnp.bfloat16)
    history = jnp.asarray(
        rng.normal(size=(rows_req, state_len, channels)), dtype=jnp.bfloat16
    )
    starts = jnp.arange(0, token_count + 1, window, dtype=jnp.int32)
    ids = jnp.arange(1, rows_req + 1, dtype=jnp.int32).at[-1].set(0)
    initial = jnp.asarray(rng.integers(0, 2, size=(rows_req,), dtype=bool))
    ckpt_ids = jnp.arange(1, token_count + 1, dtype=jnp.int32).reshape(rows_req, window)
    windowed = jnp.ones((rows_req,), dtype=jnp.bool_).at[0].set(False)

    out_ref, values_ref, targets_ref = pool.uniform_window_conv(
        x,
        weight,
        history,
        starts,
        ids,
        initial,
        ckpt_ids,
        windowed,
        dilation=dilation,
    )
    out_ext, extended, targets_ext = pool._uniform_window_conv_extended(
        x,
        weight,
        history,
        starts,
        ids,
        initial,
        ckpt_ids,
        windowed,
        dilation=dilation,
    )
    assert jnp.array_equal(
        jax.lax.bitcast_convert_type(out_ref, jnp.uint16),
        jax.lax.bitcast_convert_type(out_ext, jnp.uint16),
    )
    assert jnp.array_equal(targets_ref, targets_ext)

    # Live 5D Pallas DMA ring-buffer execution on CPU via InterpretParams.
    pool_arr = jnp.asarray(
        rng.normal(size=(token_count + 8, 96, 1, 2, 256)), dtype=jnp.bfloat16
    )
    assert pool._can_write_window(pool_arr, state_len, channels, jnp.bfloat16) is True

    orig_store = typed_ldst.store_typed
    typed_ldst.store_typed = lambda ref, vals, lane_split=1: ref.__setitem__(
        Ellipsis, vals.reshape(ref.shape)
    )
    try:
        ip = pltpu.InterpretParams()
        p_ref = pool.write_region(pool_arr, values_ref, targets_ref, interpret=ip)
        p_got = pool.write_region_window(
            pool_arr, extended, targets_ext, state_len=state_len, interpret=ip
        )
    finally:
        typed_ldst.store_typed = orig_store

    assert jnp.array_equal(
        jax.lax.bitcast_convert_type(p_ref, jnp.uint16),
        jax.lax.bitcast_convert_type(p_got, jnp.uint16),
    )

    # Verify active uniform_cond_enabled() (bounded=0) traces q38_ple_write_window
    # on real Qwen3.8-Flash FP8 pool geometry and eliminates the 4D stack.
    monkeypatch.setenv("VLLM_TPU_PLE_UNIFORM_COND", "1")
    monkeypatch.setenv("VLLM_TPU_PLE_WINDOW_WRITE", "1")
    pool_fp8 = jax.ShapeDtypeStruct((128, 1664, 1, 4, 256), jnp.float8_e4m3fn)
    assert pool._can_write_window(pool_fp8, 9, 10240, jnp.bfloat16) is True
    jpr = jax.make_jaxpr(
        lambda p, xv, w, st, i, init, rids, cids, win: (
            pool.pooled_short_conv_speculative(
                xv, w, p, st, i, init, rids, cids, win, dilation=3, state_len=9
            )
        )
    )(
        pool_fp8,
        jax.ShapeDtypeStruct((token_count, 10240), jnp.bfloat16),
        jax.ShapeDtypeStruct((10240, 4), jnp.bfloat16),
        jax.ShapeDtypeStruct((129,), jnp.int32),
        jax.ShapeDtypeStruct((128,), jnp.int32),
        jax.ShapeDtypeStruct((128,), jnp.bool_),
        jax.ShapeDtypeStruct((128,), jnp.int32),
        jax.ShapeDtypeStruct((128, 4), jnp.int32),
        jax.ShapeDtypeStruct((128,), jnp.bool_),
    )
    jpr_s = str(jpr)
    assert "q38_ple_write_window" in jpr_s
    assert f"bf16[{rows_req},4,9,10240]" not in jpr_s


def test_pool_can_write_window_sublane_and_wrdefer_guards(monkeypatch):
    """Verify _can_write_window guards sublane alignment and wrdefer."""
    pool_fp8 = jax.ShapeDtypeStruct((128, 1664, 1, 4, 256), jnp.float8_e4m3fn)
    assert pool._can_write_window(pool_fp8, 9, 10240, jnp.bfloat16) is True
    assert pool._can_write_window(pool_fp8, 9, 512, jnp.bfloat16) is False
    assert pool._can_write_window(pool_fp8, 9, 300, jnp.bfloat16) is False
    monkeypatch.setenv("VLLM_TPU_PLE_WRDEFER", "4")
    assert pool._can_write_window(pool_fp8, 9, 10240, jnp.bfloat16) is False


def test_router_topk_fast_has_no_in_function_import():
    """Verify router_topk_fast hoists imports out of route_with_fast_topk."""
    rtk_tree = ast.parse(
        (
            SRC_ROOT / "models/qwen4_exp/experimental/ops/router_topk_fast.py"
        ).read_text(),
        filename="router_topk_fast.py",
    )
    for node in ast.walk(rtk_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "route_with_fast_topk":
            inner_imports = [
                n for n in ast.walk(node) if isinstance(n, (ast.Import, ast.ImportFrom))
            ]
            assert inner_imports == []
