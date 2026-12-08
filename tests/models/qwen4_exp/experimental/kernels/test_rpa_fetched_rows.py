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
"""A KV window row past the rows a step fetched cannot reach ``p @ v``.

The decode attention kernels reuse each lane's KV window across items; a row the
current item did not fetch holds an earlier item's bytes and enters ``p @ v`` with
``p == 0``. ``select_fetched_rows`` zeroes those rows, so a NaN left there by
another sequence leaves the output unchanged. VLLM_TPU_DECODE_ROW_ISOLATION turns
the select on in the decode kernels and keys the compile cache only when set.
Pure jnp: runs on CPU.
"""

import functools
import re
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.models.qwen4_exp.experimental import envs as exp_envs
from vllm_torchtpu.models.qwen4_exp.experimental import hooks
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.batched_rpa import (
    configs,
    flash_attention,
)

KNOB = "VLLM_TPU_DECODE_ROW_ISOLATION"


def _cfgs(layout=configs.KVLayout.HEAD_ALONG_SUBLANE, lanes=2):
    serve = SimpleNamespace(
        kv_layout=layout, per_token_scale=False, dtype_out=jnp.float32, scale_v=None
    )
    return SimpleNamespace(
        serve=serve, block=SimpleNamespace(batch_size=lanes), fuse_accum=True
    )


def _pv(p, v, cfgs):
    lanes, kv, tq, _ = p.shape
    zeros = jnp.zeros((kv, tq, v.shape[-1]), jnp.float32)
    alpha = [jnp.ones((kv, tq, 128), jnp.float32)] * lanes
    is_last = np.ones((1, lanes), dtype=bool)
    out, _ = flash_attention.flash_attention_pv(
        p, v, alpha, zeros, 0, is_last, cfgs=cfgs
    )
    return np.asarray(out)


def test_rows_past_the_fetched_rows_are_zero_and_the_rest_untouched():
    rng = np.random.default_rng(0)
    v = jnp.asarray(rng.normal(size=(2, 1, 16, 128)), jnp.bfloat16)
    out = flash_attention.select_fetched_rows(v, [5, 16], _cfgs())
    got, ref = np.asarray(out, np.float32), np.asarray(v, np.float32)
    assert (got[0, :, 5:] == 0).all()
    np.testing.assert_array_equal(got[0, :, :5], ref[0, :, :5])
    np.testing.assert_array_equal(got[1], ref[1])
    # Lanes along the lane axis (SEQ_ALONG_LANE: [B, KV, H, S]).
    vt = jnp.swapaxes(v, -1, -2)
    out_t = flash_attention.select_fetched_rows(
        vt, [5, 16], _cfgs(configs.KVLayout.SEQ_ALONG_LANE)
    )
    np.testing.assert_array_equal(
        np.asarray(out_t), np.asarray(jnp.swapaxes(out, -1, -2))
    )


def test_nan_left_in_unfetched_rows_does_not_reach_the_output():
    rng = np.random.default_rng(1)
    lanes, tq, s, h = 2, 8, 16, 128
    fetched = [6, 11]
    p = rng.uniform(size=(lanes, 1, tq, s)).astype(np.float32)
    for b, n in enumerate(fetched):
        p[b, :, :, n:] = 0.0  # masked: rows the item did not fetch
    p = jnp.asarray(p)
    clean = rng.normal(size=(lanes, 1, s, h)).astype(np.float32)
    stale = clean.copy()
    for b, n in enumerate(fetched):
        stale[b, :, n:, :] = np.nan  # an earlier item's non-finite bytes
    cfgs = _cfgs(lanes=lanes)
    ref = _pv(p, jnp.asarray(clean, jnp.bfloat16), cfgs)
    leaked = _pv(p, jnp.asarray(stale, jnp.bfloat16), cfgs)
    assert np.isnan(leaked).all(axis=-1).any()  # 0 * NaN without the select
    kept = flash_attention.select_fetched_rows(
        jnp.asarray(stale, jnp.bfloat16), fetched, cfgs
    )
    np.testing.assert_array_equal(_pv(p, kept, cfgs), ref)


def test_row_isolation_knob_parse(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    assert flash_attention.row_isolation() is False
    for value, want in (("", False), ("0", False), ("1", True)):
        monkeypatch.setenv(KNOB, value)
        assert flash_attention.row_isolation() is want
    monkeypatch.setenv(KNOB, "yes")
    with pytest.raises(ValueError):
        flash_attention.row_isolation()


def _experimental_env(monkeypatch):
    monkeypatch.setattr(hooks.plan, "compile_key_factors", lambda cfg: {})
    from vllm_torchtpu.models.qwen4_exp.experimental.ops import tp_ar_decode

    monkeypatch.setattr(tp_ar_decode, "compile_factors", lambda: {})
    return hooks._qwen4_exp_compile_key_factors(None)["experimental_env"]


def test_row_isolation_keys_the_compile_cache_only_when_set(monkeypatch):
    assert KNOB not in exp_envs.environment_variables
    assert KNOB == flash_attention.ROW_ISOLATION_ENV
    monkeypatch.delenv(KNOB, raising=False)
    unset = tpu_compiler._tpu_compile_env_factors()
    exp_unset = _experimental_env(monkeypatch)
    assert KNOB not in unset
    monkeypatch.setenv(KNOB, "0")
    assert tpu_compiler._tpu_compile_env_factors() == unset
    monkeypatch.setenv(KNOB, "1")
    on = tpu_compiler._tpu_compile_env_factors()
    assert on.pop(KNOB) == "1"
    assert on == unset
    assert _experimental_env(monkeypatch) == exp_unset


def _kernel_bodies(text):
    """Mosaic kernel name -> its serialized body, per tpu_custom_call."""
    bodies = {}
    for line in text.splitlines():
        if "@tpu_custom_call" not in line:
            continue
        name = re.search(r'kernel_name = "([^"]+)"', line).group(1)
        body = re.search(r"body\\22: \\22([A-Za-z0-9+/=]+)", line).group(1)
        bodies.setdefault(name, []).append(body)
    return bodies


def _lower_qsa_decode(union):
    from tests.models.qwen4_exp.experimental.kernels.qsa_decode_cases import (
        Q_HEADS,
        RATIO,
        WIDTH,
        _lower,
    )

    from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
        qsa_fused_union,
        qsa_rpa,
    )

    shape = jax.ShapeDtypeStruct
    cache = shape((4096, 512, 1, 4, WIDTH), jnp.float8_e4m3fn)
    if not union:
        rows, columns = 32, 64
        specs = (
            shape((rows, Q_HEADS, WIDTH), jnp.bfloat16),
            shape((rows, Q_HEADS, WIDTH), jnp.bfloat16),
            shape((rows, 512), jnp.int32),
            shape((rows,), jnp.int32),
            shape((rows, columns), jnp.int32),
            cache,
            shape((rows // 4 + 1,), jnp.int32),
        )
        fn = functools.partial(
            qsa_rpa.qsa_attention,
            max_query_len=4,
            kv_heads=1,
            ratio=RATIO,
            k_scale=0.375,
            v_scale=2.5,
        )
        return _lower(fn, *specs)
    rows, reqs, pages_per_seq = 32, 8, 160

    def fused(q, starts, pages, sel, meta, cache):
        return qsa_fused_union.fused_union_attention(
            q,
            cache,
            (starts, pages, sel, meta, None),
            ratio=qsa_fused_union.RATIO,
            k_scale=0.375,
            v_scale=2.5,
            kv_head_offset=0,
            max_query_len=4,
            tile=640,
            lanes=4,
        )

    specs = (
        shape((rows, Q_HEADS, WIDTH), jnp.bfloat16),
        shape((reqs + 1,), jnp.int32),
        shape((reqs, pages_per_seq), jnp.int32),
        shape((reqs, qsa_fused_union.RATIO * pages_per_seq), jnp.int32),
        shape((reqs, qsa_fused_union.META), jnp.int32),
        cache,
    )
    return _lower(fused, *specs)


@pytest.mark.parametrize(
    "union,changed",
    [(False, ("RPAd",)), (True, ("QSAF",))],
    ids=["rpa_decode", "fused_union"],
)
def test_row_isolation_changes_only_the_decode_kernels(monkeypatch, union, changed):
    """TPU7x lowering on CPU: the knob rewrites the decode attention kernels'
    bodies and leaves every other kernel of the step as it is."""
    from tests.models.qwen4_exp.experimental.kernels.qsa_decode_cases import TPU7X

    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: TPU7X)
    # The knob is read at trace time, and batched RPA's jit would reuse a trace
    # made under the other setting.
    monkeypatch.delenv(KNOB, raising=False)
    jax.clear_caches()
    off = _kernel_bodies(_lower_qsa_decode(union))
    monkeypatch.setenv(KNOB, "1")
    jax.clear_caches()
    on = _kernel_bodies(_lower_qsa_decode(union))
    jax.clear_caches()
    assert sorted(on) == sorted(off)
    moved = sorted(name for name in on if on[name] != off[name])
    assert moved and all(name.startswith(changed) for name in moved), moved
