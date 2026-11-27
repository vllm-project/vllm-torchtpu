# SPDX-License-Identifier: Apache-2.0
"""q38 MTPD-3 DRAFT-MK-H H0a: VLLM_TPU_QSA_MAIN_PAD_TILE (whole-row main KV writer, slot None).

Flag off, a write whose row count is not a multiple of 128 (the MTP draft's 96 rows at B1 and 32 rows
at B3) takes the XLA scatter fallback in pooled_qsa._write_main_cache_universal. Flag on, the rows are
padded to whole 128-row tiles (padded rows invalid, page len(pool)) and the tiled writer kernels run.

Pallas runs in interpret mode on CPU (the legacy interpret=True evaluator, as in
tests/kernels/test_qwen4_exp_paired_main_kv.py). Checks per form, row count, row dtype and DMA batch:
  - parity: the whole pool after the flag-on write equals the flag-off (XLA scatter) pool byte for byte;
  - engagement: flag on issues at least one pallas_call, flag off issues none for these row counts;
  - untouched rows: every pool row that no valid input row addresses keeps its random starting bytes.
Run with Q38_FORM=b1 (or b3) and PYTHONPATH=<tree>/src, JAX_PLATFORMS=cpu.
"""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.qwen4_exp import pooled_qsa, qsa_rpa

PAGES, PAGE_TOKENS, WIDTH = 6, 512, 256


@pytest.fixture
def interpret(monkeypatch):
    calls = []
    original = pl.pallas_call

    def counted(*args, **kwargs):
        calls.append(kwargs.get("name"))
        return original(*args, **{**kwargs, "interpret": True})

    monkeypatch.setattr(pl, "pallas_call", counted)
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    return calls


def _rows(rng, tokens, kind):
    def rand():
        return jnp.asarray(rng.normal(0, 1, (tokens, 1, WIDTH)), jnp.bfloat16)

    if kind == "bf16":
        return rand()
    return qsa_rpa.pack_rows(rand(), rand(), fp8=True, k_scale=0.375, v_scale=2.5)


def _raw(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))


def _case(tokens, kind, seed):
    rng = np.random.default_rng(seed)
    rows = _rows(rng, tokens, kind)
    pool = _rows(rng, PAGES * PAGE_TOKENS, kind).reshape((PAGES, PAGE_TOKENS) + rows.shape[1:])
    valid = rng.random(tokens) < 0.75
    flat = rng.choice(PAGES * PAGE_TOKENS, size=tokens, replace=False)  # unique destinations
    page = np.where(valid, flat // PAGE_TOKENS, PAGES).astype(np.int32)  # invalid rows -> out-of-range page
    # logical positions: any value whose remainder mod PAGE_TOKENS is the destination offset
    logical = (flat % PAGE_TOKENS + PAGE_TOKENS * rng.integers(0, 4, tokens)).astype(np.int32)
    return pool, rows, jnp.asarray(page), jnp.asarray(logical), jnp.asarray(valid), flat, valid


def _write(monkeypatch, flag, pool, rows, page, logical, valid):
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_PAD_TILE", "1" if flag else "0")

    # A new function per call: jit's trace cache is keyed on the function and the flag is read at trace time.
    def write_fn(pool, rows, page, logical, valid):
        return pooled_qsa.write_main_cache(pool, rows, page, logical, valid, slot=None)

    return jax.jit(write_fn)(pool, rows, page, logical, valid)


@pytest.mark.parametrize("batch", ["0", "8"])
@pytest.mark.parametrize("kind", ["bf16", "packed_fp8"])
@pytest.mark.parametrize("tokens", [96, 32])
def test_main_pad_tile_parity_and_engagement(interpret, monkeypatch, tokens, kind, batch):
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DMA_BATCH", batch)
    seed = 1000 + tokens * 7 + (0 if kind == "bf16" else 1) + int(batch)
    pool, rows, page, logical, valid, flat, valid_np = _case(tokens, kind, seed)
    start = _raw(pool).copy()

    interpret.clear()
    off = _write(monkeypatch, False, pool, rows, page, logical, valid)
    off_calls = list(interpret)
    interpret.clear()
    on = _write(monkeypatch, True, pool, rows, page, logical, valid)
    on_calls = list(interpret)
    print(f"MTPD3_H0A tokens {tokens} kind {kind} batch {batch} off_calls {off_calls} on_calls {on_calls}")

    # engagement: flag off = XLA scatter only; flag on = the tiled writer kernels
    assert off_calls == [], off_calls
    assert len(on_calls) >= 1, on_calls

    off_raw, on_raw = _raw(off), _raw(on)
    # parity with the scatter result, whole pool, byte for byte
    np.testing.assert_array_equal(on_raw, off_raw)

    # the valid rows landed, and every other row kept its starting bytes
    rows_raw = _raw(rows)
    touched = np.zeros(PAGES * PAGE_TOKENS, bool)
    for i in np.flatnonzero(valid_np):
        p, o = divmod(int(flat[i]), PAGE_TOKENS)
        np.testing.assert_array_equal(on_raw[p, o], rows_raw[i])
        touched[flat[i]] = True
    keep = ~touched.reshape(PAGES, PAGE_TOKENS)
    np.testing.assert_array_equal(on_raw[keep], start[keep])


def test_flag_default_off(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("VLLM_TPU_QSA_MAIN_PAD_TILE", raising=False)
    assert not envs.VLLM_TPU_QSA_MAIN_PAD_TILE
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_PAD_TILE", "1")
    assert envs.VLLM_TPU_QSA_MAIN_PAD_TILE


def test_import_is_the_form_copy():
    import os

    form = os.environ.get("Q38_FORM", "")
    assert form in ("b1", "b3"), form
    assert f"/_forms/{form}/vllm_torchtpu/" in pooled_qsa.__file__, pooled_qsa.__file__


