# SPDX-License-Identifier: Apache-2.0
"""TPU_TP_PALLAS_ALL_REDUCE_RH_PAD_Q: target all-reduce buckets the int8 RH
mode cannot tile (rows not a multiple of 64, served T96 / T160) are zero-padded
to the next multiple of 64 and take the int8 mode instead of the bf16
fallback. Routing on the host; bits in Pallas interpret mode over 8 CPU
devices."""

import numpy as np
import pytest

from tests.kernels.collectives.test_tp_all_reduce_rh import (  # noqa: F401
    H,
    N,
    ORDERS,
    _devices,
    _random_parts,
    _ranks,
    _shard,
    interpret,
)

jnp = pytest.importorskip("jax.numpy")
par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
rh = par.rh_ar

KEY = "TPU_TP_PALLAS_ALL_REDUCE_RH_PAD_Q"


def test_flag_default_off_and_compile_factor(monkeypatch):
    from vllm_torchtpu.compilation import tpu_compiler

    monkeypatch.delenv(KEY, raising=False)
    assert par.envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PAD_Q is False
    # It changes the compiled AR program: it must stay a compile-cache factor.
    assert KEY not in tpu_compiler._TPU_COMPILE_ENV_IGNORED


@pytest.mark.parametrize(
    "rows,mode,rh_min,rh_max,want",
    [
        (96, "i8", 64, 512, 128),
        (160, "i8", 64, 512, 192),
        (160, "i8rs", 64, 512, 192),
        (224, "i8", 64, 512, 256),
        (64, "i8", 64, 512, 0),  # already tiled
        (128, "i8", 64, 512, 0),
        (96, "bf16", 64, 512, 0),  # not an int8 mode (the draft op's mode)
        (96, "f32", 64, 512, 0),
        (48, "i8", 64, 512, 0),  # below RH_MIN_ROWS: hier/flat path unchanged
        (96, "i8", 0, 512, 0),  # RH kernel not armed
        (336, "i8", 64, 0, 0),  # padded 384 above the byte cap without RH_MAX_ROWS
        (336, "i8", 64, 512, 384),
    ],
)
def test_pad_rows(rows, mode, rh_min, rh_max, want):
    assert par.rh_pad_rows(rows, H, N, rh_min, rh_max, mode) == want


def _route(monkeypatch, rows, mode, pad_q):
    calls = []
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, m="f32", p=1: calls.append((x.shape[0], m)) or x)
    monkeypatch.setattr(par.qar, "all_reduce_v2", lambda x, r, t: calls.append("qar") or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: calls.append("psum") or x)
    body = par._body(N, 589824, "x", direct_rows=16, qar_min_rows=1024, qar_tab=object(),
                     rh_tab=rh.layout_table(_devices(range(N))), rh_min_rows=64,
                     rh_mode=mode, rh_parts=2, rh_max_rows=512, rh_pad_q=pad_q)
    out = body(jnp.zeros((rows, H), jnp.bfloat16), None)
    return calls, out.shape


@pytest.mark.parametrize("rows,padded", [(96, 128), (160, 192)])
def test_routing_pads_to_int8(monkeypatch, rows, padded):
    calls, shape = _route(monkeypatch, rows, "i8", True)
    assert calls == [(padded, "i8")] and shape == (rows, H)
    # Off: the same bucket goes to the RH kernel unpadded (bf16 fallback inside).
    calls, shape = _route(monkeypatch, rows, "i8", False)
    assert calls == [(rows, "i8")] and shape == (rows, H)


@pytest.mark.parametrize("rows", [64, 128, 192])
def test_routing_tiled_buckets_unchanged(monkeypatch, rows):
    assert _route(monkeypatch, rows, "i8", True)[0] == _route(monkeypatch, rows, "i8", False)[0]


def test_draft_mode_never_pads(monkeypatch):
    """The draft op runs RH in bf16 (draft_rh_mode): no int8, no padding."""
    mode = par.draft_rh_mode("i8")
    assert mode == "bf16"
    assert _route(monkeypatch, 96, mode, True)[0] == [(96, "bf16")]


def _run_body(parts, pad_q, mode="i8"):
    tab = rh.layout_table(_devices(ORDERS[1]))
    rows = parts.shape[1]
    body = par._body(N, 589824, "x", direct_rows=16, rh_tab=tab, rh_min_rows=64,
                     rh_mode=mode, rh_parts=2, rh_max_rows=512, rh_pad_q=pad_q)
    f = _shard(lambda x, r: body(x, r), 2)
    out = f(jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16), _ranks())
    return np.asarray(out.astype(jnp.float32)).reshape(N, rows, -1)


def _run_rh_padded(parts, padded, mode="i8"):
    """Reference: the int8 kernel on explicitly zero-padded parts, sliced."""
    tab = rh.layout_table(_devices(ORDERS[1]))
    rows = parts.shape[1]
    pp = np.zeros((N, padded, parts.shape[2]), np.float32)
    pp[:, :rows] = parts
    f = _shard(lambda x, r: rh.all_reduce(x, r, tab, mode, 2), 2)
    out = f(jnp.asarray(pp.reshape(N * padded, -1), jnp.bfloat16), _ranks())
    return np.asarray(out.astype(jnp.float32)).reshape(N, padded, -1)[:, :rows]


@pytest.mark.parametrize("rows,padded", [(96, 128), (160, 192)])
def test_padded_bits_and_precision(interpret, rows, padded):
    parts = _random_parts(rows, H, seed=rows + 3)
    got = _run_body(parts, True)
    # Bits: exactly the int8 kernel on the zero-padded rows.
    np.testing.assert_array_equal(got, _run_rh_padded(parts, padded))
    # All ranks agree.
    for i in range(1, N):
        np.testing.assert_array_equal(got[i], got[0])
    # Precision: the int8 class (same bound as test_rh_int8_precision), and
    # not bitwise vs today's bf16 fallback (hence served GSM8K).
    exact = parts.astype(np.float64).sum(0)
    rel = np.linalg.norm(got[0] - exact) / np.linalg.norm(exact)
    assert rel < 0.012, rel
    off = _run_body(parts, False)
    assert not np.array_equal(got, off)
