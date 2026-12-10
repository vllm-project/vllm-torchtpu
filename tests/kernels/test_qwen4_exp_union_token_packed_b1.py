# SPDX-License-Identifier: Apache-2.0
"""q38 PREFQSA2 token-packed tiles (VLLM_TPU_QSA_PREFILL_UNION_TOKEN_PACKED): the compact
pool written token-packed with zeros past each request's longest row, and the gathered
walk reading K / V as stride-4 row loads bitcast to FP8.

Run with Q38_FORM=b1; skipped otherwise. Off TPU the Pallas kernels run in interpret mode.

Checks: the packed copy's bytes against numpy (byte j of row 4g + a = vector a of token
4g + j, zeros past the valid count; off TPU the copy is ``compact_copy_packed_xla``, the
layout's reference, which the TPU microbench compares with the kernel); the token-packed walk bit for bit the plain walk on a
finite pool, with the class walk too; E4M3 NaN codes in the unwritten tail slots give the
same finite output; a planted wrong token order inside the words fails the float64 rule;
the dispatch passes the key.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.qwen4_exp import qsa_union_dense as ud

from test_qwen4_exp_union_class_walk_b1 import (  # noqa: F401  (kernels is a fixture)
    CAP,
    KV_TILE,
    PAGE,
    RATIO,
    SUB,
    _compare,
    _step,
    _walk,
    _within,
    kernels,
)

pytestmark = pytest.mark.skipif(
    not hasattr(ud, "compact_valid"), reason="needs Q38_FORM=b1 (q38 PREFQSA2)"
)


def test_packed_copy_bytes(kernels):
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 256, size=(5, PAGE, 1, 4, 256), dtype=np.uint8)
    pool = jax.lax.bitcast_convert_type(jnp.asarray(raw), jnp.float8_e4m3fn)
    pairs = jnp.asarray([[3, 0], [1, 2], [4, 1], [0, 3]], jnp.int32)
    valid = jnp.asarray([PAGE, 1234, 7, 0], jnp.int32)
    out = ud.compact_copy(pool, pairs, jnp.asarray(3, jnp.int32), valid=valid)
    got = np.asarray(jax.lax.bitcast_convert_type(out, jnp.uint8))
    for (src, dst), n in zip(np.asarray(pairs)[:3], np.asarray(valid)[:3]):
        page = raw[src, :, 0].copy()  # [tokens, vector, dim]
        page[n:] = 0
        want = page.reshape(PAGE // 4, 4, 4, 256).transpose(0, 2, 1, 3).reshape(PAGE, 4, 256)
        np.testing.assert_array_equal(got[dst, :, 0], want, err_msg=f"page {src} -> {dst}")


def _config(step, **options):
    return _walk(step, compact_reqs=4, walk_ring=3, **options)


@pytest.mark.parametrize("sub", [0, SUB], ids=["plain", "class-walk"])
def test_token_packed_is_the_plain_walk(kernels, sub):
    step = _step(7, (640, 300), (2000, 5000))
    extra = {"subgroups": sub} if sub else {}
    plain = _config(step, **extra)
    jax.clear_caches()
    packed = _config(step, token_packed=True, **extra)
    np.testing.assert_array_equal(packed.view(np.uint16), plain.view(np.uint16))


def test_nan_tail_slots(kernels):
    # The pool is torch.empty in serving: slots past a request's last written token may hold E4M3 NaN codes.
    q, gate, blocks, lengths, table, pool, starts = _step(8, (640, 301), (2001, 5003))
    raw = np.asarray(jax.lax.bitcast_convert_type(pool, jnp.uint8)).copy()
    lens, tab, st = np.asarray(lengths), np.asarray(table), np.asarray(starts)
    for r in range(len(st) - 1):
        end = int(lens[st[r] : st[r + 1]].max())
        for t in range(end, end + 64):
            raw[tab[st[r]][t // PAGE], t % PAGE] = 0x7F
    poisoned = (q, gate, blocks, lengths, table, jax.lax.bitcast_convert_type(jnp.asarray(raw), jnp.float8_e4m3fn),
                starts)
    plain = _config(poisoned)
    jax.clear_caches()
    packed = _config(poisoned, token_packed=True)
    live = lens > 0
    assert np.isfinite(packed[live].astype(np.float32)).all()
    np.testing.assert_array_equal(packed.view(np.uint16), plain.view(np.uint16))


def test_wrong_token_order_fails(kernels, monkeypatch):
    step = _step(7, (640, 300), (2000, 5000))
    plain = _config(step)
    jax.clear_caches()
    monkeypatch.setattr(ud, "_PACK_ORDER", (1, 0, 2, 3))
    packed = _config(step, token_packed=True)
    moved, drift, perr, cerr = _compare(step, plain, packed)
    print(f"planted token order: {moved:.2e} moved, drift {drift:.2e}, f64 {cerr} vs {perr}")
    assert not _within(moved, drift, perr, cerr), (moved, drift, perr, cerr)


def test_dispatch_passes_the_key(kernels, monkeypatch):
    from vllm_torchtpu.kernels.qwen4_exp import qsa_rpa

    seen = {}
    original = ud.union_walk_prefill

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(ud, "union_walk_prefill", spy)
    for k, v in {
        "VLLM_TPU_QSA_PREFILL_UNION_WALK": "64",
        "VLLM_TPU_QSA_PREFILL_UNION_MIN_CONTEXT": "0",
        "VLLM_TPU_QSA_PREFILL_UNION_CAP": str(CAP),
        "VLLM_TPU_QSA_PREFILL_UNION_KV_TILE": str(KV_TILE),
        "VLLM_TPU_QSA_PREFILL_LEAN": "1",
        "VLLM_TPU_QSA_PREFILL_UNION_LISTED": "reference",
        "VLLM_TPU_QSA_PREFILL_UNION_GATHERED": "reference",
        "VLLM_TPU_QSA_PREFILL_UNION_IN_PLACE": "1",
        "VLLM_TPU_QSA_PREFILL_UNION_GATHERED_LEAN": "1",
        "VLLM_TPU_QSA_PREFILL_UNION_BF16_SOFTMAX": "1",
        "VLLM_TPU_QSA_PREFILL_UNION_FOS": "2",
        "VLLM_TPU_QSA_PREFILL_UNION_LEAN_TILE": "1",
        "VLLM_TPU_QSA_PREFILL_UNION_COMPACT_REQS": "4",
        "VLLM_TPU_QSA_PREFILL_UNION_TOKEN_PACKED": "1",
    }.items():
        monkeypatch.setenv(k, v)
    q, gate, blocks, lengths, table, pool, starts = _step(6, (1024,), (3000,))
    qsa_rpa._prefill_attention(
        q, gate, blocks, lengths, table, pool, starts, kv_heads=2, ratio=RATIO
    )
    assert seen.get("token_packed") is True
