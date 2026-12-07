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
"""Qwen3.8 segment kernel reading GDN states from a unified-pool byte layout (CPU)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.core import kernel
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.megakernel.core.modules.hc import RESIDUAL_OUT
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import qwen38
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38_inputs import (  # noqa: E501
    pack_segment,
    random_segment_inputs,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38_pack import (
    shard_step_inputs,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38_reference import (  # noqa: E501
    segment_reference,
)

G = qwen38.TINY
TILES = Tiles(bank=1 << 20, nbd=10, nbe=8, ebank=512 << 10, vmem_mib=64)
LANES = 256


def _write_f32_rows(block: np.ndarray, rows: np.ndarray) -> None:
    """f32 typed rows -> one kernel block's bytes `[128, 1, 4, 256]` (4 pack rows per
    word,
    little-endian, row 0 in the low byte), starting at typed row 0."""
    kb, h2p, pack, lanes = block.shape
    words = np.zeros((kb * h2p * pack // 4, lanes), np.uint32)
    old = (
        np.moveaxis(block.reshape(kb, h2p, pack // 4, 4, lanes), 3, -1)
        .copy()
        .view(np.uint32)
    )
    words[...] = old.reshape(-1, lanes)
    words[: rows.shape[0]] = rows.view(np.uint32)
    b = words.reshape(kb, h2p, pack // 4, lanes, 1).view(np.uint8)
    block[...] = np.moveaxis(b, -1, 3).reshape(kb, h2p, pack, lanes)


def _encode(raw: np.ndarray, m: int, ssm: np.ndarray, conv: np.ndarray) -> None:
    flat = ssm.astype(np.float32).reshape(3, -1, LANES)
    for j in range(3):
        _write_f32_rows(raw[4 * m + j], flat[j])
    _write_f32_rows(raw[4 * m + 3], conv.astype(np.float32).reshape(-1, LANES))


@pytest.mark.parametrize("fresh", [False, True])
def test_pool_gdn_segment_matches_reference(fresh: bool):
    R, L, T, NS = 2, qwen38.SEGMENT_LAYERS - 1, 4, 2
    B, NL = NS * T, L
    ex = ExecSpec(R=R, B=B, T=T, ctx=128, interpret=True, tiles=TILES)
    spec = qwen38.segment_spec(G, R, L=L, head=True, pool_gdn=True)
    inp = random_segment_inputs(jax.random.PRNGKey(9), G, ex, L, gain=0.25, head=True)
    rng = np.random.default_rng(1)
    nmb = 1 + NL * NS
    rb = 1 + np.arange(NL * NS, dtype=np.int32).reshape(NL, NS)
    raws, conv0, rec0 = (
        [],
        np.zeros((R, NL, NS, 3, 1280), np.float32),
        np.zeros((R, NL, NS, 6, 128, 128), np.float32),
    )
    for r in range(R):
        raw = np.zeros((nmb * 4, 128, 1, 4, LANES), np.uint8)
        for ln in range(NL):
            for s in range(NS):
                ssm = rng.standard_normal((6, 128, 128)).astype(np.float32) * 0.05
                conv = rng.standard_normal((3, 1280)).astype(np.float32) * 0.05
                _encode(raw, rb[ln, s], ssm, conv)
                if not fresh:
                    rec0[r, ln, s], conv0[r, ln, s] = ssm, conv
        raws.append(raw)
    inp.st_l = {
        "conv": jnp.asarray(conv0),
        "rec": jnp.asarray(rec0).astype(jnp.bfloat16),
    }
    ref, ref_states = segment_reference(
        G, ex, inp.x, inp.hc, inp.w_l, inp.st_l, L=L, head=True
    )

    w_mk, _, _ = pack_segment(spec, G, ex, inp, head=True)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos, hid, w_mk, st = shard_step_inputs(mesh, ex, inp.pos, inp.x, w_mk, {})
    tp, rep = NamedSharding(mesh, P("tp")), NamedSharding(mesh, P())
    pool = jnp.concatenate(
        [jax.lax.bitcast_convert_type(jnp.asarray(r), jnp.float8_e4m3fn) for r in raws]
    )
    extras = (
        jax.device_put(pool, tp),
        jax.device_put(jnp.asarray(rb), rep),
        jax.device_put(jnp.full((NL, NS), 0 if fresh else 1, jnp.int32), rep),
    )
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos, hid, w_mk, st, *extras)
    res = np.asarray(outs[RESIDUAL_OUT].reshape(R, ex.M, -1)[:, :B], np.float32)
    refn = np.asarray(ref, np.float32)
    scale = float(np.abs(refn).mean())
    for r in range(R):
        assert float(np.abs(res[r] - refn).mean()) < 1e-2 * scale
    rec_mk = np.asarray(outs["rec_ckpt"], np.float32).reshape(R, NL, NS, T, 6, 128, 128)
    for li in range(NL):
        rec_ref = np.asarray(ref_states[li]["rec_ckpt"], np.float32).reshape(
            R, NS, T, 6, 128, 128
        )
        np.testing.assert_allclose(rec_mk[:, li], rec_ref, atol=2e-2, rtol=2e-2)


def _wide_pool_step(
    monkeypatch, chunk_gather: str, has_state: np.ndarray, state_prefetch: bool = True
):
    """Residual and checkpoints of a WIDE (chunked-state) pool segment step."""
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import (
        qwen38_gdn_pool,
    )

    monkeypatch.setattr(qwen38_gdn_pool, "CHUNK_GATHER", chunk_gather)
    R, L, T, NS = 2, qwen38.SEGMENT_LAYERS - 1, 4, 6
    B, NL = NS * T, L
    ex = ExecSpec(R=R, B=B, T=T, ctx=128, interpret=True, tiles=TILES)
    assert ex.WIDE
    spec = qwen38.segment_spec(
        G, R, L=L, head=True, pool_gdn=True, gdn_prefetch=state_prefetch
    )
    inp = random_segment_inputs(jax.random.PRNGKey(5), G, ex, L, gain=0.25, head=True)
    rng = np.random.default_rng(3)
    nmb = 1 + NL * NS
    rb = 1 + rng.permutation(NL * NS).astype(np.int32).reshape(NL, NS)
    raws = []
    for _ in range(R):
        raw = np.zeros((nmb * 4, 128, 1, 4, LANES), np.uint8)
        for li in range(NL):
            for s in range(NS):
                ssm = rng.standard_normal((6, 128, 128)).astype(np.float32) * 0.05
                conv = rng.standard_normal((3, 1280)).astype(np.float32) * 0.05
                _encode(raw, rb[li, s], ssm, conv)
        raws.append(raw)
    w_mk, _, _ = pack_segment(spec, G, ex, inp, head=True)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos, hid, w_mk, st = shard_step_inputs(mesh, ex, inp.pos, inp.x, w_mk, {})
    tp, rep = NamedSharding(mesh, P("tp")), NamedSharding(mesh, P())
    pool = jnp.concatenate(
        [jax.lax.bitcast_convert_type(jnp.asarray(r), jnp.float8_e4m3fn) for r in raws]
    )
    extras = (
        jax.device_put(pool, tp),
        jax.device_put(jnp.asarray(rb), rep),
        jax.device_put(jnp.asarray(has_state, jnp.int32), rep),
    )
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos, hid, w_mk, st, *extras)
    return {k: np.asarray(outs[k]) for k in (RESIDUAL_OUT, "rec_ckpt", "conv_ckpt")}


def test_pool_gdn_chunk_gather_is_exact(monkeypatch):
    """Chunk gather (states read per `recb` slot) == states staged in `pg_rec`, bitwise,
    with a mix of requests with and without a prior state."""
    NL, NS = qwen38.SEGMENT_LAYERS - 1, 6
    has_state = (np.arange(NL * NS).reshape(NL, NS) % 3 != 1).astype(np.int32)
    staged = _wide_pool_step(monkeypatch, "0", has_state)
    chunked = _wide_pool_step(monkeypatch, "1", has_state)
    for k in staged:
        np.testing.assert_array_equal(chunked[k], staged[k], err_msg=k)


def test_pool_gdn_state_prefetch_is_exact(monkeypatch):
    """The whole-state gather's requests' copies started before the HC mix (one per
    staging
    buffer, `Qwen38PoolGDN.prefetch`) == started in the gather, bitwise, over 6
    requests."""
    NL, NS = qwen38.SEGMENT_LAYERS - 1, 6
    has_state = (np.arange(NL * NS).reshape(NL, NS) % 3 != 1).astype(np.int32)
    late = _wide_pool_step(monkeypatch, "0", has_state, state_prefetch=False)
    early = _wide_pool_step(monkeypatch, "0", has_state, state_prefetch=True)
    for k in late:
        np.testing.assert_array_equal(early[k], late[k], err_msg=k)


@pytest.mark.parametrize("chunk_gather", ["0", "1"])
def test_pool_gdn_staging_refill_is_exact(monkeypatch, chunk_gather):
    """Fewer staging buffers than requests (each refilled once its request is read out),
    with
    the copies started before the HC mix == no prefetch, bitwise, over 6 requests, for
    the
    whole-state and the chunk gather."""
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import (
        qwen38_gdn_pool,
    )

    NL, NS = qwen38.SEGMENT_LAYERS - 1, 6
    has_state = (np.arange(NL * NS).reshape(NL, NS) % 3 != 1).astype(np.int32)
    late = _wide_pool_step(monkeypatch, chunk_gather, has_state, state_prefetch=False)
    monkeypatch.setattr(qwen38_gdn_pool, "PREFETCH_BUFS", 4)
    monkeypatch.setattr(qwen38_gdn_pool, "CONV_PREFETCH_BUFS", 4)
    early = _wide_pool_step(monkeypatch, chunk_gather, has_state, state_prefetch=True)
    for k in late:
        np.testing.assert_array_equal(early[k], late[k], err_msg=k)


def _live_pool_step(monkeypatch, NS: int, n_live: int, live_rows: int, chunk="0"):
    """(live rows' residual and checkpoints, pad rows' residual) of a pool segment
    verify step whose last `NS - n_live` requests are pads (null read block, no
    prior state), with or without the live-row mask (`ExecSpec.live_rows`)."""
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import (
        qwen38_gdn_pool,
    )

    monkeypatch.setattr(qwen38_gdn_pool, "CHUNK_GATHER", chunk)
    R, L, T = 2, qwen38.SEGMENT_LAYERS - 1, 4
    B, NL = NS * T, L
    ex = ExecSpec(
        R=R, B=B, T=T, ctx=128, interpret=True, tiles=TILES, live_rows=live_rows
    )
    spec = qwen38.segment_spec(G, R, L=L, head=True, pool_gdn=True, gdn_prefetch=True)
    inp = random_segment_inputs(jax.random.PRNGKey(13), G, ex, L, gain=0.25, head=True)
    rng = np.random.default_rng(6)
    rb = np.zeros((NL, NS), np.int32)
    rb[:, :n_live] = 1 + np.arange(NL * n_live, dtype=np.int32).reshape(NL, n_live)
    has_state = (rb > 0).astype(np.int32)
    raws = []
    for _ in range(R):
        raw = np.zeros(((1 + NL * n_live) * 4, 128, 1, 4, LANES), np.uint8)
        for li in range(NL):
            for s in range(n_live):
                ssm = rng.standard_normal((6, 128, 128)).astype(np.float32) * 0.05
                conv = rng.standard_normal((3, 1280)).astype(np.float32) * 0.05
                _encode(raw, rb[li, s], ssm, conv)
        raws.append(raw)
    w_mk, _, _ = pack_segment(spec, G, ex, inp, head=True)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos, hid, w_mk, st = shard_step_inputs(mesh, ex, inp.pos, inp.x, w_mk, {})
    tp, rep = NamedSharding(mesh, P("tp")), NamedSharding(mesh, P())
    pool = jnp.concatenate(
        [jax.lax.bitcast_convert_type(jnp.asarray(r), jnp.float8_e4m3fn) for r in raws]
    )
    extras = [
        jax.device_put(pool, tp),
        jax.device_put(jnp.asarray(rb), rep),
        jax.device_put(jnp.asarray(has_state), rep),
    ]
    if live_rows:
        live = np.repeat((np.arange(NS) < n_live).astype(np.int32), T)
        extras.append(jax.device_put(jnp.asarray(live), rep))
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos, hid, w_mk, st, *extras)
    rows = n_live * T
    res = np.asarray(outs[RESIDUAL_OUT]).reshape(R, ex.M, -1)
    rec = np.asarray(outs["rec_ckpt"]).reshape(R, NL, NS, -1)[:, :, :n_live]
    conv = np.asarray(outs["conv_ckpt"]).reshape(R, NL, NS, -1)[:, :, :n_live]
    live = {"res": res[:, :rows], "rec_ckpt": rec, "conv_ckpt": conv}
    return live, res[:, rows:B]


@pytest.mark.parametrize(
    ("NS", "n_live", "chunk"),
    [(2, 1, "0"), (6, 4, "1")],
    ids=["whole_state_b8", "chunk_gather_b24"],
)
def test_pool_gdn_live_rows_keep_live_rows_bitwise(monkeypatch, NS, n_live, chunk):
    """X-K-LIVE: pad requests skip their pool copies and pad rows add no routed
    experts; the live rows' residual and checkpoints are bitwise unchanged."""
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel._core_compat import (
        EXEC_SPEC_HAS_LIVE_ROWS,
    )

    if not EXEC_SPEC_HAS_LIVE_ROWS:
        pytest.skip("requires #4030 megakernel core ExecSpec.live_rows")
    off, off_pad = _live_pool_step(monkeypatch, NS, n_live, 0, chunk)
    on, on_pad = _live_pool_step(monkeypatch, NS, n_live, 1, chunk)
    for k in off:
        np.testing.assert_array_equal(on[k], off[k], err_msg=k)
    # The mask engaged: experts only pad rows picked are no longer computed.
    assert not np.array_equal(on_pad, off_pad)
