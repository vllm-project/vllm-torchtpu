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
"""TPU_DCP_MLA_UNCAPPED_BODY: the uncapped DCP body's levers attend exactly
like the plain body on every kv rung.

One chunk of pre-gathered top-k tiles (SparseCore layout, padded rope rows)
is attended with and without the levers and must give the same output and
lse bit for bit. Its grid steps cover every kv rung, an all-empty step and
empty tokens; keys past each token's kv_len hold fp8 NaN bytes, so a lever
that let one reach a live score or the PV would turn the output NaN. The
kernel runs on TPU, or on CPU in the Pallas TPU interpreter.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla
from vllm_torchtpu.kernels.mla.sparse import native_sc_cache_layout

pytestmark = pytest.mark.tpu_test

HEADS, NOPE, TOPK, BZ = 64, 512, 2048, 16
NAN_BYTE = 0x7F

# kv_len per token, one 16-token grid step per row: rungs 256, 512, 1024 and
# 2048 (the step's longest row picks it), an all-empty step, and a step with
# empty tokens beside a full one.
KV_LENS = np.concatenate(
    [
        np.r_[1, 255, 256, 7, 0, 100, np.arange(10) * 23 + 3],
        np.r_[257, 512, 300, 1, np.arange(12) * 37 + 5],
        np.r_[1023, 1024, 513, 999, np.arange(12) * 71 + 11],
        np.r_[2048, 1025, 1500, 0, 2047, np.arange(11) * 151 + 9],
        np.zeros(16, np.int64),
        np.r_[0, 0, 2048, np.zeros(13, np.int64)],
    ]
).astype(np.int32)


def _finite_bytes(rng, shape):
    """Random fp8 e4m3fn bytes without the two NaN codes."""
    b = rng.integers(0, 0x7F, shape, dtype=np.uint8)
    return b | (rng.integers(0, 2, shape, dtype=np.uint8) << 7)


def gathered_chunk(seed, kv_lens=KV_LENS):
    """Per-token gathered tiles: live keys finite, every key past kv_len NaN."""
    rng = np.random.default_rng(seed)
    tokens = kv_lens.shape[0]
    nope = np.full((tokens, TOPK, 4 * 128), NAN_BYTE, np.uint8)
    rope = np.full((tokens, TOPK, 128), NAN_BYTE, np.uint8)
    for t, kv in enumerate(kv_lens):
        nope[t, :kv] = _finite_bytes(rng, (kv, 512))
        rope[t, :kv, :64] = _finite_bytes(rng, (kv, 64))
        rope[t, :kv, 64:] = 0
    nope_words = native_sc_cache_layout.pack_nope(nope.reshape(tokens, TOPK, 4, 128))
    rope_words = native_sc_cache_layout.pack_selected_rope_for_tc(rope.reshape(-1, 128))
    return (
        nope_words.reshape(tokens, TOPK, 128),
        rope_words.reshape(tokens, TOPK // 4, 128),
    )


def pack_gathered_rope(rope_words):
    """Padded gathered rope rows -> the packed gather's (`packed_out`): row p
    of each 16-row atom holds quad p in words [0, 64) and quad p + 8 in
    words [64, 128)."""
    tokens = rope_words.shape[0]
    atoms = rope_words.reshape(-1, 16, 128)
    packed = np.concatenate([atoms[:, :8, :64], atoms[:, 8:, :64]], axis=-1)
    return packed.reshape(tokens, TOPK // 8, 128)


def attend(
    chunk,
    levers,
    kv_lens=KV_LENS,
    seed=0,
    packed_gather=False,
    kv_rungs=(),
    loop_rows=0,
):
    tokens = kv_lens.shape[0]
    rng = np.random.default_rng(seed + 1)
    q = jnp.asarray(rng.standard_normal((tokens, HEADS, NOPE)) * 0.5, jnp.bfloat16)
    q_pe = jnp.asarray(
        rng.standard_normal((tokens, HEADS, sparse_mla.Q_ROPE_DIM)) * 0.5,
        jnp.bfloat16,
    )
    pages = jnp.zeros((1, 8, 128), jnp.uint32)

    @jax.jit
    def run(q, q_pe, nope, rope, kv_lens):
        return sparse_mla.sparse_attention_chunk(
            q,
            pages,
            pages,
            kv_lens,
            None,
            jnp.full((tokens, HEADS), -jnp.inf, jnp.float32),
            start_pos=0,
            end_pos=tokens,
            token_end=jnp.int32(tokens),
            sm_scale=0.0625,
            k_scale=0.75,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            topk_override=TOPK,
            is_dcp_mode=True,
            q_pe=q_pe,
            lse_lane_dense=True,
            lse_mask_empty=True,
            row_levers=levers,
            packed_gather=packed_gather,
            dcp_kv_rungs=kv_rungs,
            dcp_loop_rows=loop_rows,
            pre_gathered=(nope, rope, None),
        )

    out, lse = run(q, q_pe, jnp.asarray(chunk[0]), jnp.asarray(chunk[1]), kv_lens)
    return np.asarray(out.astype(jnp.float32)), np.asarray(lse)


@pytest.fixture
def interpret_on_cpu(monkeypatch):
    if jax.devices()[0].platform == "tpu":
        return
    pallas_call = pl.pallas_call

    def interpreted(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams()
        return pallas_call(*args, **kwargs)

    monkeypatch.setattr(sparse_mla.pl, "pallas_call", interpreted)


LEVER_SETS = {
    "default": sparse_mla.DCP_UNCAPPED_BODY_DEFAULT,
    "default_pair": tuple(
        v for v in sparse_mla.DCP_UNCAPPED_BODY_DEFAULT if v != "tok4"
    )
    + ("pair",),
    # The rung-wide fetch: rows past kv_len reach VMEM as gathered (NaN here).
    "no_lrows": tuple(v for v in sparse_mla.DCP_UNCAPPED_BODY_DEFAULT if v != "lrows"),
}


@pytest.mark.parametrize("name", sorted(LEVER_SETS))
def test_uncapped_dcp_levers_attend_bit_identically(interpret_on_cpu, name):
    chunk = gathered_chunk(seed=20261212)
    out0, lse0 = attend(chunk, ())
    out1, lse1 = attend(chunk, LEVER_SETS[name])
    live = KV_LENS > 0
    assert np.isfinite(out0[live]).all() and np.isfinite(lse0[live]).all()
    np.testing.assert_array_equal(out0[~live], 0)
    assert np.all(lse0[~live] == -np.inf)
    np.testing.assert_array_equal(out1, out0)
    np.testing.assert_array_equal(lse1, lse0)


@pytest.mark.parametrize("name", ["default", "no_lrows"])
def test_uncapped_dcp_levers_packed_rope_rows(interpret_on_cpu, name):
    """The packed rope gather (eight keys per row): "lrows" rounds each fetch
    to 64 rows, so kv_lens off that grain (KV_LENS) keep live keys at the
    edge of a fetch."""
    nope, rope = gathered_chunk(seed=20261225)
    out0, lse0 = attend((nope, rope), ())
    out1, lse1 = attend(
        (nope, pack_gathered_rope(rope)), LEVER_SETS[name], packed_gather=True
    )
    np.testing.assert_array_equal(out1, out0)
    np.testing.assert_array_equal(lse1, lse0)


def test_a_live_nan_key_changes_the_output(interpret_on_cpu):
    """Positive control: the comparison sees one poisoned live key."""
    chunk = gathered_chunk(seed=11)
    out0, _ = attend(chunk, LEVER_SETS["default"])
    nope = chunk[0].copy()
    nope[48, 0] = np.uint32(0x7F7F7F7F)  # token 48 (kv_len 2048), key 0
    out1, _ = attend((nope, chunk[1]), LEVER_SETS["default"])
    assert np.isnan(out1[48]).any() and not np.isnan(out0[48]).any()


@pytest.mark.parametrize(
    "kv_rungs", [(1024, 1280, 1536), (512, 1024, 1536), (256, 640, 1024, 1152, 1536)]
)
def test_dcp_kv_rungs_attend_bit_identically(interpret_on_cpu, kv_rungs):
    """`dcp_kv_rungs`: another kv ladder (steps landing between, on and past
    its rungs; keys past kv_len NaN) gives the default ladder's output and lse
    bit for bit, with and without "lrows"."""
    chunk = gathered_chunk(seed=20261224)
    for levers in (LEVER_SETS["default"], LEVER_SETS["no_lrows"]):
        out0, lse0 = attend(chunk, levers)
        out1, lse1 = attend(chunk, levers, kv_rungs=kv_rungs)
        live = KV_LENS > 0
        assert np.isfinite(out1[live]).all()
        np.testing.assert_array_equal(out1, out0)
        np.testing.assert_array_equal(lse1, lse0)


@pytest.mark.parametrize(
    "kv_rungs, loop_rows",
    [((1152, 1280, 1536), 1280), ((512, 1024, 1536), 512), ((), 128)],
)
def test_dcp_token_loop_rungs_attend_bit_identically(
    interpret_on_cpu, kv_rungs, loop_rows
):
    """The token loop ("tok4") on the rungs wider than `dcp_loop_rows` (every
    rung the steps reach, all-empty and partly empty steps included) gives
    the unrolled body's output and lse bit for bit."""
    chunk = gathered_chunk(seed=20261230)
    out0, lse0 = attend(chunk, ())
    out1, lse1 = attend(
        chunk, LEVER_SETS["default"], kv_rungs=kv_rungs, loop_rows=loop_rows
    )
    np.testing.assert_array_equal(out1, out0)
    np.testing.assert_array_equal(lse1, lse0)


def test_dcp_token_loop_rungs_packed_rope_rows(interpret_on_cpu):
    """The token loop on the packed rope gather (eight keys per row, 64-row
    lrows fetches, `expand_packed_rope`), as served: the auto ladder's loop
    rungs give the plain body's output and lse bit for bit."""
    nope, rope = gathered_chunk(seed=20261231)
    out0, lse0 = attend((nope, rope), ())
    out1, lse1 = attend(
        (nope, pack_gathered_rope(rope)),
        LEVER_SETS["default"],
        packed_gather=True,
        kv_rungs=sparse_mla.dcp_share_kv_rungs(TOPK, 2),
        loop_rows=sparse_mla.dcp_share_loop_rows(TOPK, 2),
    )
    np.testing.assert_array_equal(out1, out0)
    np.testing.assert_array_equal(lse1, lse0)


def test_dcp_share_kv_rungs():
    """TPU_DCP_MLA_KV_RUNGS=auto: the rank-share ladder at DCP 2 only."""
    assert sparse_mla.dcp_share_kv_rungs(2048, 2) == (1152, 1280, 1536)
    assert sparse_mla.dcp_share_kv_rungs(1024, 2) == (512, 640, 768)
    assert sparse_mla.dcp_share_kv_rungs(512, 2) == (256, 384)
    assert sparse_mla.dcp_share_kv_rungs(4096, 2) == (2048, 2560, 3072)
    assert sparse_mla.dcp_share_kv_rungs(2048, 4) == ()
    assert sparse_mla.dcp_share_kv_rungs(2048, 8) == ()


def test_dcp_share_loop_rows():
    """TPU_DCP_MLA_LOOP_ROWS=auto: the rungs past 5s/4 loop at DCP 2, topk 2048."""
    assert sparse_mla.dcp_share_loop_rows(2048, 2) == 1280
    assert sparse_mla.dcp_share_loop_rows(1024, 2) == 0
    assert sparse_mla.dcp_share_loop_rows(4096, 2) == 0
    assert sparse_mla.dcp_share_loop_rows(2048, 4) == 0
