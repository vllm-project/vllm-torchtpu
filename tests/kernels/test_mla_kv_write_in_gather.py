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
"""TPU_MLA_KV_WRITE_IN_GATHER: the SparseCore gather writes the KV rows.

The claim is bit-identity with the incumbent: the step's rows written by the
cache writer (golden `update_sparse_mla_kv_cache_dcp_jax`, which
`tc_scatter` matches), then the plain native-SC gather. Checked

* per gather call, every rank of a DCP16/il4 group, the `test_mla_tc_kv_writer`
  cells (decode, padded bucket, straddling MTP steps, page boundaries, all
  rows on one rank, all padding): both whole caches and every gathered row,
  with the step's own rows placed in the gather (first row of every owner's
  first batch, so a missing write or fence reads stale bytes), on the live
  gather and on an idle rank's zero-trip gather;
* through `sparse_mla_attention_dcp` on DCP ranks (test_mla_decode_prologue's
  prefill + decode steps, production env incl. TPU_MLA_DECODE_PROLOGUE):
  each rank's caches, partial outputs and lse;

with positive controls the comparison must catch: wrong row, write ignoring
the owner mask, wrong owner, skipped write, no fence.
"""

import os
import sys
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import test_mla_decode_prologue as prologue  # noqa: E402
import test_mla_tc_kv_writer as tcw  # noqa: E402

from vllm_torchtpu.kernels.mla import kv_cache_utils  # noqa: E402
from vllm_torchtpu.kernels.mla.sparse import native_sc_gather  # noqa: E402

pytestmark = pytest.mark.tpu_test

FLAG = "TPU_MLA_KV_WRITE_IN_GATHER"
MAX_TOKENS_FLAG = "TPU_MLA_KV_WRITE_IN_GATHER_MAX_TOKENS"
OUT_SIZE = 4 * 2048  # 4 query tokens x topk 2048 (decode-sized gather)
NUM_OWNERS = 32
# The writer cells, and MTP steps of 16 sequences that start mid-chunk: the
# 64-token bucket, four write rounds sharing one semaphore set.
_CELLS = {
    **tcw._CELLS,
    "straddle_chunk_t64": (
        [
            (tcw._rank_chunk(r, c) + off, 4)
            for r, c, off in zip(
                (0, 3, 7, 15, 9, 11, 2, 14, 1, 4, 5, 6, 8, 10, 12, 13),
                (0, 5, 17, 63, 70, 100, 129, 150, 33, 41, 88, 120, 160, 175, 12, 190),
                (1, 2, 3, 1, 2, 3, 2, 1, 3, 1, 2, 3, 1, 2, 3, 1),
            )
        ],
        64,
    ),
}
_WRITE_CELLS = tuple(
    n for n, (_, t) in _CELLS.items() if t <= native_sc_gather.MAX_WRITE_TOKENS
)
_CONTROL_CELLS = (*tcw._CONTROL_CELLS, "straddle_chunk_t64")


def _require_tpu():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("the native SparseCore gather needs a TPU")


def _indices(dst_rows, num_rows, seed):
    """Random cache rows with every owned step row planted where each
    owner's first batch starts (gathered first) and again at random spots."""
    rng = np.random.default_rng(seed)
    flat = rng.integers(0, num_rows, OUT_SIZE, dtype=np.int32)
    owned = np.asarray(dst_rows)[np.asarray(dst_rows) >= 0]
    if owned.size:
        per_owner = OUT_SIZE // NUM_OWNERS
        flat[::per_owner] = np.resize(owned, NUM_OWNERS)
        spots = rng.choice(OUT_SIZE, size=4 * owned.size, replace=False)
        flat[spots] = np.resize(owned, spots.size)
    return jnp.asarray(flat.reshape(4, 2048))


def _packed(inp):
    """As the wiring hands them over: 128-lane rows (rope zero-padded)."""
    from vllm_torchtpu.layers.core import attention_interface

    nope_spec, rope_spec = tcw._specs(packed_rope=inp["packed_rope"])
    return (
        attention_interface._pack_lane_dense(inp["kv_c_normed"], nope_spec.token_bytes),
        attention_interface._pack_lane_dense(inp["k_pe"], rope_spec.token_bytes),
    )


def _gather(caches, indices, num_live, kv_write=None, fault=None, packed_rope=False):
    return jax.block_until_ready(
        native_sc_gather.dsa_gather_native_sc(
            caches[0],
            caches[1],
            indices,
            out_size=OUT_SIZE,
            atoms_per_batch=1,
            num_live_indices=jnp.int32(num_live),
            live_multiple=2048,
            kv_write=kv_write,
            write_fault=fault,
            packed_rope=packed_rope,
        )
    )


def _run_rank(inp, rank, num_live, fault=None):
    """(candidate outputs, oracle outputs): 2 gathered + 2 caches each."""
    dst = tcw._dst_rows(inp, rank)
    want_caches = tcw._golden(inp, rank)
    num_rows = want_caches[0].shape[0] * want_caches[0].shape[1]
    idx = _indices(dst, num_rows, seed=rank)
    packed_rope = inp["packed_rope"]
    want = (
        *_gather(want_caches, idx, num_live, packed_rope=packed_rope),
        *want_caches,
    )
    got = _gather(
        inp["caches"], idx, num_live, (dst, *_packed(inp)), fault, packed_rope
    )
    return got, want, dst


def _compare(got, want, num_live):
    """Caches whole; gathered rows only below the live bound."""
    groups = num_live // native_sc_gather.ROPE_PACKING
    pairs = (
        (np.asarray(got[0])[:num_live], np.asarray(want[0])[:num_live]),
        (np.asarray(got[1])[:groups], np.asarray(want[1])[:groups]),
        (np.asarray(got[2]), np.asarray(want[2])),
        (np.asarray(got[3]), np.asarray(want[3])),
    )
    return [np.array_equal(g, w) for g, w in pairs]


@pytest.mark.parametrize("num_live", [OUT_SIZE, 0])
@pytest.mark.parametrize("cell", _WRITE_CELLS)
def test_gather_write_matches_writer_then_gather(cell, num_live):
    _require_tpu()
    seqs, num_tokens = _CELLS[cell]
    inp = tcw._inputs(seqs, num_tokens)
    owned = 0
    for rank in range(tcw.DCP_SIZE):
        got, want, dst = _run_rank(inp, rank, num_live)
        owned += int(jnp.sum(dst >= 0))
        ok = _compare(got, want, num_live)
        assert all(ok), f"{cell} rank {rank} live {num_live}: nope/rope/caches {ok}"
    assert owned == inp["num_valid"]


@pytest.mark.parametrize("num_live", [OUT_SIZE, 0])
@pytest.mark.parametrize("cell", _WRITE_CELLS)
def test_packed_rope_gather_write_matches_writer_then_gather(cell, num_live):
    """TPU_SPARSE_MLA_PACKED_ROPE: the write phase DMAs 16-word rope tokens
    (eight to a cache row) and the gather reads them back padded."""
    _require_tpu()
    seqs, num_tokens = _CELLS[cell]
    inp = tcw._inputs(seqs, num_tokens, packed_rope=True)
    for rank in range(tcw.DCP_SIZE):
        got, want, _ = _run_rank(inp, rank, num_live)
        ok = _compare(got, want, num_live)
        assert all(ok), f"{cell} rank {rank} live {num_live}: nope/rope/caches {ok}"


@pytest.mark.parametrize("fault", ["wrong_row", "skip_write"])
def test_packed_rope_gather_write_positive_control_fails(fault):
    _require_tpu()
    seqs, num_tokens = tcw._CELLS["straddle_chunk_t32"]
    inp = tcw._inputs(seqs, num_tokens, packed_rope=True)
    owning = caught = 0
    for rank in range(tcw.DCP_SIZE):
        got, want, dst = _run_rank(inp, rank, OUT_SIZE, fault)
        if bool(jnp.any(dst >= 0)):
            owning += 1
            caught += not all(_compare(got, want, OUT_SIZE))
    assert owning > 1
    assert caught == owning, f"{fault} missed on {owning - caught} ranks"


@pytest.mark.parametrize(
    "fault", ["wrong_row", "skip_write", "ignore_owner", "no_fence", "late_write"]
)
@pytest.mark.parametrize("cell", _CONTROL_CELLS)
def test_gather_write_positive_control_fails(cell, fault):
    """Every rank that owns a row must go red (ignore_owner: every rank
    that does not own all of them); no_fence must at least change a gathered
    row somewhere, or the fence is not shown to matter."""
    _require_tpu()
    seqs, num_tokens = _CELLS[cell]
    inp = tcw._inputs(seqs, num_tokens)
    owning = caught = gathered_caught = 0
    # no_fence is a race (hit on 0-2 of ~10 owning ranks per pass, j-a5040f59
    # / j-04b743b8): repeat it so a pass that never reads stale is unlikely.
    reps = 8 if fault == "no_fence" else 1
    for rank in [r for r in range(tcw.DCP_SIZE) for _ in range(reps)]:
        got, want, dst = _run_rank(inp, rank, OUT_SIZE, fault)
        ok = _compare(got, want, OUT_SIZE)
        owns = bool(jnp.any(dst >= 0))
        if fault == "ignore_owner":
            owns = not bool(jnp.all(dst >= 0))
        if owns:
            owning += 1
            caught += not all(ok)
            gathered_caught += not (ok[0] and ok[1])
    assert owning > reps
    if fault in ("no_fence", "late_write"):
        # Caches end right; only the gathered rows can show the ordering.
        print(f"{fault}: gathered rows differ on {gathered_caught}/{owning} ranks")
        if fault == "no_fence" and cell == "decode_t16" and not gathered_caught:
            # One owned row per owning rank: the race is hit on 0-12 % of
            # passes (0/9, 1/9, 9/72, 3/72, 0/72 over five jobs);
            # straddle_chunk_t32 (2-4 rows per owner) hits it every job.
            pytest.xfail("no_fence race not hit with one row per owner")
        assert gathered_caught > 0, f"{fault} never read a stale row"
    else:
        assert caught == owning, f"{fault} missed on {owning - caught} ranks"


# --- DCP: sparse_mla_attention_dcp, caches + partials on every rank --------


def _dcp(
    dcp, flag, kv_write_fault=None, packed_rope=False, bucket64=False, max_tokens=None
):
    env = dict(prologue.PROD_ENV, TPU_MLA_DECODE_PROLOGUE="1")
    if flag:
        env[FLAG] = "1"
    if max_tokens is not None:
        env[MAX_TOKENS_FLAG] = str(max_tokens)
    from vllm_torchtpu.kernels.mla import tc_scatter

    jax.clear_caches()  # the spies below count traces
    with (
        mock.patch.dict(os.environ, env),
        mock.patch.object(
            tc_scatter, "scatter_caches", wraps=tc_scatter.scatter_caches
        ) as tc_spy,
        mock.patch.object(
            native_sc_gather,
            "dsa_gather_native_sc",
            wraps=native_sc_gather.dsa_gather_native_sc,
        ) as gather_spy,
    ):
        if not flag:
            os.environ.pop(FLAG, None)
        if max_tokens is None:
            os.environ.pop(MAX_TOKENS_FLAG, None)
        extra = {} if kv_write_fault is None else {"kv_write_fault": kv_write_fault}
        res = prologue._dcp_run(
            dcp, candidate=True, packed_rope=packed_rope, bucket64=bucket64, **extra
        )
        writes_in_gather = sum(
            c.kwargs.get("kv_write") is not None for c in gather_spy.call_args_list
        )
    return res, tc_spy.call_count, writes_in_gather


def _dcp_size():
    return min(8, len(jax.devices()))


def test_dcp_caches_partials_and_lse_bit_identical():
    _require_tpu()
    dcp = _dcp_size()
    if dcp < 2:
        pytest.skip("DCP needs at least 2 devices")
    ref, ref_tc, ref_kvw = _dcp(dcp, flag=False)
    got, got_tc, got_kvw = _dcp(dcp, flag=True)
    # Wiring: the incumbent writes the 2 decode steps with tc_scatter; the
    # candidate writes them in the gather and never calls tc_scatter.
    assert (ref_tc, ref_kvw) == (2, 0), (ref_tc, ref_kvw)
    assert (got_tc, got_kvw) == (0, 2), (got_tc, got_kvw)
    for i, (a, b) in enumerate(zip(ref, got)):
        for k in ("nope", "rope", "out", "lse"):
            np.testing.assert_array_equal(b[k], a[k], err_msg=f"step {i} {k}")
        lse = a["lse"].view(np.float32).reshape(dcp, -1, prologue.HEADS)
        assert np.isfinite(lse).any(axis=0)[: a["real"]].all(), f"step {i}"


def test_dcp_bucket64_writes_in_the_live_group_gather():
    """TPU_MLA_KV_WRITE_IN_GATHER_MAX_TOKENS=64: the 64-token mixed bucket, a
    one-chunk live-group call, writes its rows in its gather (four rounds)
    instead of the SparseCore cache scatters; caches, partials and lse stay
    bit-identical, and the 256-token bucket keeps its writer."""
    _require_tpu()
    dcp = _dcp_size()
    if dcp < 2:
        pytest.skip("DCP needs at least 2 devices")
    ref, ref_tc, ref_kvw = _dcp(dcp, flag=False, bucket64=True)
    got, got_tc, got_kvw = _dcp(dcp, flag=True, bucket64=True, max_tokens=64)
    assert (ref_tc, ref_kvw) == (2, 0), (ref_tc, ref_kvw)
    assert (got_tc, got_kvw) == (0, 3), (got_tc, got_kvw)
    for i, (a, b) in enumerate(zip(ref, got)):
        for k in ("nope", "rope", "out", "lse"):
            np.testing.assert_array_equal(b[k], a[k], err_msg=f"step {i} {k}")


def test_dcp_bucket64_fused_live_prep_bit_identical():
    """TPU_DCP_MLA_MIXED_FUSED_PREP on the 64-token bucket, a one-chunk
    live-group call shorter than 128 tokens, with its rows written in the
    gather, under three configs: unfused (reference), fused with
    TPU_DCP_MLA_FUSED_PREP_SHORT_CHUNK off (the 64-token call keeps the
    unfused prep; the 256-token step takes the fused one), and fused with it
    on (the fused prep serves the 64-token call too). Caches, partials and lse
    are bit-identical to the reference's in both fused configs."""
    _require_tpu()
    dcp = _dcp_size()
    if dcp < 2:
        pytest.skip("DCP needs at least 2 devices")
    from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_kernel

    configs = {"ref": ("0", "0"), "short_off": ("1", "0"), "short_on": ("1", "1")}
    runs = {}
    for name, (fused, short) in configs.items():
        jax.clear_caches()  # retrace each config, so the spy sees every prep call
        with (
            mock.patch.dict(
                os.environ,
                {
                    "TPU_DCP_MLA_MIXED_FUSED_PREP": fused,
                    "TPU_DCP_MLA_FUSED_PREP_SHORT_CHUNK": short,
                },
            ),
            mock.patch.object(
                sparse_kernel,
                "prepare_capped_window_live_fused",
                wraps=sparse_kernel.prepare_capped_window_live_fused,
            ) as prep_spy,
        ):
            res, tc, kvw = _dcp(dcp, flag=True, bucket64=True, max_tokens=64)
            # Chunks the fused prep served (the 256-token step is eligible with
            # the fused prep alone; the 64-token one needs the short-chunk flag).
            calls = prep_spy.call_args_list
            chunks = sorted({c.kwargs["chunk_size"] for c in calls})
        runs[name] = (res, tc, kvw, chunks)
    ref, ref_tc, ref_kvw, ref_chunks = runs["ref"]
    off, off_tc, off_kvw, off_chunks = runs["short_off"]
    got, got_tc, got_kvw, got_chunks = runs["short_on"]
    # Wiring: all write in the gather; the fused configs take the fused prep,
    # and only the short-chunk flag sends the 64-token chunk to it.
    assert (ref_tc, ref_kvw, ref_chunks) == (0, 3, []), runs["ref"][1:]
    assert (off_tc, off_kvw) == (0, 3), runs["short_off"][1:]
    assert 64 not in off_chunks and 256 in off_chunks, runs["short_off"][1:]
    assert (got_tc, got_kvw) == (0, 3) and 64 in got_chunks, runs["short_on"][1:]
    for cand in (off, got):
        for i, (a, b) in enumerate(zip(ref, cand)):
            for k in ("nope", "rope", "out", "lse"):
                np.testing.assert_array_equal(b[k], a[k], err_msg=f"step {i} {k}")


def _rope_tokens(words, token_words):
    """A SparseCore rope cache -> u8[tokens, 64], each token's real bytes.

    Word `w` byte `b` of a token holds its byte `b * token_words + w`
    (`pack_tokens`); a padded token's bytes past 64 are dropped.
    """
    u8 = np.asarray(words).reshape(-1, token_words).view(np.uint8)
    tokens = (
        u8.reshape(-1, token_words, 4).transpose(0, 2, 1).reshape(-1, 4 * token_words)
    )
    return tokens[:, :64]


@pytest.mark.parametrize("flag", [False, True])
def test_dcp_packed_rope_matches_padded(flag):
    """TPU_SPARSE_MLA_PACKED_ROPE through `sparse_mla_attention_dcp` (the cache
    writer, or the write in the gather with the flag): same partials, lse and
    nope caches as the padded rope cache, the same rope bytes per token."""
    _require_tpu()
    dcp = _dcp_size()
    if dcp < 2:
        pytest.skip("DCP needs at least 2 devices")
    ref, _, ref_kvw = _dcp(dcp, flag=flag)
    got, _, got_kvw = _dcp(dcp, flag=flag, packed_rope=True)
    assert got_kvw == ref_kvw == (2 if flag else 0)
    for i, (a, b) in enumerate(zip(ref, got)):
        for k in ("nope", "out", "lse"):
            np.testing.assert_array_equal(b[k], a[k], err_msg=f"step {i} {k}")
        assert b["rope"].size * 2 == a["rope"].size
        np.testing.assert_array_equal(
            _rope_tokens(b["rope"], native_sc_gather.PACKED_ROPE_WORDS),
            _rope_tokens(a["rope"], native_sc_gather.ROPE_WORDS),
            err_msg=f"step {i} rope",
        )


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_owner",
        "wrong_row",
        "skip_write",
        "no_fence",
        "late_write",
        "ignore_owner",
    ],
)
def test_dcp_positive_control_fails(fault):
    _require_tpu()
    dcp = _dcp_size()
    if dcp < 2:
        pytest.skip("DCP needs at least 2 devices")
    ref, _, _ = _dcp(dcp, flag=False)
    got, _, kvw = _dcp(dcp, flag=True, kv_write_fault=fault)
    assert kvw == 2
    diff = {
        k: [not np.array_equal(a[k], b[k]) for a, b in zip(ref, got)]
        for k in ("nope", "rope", "out", "lse")
    }
    print(f"{fault}: differs per step {diff}")
    if fault == "no_fence" and not any(diff["out"] + diff["lse"]):
        # A race, not an order: through the full DCP call the single writer
        # has finished before any read here (measured j-a5040f59). The
        # kernel-level control above, which plants the step's rows first in
        # every owner's gather, is the one that catches it.
        pytest.xfail("no_fence race not hit at DCP timing")
    if fault in ("no_fence", "late_write"):
        # Caches end right either way; only the attention can see the order.
        assert any(diff["out"] + diff["lse"]), f"{fault} not caught"
    else:
        assert any(sum(diff.values(), [])), f"fault {fault} not caught"


def test_flag_defaults_off():
    from vllm_torchtpu import envs

    with mock.patch.dict(os.environ):
        os.environ.pop(FLAG, None)
        os.environ.pop(MAX_TOKENS_FLAG, None)
        assert not envs.TPU_MLA_KV_WRITE_IN_GATHER
        assert envs.TPU_MLA_KV_WRITE_IN_GATHER_MAX_TOKENS == 32


def test_write_semaphore_sets():
    """Up to two rounds each round keeps its own set (the 16- and 32-token
    kernels as before); three to six rounds and the single-writer control share
    one, the three semaphores of a one-round write."""
    sets = native_sc_gather.write_semaphore_sets
    assert [sets(t, None) for t in (16, 32, 48, 64, 80, 96)] == [1, 2, 1, 1, 1, 1]
    assert sets(32, "no_fence") == sets(64, "no_fence") == sets(80, "no_fence") == 1


def test_kv_write_in_gather_max_tokens():
    """The 64- to 128-token buckets take the write only under the knob, and no
    knob value takes a bucket past `native_sc_gather.MAX_WRITE_TOKENS`."""
    from vllm_torchtpu.kernels.mla.sparse import native_sc_gather
    from vllm_torchtpu.layers.core import attention_interface

    nope_spec, rope_spec = tcw._specs()
    supported = attention_interface.kv_write_in_gather_supported
    env = {"TPU_DCP_MLA_TOPK_CAP": "512"}
    with mock.patch.dict(os.environ, env):
        os.environ.pop(MAX_TOKENS_FLAG, None)
        assert supported(nope_spec, rope_spec, 32, 2048)
        assert not supported(nope_spec, rope_spec, 64, 2048)
    with mock.patch.dict(os.environ, {**env, MAX_TOKENS_FLAG: "64"}):
        assert supported(nope_spec, rope_spec, 64, 2048)
        assert not supported(nope_spec, rope_spec, 80, 2048)
    with mock.patch.dict(os.environ, {**env, MAX_TOKENS_FLAG: "96"}):
        assert supported(nope_spec, rope_spec, 80, 2048)
        assert supported(nope_spec, rope_spec, 96, 2048)
    with mock.patch.dict(os.environ, {**env, MAX_TOKENS_FLAG: "128"}):
        assert supported(nope_spec, rope_spec, 128, 2048)
        assert not supported(nope_spec, rope_spec, 144, 2048)
    cap = native_sc_gather.MAX_WRITE_TOKENS
    with mock.patch.dict(os.environ, {**env, MAX_TOKENS_FLAG: str(4 * cap)}):
        assert supported(nope_spec, rope_spec, cap, 2048)
        assert not supported(nope_spec, rope_spec, cap + 16, 2048)


def test_one_capped_gather_takes_the_one_chunk_live_group_bucket():
    """Under the production chunking the 64-, 80- and 96-token buckets are
    one live-group chunk (one gather); a bucket of two chunks is not."""
    from vllm_torchtpu.layers.core import attention_interface

    with mock.patch.dict(os.environ, prologue.PROD_ENV):
        assert attention_interface.one_capped_gather(32, 512)
        assert attention_interface.one_capped_gather(64, 512)
        assert attention_interface.one_capped_gather(80, 512)
        assert attention_interface.one_capped_gather(96, 512)
        assert not attention_interface.one_capped_gather(512, 512)
        assert not attention_interface.one_capped_gather(64, None)


@pytest.mark.parametrize("cell", _WRITE_CELLS)
def test_lane_dense_pack_is_pack_tokens(cell):
    """The wiring's 128-lane pack == `pack_tokens` (rope: words [0, 32),
    zeros after), on raw random bytes."""
    from vllm_torchtpu.layers.core import attention_interface

    seqs, num_tokens = _CELLS[cell]
    inp = tcw._inputs(seqs, num_tokens)
    for values, spec in zip(("kv_c_normed", "k_pe"), tcw._specs()):
        want = np.asarray(kv_cache_utils.pack_tokens(inp[values], spec.token_bytes))
        got = np.asarray(
            attention_interface._pack_lane_dense(inp[values], spec.token_bytes)
        )
        assert got.shape == (num_tokens, 128)
        np.testing.assert_array_equal(got[:, : want.shape[1]], want)
        assert not got[:, want.shape[1] :].any()


@pytest.mark.parametrize("tokens", [32, 64])
def test_live_rows_with_two_round_write_is_rejected(tokens):
    """row_live_atoms with a kv_write of more than 16 tokens (two write rounds)
    hangs the kernel on v7x; the wrapper refuses it before launching."""
    _require_tpu()
    out_size = tokens * 2048
    write = native_sc_gather.pack_write_rows(
        jnp.full((tokens,), -1, jnp.int32),
        jnp.zeros((tokens, 128), jnp.uint32),
        jnp.zeros((tokens, native_sc_gather.ROPE_WORDS), jnp.uint32),
    )
    with pytest.raises(ValueError, match="hangs the kernel"):
        native_sc_gather.dsa_gather_native_sc(
            jnp.zeros((64, 256, 128), jnp.uint32),
            jnp.zeros((64, 64, 128), jnp.uint32),
            jnp.zeros((out_size // 128 + 8, 128), jnp.int32),
            out_size=out_size,
            atoms_per_batch=1,
            live_multiple=2048,
            live_vec_offset=out_size,
            linear_indices=True,
            row_live_atoms=jnp.zeros((4 * tokens,), jnp.int32),
            kv_write=write,
        )


def test_lane_dense_pack_is_pack_tokens_packed_rope():
    """Packed rope: the 128-lane rope row carries the 16-word token."""
    from vllm_torchtpu.layers.core import attention_interface

    seqs, num_tokens = tcw._CELLS["decode_t16"]
    inp = tcw._inputs(seqs, num_tokens, packed_rope=True)
    _, rope_spec = tcw._specs(packed_rope=True)
    assert rope_spec.token_bytes == 64
    want = np.asarray(kv_cache_utils.pack_tokens(inp["k_pe"], rope_spec.token_bytes))
    got = np.asarray(
        attention_interface._pack_lane_dense(inp["k_pe"], rope_spec.token_bytes)
    )
    assert want.shape == (num_tokens, native_sc_gather.PACKED_ROPE_WORDS)
    np.testing.assert_array_equal(got[:, : want.shape[1]], want)
    assert not got[:, want.shape[1] :].any()


@pytest.mark.parametrize("width", [16, 32, 128])
def test_pack_write_rows_takes_every_rope_width(width):
    """16-word (packed) and 32-word rope tokens, or their 128-lane rows, all
    land in words [0, width) of the rope block, zeros after."""
    t = 5
    rng = np.random.default_rng(width)
    rope = rng.integers(0, 2**32, (t, width), np.uint32)
    rows = native_sc_gather.pack_write_rows(
        jnp.arange(t, dtype=jnp.int32),
        jnp.zeros((t, 128), jnp.uint32),
        jnp.asarray(rope),
    )
    tp = native_sc_gather.NUM_SUBCORES
    block = np.asarray(rows)[native_sc_gather.WRITE_ROPE_PART * tp :][:t]
    np.testing.assert_array_equal(block[:, :width], rope)
    assert not block[:, width:].any()
    with pytest.raises(ValueError, match="rope_rows"):
        native_sc_gather.pack_write_rows(
            jnp.arange(t, dtype=jnp.int32),
            jnp.zeros((t, 128), jnp.uint32),
            jnp.zeros((t, 64), jnp.uint32),
        )


@pytest.mark.parametrize("packed_rope", [False, True])
def test_kv_write_in_gather_supports_packed_rope(packed_rope):
    from vllm_torchtpu.layers.core import attention_interface

    nope_spec, rope_spec = tcw._specs(packed_rope=packed_rope)
    with mock.patch.dict(os.environ, {"TPU_DCP_MLA_TOPK_CAP": "512"}):
        assert attention_interface.kv_write_in_gather_supported(
            nope_spec, rope_spec, 16, 2048
        )
