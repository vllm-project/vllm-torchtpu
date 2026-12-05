# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_W0_STANDIN: the guard, the E bucket, the selection sink's rows and
the dial table (runner/w0_standin.py)."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.runner import w0_standin as ws

K = 3
W = K + 1
RATIO = 4
TOPK = 2048
GROUPS = TOPK // RATIO
WIDTH = TOPK + RATIO - 1
PADDINGS = [16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256]


def _classify(rows, spec=None, **kw):
    spec = [K] * len(rows) if spec is None else spec
    args = {"num_chunks": 1, "synthetic": True, "embeds": False}
    args.update(kw)
    return ws.classify(rows, spec, K, **args)


@pytest.mark.parametrize("reqs", [64, 63, 57, 56, 40, 33])
def test_uniform_33_to_64_requests_are_e(reqs):
    assert _classify([W] * reqs) == ("E", None)


@pytest.mark.parametrize("reqs", [32, 16, 1])
def test_uniform_32_requests_or_fewer_are_lo(reqs):
    assert _classify([W] * reqs) == ("Lo", None)


def test_other_steps_are_stock_by_reason():
    assert _classify([W] * 40 + [100]) == ("stock", "mixed")
    assert _classify([W] * 63 + [1]) == ("stock", "one_row")
    assert _classify([W] * 40, embeds=True) == ("stock", "embeds")
    assert _classify([W] * 40, num_chunks=2) == ("stock", "other")
    assert _classify([W] * 40, synthetic=False) == ("stock", "other")
    assert _classify([W] * 39 + [2]) == ("stock", "other")
    assert _classify([W] * 40, spec=[K] * 39 + [2]) == ("stock", "other")


def _runner(rows_per_req, *, synthetic=True):
    ids = [f"r{i}" for i in range(len(rows_per_req))]
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=len(ids), req_ids=ids),
        rejection_sampler=SimpleNamespace(synthetic_mode=synthetic),
        supports_mm_inputs=False,
        max_num_tokens=256,
        _dp_target_bucket=None,
        _w0_e_step=False,
    )
    so = SimpleNamespace(
        num_scheduled_tokens=dict(zip(ids, rows_per_req)),
        scheduled_spec_decode_tokens={r: [-1] * K for r in ids},
    )
    return runner, so


def _standin():
    s = object.__new__(ws.StandIn)
    s.k = K
    s.mode = "on"
    s.pending = None
    return s


@pytest.mark.parametrize(
    "rows,kind,bucket",
    [
        ([W] * 64, "E", 256),
        ([W] * 57, "E", 256),
        ([W] * 40, "E", 256),
        ([W] * 33, "E", 256),
        ([W] * 32, "Lo", None),
        ([W] * 16, "Lo", None),
        ([W] * 40 + [100], "stock", None),
        ([W] * 63 + [1], "stock", None),
    ],
)
def test_bucket_override_on_e_only(rows, kind, bucket):
    s = _standin()
    runner, so = _runner(rows)
    s.decide(runner, so, 1)
    assert s.pending.kind == kind
    assert runner._dp_target_bucket == bucket
    assert runner._w0_e_step is (kind == "E")


def test_off_mode_decides_nothing():
    s = _standin()
    s.mode = "off"
    runner, so = _runner([W] * 40)
    s.decide(runner, so, 1)
    assert (
        s.pending is None and runner._dp_target_bucket is None and not runner._w0_e_step
    )


def test_e_bucket_matches_a_57_request_step():
    """The token bucket, logits length and loop bucket of an E step equal a
    natural 57-request step's."""
    from vllm_torchtpu.layers.core.sequence_layout import _all_padded_num_tokens
    from vllm_torchtpu.runner.tpu_runner import (
        _get_padded_num_reqs_with_upper_limit,
        _get_padded_token_len,
    )

    natural = SimpleNamespace(num_tokens_paddings=PADDINGS, _dp_target_bucket=None)
    want_tokens = _all_padded_num_tokens(natural, 57 * W)
    want_logits = _get_padded_token_len(PADDINGS, 57 * W)
    want_loop = _get_padded_token_len(PADDINGS, 57)
    for reqs in (33, 40, 48, 56, 64):
        e = SimpleNamespace(num_tokens_paddings=PADDINGS, _dp_target_bucket=256)
        assert _all_padded_num_tokens(e, reqs * W) == want_tokens == 256
        assert _get_padded_num_reqs_with_upper_limit(reqs, 64) == 64
        assert max(_get_padded_token_len(PADDINGS, reqs * W), 256) == want_logits
        assert _get_padded_token_len(PADDINGS, 64) == want_loop == 64


def _sink(positions, num_live, rel_table, counter=0):
    fn = jax.jit(
        lambda p, n, r, c: ws.sink_rows(p, n, r, c, ratio=RATIO, token_topk=TOPK)
    )
    return np.asarray(
        fn(
            jnp.asarray(positions, jnp.int32),
            jnp.int32(num_live),
            jnp.asarray(rel_table),
            jnp.int32(counter),
        )
    )


@pytest.mark.parametrize("context", [26, 2000, 10000, 200000])
def test_sink_rows(context):
    rel = ws.load_template()
    assert rel.shape[1] == GROUPS and np.all(np.diff(rel, axis=1) > 0)
    rows = 16
    live = 8
    # Two requests of 4 rows at the context's last positions, then pad rows
    # with stale positions.
    pos = np.array([context - 4 + j for j in range(4)] * 2 + [123456] * (rows - live))
    out = _sink(pos, live, rel, counter=5)
    assert out.shape == (rows, WIDTH) and out.dtype == np.int32
    assert np.all(out[live:] == -1)
    for i in range(live):
        length = int(pos[i]) + 1
        row = out[i]
        cnt = length // RATIO
        want = min(cnt, GROUPS)
        # The list: `want` blocks, each its group's four tokens.
        blocks = row[: want * RATIO].reshape(want, RATIO)
        assert np.all(blocks >= 0)
        assert np.array_equal(blocks, blocks[:, :1] + np.arange(RATIO))
        groups = blocks[:, 0] // RATIO
        assert len(set(groups.tolist())) == want and np.all(np.diff(groups) > 0)
        assert groups.min(initial=0) >= 0 and groups.max(initial=0) < max(cnt, 1)
        if cnt <= GROUPS:
            assert np.array_equal(groups, np.arange(cnt))
        # The partial group's tokens follow the list, inside the context.
        tail = row[want * RATIO : want * RATIO + RATIO - 1]
        want_tail = [
            t if t < length else -1 for t in range(cnt * RATIO, cnt * RATIO + RATIO - 1)
        ]
        assert tail.tolist() == want_tail
        # -1 after the list.
        assert np.all(row[want * RATIO + RATIO - 1 :] == -1)
        assert np.all((row == -1) | ((row >= 0) & (row < length)))


def test_sink_blocks_match_the_reference():
    rel = ws.load_template()
    lengths = np.array(
        [0, 26, 2047, 2048, 2052, 2053, 10000, 200000, 262144], dtype=np.int32
    )
    picked = rel[np.arange(len(lengths)) % rel.shape[0]]
    got = np.asarray(
        jax.jit(lambda n, r: ws.sink_blocks(n, r, RATIO))(
            jnp.asarray(lengths), jnp.asarray(picked)
        )
    )
    assert np.array_equal(got, ws.sink_blocks_np(lengths, picked, RATIO))


def test_dial_table():
    table = ws.dial_table(11.0, PADDINGS)
    assert table == {
        16: 7.66,
        32: 8.14,
        48: 8.62,
        64: 9.1,
        80: 9.58,
        96: 10.06,
        112: 10.54,
        128: 11.02,
        256: 11.0,
    }
    assert ws.dial_table(9.5, PADDINGS)[256] == 9.5
    assert (
        ws.e_bin(33) == "33-40" and ws.e_bin(40) == "33-40" and ws.e_bin(64) == "57-64"
    )
