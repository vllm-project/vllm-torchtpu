# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_MOE_ROUTE_DUMP: the host side of the MoE routing dump (sampling,
saving, statistics); the buffer write runs in the fused MoE decode op."""

import json
import types

import numpy as np
import pytest
import torch

from vllm_torchtpu.models.vllm.qwen4_exp import routing_dump


class _Sync:
    """threading.Thread stand-in that runs the target at start()."""

    def __init__(self, target, args, daemon):
        self._run = lambda: target(*args)

    def start(self):
        self._run()


def _layers(n_layers, rows, top_k=10):
    out = []
    for i in range(n_layers):
        layer = torch.nn.Module()
        buf = torch.full((rows + 1, top_k), -1, dtype=torch.int32)
        layer.register_buffer("_routing_dump", buf, persistent=False)
        out.append((f"model.layers.{i}.mlp.experts", layer))
    return out


def _runner(num_reqs, k1):
    qsl = np.arange(num_reqs + 1, dtype=np.int32) * k1
    return types.SimpleNamespace(model=None, query_start_loc_np=qsl)


@pytest.fixture
def dump(monkeypatch, tmp_path):
    monkeypatch.setattr(
        routing_dump,
        "_state",
        {"first": None, "due": None, "taken": 0, "busy": False, "profile": None},
    )
    monkeypatch.setattr(routing_dump.threading, "Thread", _Sync)
    monkeypatch.setattr(routing_dump, "_tp_rank", lambda: 0)
    monkeypatch.setenv("CDK_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_TPU_MOE_ROUTE_DUMP", "64")
    layers = _layers(2, 64)
    monkeypatch.setattr(routing_dump, "_moe_layers", lambda model: layers)
    return tmp_path, layers


def test_xprof_schedule_samples_profiled_verify_steps(monkeypatch, dump):
    out, layers = dump
    monkeypatch.setenv("VLLM_TPU_MOE_ROUTE_DUMP_AT", "xprof:0:2")
    rng = np.random.default_rng(0)
    m = 64
    for i, (_, layer) in enumerate(layers):
        layer._routing_dump[0] = 60 - i
        layer._routing_dump[1 : m + 1] = torch.from_numpy(
            rng.integers(0, 512, size=(m, 10), dtype=np.int32)
        )
    runner = _runner(16, 4)
    routing_dump.after_forward(runner, 16, m, 0)
    assert not list(out.glob("moeroute/*")), "sampled before the profiler started"
    routing_dump.on_profile(True)
    routing_dump.after_forward(_runner(15, 4), 15, m, 0)
    assert not list(out.glob("moeroute/*")), (
        "sampled a step with too few verify requests"
    )
    routing_dump.after_forward(runner, 16, m, 1)
    assert not list(out.glob("moeroute/*")), "sampled a later pipeline chunk"
    for _ in range(3):
        routing_dump.after_forward(runner, 16, m, 0)
    files = sorted(out.glob("moeroute/sample*.npz"))
    assert [f.name for f in files] == ["sample00.npz", "sample01.npz"]
    z = np.load(files[0])
    meta = json.loads(str(z["meta"]))
    assert meta["m"] == m and meta["tokens"] == 64 and meta["requests"] == 16
    assert meta["since_profile"] is not None
    assert meta["layers"] == [name for name, _ in layers]
    assert z["valid"].tolist() == [60, 59]
    assert z["topk_ids"].shape == (2, m, 10)
    want = np.stack([layer._routing_dump[1 : m + 1].numpy() for _, layer in layers])
    assert np.array_equal(z["topk_ids"], want)


def test_timed_schedule_waits_t0_after_the_first_verify_step(monkeypatch, dump):
    out, _ = dump
    monkeypatch.setenv("VLLM_TPU_MOE_ROUTE_DUMP_AT", "30:5:1")
    clock = [100.0]
    monkeypatch.setattr(routing_dump.time, "monotonic", lambda: clock[0])
    runner = _runner(16, 4)
    routing_dump.after_forward(runner, 16, 64, 0)
    clock[0] = 129.0
    routing_dump.after_forward(runner, 16, 64, 0)
    assert not list(out.glob("moeroute/*"))
    clock[0] = 130.0
    routing_dump.after_forward(runner, 16, 64, 0)
    clock[0] = 200.0
    routing_dump.after_forward(runner, 16, 64, 0)
    assert [f.name for f in out.glob("moeroute/*")] == ["sample00.npz"]


def test_layer_stats_counts_touched_experts_and_tiles():
    # 2 ranks of 4 experts, 2-row blocks, 4-row tiles (2 blocks a tile).
    ids = np.array([[0, 5], [0, 1], [1, 6], [0, 2], [0, 4], [3, 0]])
    kw = dict(experts_per_rank=4, ranks=2, block=2, tile_rows=4)
    s = routing_dump.layer_stats(ids, 6, **kw)
    # Expert 0 is in all three blocks (2 tiles); 1, 2, 3 one tile each.
    assert s["touched"] == [4, 3]
    assert s["routed"] == [9, 3]
    assert s["tiles"] == [5, 3]
    assert (s["busiest"], s["busiest_tiles"], s["busiest_touched"]) == (0, 5, 4)
    v = routing_dump.layer_stats(ids, 4, **kw)
    assert v["rows"] == 4 and v["touched"] == [3, 2] and v["tiles"] == [3, 2]
    summary = routing_dump.summarize([s, v])
    assert summary["busiest_tiles_sum"] == 8 and summary["busiest_tiles_max"] == 5


@pytest.mark.parametrize("masked", [False, True])
def test_fused_moe_decode_writes_the_count_and_routing(monkeypatch, masked):
    from vllm_torchtpu.layers.adapter import fused_moe_decode as fmd

    def rows_update(buf, rows):
        buf[: rows.shape[0]] = rows

    monkeypatch.setattr(fmd, "update_rows_", rows_update)
    monkeypatch.setattr(fmd, "fused_moe_decode_masks_padding", lambda qm: masked)
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "0")
    monkeypatch.setattr(
        fmd.token_padding,
        "local_valid_count",
        lambda n: torch.tensor([3], dtype=torch.int32),
    )
    ids = torch.arange(40, dtype=torch.int64).view(4, 10)
    dump = torch.full((9, 10), -1, dtype=torch.int32)
    fmd._write_routing_dump(object(), dump, torch.zeros(4, 16), ids)
    assert dump[0].tolist() == [3 if masked else 4] * 10
    assert torch.equal(dump[1:5], ids.to(torch.int32))
    assert bool((dump[5:] == -1).all())


def test_fused_moe_decode_write_keeps_the_row_count_dynamic(monkeypatch):
    # The branch stands for the QSA row-shard guard (at most 64 slots x 4 rows);
    # traced at that bound, the write must add no guard that pins the count.
    from vllm_torchtpu.layers.adapter import fused_moe_decode as fmd

    monkeypatch.setattr(
        fmd, "update_rows_", lambda buf, rows: buf.add_(rows.sum().to(buf.dtype))
    )
    monkeypatch.setattr(fmd, "fused_moe_decode_masks_padding", lambda qm: True)
    monkeypatch.setattr(
        fmd.token_padding,
        "local_valid_count",
        lambda n: torch.zeros(1, dtype=torch.int32) + n,
    )
    dump = torch.zeros(257, 10, dtype=torch.int32)

    def step(x):
        if x.shape[0] <= 64 * 4:
            fmd._write_routing_dump(None, dump, x, x[:, :10].to(torch.int64))
        return x + 1

    torch._dynamo.reset()
    x = torch.ones(256, 16)
    torch._dynamo.mark_dynamic(x, 0)
    torch.compile(step, backend="eager", fullgraph=True)(x)
    # The count row (256 in all 10 columns) and 256 x 10 routing ids of 1.
    assert int(dump[0, 0]) == 256 * 10 + 256 * 10


def test_saves_at_most_n_rows_of_a_larger_buffer(monkeypatch, dump):
    out, _ = dump
    monkeypatch.setenv("VLLM_TPU_MOE_ROUTE_DUMP_AT", "0:1:1")
    layers = _layers(2, 96)
    monkeypatch.setattr(routing_dump, "_moe_layers", lambda model: layers)
    for _, layer in layers:
        layer._routing_dump[1:] = torch.arange(96 * 10, dtype=torch.int32).view(96, 10)
    routing_dump.after_forward(_runner(20, 4), 20, 80, 0)
    z = np.load(out / "moeroute" / "sample00.npz")
    assert z["topk_ids"].shape == (2, 64, 10)
    assert np.array_equal(z["topk_ids"][1], layers[1][1]._routing_dump[1:65].numpy())
