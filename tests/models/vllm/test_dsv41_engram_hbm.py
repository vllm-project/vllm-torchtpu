# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TPU_DEEPSEEK_V41_ENGRAM_HBM device lookup against the host exchange's layout.

The SPMD lookup check needs 8 devices; without them it reruns itself in a
subprocess on 8 forced CPU devices, so it also runs on the CPU lane.
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
import torch
from jax.sharding import Mesh

from vllm_torchtpu.models.vllm.deepseek_v41.common import engram_hbm

WORLD, NODE, TOKENS, PART_COLS, HEAD_ROWS, DIM, BLOCK = 8, 4, 5, 3, 40, 8, 4
COLS = PART_COLS * NODE


def _reference(raw, scale, block=BLOCK):
    values = raw.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    power = (scale.astype(np.int32) << 23).view(np.float32)
    power = np.repeat(power, block, -1)
    invalid = np.repeat(scale == 255, block, -1)
    return np.where(invalid, 0.0, values * power).astype(ml_dtypes.bfloat16)


def test_lookup_matches_host_exchange_layout():
    if len(jax.devices()) >= WORLD:
        _check_lookup()
        return
    code = (
        "import importlib.util, sys;"
        f"spec = importlib.util.spec_from_file_location('t', {__file__!r});"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
        "m._check_lookup()"
    )
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"--xla_force_host_platform_device_count={WORLD}",
    )
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


def test_prefill_lookup_rows_kernel_matches_xla_path(monkeypatch):
    # The exchanged rows' dequant kernel at a prefill bucket, grouped
    # exchange (node < world) included, against the XLA path's rows.
    if jax.default_backend() != "tpu" or len(jax.devices()) < WORLD:
        pytest.skip("the rows kernel runs on TPU, the lookup on 8 devices")
    outs = []
    for kernel in (True, False):
        monkeypatch.setattr(
            "vllm_torchtpu.envs.TPU_DEEPSEEK_V41_ENGRAM_HBM_ROWS_KERNEL", kernel
        )
        outs.append(_check_lookup(tokens=128, dim=256, block=32))
    np.testing.assert_array_equal(outs[0].view(np.uint16), outs[1].view(np.uint16))


def test_decode_lookup_kernel_matches_xla_path(monkeypatch):
    # The decode bucket's DMA lookup (engram_lookup_rows): 390-row head
    # shards, padded as upload_table pads them (392 table rows, 512 scale rows).
    if jax.default_backend() != "tpu" or len(jax.devices()) < WORLD:
        pytest.skip("the lookup kernel runs on TPU, the lookup on 8 devices")
    outs = []
    for kernel in (True, False):
        monkeypatch.setattr(
            "vllm_torchtpu.envs.TPU_DEEPSEEK_V41_ENGRAM_HBM_DECODE_KERNEL", kernel
        )
        outs.append(_check_lookup(tokens=16, dim=256, block=32, head_rows=130))
    np.testing.assert_array_equal(outs[0].view(np.uint16), outs[1].view(np.uint16))


def test_padded_rows_are_whole_words_and_scale_tiles():
    assert engram_hbm.padded_rows(48001319) == (48001320, 48001408)
    assert engram_hbm.padded_rows(256) == (256, 256)


def _check_lookup(tokens=TOKENS, dim=DIM, block=BLOCK, head_rows=HEAD_ROWS):
    """The lookup's rows of every rank, checked against the host layout."""
    assert len(jax.devices()) >= WORLD
    rng = np.random.default_rng(0)
    offsets = np.arange(COLS) * head_rows  # global row id = head offset + id
    # Rank r holds the heads of node-local shard r % NODE, as the host does.
    meta = tuple(
        (
            PART_COLS * (r % NODE),
            int(offsets[PART_COLS * (r % NODE)]),
            int(offsets[PART_COLS * (r % NODE)] + PART_COLS * head_rows),
            PART_COLS * head_rows,
        )
        for r in range(WORLD)
    )
    rows = PART_COLS * head_rows
    full_raw = rng.integers(0, 255, (COLS * head_rows, dim), dtype=np.uint8)
    full_scale = rng.integers(100, 150, (COLS * head_rows, dim // block), np.uint8)
    table_rows, scale_rows = engram_hbm.padded_rows(rows)  # as upload_table pads

    def padded(x, n, fill):
        return np.concatenate([x, np.full((n - len(x), x.shape[1]), fill, x.dtype)])

    table = np.concatenate([padded(full_raw[m[1] : m[2]], table_rows, 0) for m in meta])
    scales = np.concatenate(
        [padded(full_scale[m[1] : m[2]], scale_rows, 255) for m in meta]
    )
    hashes = np.stack(
        [offsets + rng.integers(0, head_rows, (tokens, COLS)) for _ in range(WORLD)]
    ).astype(np.int32)
    hashes[3, 1, 5] = -1  # a dead n-gram reads as zeros
    hashes[5, 3:] = engram_hbm.PADDING_HASH  # so do padding tokens

    expected = np.zeros((WORLD, tokens, COLS, dim), ml_dtypes.bfloat16)
    for r in range(WORLD):
        for t in range(tokens):
            for c in range(COLS):
                g = hashes[r, t, c]
                if g >= 0:
                    expected[r, t, c] = _reference(full_raw[g], full_scale[g], block)

    mesh = Mesh(np.array(jax.devices()[:WORLD]), (engram_hbm._AXIS,))
    merged_max = engram_hbm.MERGED_EXCHANGE_MAX_TOKENS
    # Rows and scales in one exchange (decode buckets), then in two.
    for threshold in (merged_max, 0) if tokens <= merged_max else (merged_max,):
        engram_hbm.MERGED_EXCHANGE_MAX_TOKENS = threshold
        lookup = engram_hbm.make_lookup(
            mesh, COLS, PART_COLS, rows, dim, block, NODE, meta
        )
        out = lookup(
            jnp.asarray(hashes.reshape(WORLD * tokens, COLS)),
            jnp.asarray(table),
            jnp.asarray(scales),
            jnp.arange(WORLD, dtype=jnp.int32).reshape(WORLD, 1),
        )
        # The `after` form: the same rows, and its extra array back unchanged.
        dep = jnp.arange(WORLD * tokens * 4, dtype=jnp.float32).reshape(-1, 4)
        after_rows, after_dep = engram_hbm.make_lookup(
            mesh, COLS, PART_COLS, rows, dim, block, NODE, meta, after=True
        )(
            jnp.asarray(hashes.reshape(WORLD * tokens, COLS)),
            jnp.asarray(table),
            jnp.asarray(scales),
            jnp.arange(WORLD, dtype=jnp.int32).reshape(WORLD, 1),
            dep,
        )
        engram_hbm.MERGED_EXCHANGE_MAX_TOKENS = merged_max
        out = np.asarray(out).reshape(WORLD, tokens, COLS, dim)
        np.testing.assert_array_equal(out.view(np.uint16), expected.view(np.uint16))
        np.testing.assert_array_equal(
            np.asarray(after_rows).reshape(out.shape).view(np.uint16),
            expected.view(np.uint16),
        )
        np.testing.assert_array_equal(np.asarray(after_dep), np.asarray(dep))
    return out


def test_dequant_matches_reference():
    rng = np.random.default_rng(1)
    raw = rng.integers(0, 255, (6, DIM), dtype=np.uint8)
    scale = rng.integers(100, 150, (6, DIM // BLOCK), dtype=np.uint8)
    scale[2] = 255
    got = np.asarray(engram_hbm.dequant(jnp.asarray(raw), jnp.asarray(scale), BLOCK))
    want = _reference(raw, scale)
    same = got.view(np.uint16) == want.view(np.uint16)
    both_nan = np.isnan(got.astype(np.float32)) & np.isnan(want.astype(np.float32))
    assert (same | both_nan).all()


def _gate(monkeypatch, mode, *, ep=16, explicit=False, tp=1, **kw):
    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import ep_mesh

    group = SimpleNamespace(world_size=ep) if ep else None
    monkeypatch.setattr(ep_mesh, "get_ep_group", lambda: group)
    monkeypatch.setattr(engram_hbm, "_tp_size", lambda: tp)
    monkeypatch.setattr(envs, "TPU_DEEPSEEK_V41_ENGRAM_HBM", mode)
    if explicit:
        monkeypatch.setenv("TPU_DEEPSEEK_V41_ENGRAM_HBM", mode)
    else:
        monkeypatch.delenv("TPU_DEEPSEEK_V41_ENGRAM_HBM", raising=False)
    staged = SimpleNamespace(device=SimpleNamespace(type=kw.pop("dev", "tpu")))
    args = dict(staged_raw=staged, dp_size=8, layer_hash_index=0) | kw
    return engram_hbm.should_use_hbm_lookup(**args)


def test_default_is_auto_and_enables_first_from_ep16(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_DEEPSEEK_V41_ENGRAM_HBM", raising=False)
    assert envs.environment_variables["TPU_DEEPSEEK_V41_ENGRAM_HBM"]() == "auto"
    assert engram_hbm.AUTO_MIN_EP_SIZE == 16
    assert _gate(monkeypatch, "auto", ep=16) is True
    assert _gate(monkeypatch, "auto", ep=32) is True
    assert _gate(monkeypatch, "auto", ep=16, layer_hash_index=1) is False
    assert _gate(monkeypatch, "auto", ep=8) is False
    assert _gate(monkeypatch, "auto", ep=None) is False
    # auto falls back (warns) instead of raising when the layout cannot apply.
    assert _gate(monkeypatch, "auto", ep=16, dp_size=1) is False
    assert _gate(monkeypatch, "auto", ep=16, explicit=True, dp_size=1) is False


def test_dp_shared_tables_need_an_explicit_mode(monkeypatch):
    # auto keeps DP-shared host tables on the host path, whatever the EP size.
    assert _gate(monkeypatch, "auto", ep=16, dp_shared=True) is False
    assert _gate(monkeypatch, "first", ep=8, explicit=True, dp_shared=True) is True
    assert _gate(monkeypatch, "all", explicit=True, dp_shared=True) is True


def test_explicit_modes_and_gating(monkeypatch):
    assert _gate(monkeypatch, "first", ep=8, explicit=True) is True
    assert _gate(monkeypatch, "first", explicit=True, layer_hash_index=1) is False
    assert _gate(monkeypatch, "all", ep=8, explicit=True) is True
    assert _gate(monkeypatch, "all", explicit=True, layer_hash_index=1) is True
    assert _gate(monkeypatch, "off", explicit=True) is False
    for kw in ({"dev": "cpu"}, {"dp_size": 1}, {"tp": 2}, {"ep": None}):
        with pytest.raises(ValueError, match="cannot apply"):
            _gate(monkeypatch, "first", explicit=True, **kw)
    # A layer the mode does not select never raises.
    assert (
        _gate(monkeypatch, "first", explicit=True, dp_size=1, layer_hash_index=1)
        is False
    )


def test_upload_table_pads_with_invalid_scale():
    weight = torch.arange(3 * DIM, dtype=torch.uint8).reshape(3, DIM)
    scales = torch.full((3, DIM // BLOCK), 127, dtype=torch.uint8)
    table, table_scales = engram_hbm.upload_table(
        weight, scales, torch.device("cpu"), rows=5
    )
    assert table.shape[0] == 8 and table_scales.shape[0] == 128  # padded_rows(5)
    assert torch.equal(table[:3], weight) and not table[3:].any()
    assert torch.equal(table_scales[:3], scales)
    assert (table_scales[3:] == 255).all()


def _hbm_engram():
    """A host-offload Engram served from HBM, with its lookup op faked."""
    from vllm_torchtpu.models.vllm.deepseek_v41.common import engram as common

    seen: list[tuple] = []

    def op(hashes, table, scales, rank):
        seen.append((hashes, table, scales, rank))
        # Row t carries t, so slicing and column trimming are visible; the
        # op returns each token's heads flat, as the lookup does.
        num_tokens = hashes.shape[0]
        return (
            torch.arange(num_tokens, dtype=torch.bfloat16)
            .reshape(-1, 1)
            .expand(num_tokens, (COLS + 2) * DIM)
            .clone()
        )

    e = common.Engram.__new__(common.Engram)
    torch.nn.Module.__init__(e)
    e.layer_hash_index = 0
    e.embed_tokens = SimpleNamespace(
        n_hash_cols=COLS,
        part_n_hash_cols=PART_COLS,
        block_size=BLOCK,
        dp_size=NODE,
        tp_size=1,
    )
    e.use_sequence_parallel = False
    e._staged_raw = torch.zeros(1)
    e._uses_hbm = True
    e._hbm_op = op
    e._hbm_after_op = None
    e.register_buffer(
        "_hbm_raw_table", torch.zeros((HEAD_ROWS, DIM), dtype=torch.uint8)
    )
    e.register_buffer("_hbm_scale_table", torch.ones((HEAD_ROWS, 2), dtype=torch.uint8))
    e.register_buffer("_hbm_rank_index", torch.tensor([[3]], dtype=torch.int32))
    return e, seen


def test_hbm_prepare_embeddings_leaves_the_lookup_to_the_stage():
    e, seen = _hbm_engram()
    e.prepare_embeddings(torch.ones((4, COLS), dtype=torch.int32))
    assert not seen  # no device program is launched outside the stage


def test_hbm_embed_looks_up_the_stage_hashes():
    e, seen = _hbm_engram()
    hashes = torch.arange(5 * COLS, dtype=torch.int64).reshape(5, COLS)
    rows = e.embed(hashes)
    ((got, table, scales, rank),) = seen
    assert got.dtype == torch.int32 and torch.equal(got, hashes.to(torch.int32))
    assert table is e._hbm_raw_table and scales is e._hbm_scale_table
    assert rank is e._hbm_rank_index
    assert rows.shape == (5, COLS, DIM)  # trimmed to the real hash columns
    assert torch.equal(rows[:, 0, 0], torch.arange(5, dtype=torch.bfloat16))


def test_hbm_embed_marks_padding_rows():
    from vllm_torchtpu.layers.adapter import token_padding

    e, seen = _hbm_engram()
    state = token_padding.TokenPaddingState.create(8, torch.device("cpu"))
    state.update(3, 8)
    token_padding.set_padding_state(state)
    try:
        e.embed(torch.ones((8, COLS), dtype=torch.int64))
    finally:
        token_padding.set_padding_state(None)
    ((got, *_),) = seen
    assert torch.equal(got[:3], torch.ones((3, COLS), dtype=torch.int32))
    assert torch.all(got[3:] == engram_hbm.PADDING_HASH)


def test_hbm_embed_rows_follow_the_hash_token_dim():
    # One op serves every bucket: the token dim comes from the hashes.
    e, seen = _hbm_engram()
    for tokens in (1, 3, 8):
        assert (
            e.embed(torch.zeros((tokens, COLS), dtype=torch.int32)).shape[0] == tokens
        )
    assert [h.shape[0] for h, *_ in seen] == [1, 3, 8]


def test_hbm_projection_waits_for_the_layer_input_at_prefill_buckets():
    # Rows exchanged apart from their scales (a prefill bucket) are dequantized
    # once the layer's input exists; decode buckets keep XLA's placement.
    e, _ = _hbm_engram()

    def streams(tokens, device="tpu"):
        return SimpleNamespace(device=SimpleNamespace(type=device), shape=(tokens, 4))

    limit = engram_hbm.MERGED_EXCHANGE_MAX_TOKENS
    assert not e._defers_hbm_projection(streams(1024))  # no `after` lookup built
    e._hbm_after_op = object()
    assert e._defers_hbm_projection(streams(1024))
    assert e._defers_hbm_projection(streams(limit + 1))
    assert not e._defers_hbm_projection(streams(limit))
    assert not e._defers_hbm_projection(streams(1024, "cpu"))
    e._uses_hbm = False  # a host-path layer
    assert not e._defers_hbm_projection(streams(1024))


def test_deferred_hbm_forward_matches_the_plain_lookup(monkeypatch):
    # The `after` branch of Engram.forward (rows and streams kept flat) gives
    # the plain branch's output, n_hash_cols < the lookup's columns included,
    # here on the XLA gate path.
    from vllm_torchtpu.models.vllm.deepseek_v41.common import engram as common

    e, _ = _hbm_engram()
    hc, tokens = 4, 6
    width = (COLS + 2) * DIM  # the lookup returns 2 columns beyond n_hash_cols
    rows = torch.arange(tokens * width, dtype=torch.float32).reshape(tokens, width)
    rows = (rows % 97 / 97).to(torch.bfloat16)
    e._hbm_op = lambda h, *tables: rows[: h.shape[0]]
    e._hbm_after_op = lambda h, *tables_and_dep: (
        rows[: h.shape[0]],
        tables_and_dep[-1],
    )
    e.hc_mult, e.dim, e.eps, e.clamp_value = hc, DIM, 1e-6, 1e-6
    e.q_weight = torch.ones(hc, DIM)
    e.k_weight = torch.linspace(0.5, 1.5, DIM)
    monkeypatch.setattr(common, "_GATE_OPS", {})
    # A fixed mix of the hash columns the layer uses, so a wrong slice shows.
    mix = torch.randn(
        COLS * DIM, (hc + 1) * DIM, generator=torch.Generator().manual_seed(0)
    )
    monkeypatch.setattr(e, "_project_kv", lambda x: (x.float() @ mix).to(x.dtype))
    hidden = torch.randn(tokens, hc, DIM, generator=torch.Generator().manual_seed(1))
    hidden = hidden.to(torch.bfloat16)
    hashes = torch.zeros((tokens, COLS), dtype=torch.int32)
    outs = []
    for deferred in (False, True):
        monkeypatch.setattr(e, "_defers_hbm_projection", lambda _, d=deferred: d)
        outs.append(e.forward(hidden, hashes))
    assert outs[1].shape == hidden.shape
    assert torch.equal(outs[0], outs[1])


def test_stage_hashes_only_with_hbm_layers():
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.model import DeepseekV41Model

    model = DeepseekV41Model.__new__(DeepseekV41Model)
    torch.nn.Module.__init__(model)
    hashes = torch.ones((4, 2, COLS), dtype=torch.int64)
    model._hbm_engram_cached = False
    assert model._hbm_stage_hashes(hashes, torch.zeros(4)) is None
    model._hbm_engram_cached = True
    assert model._hbm_stage_hashes(None, torch.zeros(4)) is None
    staged = model._hbm_stage_hashes(hashes, torch.zeros(4))
    assert staged.dtype == torch.int32 and torch.equal(staged, hashes.to(torch.int32))


def test_step_hashes_gathers_host_layers_once():
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.engram import Engram
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.model import _StepHashes

    def engram(uses_hbm: bool) -> Engram:
        e = Engram.__new__(Engram)
        torch.nn.Module.__init__(e)
        e._uses_hbm = uses_hbm
        return e

    calls: list[torch.Tensor] = []
    device = torch.arange(4)
    step = _StepHashes(device, lambda h: calls.append(h) or h + 100, eager=False)
    assert step.for_layer(engram(True)) is device
    assert not calls  # no D2H/gather while only HBM layers ran
    host = step.for_layer(engram(False))
    assert torch.equal(host, device + 100)
    assert step.for_layer(engram(False)) is host and len(calls) == 1


def test_step_hashes_eager_gathers_up_front():
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.engram import Engram
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.model import _StepHashes

    host_layer = Engram.__new__(Engram)
    torch.nn.Module.__init__(host_layer)
    host_layer._uses_hbm = False
    calls: list[torch.Tensor] = []
    device = torch.arange(4)
    step = _StepHashes(device, lambda h: calls.append(h) or h + 100, eager=True)
    assert len(calls) == 1  # gathered before any layer is staged
    host = step.for_layer(host_layer)
    assert torch.equal(host, device + 100)
    assert step.for_layer(host_layer) is host and len(calls) == 1


def _embedding(dp_shared: bool, head_sizes, *, dp_size=1, head_start=0, vocab=(0, 0)):
    from vllm_torchtpu.models.vllm.deepseek_v41.common import engram as common

    emb = common.ParallelEngramEmbedding.__new__(common.ParallelEngramEmbedding)
    emb.tpu_dp_shared_memory = dp_shared
    emb.head_sizes = tuple(head_sizes)
    emb.n_hash_cols = len(head_sizes)
    emb.dp_size = dp_size
    emb.head_start = head_start
    emb.part_n_hash_cols = -(-len(head_sizes) // dp_size)
    emb.vocab_start_idx, emb.vocab_end_idx = vocab
    return emb


def test_dp_shared_table_shards_heads_like_a_head_sharded_one(monkeypatch):
    from vllm_torchtpu.models.vllm.deepseek_v41.common import engram as common

    sizes = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]
    offsets = np.cumsum([0, *sizes])
    shards = []
    for rank in range(NODE):
        group = SimpleNamespace(world_size=NODE, rank_in_group=rank)
        monkeypatch.setattr(common.upstream, "get_engram_dp_group", lambda g=group: g)
        shards.append(_embedding(True, sizes).node_head_shard())
    part = len(sizes) // NODE
    for rank, shard in enumerate(shards):
        # Upstream's head sharding of the same table over the same group.
        assert shard == common.HeadShard(
            NODE,
            rank * part,
            part,
            int(offsets[rank * part]),
            int(offsets[(rank + 1) * part]),
        )
    # Together the shards cover every row once.
    assert [s.vocab_start for s in shards[1:]] == [s.vocab_end for s in shards[:-1]]
    assert shards[-1].vocab_end == sum(sizes)


def test_head_sharded_table_is_its_own_shard():
    emb = _embedding(False, [5, 7, 11, 13], dp_size=2, head_start=2, vocab=(12, 36))
    assert emb.node_head_shard() == (2, 2, 2, 12, 36)


def test_dp_shared_hbm_layer_is_not_staged_on_host():
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.engram import Engram
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.model import (
        DeepseekV41Model,
        _StepHashes,
    )

    calls: list[str] = []

    def engram(uses_hbm: bool) -> Engram:
        e = Engram.__new__(Engram)
        torch.nn.Module.__init__(e)
        e._uses_hbm = uses_hbm
        e.layer_hash_index = 0
        e.embed_tokens = SimpleNamespace(host_offload=True, dp_size=1)
        e.start_prepared_embeddings = lambda h: calls.append("host gather")
        e.activate_prepared_embeddings = lambda n, u: calls.append("activate")
        e.prepare_embeddings = lambda h: calls.append("prepare")
        return e

    model = DeepseekV41Model.__new__(DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.layers = [SimpleNamespace(engram=engram(True))]
    step = _StepHashes(torch.zeros((4, 1, COLS)), lambda h: h, eager=False)
    model._stage_engram_layers(0, 1, step)
    assert calls == ["prepare"]  # Engram.prepare_embeddings returns for HBM layers
    calls.clear()
    model.layers = [SimpleNamespace(engram=engram(False))]
    model._stage_engram_layers(0, 1, step)
    assert calls == ["host gather", "activate"]
