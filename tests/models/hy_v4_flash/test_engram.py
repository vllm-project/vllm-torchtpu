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
"""Hy4-Flash Engram hashing against a per-token port of upstream's kernel."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.models.hy_v4_flash.settings_test_utils import install_settings
from vllm_torchtpu.models.hy_v4_flash.engram import EngramHasher, head_range
from vllm_torchtpu.models.hy_v4_flash.kernels import engram_gather
from vllm_torchtpu.models.hy_v4_flash.model import (
    FlashDecoderLayer,
    engram_gather_parts,
    engram_gather_start,
)

VOCAB = 300
PAD = 7


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    # `FlashEngram` reads the process's settings when it is built.
    install_settings(monkeypatch)


def _config():
    return SimpleNamespace(
        engram_layer_ids=[2, 12],
        engram_max_ngram_size=3,
        engram_n_head_per_ngram=4,
        engram_pad_id=PAD,
        vocab_size=VOCAB,
        engram_seed=0,
        engram_layer_head_vocab_sizes={
            "2": [[101, 103, 107, 109], [113, 127, 131, 137]],
            "12": [[139, 149, 151, 157], [163, 167, 173, 179]],
        },
    )


def _reference(config, lookup, ids):
    """Upstream `_ngram_hash_kernel` for one request, one token at a time."""
    compressed = int(lookup.max()) + 1
    token_map = list(lookup) + [int(lookup[PAD])] * (VOCAB - len(lookup))
    pad_id = token_map[PAD]
    bound = max(1, (np.iinfo(np.int64).max // compressed) // 2)
    out = []
    for layer_id in config.engram_layer_ids:
        mult = (
            np.random.default_rng(10007 * layer_id).integers(
                0, bound, size=3, dtype=np.int64
            )
            * 2
            + 1
        )
        sizes = [
            p for o in config.engram_layer_head_vocab_sizes[str(layer_id)] for p in o
        ]
        offsets = np.cumsum([0, *sizes[:-1]])
        rows = []
        for pos, own in enumerate(ids):
            if own < 0 or own >= VOCAB or own == PAD:
                rows.append([-1] * 8)
                continue
            rolling, blocked, row = np.int64(0), False, []
            for shift in range(3):
                h = pos - shift
                tid = ids[h] if h >= 0 else -1
                blocked |= h < 0 or tid < 0 or tid >= VOCAB
                value = pad_id if blocked else token_map[tid]
                with np.errstate(over="ignore"):
                    rolling ^= np.int64(value) * mult[shift]
                if shift:
                    for head in range(4):
                        col = (shift - 1) * 4 + head
                        row.append(int(rolling % sizes[col]) + int(offsets[col]))
            rows.append(row)
        out.append(rows)
    return np.array(out)


def test_buckets_match_reference():
    rng = np.random.default_rng(1)
    config = _config()
    lookup = rng.integers(0, 120, size=VOCAB - 20)
    hasher = EngramHasher(config)
    hasher.load_lookup(lookup)
    ids = rng.integers(0, VOCAB + 10, size=40)
    ids[[3, 17]] = PAD
    history = np.full((len(ids), 3), -1, dtype=np.int64)
    for shift in range(3):
        history[shift:, shift] = ids[: len(ids) - shift]
    np.testing.assert_array_equal(
        hasher.buckets(history), _reference(config, lookup, list(ids))
    )


@pytest.mark.parametrize("tp", [1, 2, 8])
def test_head_range_covers_heads(tp):
    sizes = [5, 9, 3, 7, 11, 2, 8, 6, 4, 10, 1, 12, 5, 6, 7, 8]
    ranges = [head_range(sizes, tp, r) for r in range(tp)]
    assert ranges[0][0] == 0 and ranges[-1][1] == len(sizes)
    assert all(a[1] == b[0] and a[0] < a[1] for a, b in zip(ranges, ranges[1:]))


def test_table_loads_each_local_head_as_host_tiles(monkeypatch):
    from vllm_torchtpu.models.hy_v4_flash import engram

    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: 1)
    # The host copy as a CPU transpose (`_to_host` compiles for the TPU).
    moved = []

    def to_host(tiles):
        moved.append(tiles)
        return tiles.transpose(0, 1).reshape(8, -1)

    monkeypatch.setattr(engram, "_to_host", lambda: to_host)
    sizes, dim = [20, 30, 17, 33], 4
    table = engram.HostEngramTable(sizes, dim, heads_per_order=2)
    assert (table.head_start, table.head_end) == (2, 4)
    assert table.primes == (17, 33) and table.row_starts == (50, 67)
    assert table.orders == (1, 1)
    weight = torch.randn(sum(sizes), dim).bfloat16()
    tables = table.load(weight, tiles=3, device=torch.device("cpu"))
    assert [tuple(t.shape) for t in tables] == [(8, 3 * 128)] * 2
    for head, (start, prime) in enumerate(zip(table.row_starts, table.primes)):
        tiles = moved[head].numpy()
        words = weight[start : start + prime].view(torch.int32).numpy()
        np.testing.assert_array_equal(tiles, engram_gather.pack_tiles(words, 3))
    with pytest.raises(ValueError, match="need 3 tiles"):
        table.load(weight, tiles=2, device=torch.device("cpu"))


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [24, 300])
def test_gather_reads_the_hashed_rows_from_host_memory(monkeypatch, tokens):
    """`FlashEngram.gather` in a compiled program: the hashed rows, read
    from the pinned host tables (300 tokens: by the SparseCores, where the
    chip has them)."""
    from vllm_torchtpu.models.hy_v4_flash import engram

    install_settings(monkeypatch, sparse_core_overlap=True)
    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: 1)
    config = SimpleNamespace(
        hidden_size=128,
        hc_mult=2,
        engram_n_embed_per_ngram=192,
        engram_n_head_per_ngram=2,
        rms_norm_eps=1e-6,
    )
    sizes = [20, 30, 17, 33]
    layer = engram.FlashEngram(config, sizes, "engram", tiles=3).to("tpu")
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(sum(sizes), 96, generator=generator).bfloat16()
    assert layer.load_weight("multi_head_embedding.embedding.weight", weight)
    assert layer.loaded
    # Local heads 2 and 3: rows of tables of 17 and 33.
    rows = torch.stack(
        [torch.randint(0, prime, (tokens,), generator=generator) for prime in (17, 33)],
        dim=1,
    ).to(torch.int32)
    live = torch.rand(tokens, generator=generator) < 0.8
    gather = torch.compile(layer.gather, backend="tpu", fullgraph=True, dynamic=False)
    out = gather(rows.to("tpu"), live.to("tpu")).cpu()

    want = torch.cat(
        [weight[start + rows[:, h].long()] for h, start in enumerate((50, 67))],
        dim=1,
    )
    want[~live] = 0
    assert torch.equal(out, want)


def test_projections_load_as_in_out_columns(monkeypatch):
    """Each key projection and the value projection fill their own columns of
    `proj_weight` (`[in, out]`) with this rank's heads' input rows."""
    from vllm_torchtpu.models.hy_v4_flash import engram

    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: 1)
    config = SimpleNamespace(
        hidden_size=8,
        hc_mult=2,
        engram_n_embed_per_ngram=6,
        engram_n_head_per_ngram=2,
        rms_norm_eps=1e-6,
    )
    layer = engram.FlashEngram(config, [5, 9, 3, 7], "engram", tiles=1)
    assert (layer.table.head_start, layer.local_width) == (2, 6)
    gen = torch.Generator().manual_seed(0)
    names = ("key_projs.0.weight", "key_projs.1.weight", "value_proj.weight")
    loaded = [torch.randn(8, 12, generator=gen).bfloat16() for _ in names]
    for name, value in zip(names, loaded):
        assert layer.load_weight(name, value)
    want = torch.cat([value[:, 6:12].T for value in loaded], dim=1)
    assert torch.equal(layer.proj_weight.data, want)
    # Both ranks hold two heads: every head's rows for the gathered rows.
    assert layer.gathers
    want = torch.cat([value.T for value in loaded], dim=1)
    assert torch.equal(layer.full_proj_weight.data, want)


def test_lookup_norms_load_into_their_heads_lanes(monkeypatch):
    """This rank's heads' lookup norms fill their `head_dim` lanes of the
    flat weight in turn; every head's fill the gathered rows' weight."""
    from vllm_torchtpu.models.hy_v4_flash import engram

    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: 1)
    config = SimpleNamespace(
        hidden_size=8,
        hc_mult=2,
        engram_n_embed_per_ngram=6,
        engram_n_head_per_ngram=2,
        rms_norm_eps=1e-6,
    )
    layer = engram.FlashEngram(config, [5, 9, 3, 7], "engram", tiles=1)
    norms = torch.randn(4, 3, generator=torch.Generator().manual_seed(0)).bfloat16()
    kept = [
        layer.load_weight(f"lookup_per_head_norms.{h}.weight", norms[h])
        for h in range(4)
    ]
    assert kept == [True] * 4
    assert torch.equal(layer.lookup_norm_weight.data, norms[2:].flatten())
    assert torch.equal(layer.full_lookup_norm_weight.data, norms.flatten())


def test_uneven_head_splits_keep_the_reduced_projection(monkeypatch):
    """Ranks with different head counts cannot gather equal rows: only this
    rank's heads are kept."""
    from vllm_torchtpu.models.hy_v4_flash import engram

    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: 0)
    config = SimpleNamespace(
        hidden_size=8,
        hc_mult=2,
        engram_n_embed_per_ngram=6,
        engram_n_head_per_ngram=2,
        rms_norm_eps=1e-6,
    )
    # Heads 0..2 on rank 0, head 3 on rank 1.
    layer = engram.FlashEngram(config, [5, 5, 5, 20], "engram", tiles=1)
    assert layer.local_width == 9 and not layer.gathers
    assert not hasattr(layer, "full_proj_weight")
    norm = torch.ones(3).bfloat16()
    assert not layer.load_weight("lookup_per_head_norms.3.weight", norm)


def _gather_config():
    return SimpleNamespace(
        hidden_size=128,
        hc_mult=2,
        engram_n_embed_per_ngram=192,
        engram_n_head_per_ngram=2,
        rms_norm_eps=1e-6,
    )


@pytest.mark.parametrize("tokens", [64, 256])
def test_large_steps_gather_the_rows_instead_of_reducing_the_projection(
    monkeypatch, tokens
):
    from vllm_torchtpu.models.hy_v4_flash import engram

    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: 1)
    calls = []

    def gather(x, dim):
        calls.append(("gather", dim))
        return torch.cat([torch.zeros_like(x), x], dim)

    def reduce(x):
        calls.append(("reduce",))
        return x

    monkeypatch.setattr(engram, "tensor_model_parallel_all_gather", gather)
    monkeypatch.setattr(engram, "tensor_model_parallel_all_reduce", reduce)
    layer = engram.FlashEngram(_gather_config(), [5, 9, 3, 7], "engram", tiles=1)
    projected = []

    def op(side):
        def project(rows, *weights):
            projected.append((side, rows, weights))
            return rows.new_zeros(rows.shape[0], weights[1].shape[1])

        return project

    layer._local_project_op = op("local")
    layer._gathered_project_op = op("gathered")
    layer._update_op = lambda *args: None
    out = torch.zeros(tokens, 128, dtype=torch.bfloat16)
    norm = torch.nn.RMSNorm(128, dtype=torch.bfloat16)
    pending = (out, torch.zeros(tokens, 2), norm)
    rows = torch.ones(tokens, layer.local_width, dtype=torch.bfloat16)
    layer.update(
        torch.zeros(tokens, 256, dtype=torch.bfloat16), pending, rows, out[:, :1]
    )

    ((side, rows, weights),) = projected
    if tokens >= engram.GATHER_TOKENS:
        assert (side, calls) == ("gathered", [("gather", -1)])
        width = layer.total_width
    else:
        assert (side, calls) == ("local", [("reduce",)])
        width = layer.local_width
    assert rows.shape == (tokens, width)
    # Either side takes both projections' weights and the rank's columns in
    # one order: the traces of all token counts take the same inputs.
    norm, weight, bias, full_norm, full_weight, full_bias, indices, columns = weights
    assert weight is layer.proj_weight and full_weight is layer.full_proj_weight
    assert columns is layer.own_columns
    assert torch.equal(bias[0], layer.proj_bias)
    # The bias of the whole projection: on every rank, not only rank 0's.
    assert torch.equal(full_bias[0], layer.full_proj_bias)
    assert (norm.shape[-1], full_norm.shape[-1]) == (
        layer.local_width,
        layer.total_width,
    )
    assert indices.tolist() == [0, 0, 0, 0]


def test_split_streams_reduce_scatter_the_rows_in_their_ranks_columns(monkeypatch):
    # Rank 1 of 2: its rows in the second half of the columns, zeros in the
    # first, so the sum over the ranks is every rank's rows side by side.
    from vllm_torchtpu.models.hy_v4_flash import engram

    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: 1)
    scattered = []

    def reduce(x):
        scattered.append(x)
        return x[: x.shape[0] // 2]

    monkeypatch.setattr(engram.seqpar, "active", lambda: True)
    monkeypatch.setattr(engram.seqpar, "reduce", reduce)
    monkeypatch.setattr(engram.seqpar, "take", lambda x: x[: x.shape[0] // 2])
    layer = engram.FlashEngram(_gather_config(), [5, 9, 3, 7], "engram", tiles=1)
    projected = []

    def project(rows, *weights):
        projected.append(rows)
        return rows.new_zeros(rows.shape[0], weights[1].shape[1])

    layer._gathered_project_op = project
    layer._update_op = lambda *args: None
    tokens, width = 256, layer.local_width
    out = torch.zeros(tokens, 128, dtype=torch.bfloat16)
    norm = torch.nn.RMSNorm(128, dtype=torch.bfloat16)
    pending = (out, torch.zeros(tokens, 2), norm)
    rows = torch.arange(1, tokens * width + 1, dtype=torch.float32).reshape(
        tokens, width
    )
    rows = (rows % 251 + 1).bfloat16()
    layer.update(
        torch.zeros(tokens, 256, dtype=torch.bfloat16), pending, rows, out[:, :1]
    )

    ((full,),) = [scattered]
    assert full.shape == (tokens, 2 * width)
    assert torch.equal(full[:, width:], rows) and not full[:, :width].any()
    ((got,),) = [projected]
    assert got.shape == (tokens // 2, 2 * width)


@pytest.mark.tpu_test
def test_gathered_projection_matches_the_reduced_one(monkeypatch):
    """Each rank's projection of every head's rows with the whole weights is
    the sum of the ranks' projections of their own heads' rows."""
    from vllm_torchtpu.models.hy_v4_flash import engram

    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: 2)
    config = _gather_config()
    gen = torch.Generator().manual_seed(0)
    weights = {}
    for family in ("key_projs.0", "key_projs.1", "value_proj"):
        weights[f"{family}.weight"] = torch.randn(128, 384, generator=gen) * 0.05
        weights[f"{family}.bias"] = torch.randn(128, generator=gen)
    for head in range(4):
        weights[f"lookup_per_head_norms.{head}.weight"] = 1 + torch.rand(
            96, generator=gen
        )
    layers = []
    for rank in (0, 1):
        monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda r=rank: r)
        layer = engram.FlashEngram(config, [5, 9, 3, 7], "engram", tiles=1)
        for name, value in weights.items():
            layer.load_weight(name, value.bfloat16())
        layers.append(layer)
    rows = torch.randn(64, 384, generator=gen).bfloat16()
    indices = torch.zeros(4, dtype=torch.int32).to("tpu")

    def project(op, layer, rows):
        args = (
            rows,
            layer.lookup_norm_weight.data[None],
            layer.proj_weight.data,
            layer.proj_bias.data[None],
            layer.full_lookup_norm_weight.data[None],
            layer.full_proj_weight.data,
            layer.full_proj_bias.data[None],
        )
        columns = layer.own_columns.to("tpu")
        return op(*(x.to("tpu") for x in args), indices, columns).cpu()

    reduced = sum(
        project(
            layer._local_project_op, layer, rows[:, 192 * rank : 192 * (rank + 1)]
        ).float()
        for rank, layer in enumerate(layers)
    )
    for layer in layers:
        gathered = project(layer._gathered_project_op, layer, rows)
        # One bf16 rounding of the whole sum against one per rank.
        torch.testing.assert_close(gathered.float(), reduced, rtol=1 / 64, atol=0.05)


def test_engram_ops_take_the_banked_stacks_and_the_layers_indices(monkeypatch):
    from vllm_torchtpu.models.hy_v4_flash import engram
    from vllm_torchtpu.models.hy_v4_flash.param_bank import bank_small_tensors

    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(engram, "tensor_model_parallel_all_reduce", lambda x: x)
    config = SimpleNamespace(
        hidden_size=128,
        hc_mult=2,
        engram_n_embed_per_ngram=192,
        engram_n_head_per_ngram=2,
        rms_norm_eps=1e-6,
    )

    class Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.engram = engram.FlashEngram(config, [5, 9], "engram", tiles=1)
            self.norm = torch.nn.RMSNorm(128, dtype=torch.bfloat16)

    root = torch.nn.Module()
    root.layers = torch.nn.ModuleList(Layer() for _ in range(3))
    generator = torch.Generator().manual_seed(0)
    for param in root.parameters():
        param.data.normal_(generator=generator)
    layer = root.layers[2].engram
    names = (
        "lookup_norm_weight",
        "proj_bias",
        "key_norm_weight",
        "query_norm_weight",
        "hc_scale_weight",
        "unified_pre_gamma",
    )
    want = [getattr(layer, name).clone() for name in names]
    out_norm_weight = root.layers[1].norm.weight.clone()
    bank_small_tensors(root)

    calls = []
    layer._project_op = lambda *args: calls.append(args) or "proj"
    layer._update_op = lambda *args: calls.append(args)
    hidden = torch.zeros(4, 2 * 128, dtype=torch.bfloat16)
    out = torch.zeros(4, 128, dtype=torch.bfloat16)
    pending = (out, torch.zeros(4, 2), root.layers[1].norm)
    layer.update(hidden, pending, torch.zeros(4, 192, dtype=torch.bfloat16), out[:, :1])

    (_, lookup, weight, bias, project_at), update = calls
    out_stack, proj, _, *stacks, update_at = update[3:]
    assert weight is layer.proj_weight and proj == "proj"
    # Whole stacks of the three layers' copies (the lookup norms as rows of
    # this chip's heads' lanes).
    stacks = [lookup, bias, *stacks]
    shapes = [(3, 192), (3, 3, 128), (3, 2, 128), (3, 2, 128), (3, 2, 128), (3, 128)]
    assert [tuple(s.shape) for s in stacks] == shapes
    indices = torch.cat([project_at, update_at[1:]])
    assert project_at.dtype == update_at.dtype == torch.int32
    for stack, index, value in zip(stacks, indices, want):
        assert torch.equal(stack[index], value)
    assert out_stack.shape == (3, 128)
    assert torch.equal(out_stack[update_at[0]], out_norm_weight)


def _gated_update_reference(hidden, proj, live, key_norm, query_norm, gamma, scales):
    """Upstream `_gated_update_kernel`, one (token, channel) at a time."""
    eps = torch.finfo(torch.float32).eps
    dim = hidden.shape[-1]
    hc = hidden.shape[1]
    out = hidden.clone()
    for t in range(hidden.shape[0]):
        if not live[t]:
            continue
        value = proj[t, hc].float()
        signal = gamma.float() * value * torch.rsqrt((value * value).sum() / dim + eps)
        for c in range(hc):
            query = hidden[t, c].float()
            key = proj[t, c].float()
            key = key * torch.rsqrt((key * key).sum() / dim + eps) * key_norm[c].float()
            key = key.bfloat16()
            normed = query * torch.rsqrt((query * query).sum() / dim + eps)
            normed = (normed * query_norm[c].float()).bfloat16()
            products = (key.float() * normed.float()).bfloat16()
            dot = products.float().sum().bfloat16().float()
            dot = (dot * (1.0 / dim**0.5)).bfloat16().float()
            magnitude = dot.abs().clamp_min(1e-6).sqrt().bfloat16().float()
            gate = torch.sigmoid(torch.sign(dot) * magnitude).bfloat16().float()
            update = ((gate + scales[c].float()) * signal).bfloat16().float()
            out[t, c] = (query + update).bfloat16()
    return out


@pytest.mark.tpu_test
def test_gated_update_matches_reference():
    from unittest import mock

    from vllm_torchtpu.models.hy_v4_flash import engram as engram_module

    config = SimpleNamespace(
        hidden_size=256,
        hc_mult=4,
        engram_n_embed_per_ngram=192,
        engram_n_head_per_ngram=2,
        rms_norm_eps=1e-6,
    )
    sizes = [11, 13, 17, 19]
    with (
        mock.patch.object(
            engram_module, "get_tensor_model_parallel_world_size", return_value=1
        ),
        mock.patch.object(
            engram_module, "get_tensor_model_parallel_rank", return_value=0
        ),
        mock.patch.object(
            engram_module, "tensor_model_parallel_all_reduce", side_effect=lambda x: x
        ),
    ):
        layer = engram_module.FlashEngram(config, sizes, "engram", tiles=2)
        generator = torch.Generator().manual_seed(0)
        for param in layer.parameters():
            param.data.normal_(generator=generator)
        hidden = torch.randn(16, 4, 256, generator=generator).bfloat16()
        rows = torch.randn(16, layer.local_width, generator=generator).bfloat16()
        live = torch.rand(16, generator=generator) < 0.7
        # No block output pending: a zero output with zero post gates.
        pending = (
            torch.zeros(16, 256, dtype=torch.bfloat16),
            torch.zeros(16, 4),
            torch.nn.RMSNorm(256, dtype=torch.bfloat16),
        )
        params = {name: p.data.clone() for name, p in layer.named_parameters()}
        layer.to("tpu")
        out = layer.update(
            hidden.flatten(1).to("tpu"),
            tuple(x.to("tpu") for x in pending),
            rows.to("tpu"),
            live.to(torch.bfloat16).view(-1, 1).to("tpu"),
        )
    out = out.cpu().view(16, 4, 256)

    # The projection input: per-head RMS-normalized rows (upstream lookup_norm).
    eps = torch.finfo(torch.float32).eps
    x = rows.view(16, -1, layer.head_dim).float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    lookup_norm = params["lookup_norm_weight"].view(-1, layer.head_dim)
    x = (x * lookup_norm.float()).bfloat16().view(16, -1)
    proj = torch.nn.functional.linear(
        x, params["proj_weight"].T, params["proj_bias"].flatten()
    ).view(16, 5, 256)
    expected = _gated_update_reference(
        hidden,
        proj,
        live,
        params["key_norm_weight"],
        params["query_norm_weight"],
        params["unified_pre_gamma"],
        params["hc_scale_weight"],
    )
    # The kernels sum in another order: a value or a gate a bf16 step apart.
    torch.testing.assert_close(out.float(), expected.float(), rtol=2 / 128, atol=2e-2)


# Hy4-Flash's DSA layers: the ones whose KV compaction makes SparseCore calls.
_DSA_LAYERS = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)


@pytest.mark.parametrize(
    "index, barriers, expected",
    [
        # No compaction: at the input of the layer two ahead.
        (11, (), (9, False)),
        (1, (), (0, False)),
        # A compacting layer in between: after its attention.
        (11, _DSA_LAYERS, (9, True)),
        (31, _DSA_LAYERS, (29, True)),
        (1, _DSA_LAYERS, (0, True)),
        (6, (4, 5), (5, True)),
        # None in between: unchanged.
        (21, _DSA_LAYERS, (19, False)),
    ],
)
def test_gather_starts_after_the_last_compacting_attention(index, barriers, expected):
    assert engram_gather_start(index, barriers) == expected


@pytest.mark.parametrize(
    "index, barriers, expected",
    [
        # After the attention of the layer right before: half the heads from
        # the input two layers ahead (layer 0's: the step's start).
        (1, _DSA_LAYERS, [((0, False), slice(0, 1)), ((0, True), slice(1, 2))]),
        (6, (4, 5), [((4, False), slice(0, 1)), ((5, True), slice(1, 2))]),
        # A whole layer or more after the barrier: one read.
        (11, _DSA_LAYERS, [((9, True), slice(0, 2))]),
        (21, _DSA_LAYERS, [((19, False), slice(0, 2))]),
        (1, (), [((0, False), slice(0, 2))]),
    ],
)
def test_gather_splits_heads_when_one_mlp_is_left_to_hide_it(index, barriers, expected):
    assert engram_gather_parts(index, barriers, 2) == expected
    assert engram_gather_parts(index, barriers, 1)[0][1] == slice(0, 1)


def test_layer_hands_the_attention_output_to_after_attention():
    calls = []
    attn_out = torch.full((2, 4), 7.0)

    class Recorder:
        output_norm = None

        def __init__(self, name, out=None):
            self.name, self.out = name, out

        def __call__(self, *args, **kwargs):
            calls.append(self.name)
            return self.out

        def mix(self, hidden, norm, pending):
            calls.append(self.name)
            return hidden, attn_out, None

    layer = SimpleNamespace(
        engram_layer=None,
        input_layernorm=None,
        post_attention_layernorm=None,
        hc_attn_layer=Recorder("attn mix"),
        self_attn=Recorder("attention", attn_out),
        hc_mlp_layer=Recorder("mlp mix"),
        mlp=Recorder("mlp"),
    )

    def after(x):
        calls.append("after")
        assert x is attn_out

    FlashDecoderLayer.forward(layer, None, torch.zeros(2, 4), ([], None), None, after)
    assert calls == ["attn mix", "attention", "after", "mlp mix", "mlp"]
