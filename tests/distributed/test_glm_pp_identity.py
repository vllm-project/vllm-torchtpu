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
"""PP x DCP stage pages rebuilt as a TP = DCP identity producer's decode-rank pages."""

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer.raiden import pp_identity as ppi


def _owner(t, interleave, dcp):
    """(rank, local position) of token ``t`` under vLLM's DCP slot mapping."""
    local = (t // (interleave * dcp)) * interleave + t % interleave
    return (t // interleave) % dcp, local


def _write(page, tag, slot, data, tokens_per_row):
    """Writes one token the way the cache writers place it, per class."""
    if tag == "nope":
        page[slot] = data
    elif tag == "rope":
        words = data.shape[0]
        row, col = divmod(slot, tokens_per_row)
        page[row, col * words : (col + 1) * words] = data
    else:
        page[..., slot] = data.reshape(page.shape[:-1])


class _Geometry:
    def __init__(self, page_tokens, nope_words, rope_words, idx_rows):
        self.page_tokens = page_tokens
        self.rope_tpr = 8
        self.shapes = {
            "nope": (page_tokens, nope_words),
            "rope": (page_tokens // self.rope_tpr, rope_words * self.rope_tpr),
            "idx": (idx_rows, 4, page_tokens),
        }
        self.dtypes = {"nope": torch.int32, "rope": torch.int32, "idx": torch.uint8}
        self.token_elems = {
            "nope": nope_words,
            "rope": rope_words,
            "idx": idx_rows * 4,
        }


# Real j-83aa632f geometry: SC nope [256, 128] u32, packed rope [32, 128] u32,
# SEQ_ALONG_LANE indexer [33, 4, 256] u8.
REAL = _Geometry(256, 128, 16, 33)
SMALL = _Geometry(16, 4, 2, 3)


def _model(num_layers, indexer_layers):
    """Layer names of a GLM-like model whose last layer is the MTP drafter."""
    names = {}
    for i in range(num_layers):
        names[f"model.layers.{i}.self_attn.attn"] = ("nope", "rope")
        if i in indexer_layers:
            names[f"model.layers.{i}.self_attn.indexer.k_cache"] = "idx"
    return names


def _token_data(geo, layers, num_tokens, seed):
    """Synthetic per-token KV for every layer and class, never zero."""
    gen = np.random.default_rng(seed)
    data = {}
    for name, kinds in layers.items():
        for kind in kinds if isinstance(kinds, tuple) else (kinds,):
            hi = 255 if kind == "idx" else 2**31 - 1
            data[name, kind] = gen.integers(1, hi, (num_tokens, geo.token_elems[kind]))
    return data


def _rank_pages(geo, data, name, kind, num_tokens, interleave, dcp, rank, poison, seed):
    """The request's pages on one DCP rank, read through a shuffled block table."""
    num_pages = ppi.request_pages(num_tokens, geo.page_tokens, dcp)
    pool_blocks = num_pages + 3
    pool = torch.full((pool_blocks, *geo.shapes[kind]), poison, dtype=geo.dtypes[kind])
    block_ids = torch.randperm(
        pool_blocks, generator=torch.Generator().manual_seed(seed)
    )
    block_ids = block_ids[:num_pages]
    for t in range(num_tokens):
        owner, pos = _owner(t, interleave, dcp)
        if owner != rank:
            continue
        page, slot = divmod(pos, geo.page_tokens)
        values = torch.from_numpy(data[name, kind][t]).to(geo.dtypes[kind])
        _write(pool[block_ids[page]], kind, slot, values, geo.rope_tpr)
    return pool[block_ids]


def _layer_pages(
    geo, layers, data, num_tokens, interleave, dcp, rank, poison=0, seed=0
):
    out = {}
    for i, (name, kinds) in enumerate(layers.items()):
        args = (num_tokens, interleave, dcp, rank, poison, seed + i)
        if isinstance(kinds, tuple):
            out[name] = tuple(_rank_pages(geo, data, name, k, *args) for k in kinds)
        else:
            out[name] = _rank_pages(geo, data, name, kinds, *args)
    return out


def _tags(geo):
    """Pool tag of each test class."""
    return {"nope": "mla.nope", "rope": "mla.rope", "idx": "dsa.idx"}


def _bytes(tensor):
    return tensor.contiguous().view(torch.uint8)


def _assert_identical(got, want):
    assert list(got) == list(want)
    for name in want:
        g = got[name] if isinstance(got[name], tuple) else (got[name],)
        w = want[name] if isinstance(want[name], tuple) else (want[name],)
        for a, b in zip(g, w, strict=True):
            assert a.shape == b.shape and a.dtype == b.dtype, name
            assert torch.equal(_bytes(a), _bytes(b)), name


def _stage_layers(layers, split):
    names = list(layers)
    out, start = [], 0
    for count in split:
        out.append({n: layers[n] for n in names[start : start + count]})
        start += count
    return out


def _emulate(geo, layers, split, num_tokens, interleave, stage_dcp, poison=0):
    """Every decode rank's pages built by the PP stages, keyed by unit."""
    data = _token_data(geo, layers, num_tokens, seed=num_tokens)
    stages = _stage_layers(layers, split)
    units = {}
    for stage, stage_names in enumerate(stages):
        for d in range(stage_dcp):
            pages = _layer_pages(
                geo,
                stage_names,
                data,
                num_tokens,
                interleave,
                stage_dcp,
                d,
                poison=poison,
                seed=100 * stage + d,
            )
            for unit_stage in range(len(split)):
                u = ppi.emulated_unit(unit_stage, d, stage_dcp)
                units.setdefault(u, []).append(
                    ppi.build_decode_rank_layers(
                        pages,
                        num_tokens=num_tokens,
                        page_tokens=geo.page_tokens,
                        interleave=interleave,
                        src_dcp=stage_dcp,
                        src_rank=d,
                        dst_dcp=len(split) * stage_dcp,
                        dst_rank=u,
                    )
                )
    return data, {u: ppi.merge_stage_layers(parts) for u, parts in units.items()}


def _reference(geo, layers, data, num_tokens, interleave, dst_dcp, rank):
    """What a TP = DCP identity producer's rank ``rank`` ships: its request pages."""
    ref = _layer_pages(
        geo, layers, data, num_tokens, interleave, dst_dcp, rank, seed=7 + rank
    )
    return {name: ref[name] for name in sorted(ref)}


# 13 layers: names past 10 sort before 2, and layer 12 is the MTP drafter.
_LAYERS = _model(13, indexer_layers={0, 3, 7, 12})
_SPLIT = (4, 4, 4, 5)  # entries of _LAYERS (attn + indexer caches) per stage


@pytest.mark.parametrize(
    "num_tokens", [1, 3, 4, 5, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1000]
)
def test_every_unit_matches_the_identity_producer(num_tokens):
    geo, interleave, stage_dcp = SMALL, 4, 2
    assert sum(_SPLIT) == len(_LAYERS)
    data, units = _emulate(geo, _LAYERS, _SPLIT, num_tokens, interleave, stage_dcp)
    assert sorted(units) == list(range(8))
    for u, got in units.items():
        _assert_identical(
            got, _reference(geo, _LAYERS, data, num_tokens, interleave, 8, u)
        )


@pytest.mark.parametrize("num_tokens", [1, 2047, 2048, 2049, 4500])
def test_real_page_geometry_matches_the_identity_producer(num_tokens):
    layers = _model(3, indexer_layers={0, 2})  # layer 2 plays the MTP drafter
    data, units = _emulate(REAL, layers, (2, 1, 1, 1), num_tokens, 4, 2)
    for u in (0, 3, 6, 7):
        _assert_identical(units[u], _reference(REAL, layers, data, num_tokens, 4, 8, u))
    nope, rope = units[0]["model.layers.0.self_attn.attn"]
    idx = units[0]["model.layers.0.self_attn.indexer.k_cache"]
    pages = -(-num_tokens // 2048)
    assert tuple(nope.shape) == (pages, 256, 128)
    assert tuple(rope.shape) == (pages, 32, 128)
    assert tuple(idx.shape) == (pages, 33, 4, 256)


@pytest.mark.parametrize("num_tokens", [5, 63, 100, 127, 129, 600, 1023])
def test_stale_stage_slots_never_reach_the_decode(num_tokens):
    geo = SMALL
    data, units = _emulate(geo, _LAYERS, _SPLIT, num_tokens, 4, 2, poison=0x5A)
    for u, got in units.items():
        _assert_identical(got, _reference(geo, _LAYERS, data, num_tokens, 4, 8, u))


@pytest.mark.parametrize("num_tokens", [1, 7, 8, 9, 63, 64, 65, 1000])
@pytest.mark.parametrize("src_dcp,dst_dcp", [(2, 8), (4, 8), (1, 4), (2, 2)])
def test_token_map_matches_the_slot_mapping(num_tokens, src_dcp, dst_dcp):
    interleave = 4
    for r in range(dst_dcp):
        dst_pos, src_pos = ppi.decode_rank_token_map(
            num_tokens,
            interleave=interleave,
            src_dcp=src_dcp,
            src_rank=r % src_dcp,
            dst_dcp=dst_dcp,
            dst_rank=r,
        )
        want = []
        for t in range(num_tokens):
            owner, pos = _owner(t, interleave, dst_dcp)
            if owner == r:
                s_owner, s_pos = _owner(t, interleave, src_dcp)
                assert s_owner == r % src_dcp
                want.append((pos, s_pos))
        assert list(zip(dst_pos.tolist(), src_pos.tolist(), strict=True)) == want
        assert ppi.local_token_count(num_tokens, interleave, dst_dcp, r) == len(want)


def test_pages_round_trip_through_tokens():
    for kind, tag in _tags(REAL).items():
        pages = torch.randint(0, 200, (3, *REAL.shapes[kind])).to(REAL.dtypes[kind])
        tokens = ppi.pages_to_tokens(pages, tag, 256)
        assert tokens.shape[0] == 3 * 256
        back = ppi.tokens_to_pages(tokens, tag, 256, REAL.shapes[kind])
        assert torch.equal(back, pages)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (dict(dst_rank=3), "not held by stage rank"),
        (dict(dst_dcp=6, dst_rank=2), "multiple of src_dcp"),
        (dict(num_tokens=0), "must be positive"),
    ],
)
def test_token_map_fails_closed(kwargs, message):
    args = dict(
        num_tokens=100, interleave=4, src_dcp=4, src_rank=0, dst_dcp=8, dst_rank=4
    )
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        ppi.decode_rank_token_map(**args)


def test_builder_refuses_unknown_layouts_and_short_inputs():
    with pytest.raises(ValueError, match="no decode-rank page layout"):
        ppi.pages_to_tokens(torch.zeros(1, 4, 4, 16), "dsa.idx", 256)
    with pytest.raises(ValueError, match="expected 2 source pages"):
        ppi.build_decode_rank_pages(
            torch.zeros(1, 16, 4, dtype=torch.int32),
            tag="mla.nope",
            num_tokens=40,
            page_tokens=16,
            interleave=4,
            src_dcp=2,
            src_rank=0,
            dst_dcp=8,
            dst_rank=0,
        )


def test_two_stages_cannot_claim_one_layer():
    with pytest.raises(ValueError, match="held by two stages"):
        ppi.merge_stage_layers([{"a": 1}, {"a": 2}])
