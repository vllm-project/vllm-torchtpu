# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The megakernel aggregate role: selection, row split, loader sharing (Kimi-K3
and Kimi-K3.1), the shared pools and index-key cache, the EP8 prefill MoE
layout, caching."""

import json
import types

import numpy as np
import pytest
import torch

from vllm_torchtpu.megakernel import backend
from vllm_torchtpu.megakernel.config import MegakernelEngineConfig
from vllm_torchtpu.megakernel.kimi_k3 import aggregate as aggregate_module
from vllm_torchtpu.megakernel.kimi_k3 import pools
from vllm_torchtpu.megakernel.kimi_k3 import program as k3
from vllm_torchtpu.megakernel.kimi_k3.aggregate import (
    KimiAggregate,
    role_config,
    split_rows,
)
from vllm_torchtpu.megakernel.kimi_k3.config import KernelConfig
from vllm_torchtpu.megakernel.kimi_k3.kernels import rank_loader
from vllm_torchtpu.megakernel.program import RequestInput

pytestmark = pytest.mark.cpu_test


def _vllm_config(kv_role=None, extra=None):
    kv = None
    if kv_role is not None:
        kv = types.SimpleNamespace(
            is_kv_producer=kv_role in ("kv_producer", "kv_both"),
            is_kv_consumer=kv_role in ("kv_consumer", "kv_both"),
        )
    return types.SimpleNamespace(
        load_config=types.SimpleNamespace(
            load_format="megakernel",
            model_loader_extra_config=extra or {"presharded": "/p"},
        ),
        kv_transfer_config=kv,
        model_config=None,
        speculative_config=None,
    )


@pytest.mark.parametrize(
    "kv_role, expected",
    [(None, "aggregate"), ("kv_producer", "prefill"), ("kv_consumer", "decode")],
)
def test_role_selection(kv_role, expected):
    assert backend.role(_vllm_config(kv_role)) == expected


def test_role_rejects_kv_both_and_unknown_aggregate_keys():
    with pytest.raises(ValueError, match="one role of a P/D pair"):
        backend.role(_vllm_config("kv_both"))
    with pytest.raises(ValueError, match="aggregate role"):
        backend.role(_vllm_config(None, {"presharded": "/p", "draft": "/d"}))
    config = _vllm_config(
        None, {"presharded": "/p", "synthetic_acceptance_lengths": {"7": 3.78}}
    )
    assert backend.synthetic_acceptance_lengths(config) == {7: 3.78}
    assert backend.attention_dp(config) == 1
    assert backend.draft(config) is None


def test_narrow_passes_default_on_attention_dp2_decoders():
    dp2 = {"presharded": "/p", "attention_dp": 2}
    shapes = backend.routed_expert_narrow_shapes
    assert shapes(_vllm_config("kv_consumer", dp2)) == backend.DEFAULT_NARROW_SHAPES
    # an empty list turns them off, a list picks the shapes
    assert (
        shapes(_vllm_config("kv_consumer", {**dp2, "routed_expert_narrow_shapes": []}))
        == ()
    )
    picked = {**dp2, "routed_expert_narrow_shapes": [[32, 4]]}
    assert shapes(_vllm_config("kv_consumer", picked)) == ((32, 4),)
    # no default without attention DP2 or the routed stream, nor for the other roles
    assert shapes(_vllm_config("kv_consumer")) == ()
    loop = {**dp2, "routed_expert_fp8_activations": False}
    assert shapes(_vllm_config("kv_consumer", loop)) == ()
    assert shapes(_vllm_config("kv_producer")) == ()
    assert shapes(_vllm_config(None)) == ()


def test_routed_expert_fp8_activations_loader_key():
    off = {"presharded": "/p", "routed_expert_fp8_activations": False}
    assert backend.routed_expert_fp8_activations(_vllm_config("kv_consumer"))
    assert not backend.routed_expert_fp8_activations(_vllm_config("kv_consumer", off))
    # the prefill role holds its own experts and the aggregate engine always
    # keeps Kimi's expert loop: neither takes the key
    with pytest.raises(ValueError, match="prefill role"):
        backend.presharded(_vllm_config("kv_producer", off))
    with pytest.raises(ValueError, match="aggregate role"):
        backend.role(_vllm_config(None, off))
    assert backend.routed_expert_fp8_activations(_vllm_config("kv_producer"))
    # the removed bf16 option is no longer a key
    with pytest.raises(ValueError, match="decode role"):
        backend.presharded(
            _vllm_config(
                "kv_consumer",
                {"presharded": "/p", "routed_expert_bf16_activations": True},
            )
        )


def test_backend_not_selected():
    config = _vllm_config()
    config.load_config.load_format = "auto"
    assert backend.role(config) is None


def _engine_config(**overrides):
    values = dict(
        role="aggregate",
        tensor_parallel_size=32,
        decode_context_parallel_size=32,
        block_size=512,
        kv_cache_dtype="fp8",
        max_num_seqs=4,
        max_model_len=1 << 20,
        max_num_batched_tokens=8256,
        num_speculative_tokens=7,
        num_speculative_tokens_per_batch_size=((1, 1, 7), (2, 4, 3)),
    )
    values.update(overrides)
    return MegakernelEngineConfig(**values)


def test_aggregate_capabilities_and_role_configs():
    config = _engine_config()
    caps = k3.capabilities(config)
    assert caps.roles == frozenset({"prefill", "decode"})
    assert caps.speculation == "dspark" and caps.num_speculative_tokens == 7
    assert caps.page_aligned_chunks and caps.block_copies
    assert caps.max_step_tokens == 8256
    prefill = role_config(config, "prefill")
    assert prefill.role == "prefill" and prefill.max_num_batched_tokens == 8192
    assert prefill.num_speculative_tokens == 0
    k3.check(prefill)
    decode = role_config(config, "decode")
    assert decode.role == "decode" and decode.num_speculative_tokens == 7
    k3.check(decode)
    with pytest.raises(NotImplementedError, match="decode-only"):
        k3.check(_engine_config(mamba_ssm_cache_dtype="bfloat16"))
    with pytest.raises(NotImplementedError, match="async"):
        k3.check(_engine_config(async_scheduling=False))


def test_capabilities_name_the_dsa_top_k():
    from vllm_torchtpu.megakernel.kimi_k3.dsa import DsaConfig

    assert k3.capabilities(_engine_config()).attention_topk is None
    config = _engine_config(dsa=DsaConfig(), presharded_indexer=True)
    assert k3.capabilities(config).attention_topk == 2048


def _row(req_id, computed, scheduled, num_tokens, prompt):
    return RequestInput(
        req_id=req_id,
        computed=computed,
        scheduled=scheduled,
        token_ids=np.arange(num_tokens + 8, dtype=np.int32),
        num_tokens=num_tokens,
        num_prompt_tokens=prompt,
        block_tables=(np.zeros(4, np.int32),),
    )


def _key(row):
    return (row.computed, row.scheduled, row.num_tokens, row.num_prompt_tokens)


def test_split_rows():
    rows = [
        _row("chunk", 0, 4096, 6000, 6000),  # a prompt chunk
        _row("last", 4096, 1904, 6000, 6000),  # the prompt's last chunk
        _row("decoding", 7000, 8, 7001, 6000),  # verify of 7 drafts
        _row("idle", 7000, 0, 7001, 6000),  # not scheduled
        _row("hit", 5999, 1, 6000, 6000),  # cached up to the last token
        _row("restarted", 0, 6500, 6500, 6000),  # preempted, recomputing
        _row("to_last", 0, 5999, 6000, 6000),  # a chunk ending at the last token
    ]
    prefill, decode = split_rows(rows, {"decoding", "idle", "restarted"})
    assert [_key(r) for r in prefill] == [
        (0, 4096, 5999, 5999),
        (4096, 1903, 5999, 5999),
        (7000, 0, 7001, 6000),
        (7000, 0, 7001, 6000),
        (5999, 0, 5999, 5999),
        (0, 6499, 6499, 6499),
        (0, 5999, 5999, 5999),
    ]
    assert [_key(r) for r in decode] == [
        (0, 0, 6000, 6000),
        (5999, 1, 6000, 6000),
        (7000, 8, 7001, 6000),
        (7000, 0, 7001, 6000),
        (5999, 1, 6000, 6000),
        (6499, 1, 6500, 6000),
        (0, 0, 6000, 6000),
    ]
    assert [r.req_id for r in prefill] == [r.req_id for r in rows]


# Small stand-ins with each family's rank (MLA: [layers, rows, columns], the
# axes Kimi-K3.1's indexer columns join).
_MLA_SHAPES = {
    "m_qa": (2, 16, 8),
    "m_qb": (2, 8, 24),
    "m_ka": (2, 16, 576),
    "m_kb": (2, 4, 24),
    "m_gate": (2, 16, 24),
    "m_qnorm": (2, 1, 8),
    "m_knorm": (2, 1, 512),
}


def _write_preshard(root, rank):
    path = root / f"rank{rank:02d}"
    path.mkdir(parents=True)
    families, blob, offset = {}, [], 0
    dense = {
        name: (2, 3) for name in rank_loader.PREFILL_IO + rank_loader.PREFILL_COMMON
    }
    dense.update({name: (2, 3) for name in rank_loader.PREFILL_KDA})
    dense.update(_MLA_SHAPES)
    dense.update({name: (2, 3) for name in rank_loader.PREFILL_MOE_DENSE})
    dense.update(k_o=(2, 768, 3), m_o=(2, 768, 3))
    for name, shape in dense.items():
        value = np.full(shape, rank, np.float32)
        families[name] = {
            "file": "dense.bin",
            "offset": offset,
            "shape": list(shape),
            "dtype": "float32",
        }
        blob.append(value.tobytes())
        offset += value.nbytes
    (path / "dense.bin").write_bytes(b"".join(blob))
    for name in rank_loader.EXPERT_FAMILIES:
        value = np.full((2, 4, 4), rank, np.uint8)
        (path / f"{name}.bin").write_bytes(value.tobytes())
        families[name] = {
            "files": [f"{name}.bin"],
            "layer_ranges": [[0, 2]],
            "shape": [2, 4, 4],
            "dtype": "uint8",
        }
    (path / "index.json").write_text(
        json.dumps({"rank": rank, "layers": 93, "families": families})
    )


def _write_cache(root):
    cache = root / "prefill-sp-cache"
    cache.mkdir()
    families = {}
    for name in (
        "latent_down",
        "latent_up",
        "shared_gu_0",
        "shared_gu_1",
        "shared_down_0",
        "shared_down_1",
    ):
        np.zeros((2, 2), np.float32).tofile(cache / f"{name}.bin")
        families[name] = {"file": f"{name}.bin", "shape": [2, 2], "dtype": "float32"}
    (cache / "layout.json").write_text(json.dumps({"layers": 93, "families": families}))
    return cache


@pytest.fixture
def preshard(tmp_path):
    for rank in range(4):  # rank 0's EP8 group: its EP16 quarters are ranks 0, 2
        _write_preshard(tmp_path, rank)
    return tmp_path, _write_cache(tmp_path)


def _use_config(monkeypatch, **fields):
    monkeypatch.setattr(rank_loader, "_config", lambda: KernelConfig(**fields))


def _base(name):
    return name.partition("@")[0]


def test_prefill_loader_skips_shared_families(monkeypatch, preshard):
    root, cache = preshard
    _use_config(monkeypatch, prefill_expert_parallel=16)
    full = {_base(n) for _, n, _ in rank_loader.iter_prefill_rank(root, cache, 0)}
    _use_config(monkeypatch, prefill_expert_parallel=8)
    skip = frozenset(rank_loader.PREFILL_SHARED)
    left = [
        (g, n) for g, n, _ in rank_loader.iter_prefill_rank(root, cache, 0, skip=skip)
    ]
    assert sorted(n for _, n in left) == sorted(
        ["k_o", "m_o", "latent_down", "latent_up", "shared_gu", "shared_down"]
    )
    assert ("kda", "k_o") in left and ("mla", "m_o") in left
    assert full == set(rank_loader.PREFILL_SHARED) | {n for _, n in left}


def test_prefill_loader_k31_reads_the_decoders_other_mla_families(
    monkeypatch, preshard
):
    root, cache = preshard
    _use_config(monkeypatch, prefill_expert_parallel=8)
    skip = frozenset(rank_loader.prefill_shared_families(True, False))
    left = {n for _, n, _ in rank_loader.iter_prefill_rank(root, cache, 0, skip=skip)}
    assert left == {
        "k_o",
        "m_o",
        "latent_down",
        "latent_up",
        "shared_gu",
        "shared_down",
        *rank_loader.K31_DECODE_ONLY,
    }


def test_prefill_loader_shares_experts_only_at_ep8(monkeypatch, preshard):
    root, cache = preshard
    experts = frozenset(rank_loader.EXPERT_FAMILIES)
    _use_config(monkeypatch, prefill_expert_parallel=16)
    with pytest.raises(ValueError, match="prefill_expert_parallel 8"):
        list(rank_loader.iter_prefill_rank(root, cache, 0, skip=experts))
    _use_config(monkeypatch, prefill_expert_parallel=8)
    with pytest.raises(ValueError, match="prefill_expert_parallel 8"):
        list(rank_loader.iter_prefill_rank(root, cache, 0))
    with pytest.raises(ValueError, match="together"):
        list(
            rank_loader.iter_prefill_rank(root, cache, 0, skip=frozenset({"expert_gu"}))
        )
    with pytest.raises(ValueError, match="cannot be shared"):
        list(
            rank_loader.iter_prefill_rank(
                root, cache, 0, skip=experts | frozenset({"k_o"})
            )
        )
    _use_config(monkeypatch, prefill_expert_parallel=8, mla_sparse_prefill="rows")
    with pytest.raises(ValueError, match="every head"):
        list(
            rank_loader.iter_prefill_rank(
                root, cache, 0, skip=experts | frozenset({"m_kb"})
            )
        )


def test_prefill_shared_families():
    shared = set(rank_loader.PREFILL_SHARED)
    assert set(rank_loader.prefill_shared_families(False, False)) == shared
    assert set(rank_loader.prefill_shared_families(False, True)) == shared - {
        "m_qb",
        "m_kb",
    }
    k31 = set(rank_loader.prefill_shared_families(True, True))
    assert k31 == shared - {"m_ka", "m_qb", "m_kb", "m_qnorm", "m_knorm"}
    assert {"m_qa", "m_gate", "k_projection", "router"} <= k31
    assert set(rank_loader.EXPERT_FAMILIES) <= k31


@pytest.mark.parametrize("k31", [False, True])
def test_shared_families_are_the_decoders_arrays(monkeypatch, preshard, k31):
    """Every family the prefill takes from the decoder has the decoder's shape
    and dtype as loaded; Kimi-K3.1's decoder holds the excluded MLA families
    with its index head (or packed), so they are not shareable."""
    root, cache = preshard
    _use_config(monkeypatch, prefill_expert_parallel=16)
    prefill = {n: v for _, n, v in rank_loader.iter_prefill_rank(root, cache, 0)}
    # the toy pre-shard's experts have no repacked shapes: load the decoder's
    # native experts (expert families are skipped below)
    _use_config(monkeypatch, prefill_expert_parallel=8)
    decode = {
        _base(n): v
        for _, n, v in rank_loader.iter_decode_rank(
            root, 0, synthetic_indexer=("random", 0) if k31 else None
        )
    }
    shared = rank_loader.prefill_shared_families(k31, False)
    for name in shared:
        assert name in decode, name
        if name in rank_loader.EXPERT_FAMILIES:
            continue  # EP8 on the decoder, read as EP16 by a P/D prefill
        assert (decode[name].shape, decode[name].dtype) == (
            prefill[name].shape,
            prefill[name].dtype,
        ), name
    if k31:
        for name in rank_loader.K31_DECODE_ONLY:
            assert name not in decode or decode[name].shape != prefill[name].shape


def test_expert_jobs_are_repacked_unless_the_prefill_shares_experts(monkeypatch):
    monkeypatch.setattr(
        rank_loader.routed_expert_layout,
        "repack_jobs",
        lambda *args: iter([("repacked", 1, None)]),
    )
    rank_dir = types.SimpleNamespace(
        spec=lambda name: {"shape": [1, 2], "dtype": "uint32"},
        expert_parts=lambda name: iter([(f"native:{name}", 1, None)]),
    )
    _use_config(monkeypatch, prefill_expert_parallel=16)
    assert [job[0] for job in rank_loader._expert_jobs(rank_dir)] == ["repacked"]
    _use_config(monkeypatch, prefill_expert_parallel=8)
    assert {job[0] for job in rank_loader._expert_jobs(rank_dir)} == {
        f"native:{name}" for name in rank_loader.EXPERT_FAMILIES
    }


def test_aggregate_hands_the_decoders_tensors_to_the_prefill(monkeypatch):
    weights = {
        name: object() for name in rank_loader.PREFILL_SHARED + ("k_o", "m_norms")
    }
    for k31, rows in ((False, False), (True, True)):
        monkeypatch.setattr(
            aggregate_module,
            "active",
            lambda rows=rows: KernelConfig(
                mla_sparse_prefill="rows" if rows else "off"
            ),
        )
        calls = []
        aggregate = object.__new__(KimiAggregate)
        aggregate.config = _engine_config(dsa=object() if k31 else None)
        aggregate.decoder = types.SimpleNamespace(
            load_weights=lambda calls=calls: calls.append("decode"),
            ops=types.SimpleNamespace(weights=weights),
        )
        aggregate.prefiller = types.SimpleNamespace(
            load_weights=lambda shared, calls=calls: calls.append(shared)
        )
        aggregate.rank, aggregate._loaded = 1, False
        aggregate.load_weights()
        names = rank_loader.prefill_shared_families(k31, rows)
        assert calls[0] == "decode"
        assert calls[1] == {n: weights[n] for n in names}
        aggregate.load_weights()
        assert len(calls) == 2
    aggregate._loaded = False
    aggregate.decoder.ops.weights = {}
    with pytest.raises(RuntimeError, match="holds no"):
        aggregate.load_weights()


def _index_caches(blocks=3):
    """vLLM's caches as the runner binds them: one index-key cache under every
    MLA layer's index name (``pools.allocate_index_cache``), beside the pools."""
    from vllm_torchtpu.megakernel.kimi_k3.layout import LAYOUT

    names = [
        f"language_model.model.layers.{layer}.self_attn.indexer.k_cache"
        for layer in LAYOUT.attention_layers
    ]
    index = torch.zeros((blocks, len(names), 8, 128), dtype=torch.uint8)
    caches = {name: index for name in names}
    caches["language_model.model.layers.0.self_attn.attn"] = torch.zeros(4)
    return caches, index


def test_both_programs_bind_one_index_cache_and_see_each_others_writes():
    caches, index = _index_caches()
    bound = {}
    aggregate = object.__new__(KimiAggregate)
    aggregate._loaded, aggregate.rank = True, 0

    def binder(role):
        def bind(caches, groups):
            bound[role] = pools.index_raw_cache(caches)

        return types.SimpleNamespace(bind_kv_caches=bind)

    aggregate.decoder, aggregate.prefiller = binder("decode"), binder("prefill")
    aggregate.bind_kv_caches(caches, ())
    assert bound["decode"] is index and bound["prefill"] is index
    # A program adopts its step's index cache in place (set_), as DecodeOps
    # and the prefill's PoolWriter do: the other program reads it.
    written = torch.full_like(index, 7)
    bound["prefill"].set_(written)
    assert torch.equal(bound["decode"], written)
    bound["decode"].set_(torch.full_like(index, 9))
    assert int(bound["prefill"][0, 0, 0, 0]) == 9


def test_decoder_page_owners_are_the_prefills_cp_ranks():
    """The aggregate decoder reads DCP pages (latents and Kimi-K3.1's index
    keys, both on ``owner_table``) on the device whose prefill wrote them:
    the prefill owns page ``g`` where ``tp_rank % 32 == g % 32``."""
    from vllm_torchtpu.megakernel.kimi_k3.decode import page_owners

    rng = np.random.default_rng(0)
    position_of_tp = rng.permutation(32).tolist()
    perm = [(position_of_tp[q], q) for q in range(32)]  # pools.tp_rank_permutation
    owners = page_owners(perm)
    tp_rank_at = {p: q for q, p in enumerate(position_of_tp)}
    for position in range(32):
        assert owners[position] == tp_rank_at[position] % 32
    assert page_owners(None) is None


def test_fused_moe_expert_layouts():
    from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe import fused

    for ep, layout, local, groups, ranks, middle in (
        (16, fused.EP16, 56, 16, 2, 1536),
        (8, fused.EP8, 112, 8, 4, 768),
    ):
        assert fused.experts_for(ep) == layout
        assert (layout.local, layout.groups, layout.ranks, layout.middle) == (
            local,
            groups,
            ranks,
            middle,
        )
        # Every expert on one group; a group's ranks split the intermediate.
        assert layout.local * layout.groups == 896
        assert layout.middle * layout.ranks == 3072
    with pytest.raises(ValueError, match="EP16/TP2 and EP8/TP4"):
        fused.experts_for(32)
    with pytest.raises(ValueError, match="8 or 16"):
        KernelConfig(prefill_expert_parallel=32)
    # EP8 kernels get their own compile-cache digest.
    assert KernelConfig(prefill_expert_parallel=8).key() != KernelConfig().key()


def test_aggregate_caches_prompt_tokens_only():
    from vllm_torchtpu import _cache_only_prefill_tokens

    seen = []
    coordinator = types.SimpleNamespace(cache_blocks=lambda request, n: seen.append(n))
    scheduler = types.SimpleNamespace(
        vllm_config=_vllm_config(None),
        kv_cache_manager=types.SimpleNamespace(coordinator=coordinator),
    )
    assert _cache_only_prefill_tokens(scheduler)
    request = types.SimpleNamespace(num_prompt_tokens=6000)
    coordinator.cache_blocks(request, 4096)
    coordinator.cache_blocks(request, 7000)
    assert seen == [4096, 5999]
    pair = types.SimpleNamespace(
        vllm_config=_vllm_config("kv_consumer"),
        kv_cache_manager=types.SimpleNamespace(coordinator=types.SimpleNamespace()),
    )
    assert not _cache_only_prefill_tokens(pair)
