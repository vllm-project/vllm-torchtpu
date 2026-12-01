# SPDX-License-Identifier: Apache-2.0
"""Native pool allocation, prefix alignment and state ownership contracts."""

import inspect
import math
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.config.attention import AttentionConfig
from vllm.config.cache import CacheConfig
from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config,
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
    resolve_kv_cache_block_sizes,
)

from tests.models.vllm.qwen4_exp_test_utils import q4exp_text_config
from vllm_torchtpu.kv_cache_materializer import layer_to_pool_index
from vllm_torchtpu.models.vllm.qwen4_exp.pool_layout import pooled_cache_specs


def pool_config(tp=1, kv="fp8_e4m3", ssm="bfloat16"):
    cache = CacheConfig(
        block_size=128,
        cache_dtype=kv,
        enable_prefix_caching=True,
        mamba_cache_mode="align",
        mamba_ssm_cache_dtype=ssm,
    )
    cache.kv_cache_layout = "BLHNC"
    return NS(
        additional_config={},
        attention_config=AttentionConfig(),
        cache_config=cache,
        model_config=NS(
            hf_text_config=q4exp_text_config(), max_model_len=9216, dtype=torch.bfloat16
        ),
        parallel_config=NS(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        scheduler_config=NS(disable_hybrid_kv_cache_manager=False, max_num_seqs=8),
        speculative_config=None,
        kv_transfer_config=None,
    )


@pytest.mark.parametrize("mode", ["align", "none"])
def test_pool_initialize_builds_mamba_plan_from_materialized_layers(monkeypatch, mode):
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_torchtpu.kv_cache_materializer import MaterializedKVCache
    from vllm_torchtpu.models.vllm.qwen4_exp import pooled_cache
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    raw = torch.zeros((4, 8, 8), dtype=torch.bfloat16)
    spec = MambaSpec(
        shapes=((3, 4), (2, 2)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=128,
        page_size_padded=256,
    )
    groups = [
        NS(kv_cache_spec=spec, layer_names=["gdn", "gdn.alias"]),
        NS(kv_cache_spec=spec, layer_names=["ple"]),
    ]
    config = NS(kv_cache_groups=groups)
    runner = NS(
        device=torch.device("cpu"),
        vllm_config=NS(),
        cache_config=NS(mamba_cache_mode=mode),
        enforce_eager=True,
        _pool_block_split=1,
        may_reinitialize_input_batch=lambda *args: None,
        _precompile_mamba_state_seed_copies=lambda: None,
    )
    runner._build_mamba_copy_plan = TPUModelRunner._build_mamba_copy_plan.__get__(
        runner
    )
    cache = object.__new__(pooled_cache.Qwen4ExpPooledCache)
    cache.runner = runner
    cache.groups = groups
    cache.native_config = config
    cache.kernel_block_sizes = [128, 128]
    cache.attn_groups = [
        [
            NS(
                kv_cache_spec=g.kv_cache_spec,
                layer_names=g.layer_names,
                metadata_builders=[],
            )
        ]
        for g in groups
    ]
    cache.materialized = MaterializedKVCache(
        kv_caches={"gdn": [raw], "gdn.alias": [raw], "ple": [raw]},
        raw_tensors=[raw],
        layer_to_raw={"gdn": raw, "gdn.alias": raw, "ple": raw},
    )
    cache.allocate = lambda: None
    cache.hbm_sizing = False
    monkeypatch.setattr(pooled_cache, "AttentionMetadataBuilder", lambda *a, **kw: None)

    transfer_caches = cache.initialize(config)

    assert transfer_caches is cache.materialized.kv_caches
    assert all(tensors[0] is raw for tensors in transfer_caches.values())
    assert runner.bm_pool_layout is None
    assert runner.kv_cache_raw_tensors[0] is raw
    if mode == "align":
        assert runner._mamba_state_block_size == 128
        assert runner._pool_block_split == 2
        assert [gid for gid, tensors in runner._mamba_copy_plan] == [0, 1]
        assert all(
            len(tensors) == 1 and tensors[0] is raw
            for _, tensors in runner._mamba_copy_plan
        )
    else:
        assert runner._mamba_copy_plan == []
        assert runner._mamba_state_block_size is None


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("kv", ["bfloat16", "fp8_e4m3"])
@pytest.mark.parametrize("ssm", ["bfloat16", "float32"])
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("pack", [False, True])
def test_native_pool_preserves_prefix_alignment_and_qsa_owner_aliases(
    monkeypatch, tp, kv, ssm, prefix, pack
):
    from vllm.v1.kv_cache_interface import MambaSpec

    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K", "1" if pack else "0")
    cfg = pool_config(tp, kv, ssm)
    cfg.cache_config.enable_prefix_caching = prefix
    cfg.cache_config.mamba_cache_mode = "align" if prefix else "none"
    layout, specs = pooled_cache_specs(cfg)
    cfg.cache_config.block_size = layout.block_size
    cfg.cache_config.mamba_block_size = (
        layout.block_size if prefix else cfg.model_config.max_model_len
    )
    groups = get_kv_cache_groups(cfg, specs)
    native = get_kv_cache_config_from_groups(cfg, groups, 1024**3)
    placements = layer_to_pool_index(native)
    scheduler = generate_scheduler_kv_cache_config([native])
    scheduler_block, _ = resolve_kv_cache_block_sizes(scheduler, cfg)
    assert scheduler_block == (
        layout.block_size
        if prefix
        else math.lcm(layout.block_size, cfg.model_config.max_model_len)
    )
    assert layout.page_bytes >= max(layout.gdn_state_bytes, layout.ple_state_bytes)
    assert layout.block_size % 128 == 0
    assert {s.page_size_bytes for s in specs.values()} == {layout.page_bytes}
    for spec in specs.values():
        if isinstance(spec, MambaSpec):
            assert spec.mamba_cache_mode == cfg.cache_config.mamba_cache_mode
            assert spec.block_size == cfg.cache_config.mamba_block_size
    for name in specs:
        if name.endswith(".self_attn"):
            owner, _ = layout.compressed_owner(name)
            assert (
                placements[name] == placements[owner] == placements[name + ".raw_ring"]
            )
            assert specs[name].block_size == specs[owner].block_size


def test_ple_geometry_can_determine_the_pool_page():
    cfg = pool_config(tp=8)
    cfg.model_config.hf_text_config.ple_conv_kernel_size = 65
    layout, _ = pooled_cache_specs(cfg)
    assert layout.ple_state_bytes > layout.gdn_state_bytes
    assert layout.page_bytes >= layout.ple_state_bytes
    # One fewer 128-token interval would not fit. No literal GDN/head/page
    # constant may silently determine capacity when PLE is larger.
    assert layout.page_bytes - 128 * layout.token_bytes < layout.ple_state_bytes


def test_pool_warmup_tables_match_native_ring_padding():
    """The first request supplied 256 ring integers to an 8-integer warmup."""
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.block_table import MultiGroupBlockTable, SlotMappingMode

    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
    from vllm_torchtpu.models.vllm.qwen4_exp.pooled_cache import Qwen4ExpPooledCache

    cfg = pool_config()
    layout, specs = pooled_cache_specs(cfg)
    cfg.cache_config.block_size = cfg.cache_config.mamba_block_size = layout.block_size
    runner = NS(
        vllm_config=cfg, max_model_len=9216, device=torch.device("cpu"), attn_groups=[]
    )
    cache = Qwen4ExpPooledCache(runner, model=None)
    specs = [g.kv_cache_spec for g in cache.groups]
    native = MultiGroupBlockTable(
        max_num_reqs=8,
        max_num_batched_tokens=128,
        pin_memory=False,
        device=runner.device,
        block_sizes=[s.block_size for s in specs],
        kernel_block_sizes=[s.block_size for s in specs],
        max_num_blocks=[s.max_num_blocks_per_req(cfg, 9216) for s in specs],
        slot_mapping_modes=[
            SlotMappingMode.NONE
            if isinstance(s, MambaSpec)
            else SlotMappingMode.TOKEN_TO_KV_SLOT
            for s in specs
        ],
    )
    metadata = AttentionMetadata(
        input_positions=torch.arange(128, dtype=torch.int32, device="cpu"),
        query_start_loc=torch.tensor([0] + [128] * 8, dtype=torch.int32, device="cpu"),
        seq_lens=torch.tensor([128] + [0] * 7, dtype=torch.int32, device="cpu"),
    )
    # Exactly the pages the profiling scratch pool is sized to.
    cache.pages = cache.dummy_pages([128], active_rows=1)
    warmup = cache.dummy_metadata(metadata, active_rows=1)
    for gid, group in enumerate(cache.groups):
        item = warmup[group.layer_names[0]]
        if isinstance(group.kv_cache_spec, MambaSpec):
            assert item.mamba_state_indices.shape == (8,)
        else:
            assert (
                item.block_tables.shape == native[gid].get_cpu_tensor().flatten().shape
            )
        if group.layer_names[0].endswith(".raw_ring"):
            table = item.block_tables.reshape(8, -1)
            assert table[0, 0] > 0
            assert torch.count_nonzero(table) == 1


@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize("fold", [False, True])
def test_pool_warmup_state_tables_match_serving_under_tail_fold(
    monkeypatch, fold, num_spec
):
    """VLLM_TPU_MAMBA_TAIL_FOLD reads each state group's whole block table in
    the forward (`prefill_checkpoint_targets`). The compiled forward keeps no
    guards, so warmup must trace the row width serving stages. A `window`-wide
    trace failed the first served step with RuntimeProgramInputMismatch
    (s32[32 * 4] compiled, s32[32 * 515] supplied). Here a mixed batch of three
    verify windows plus one prefill: every warmup table has the served shape,
    and the checkpoint lookup returns per-request operands."""
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.block_table import MultiGroupBlockTable, SlotMappingMode

    from vllm_torchtpu.core.mamba_tail_fold import prefill_checkpoint_targets
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
    from vllm_torchtpu.models.vllm.qwen4_exp.pooled_cache import Qwen4ExpPooledCache

    if fold:
        monkeypatch.setenv("VLLM_TPU_MAMBA_TAIL_FOLD", "1")
    else:
        monkeypatch.delenv("VLLM_TPU_MAMBA_TAIL_FOLD", raising=False)
    monkeypatch.delenv("VLLM_TPU_MAMBA_TAIL_FOLD_UNIT", raising=False)
    cfg = pool_config()
    layout, _ = pooled_cache_specs(cfg)
    cfg.cache_config.block_size = cfg.cache_config.mamba_block_size = layout.block_size
    runner = NS(
        vllm_config=cfg, max_model_len=9216, device=torch.device("cpu"), attn_groups=[]
    )
    cache = Qwen4ExpPooledCache(runner, model=None)
    # MTP: the warmup traces one checkpoint block per verify position, and
    # serving's state specs carry them as speculative blocks.
    if num_spec:
        cfg.speculative_config = NS(num_speculative_tokens=num_spec)
    cache.groups = [
        replace(
            g, kv_cache_spec=replace(g.kv_cache_spec, num_speculative_blocks=num_spec)
        )
        if isinstance(g.kv_cache_spec, MambaSpec)
        else g
        for g in cache.groups
    ]
    specs = [g.kv_cache_spec for g in cache.groups]
    assert any(isinstance(s, MambaSpec) for s in specs)
    assert all(
        (s.num_prefill_checkpoint_blocks > 0) == fold
        for s in specs
        if isinstance(s, MambaSpec)
    )
    rows, window = 8, num_spec + 1
    # What `stage_block_table_uploads` hands each group in serving
    # (use_max_model_len: the BlockTable's own row width).
    # vLLM's GPUModelRunner.may_reinitialize_input_batch sizes each group's
    # row as spec.max_num_blocks_per_req(vllm_config, max_model_len).
    table_kwargs = dict(
        max_num_reqs=rows,
        max_num_batched_tokens=128,
        pin_memory=False,
        device=runner.device,
        block_sizes=[s.block_size for s in specs],
        kernel_block_sizes=[s.block_size for s in specs],
        max_num_blocks=[s.max_num_blocks_per_req(cfg, 9216) for s in specs],
        slot_mapping_modes=[
            SlotMappingMode.NONE
            if isinstance(s, MambaSpec)
            else SlotMappingMode.TOKEN_TO_KV_SLOT
            for s in specs
        ],
    )
    accepted = inspect.signature(MultiGroupBlockTable.__init__).parameters
    native = MultiGroupBlockTable(
        **{k: v for k, v in table_kwargs.items() if k in accepted}
    )
    lengths = [window] * 3 + [128 - 3 * window] + [0] * (rows - 4)
    seq_lens = [600] * 3 + [lengths[3]] + [0] * (rows - 4)
    starts = [0]
    for n in lengths:
        starts.append(starts[-1] + n)
    metadata = AttentionMetadata(
        input_positions=torch.arange(128, dtype=torch.int32, device="cpu"),
        query_start_loc=torch.tensor(starts, dtype=torch.int32, device="cpu"),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device="cpu"),
        request_distribution=torch.tensor([3, 3, 4], dtype=torch.int32),
    )
    cache.pages = cache.dummy_pages(seq_lens[:4], active_rows=4)
    warmup = cache.dummy_metadata(metadata, active_rows=4)
    for gid, group in enumerate(cache.groups):
        item = warmup[group.layer_names[0]]
        served = native[gid].get_cpu_tensor().flatten().shape
        if not isinstance(group.kv_cache_spec, MambaSpec):
            assert item.block_tables.shape == served
            continue
        # The state and checkpoint indices keep their shapes either way.
        assert item.mamba_state_indices.shape == (rows,)
        if num_spec:
            assert item.mamba_ckpt_indices.shape == (rows, window)
            table = item.block_tables.reshape(rows, -1)
            assert torch.equal(item.mamba_ckpt_indices, table[:, :window])
            assert torch.equal(item.mamba_state_indices, table[:, 0])
        if not fold:
            # Flag off: unchanged, the table is never read in the forward.
            assert item.mamba_prefill_ckpt is None
            assert item.block_tables.shape == (rows * window,)
            continue
        assert item.block_tables.shape == served
        assert served[0] > rows * window
        assert item.mamba_prefill_ckpt.shape == (2, rows)
        offsets, blocks = prefill_checkpoint_targets(
            item.mamba_prefill_ckpt, item.block_tables, rows
        )
        assert offsets.shape == blocks.shape == (rows,)
        assert not blocks.any()
        # A served checkpoint column past the window resolves to its block.
        width = served[0] // rows
        table = torch.zeros((rows, width), dtype=torch.int32)
        table[3, width - 1] = 77
        ckpt = torch.zeros((2, rows), dtype=torch.int32)
        ckpt[0, 3], ckpt[1, 3] = 512, width - 1
        _, blocks = prefill_checkpoint_targets(ckpt, table.reshape(-1), rows)
        assert blocks.tolist() == [0, 0, 0, 77] + [0] * (rows - 4)


# Every metadata field the GDN / PLE consumers read. A state group's block
# table is not among them (read only through its state and checkpoint ids;
# `dummy_metadata` traces it `window` wide).
_STATE_FIELDS = (
    "mamba_state_indices",
    "mamba_ckpt_indices",
    "mamba_state_stack",
    "mamba_ckpt_stack",
    "mamba_slot_read_offsets",
    "mamba_request_distribution",
    "seq_lens",
    "query_start_loc",
)


def _state_operands(per_layer, state_layers):
    """Per state layer: metadata type, the stack row, and each field's shape,
    dtype and identity class (first-seen numbering, so layers sharing one
    tensor share its number). Two dicts with equal signatures hand a traced
    forward the same operand list."""
    ids: dict[int, int] = {}
    out = []
    for name in sorted(state_layers):
        md = per_layer[name]
        row = [type(md).__name__, getattr(md, "mamba_stack_row", None)]
        for f in _STATE_FIELDS:
            x = getattr(md, f, None)
            row.append(
                None
                if x is None
                else (tuple(x.shape), x.dtype, ids.setdefault(id(x), len(ids)))
            )
        out.append(tuple(row))
    return out, len(ids)


@pytest.mark.parametrize("stacked", [False, True])
def test_pool_warmup_state_operands_match_the_served_walk(monkeypatch, stacked):
    """Warmup's forwards take their metadata from `dummy_metadata`, serving's
    from the staged walk. The compiled forward keeps no guards, so the two
    must hand every state layer the same operands. Under
    VLLM_TPU_STAGED_WALK_STACKED the walk hands each block-geometry class one
    [G, rows] / [G, rows, window] stack and a static row; a per-group warmup
    trace made the first served step pass fewer arguments than the program
    was built for. The rows must also be the walk's: a static row of another
    group would read that group's ids."""
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.block_table import MultiGroupBlockTable, SlotMappingMode

    from vllm_torchtpu.layers.core.attention_metadata import (
        AttentionMetadata,
        AttentionMetadataBuilder,
        AttentionMetadataBuilderContext,
        StackedMambaAttentionMetadata,
        mamba_ckpt_of,
        mamba_state_of,
        stage_block_table_uploads,
    )
    from vllm_torchtpu.models.vllm.qwen4_exp.pooled_cache import Qwen4ExpPooledCache

    monkeypatch.delenv("VLLM_TPU_MAMBA_TAIL_FOLD", raising=False)
    monkeypatch.setenv("VLLM_TPU_STAGED_WALK_CLASS_GATHER", "1")
    if stacked:
        monkeypatch.setenv("VLLM_TPU_STAGED_WALK_STACKED", "1")
    else:
        monkeypatch.delenv("VLLM_TPU_STAGED_WALK_STACKED", raising=False)
    num_spec, rows, pages = 3, 8, 4096
    window = num_spec + 1
    cfg = pool_config()
    layout, _ = pooled_cache_specs(cfg)
    cfg.cache_config.block_size = cfg.cache_config.mamba_block_size = layout.block_size
    runner = NS(
        vllm_config=cfg,
        max_model_len=9216,
        most_model_len=None,
        device=torch.device("cpu"),
        attn_groups=[],
        _unified_kv_layout=True,
        _has_mamba_state=False,
        _mamba_ckpt_window=window,
        # Host staging of the walk's batched upload (see stage_h2d_upload).
        _unfenced_h2d_sources=[],
        _free_h2d_sources={},
        _registered_h2d_sources=set(),
        _block_table_stage_cpu=None,
        position_ids=torch.zeros(128, dtype=torch.int32),
    )
    cache = Qwen4ExpPooledCache(runner, model=None)
    cfg.speculative_config = NS(num_speculative_tokens=num_spec)
    cache.groups = [
        replace(
            g, kv_cache_spec=replace(g.kv_cache_spec, num_speculative_blocks=num_spec)
        )
        if isinstance(g.kv_cache_spec, MambaSpec)
        else g
        for g in cache.groups
    ]
    specs = [g.kv_cache_spec for g in cache.groups]
    state_gids = [i for i, s in enumerate(specs) if isinstance(s, MambaSpec)]
    table_kwargs = dict(
        max_num_reqs=rows,
        max_num_batched_tokens=128,
        pin_memory=False,
        device=runner.device,
        block_sizes=[s.block_size for s in specs],
        kernel_block_sizes=[s.block_size for s in specs],
        max_num_blocks=[s.max_num_blocks_per_req(cfg, 9216) for s in specs],
        slot_mapping_modes=[
            SlotMappingMode.NONE
            if isinstance(s, MambaSpec)
            else SlotMappingMode.TOKEN_TO_KV_SLOT
            for s in specs
        ],
    )
    accepted = inspect.signature(MultiGroupBlockTable.__init__).parameters
    runner.input_batch = NS(
        block_table=MultiGroupBlockTable(
            **{k: v for k, v in table_kwargs.items() if k in accepted}
        )
    )
    # Distinct ids per group and row, so a wrong row or group shows.
    for gid in range(len(specs)):
        table = runner.input_batch.block_table[gid].get_cpu_tensor()
        table.copy_(
            torch.arange(table.numel(), dtype=table.dtype).reshape(table.shape)
            + 1000 * gid
            + 1
        )
    runner.attn_groups = [
        [
            NS(
                layer_names=list(group.layer_names),
                metadata_builders=[
                    AttentionMetadataBuilder(
                        group.kv_cache_spec,
                        list(group.layer_names),
                        cfg,
                        runner.device,
                        runner=runner,
                        kv_cache_group_id=gid,
                    )
                ],
            )
        ]
        for gid, group in enumerate(cache.groups)
    ]
    state_layers = [n for i in state_gids for n in cache.groups[i].layer_names]

    lengths = [window] * 3 + [0] * (rows - 3)
    seq_lens = torch.tensor([600, 700, 900] + [0] * (rows - 3), dtype=torch.int32)
    starts = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    combined = torch.tensor([3, 3, 3] * 2, dtype=torch.int32)
    ctx = AttentionMetadataBuilderContext(
        num_reqs=3,
        start_index=0,
        use_max_model_len=True,
        seq_lens=seq_lens,
        query_start_loc=starts,
        request_distribution=combined[0:3],
        mamba_slot_read_offsets=torch.zeros(pages, dtype=torch.int32),
        mamba_ckpt_window=window,
        mamba_request_distribution=combined[3:6],
    )
    runner._attn_metadata_builder_ctx = ctx
    stage_block_table_uploads(runner, ctx, rows)
    served = {}
    for (group,) in runner.attn_groups:
        built = group.metadata_builders[0].build(0, NS(num_reqs=rows))
        served.update({name: built for name in group.layer_names})

    metadata = AttentionMetadata(
        input_positions=torch.zeros(128, dtype=torch.int32),
        query_start_loc=starts,
        seq_lens=seq_lens,
        request_distribution=torch.tensor([0, 0, 3], dtype=torch.int32),
    )
    cache.pages = pages
    warmup = cache.dummy_metadata(metadata, active_rows=3)

    served_sig, served_n = _state_operands(served, state_layers)
    warmup_sig, warmup_n = _state_operands(warmup, state_layers)
    assert warmup_sig == served_sig
    assert warmup_n == served_n
    kind = StackedMambaAttentionMetadata if stacked else AttentionMetadata
    assert all(type(served[n]) is kind for n in state_layers)
    if stacked:
        # One state and one checkpoint stack per class, shared by its members.
        classes = {id(served[n].mamba_state_stack) for n in state_layers}
        assert len(classes) < len(state_gids)
    # The walk's ids are this group's own (row k of its class is group k).
    for i in state_gids:
        md = served[cache.groups[i].layer_names[0]]
        table = runner.input_batch.block_table[i].get_cpu_tensor()
        col = (seq_lens[:3].long() - 1) // specs[i].block_size
        assert torch.equal(mamba_state_of(md)[:3], table[torch.arange(3), col])
        assert torch.equal(mamba_ckpt_of(md)[:3, 0], table[torch.arange(3), col])
    _check_megakernel_gdn_operands(runner, served, warmup, stacked)


def _check_megakernel_gdn_operands(runner, served, warmup, stacked):
    """The Qwen3.8 megakernel's GDN operands (whole-step layers 3..46, head
    groups 0 and 1-2): with stacks, five operands at the walk's static rows,
    the same for warmup, and the same block ids as five per layer."""
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.layers.core.attention_metadata import (
        mamba_ckpt_of,
        mamba_stack_rows,
        mamba_state_of,
    )
    from vllm_torchtpu.megakernel_runtime.qwen38_segment_call import (
        gdn_blocks,
        gdn_prep,
        prep_rows,
    )
    from vllm_torchtpu.megakernel_runtime.qwen38_wholestep import gdn_meta_operands

    gdn = sorted(
        (n for n, md in served.items() if n.endswith(".linear_attn")),
        key=lambda n: int(n.split(".")[2]),
    )
    calls = (gdn[:1], gdn[1:3], gdn[3:])
    if stacked:
        # GdnPrepKind's computation: all three calls' block ids in one pass.
        groups = tuple(mamba_stack_rows(runner, names) for names in calls)
        union = tuple(r for g in groups for r in g)
        ops = gdn_meta_operands([served[n] for names in calls for n in names], union)
        ops = [jnp.asarray(x.numpy()) for x in ops]
        pre = gdn_prep(ops, 4, groups)
        for (r0, _), rows in zip(prep_rows(groups), groups, strict=True):
            want = gdn_blocks(ops, 4, True, stack_rows=rows)
            for a, b in zip(want, (x[r0 : r0 + len(rows)] for x in pre), strict=True):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for names in calls:
        if not stacked:
            assert len(gdn_meta_operands([served[n] for n in names], None)) == (
                5 * len(names)
            )
            continue
        rows = mamba_stack_rows(runner, names)
        assert rows == tuple(served[n].mamba_stack_row for n in names)
        for per_layer in (served, warmup):
            ops = gdn_meta_operands([per_layer[n] for n in names], rows)
            assert len(ops) == 5
        ops = gdn_meta_operands([served[n] for n in names], rows)
        flat = [
            x
            for n in names
            for x in (
                mamba_state_of(served[n]),
                ops[1],
                mamba_ckpt_of(served[n]),
                ops[3],
                ops[4],
            )
        ]
        flat, ops = ([jnp.asarray(x.numpy()) for x in xs] for xs in (flat, ops))
        want = gdn_blocks(flat, 4, True)
        got = gdn_blocks(ops, 4, True, stack_rows=rows)
        for a, b in zip(want, got, strict=True):
            assert a.shape == b.shape and a.dtype == b.dtype
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("symbolic", [False, True])
@pytest.mark.parametrize("slot", [0, 3])
def test_pooled_ops_register_and_dispatch_without_allocating_a_device(symbolic, slot):
    """Direct JAX tests miss schema/fake dispatch failures during model boot."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    from vllm_torchtpu.layers.adapter.custom_ops.ple_op import (
        build_pooled_short_conv_op,
    )
    from vllm_torchtpu.layers.adapter.custom_ops.qsa_op import build_pooled_qsa_op

    qgate_cpu = torch.empty((8, 12288), dtype=torch.bfloat16, device="cpu")
    with FakeTensorMode(shape_env=ShapeEnv()) as mode:

        def bf(*shape):
            return torch.empty(shape, dtype=torch.bfloat16, device="cpu")

        def ids(*shape):
            return torch.empty(shape, dtype=torch.int32, device="cpu")

        pool = torch.empty(
            (12, 1664, 1, 4, 256), dtype=torch.float8_e4m3fn, device="cpu"
        )
        output = build_pooled_short_conv_op(3, 9)(
            bf(8, 10240),
            bf(10240, 4),
            pool,
            ids(3),
            ids(2),
            torch.empty((2,), dtype=torch.bool, device="cpu"),
        )
        assert output.shape == (8, 10240)
        qgate = mode.from_tensor(qgate_cpu, static_shapes=not symbolic)
        output, selected = build_pooled_qsa_op()(
            qgate,
            bf(8, 512),
            bf(8, 512),
            bf(8, 640),
            bf(256),
            bf(256),
            bf(128),
            bf(128),
            ids(8),
            bf(9216, 128),
            pool,
            ids(3),
            ids(2),
            ids(2),
            ids(2, 6),
            ids(2, 6),
            compress_ratio=4,
            token_topk=2048,
            norm_eps=1e-6,
            rotary_dim=64,
            **({"compressed_slot": slot} if slot else {}),
        )
        if symbolic:
            # len(FakeTensor) concretizes the batch and breaks vLLM's host
            # split with an integer-only FX output during model compilation.
            assert isinstance(output.shape[0], torch.SymInt)
            assert isinstance(selected.shape[0], torch.SymInt)
        assert output.shape == (8, 6144)
        assert selected.shape == (8, 2051)
        assert selected.dtype == torch.int32


def packed_config(monkeypatch, pack, *, spec_tokens=3, tp=8):
    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K", "1" if pack else "0")
    cfg = pool_config(tp)
    cfg.model_config.hf_text_config.mtp_num_hidden_layers = 1
    cfg.speculative_config = NS(
        num_speculative_tokens=spec_tokens,
        method="mtp",
        use_eagle=lambda: True,
        use_eagle_block_drop=lambda: True,
    )
    return cfg


def test_packed_compressed_keys_share_owner_pages_including_mtp(monkeypatch):
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_torchtpu.models.vllm.qwen4_exp.pool_layout import (
        check_packed_compressed_groups,
    )

    unpacked_layout, unpacked = pooled_cache_specs(packed_config(monkeypatch, False))
    cfg = packed_config(monkeypatch, True)
    layout, specs = pooled_cache_specs(cfg)
    attention = [n for n in unpacked if n.endswith(".self_attn")]
    assert attention[-1].startswith("mtp.layers.")
    slots = layout.page_bytes // (
        layout.main_kernel_pages * layout.compressed_kernel_bytes
    )
    assert layout.compressed_slots == slots == 8
    assert unpacked_layout.compressed_slots == 1
    assert unpacked_layout.compressed_owners == ()
    # Consecutive layers fill a page's slots in order; the draft's included.
    for index, name in enumerate(attention):
        owner = attention[index // slots * slots] + ".compressed_k"
        assert layout.compressed_owner(name) == (owner, index % slots)
        assert unpacked_layout.compressed_owner(name) == (name + ".compressed_k", 0)
    owners = [n for n in specs if n.endswith(".compressed_k")]
    assert owners == [
        attention[i] + ".compressed_k" for i in range(0, len(attention), slots)
    ]
    # Only the members other than owners disappear; every other spec is equal.
    assert set(unpacked) - set(specs) == {n + ".compressed_k" for n in attention} - set(
        owners
    )
    assert all(specs[n] == unpacked[n] for n in specs)
    assert all(isinstance(specs[n], MLAAttentionSpec) for n in owners)
    # Other than the layout's packing fields, the geometry is unchanged.
    assert replace(layout, compressed_slots=1, compressed_owners=()) == (
        unpacked_layout
    )
    cfg.cache_config.block_size = layout.block_size
    cfg.cache_config.mamba_block_size = layout.block_size
    groups = get_kv_cache_groups(cfg, specs)
    check_packed_compressed_groups(layout, groups)
    token_groups = [
        g for g in groups if g.layer_names[0].endswith((".self_attn", ".compressed_k"))
    ]
    assert len(token_groups) == len(attention) + -(-len(attention) // slots)
    with pytest.raises(ValueError, match="one scheduler group per owner"):
        check_packed_compressed_groups(
            layout, [NS(layer_names=owners[:2])] + list(groups)
        )


def test_unpacked_specs_are_unchanged_by_default(monkeypatch):
    monkeypatch.delenv("QWEN4_EXP_PACK_COMPRESSED_K", raising=False)
    default = pooled_cache_specs(pool_config(8))
    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K", "0")
    assert pooled_cache_specs(pool_config(8)) == default
    assert default[0].compressed_owners == ()


def test_packed_pool_binds_every_qsa_layer_to_its_owner_slot(monkeypatch):
    from vllm_torchtpu.models.vllm.qwen4_exp.pooled_cache import Qwen4ExpPooledCache

    cfg = packed_config(monkeypatch, True)
    layout, specs = pooled_cache_specs(cfg)
    cfg.cache_config.block_size = cfg.cache_config.mamba_block_size = layout.block_size
    cache = object.__new__(Qwen4ExpPooledCache)
    cache.layout = layout
    carrier = object()
    caches = {name: carrier for name in specs}
    bound = {}

    class Attention:
        def __init__(self, name):
            self.name = name

        def bind_pool(self, pool, owner):
            assert pool is carrier
            bound[self.name] = owner

    for name in specs:
        if name.endswith(".self_attn"):
            cache._bind_qsa(Attention(name), name, caches)
    assert bound == {
        name: layout.compressed_owner(name)
        for name in specs
        if name.endswith(".self_attn")
    }
    assert sorted({slot for _, slot in bound.values()}) == list(range(8))


def test_qsa_bind_pool_threads_owner_table_and_static_slot():
    from functools import partial

    from vllm_torchtpu.models.vllm.qwen4_exp.qsa import Qwen4ExpQSA

    attention = object.__new__(Qwen4ExpQSA)
    torch.nn.Module.__init__(attention)
    attention.prefix = "model.layers.7.self_attn"

    def op(*args, **kwargs):
        return kwargs

    attention._op = partial(op, compress_ratio=4)
    pool = torch.zeros(1)
    attention.bind_pool(pool, ("model.layers.3.self_attn.compressed_k", 1))
    assert attention.cache_owners == (pool,)
    assert attention.compressed_cache_name == "model.layers.3.self_attn.compressed_k"
    assert attention._op.keywords == dict(compress_ratio=4, compressed_slot=1)
    # Rebinding (profiling scratch -> planned pool) replaces the slot, and slot
    # zero / unpacked pools pass no extra static argument at all.
    attention.bind_pool(pool, ("model.layers.3.self_attn.compressed_k", 0))
    assert attention._op.keywords == dict(compress_ratio=4)
    attention.bind_pool(pool)
    assert attention.compressed_cache_name == "model.layers.7.self_attn.compressed_k"
    assert attention._op.keywords == dict(compress_ratio=4)


def paired_config(monkeypatch, *, compressed=False, tp=8, kv="fp8_e4m3"):
    cfg = packed_config(monkeypatch, compressed, tp=tp)
    cfg.cache_config.cache_dtype = kv
    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "1")
    return cfg


@pytest.mark.parametrize("compressed", [False, True])
def test_paired_main_kv_pairs_target_layers_and_keeps_mtp_pages(
    monkeypatch, compressed
):
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    from vllm_torchtpu.models.vllm.qwen4_exp.pool_layout import (
        check_packed_compressed_groups,
    )

    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "0")
    unpaired_layout, unpaired = pooled_cache_specs(
        packed_config(monkeypatch, compressed)
    )
    cfg = paired_config(monkeypatch, compressed=compressed)
    layout, specs = pooled_cache_specs(cfg)
    attention = [n for n in unpaired if n.endswith(".self_attn")]
    targets = [n for n in attention if n.startswith("model.layers.")]
    assert attention == targets + ["mtp.layers.48.self_attn"]
    assert len(targets) % 2 == 0
    assert unpaired_layout.main_owners == ()
    # Consecutive target layers pair up; the draft keeps whole rows.
    for index, name in enumerate(targets):
        assert layout.main_owner(name) == (targets[index // 2 * 2], index % 2)
    assert layout.main_owner(attention[-1]) == (attention[-1], -1)
    assert unpaired_layout.main_owner(targets[1]) == (targets[1], -1)
    owners = [n for n in specs if n.endswith(".self_attn")]
    assert owners == targets[::2] + attention[-1:]
    assert set(unpaired) - set(specs) == set(targets[1::2])
    assert all(specs[n] == unpaired[n] for n in specs)
    assert all(isinstance(specs[n], FullAttentionSpec) for n in owners)
    assert replace(layout, main_owners=()) == unpaired_layout
    cfg.cache_config.block_size = layout.block_size
    cfg.cache_config.mamba_block_size = layout.block_size
    groups = get_kv_cache_groups(cfg, specs)
    check_packed_compressed_groups(layout, groups)
    main_groups = [g for g in groups if g.layer_names[0].endswith(".self_attn")]
    assert [g.layer_names for g in main_groups] == [[n] for n in owners]
    with pytest.raises(ValueError, match="main KV need one scheduler group"):
        check_packed_compressed_groups(
            layout, [NS(layer_names=owners[:2])] + list(groups)
        )


def test_paired_main_kv_halves_token_pages_with_packed_compressed_keys(monkeypatch):
    """TP8 + MTP: 13 main + 2 compressed pages per span become 7 + 2."""
    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "0")
    _, before = pooled_cache_specs(packed_config(monkeypatch, True))
    _, after = pooled_cache_specs(paired_config(monkeypatch, compressed=True))

    def token_pages(specs):
        return sum(n.endswith((".self_attn", ".compressed_k")) for n in specs)

    attention = sum(n.endswith(".self_attn") for n in before)
    assert token_pages(before) - token_pages(after) == attention // 2


@pytest.mark.parametrize("tp,kv", [(1, "fp8_e4m3"), (8, "bfloat16"), (8, "auto")])
def test_paired_main_kv_needs_free_fp8_head_slots(monkeypatch, tp, kv):
    with pytest.raises(ValueError, match="QWEN4_EXP_PACK_MAIN_KV=1"):
        pooled_cache_specs(paired_config(monkeypatch, tp=tp, kv=kv))


def test_unpaired_specs_are_unchanged_by_default(monkeypatch):
    monkeypatch.delenv("QWEN4_EXP_PACK_MAIN_KV", raising=False)
    default = pooled_cache_specs(pool_config(8))
    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "0")
    assert pooled_cache_specs(pool_config(8)) == default
    assert default[0].main_owners == ()


def test_paired_pool_binds_main_owner_only_for_paired_layers(monkeypatch):
    from vllm_torchtpu.models.vllm.qwen4_exp.pooled_cache import Qwen4ExpPooledCache

    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "0")
    _, unpaired = pooled_cache_specs(packed_config(monkeypatch, True))
    cfg = paired_config(monkeypatch, compressed=True)
    layout, specs = pooled_cache_specs(cfg)
    cache = object.__new__(Qwen4ExpPooledCache)
    cache.layout = layout
    carrier = object()
    caches = {name: carrier for name in specs}
    bound = {}

    class Attention:
        def __init__(self, name):
            self.name = name

        def bind_pool(self, pool, owner, **main):
            assert pool is carrier
            bound[self.name] = (owner, main)

    attention = [n for n in unpaired if n.endswith(".self_attn")]
    for name in attention:
        cache._bind_qsa(Attention(name), name, caches)
    for name in attention:
        owner, main = bound[name]
        assert owner == layout.compressed_owner(name)
        paired = layout.main_owner(name)
        assert main == ({} if paired[1] < 0 else {"main_owner": paired})
    assert sum(bool(main) for _, main in bound.values()) == len(attention) - 1
    with pytest.raises(KeyError):
        caches.pop(attention[0])
        cache._bind_qsa(Attention(attention[1]), attention[1], caches)


def test_qsa_bind_pool_threads_main_owner_table_and_slot():
    from functools import partial

    from vllm_torchtpu.models.vllm.qwen4_exp.qsa import Qwen4ExpQSA

    attention = object.__new__(Qwen4ExpQSA)
    torch.nn.Module.__init__(attention)
    attention.prefix = "model.layers.7.self_attn"

    def op(*args, **kwargs):
        return kwargs

    attention._op = partial(op, compress_ratio=4)
    pool = torch.zeros(1)
    attention.bind_pool(
        pool,
        ("model.layers.3.self_attn.compressed_k", 1),
        main_owner=("model.layers.3.self_attn", 1),
    )
    assert attention.main_cache_name == "model.layers.3.self_attn"
    assert attention._op.keywords == dict(
        compress_ratio=4, compressed_slot=1, main_slot=1
    )
    # Rebinding without pairing restores the layer's own pages and program.
    attention.bind_pool(pool)
    assert attention.main_cache_name == attention.prefix
    assert attention._op.keywords == dict(compress_ratio=4)
    attention.bind_pool(pool, main_owner=("model.layers.7.self_attn", 0))
    assert attention._op.keywords == dict(compress_ratio=4, main_slot=0)


# --------------------------------------------------- VLLM_TPU_QSA_MAIN_KV_DCP=2
def dcp_config(monkeypatch, *, pair=False, compressed=False, dcp="2", tp=8):
    if pair:
        cfg = paired_config(monkeypatch, compressed=compressed, tp=tp)
    else:
        cfg = packed_config(monkeypatch, compressed, tp=tp)
        monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "0")
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", dcp)
    return cfg


@pytest.mark.parametrize("dcp", ["1", "2"])
def test_tail_fold_turns_off_under_main_kv_dcp(monkeypatch, caplog, dcp):
    """za5 c48 (VLLM_TPU_QSA_MAIN_KV_DCP=2) ran the fold's worker path while
    the scheduler guard rejected the doubled scheduler block. Under any
    context parallelism the state specs carry no checkpoint block, so the
    scheduler, the manager and the worker all see the fold off, and the
    reason is logged."""
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_torchtpu.core import mamba_tail_fold

    monkeypatch.setenv("VLLM_TPU_MAMBA_TAIL_FOLD", "1")
    monkeypatch.delenv("VLLM_TPU_MAMBA_TAIL_FOLD_UNIT", raising=False)
    monkeypatch.setattr(mamba_tail_fold, "_DCP_LOGGED", set())
    cfg = dcp_config(monkeypatch, dcp=dcp)
    cfg.cache_config.enable_prefix_caching = True
    _, specs = pooled_cache_specs(cfg)
    states = [s for s in specs.values() if isinstance(s, MambaSpec)]
    assert states
    folded = {s.num_prefill_checkpoint_blocks > 0 for s in states}
    assert folded == {dcp == "1"}
    blocked = mamba_tail_fold.fold_blocked_by_context_parallel(cfg, int(dcp))
    assert (blocked is None) == (dcp == "1")
    # Opt-in: main-KV DCP folds, with the Mamba specs exactly as without DCP.
    monkeypatch.setenv("VLLM_TPU_MAMBA_TAIL_FOLD_DCP", "1")
    assert mamba_tail_fold.fold_blocked_by_context_parallel(cfg, int(dcp)) is None
    _, opted = pooled_cache_specs(cfg)
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "1")
    _, plain = pooled_cache_specs(cfg)
    for name, spec in opted.items():
        if isinstance(spec, MambaSpec):
            assert spec.num_prefill_checkpoint_blocks == 1
            assert spec == plain[name], name
    # vLLM DCP stays off even with the opt-in.
    cfg.parallel_config.decode_context_parallel_size = 2
    assert mamba_tail_fold.fold_blocked_by_context_parallel(cfg, 1)


@pytest.mark.parametrize(
    "raw,want", [(None, 1), ("0", 1), ("1", 1), ("2", 2), ("3", None)]
)
def test_main_kv_dcp_reads_the_flag(monkeypatch, raw, want):
    from vllm_torchtpu.models.vllm.qwen4_exp.pool_layout import main_kv_dcp

    if raw is None:
        monkeypatch.delenv("VLLM_TPU_QSA_MAIN_KV_DCP", raising=False)
    else:
        monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", raw)
    if want is None:
        with pytest.raises(ValueError, match="VLLM_TPU_QSA_MAIN_KV_DCP"):
            main_kv_dcp()
    else:
        assert main_kv_dcp() == want


@pytest.mark.parametrize("dcp", ["0", "1"])
def test_main_kv_dcp_off_leaves_specs_unchanged(monkeypatch, dcp):
    monkeypatch.delenv("VLLM_TPU_QSA_MAIN_KV_DCP", raising=False)
    default = pooled_cache_specs(packed_config(monkeypatch, True))
    assert pooled_cache_specs(dcp_config(monkeypatch, compressed=True, dcp=dcp)) == default


@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_main_kv_dcp_doubles_only_target_main_kv_spans(monkeypatch, pair, compressed):
    """Target main KV (paired or not): 2B tokens per entry, B stored rows per rank
    in an unchanged page. Compressed keys, rings, GDN, PLE and the MTP draft's
    main KV keep B."""
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "1")
    off_layout, off = pooled_cache_specs(dcp_config(monkeypatch, pair=pair, compressed=compressed, dcp="1"))
    layout, specs = pooled_cache_specs(dcp_config(monkeypatch, pair=pair, compressed=compressed))
    B = layout.block_size
    assert layout.main_dcp == 2 and layout.main_block_size == 2 * B
    assert replace(layout, main_dcp=1, main_dcp_owners=()) == off_layout
    assert set(specs) == set(off)
    draft = "mtp.layers.48.self_attn"
    targets = [n for n in specs if n.endswith(".self_attn") and n != draft]
    assert set(layout.main_dcp_owners) == set(targets) and targets
    for name, spec in specs.items():
        assert spec.page_size_bytes == layout.page_bytes, name
        if name in targets:
            assert (spec.block_size, spec.tokens_per_state) == (2 * B, 2), name
            assert replace(spec, block_size=B, tokens_per_state=1) == off[name], name
        else:
            assert spec == off[name], name
    assert specs[draft].block_size == B


@pytest.mark.parametrize("pair", [False, True])
def test_mtp_kv_dcp_doubles_the_draft_main_kv_span_too(monkeypatch, pair):
    """VLLM_TPU_QSA_MTP_KV_DCP: the MTP draft's main KV splits like the
    target's (2B tokens per entry, B rows per rank); nothing else changes."""
    _, target_only = pooled_cache_specs(dcp_config(monkeypatch, pair=pair, compressed=True))
    monkeypatch.setenv("VLLM_TPU_QSA_MTP_KV_DCP", "1")
    layout, specs = pooled_cache_specs(dcp_config(monkeypatch, pair=pair, compressed=True))
    B = layout.block_size
    draft = "mtp.layers.48.self_attn"
    assert draft in layout.main_dcp_owners
    assert (specs[draft].block_size, specs[draft].tokens_per_state) == (2 * B, 2)
    assert specs[draft].page_size_bytes == layout.page_bytes
    assert replace(specs[draft], block_size=B, tokens_per_state=1) == target_only[draft]
    assert {n: s for n, s in specs.items() if n != draft} == {
        n: s for n, s in target_only.items() if n != draft
    }


def test_main_kv_dcp_schedules_lcm_and_hashes_gcd_blocks(monkeypatch):
    cfg = dcp_config(monkeypatch, compressed=True)
    layout, specs = pooled_cache_specs(cfg)
    B = layout.block_size
    cfg.cache_config.block_size = B
    cfg.cache_config.mamba_block_size = B
    groups = get_kv_cache_groups(cfg, specs)
    native = get_kv_cache_config_from_groups(cfg, groups, 1024**3)
    placements = layer_to_pool_index(native)
    scheduler = generate_scheduler_kv_cache_config([native])
    assert resolve_kv_cache_block_sizes(scheduler, cfg) == (2 * B, B)
    # A layer and its compressed keys and ring still share one pool region.
    for name in layout.main_dcp_owners:
        owner, _ = layout.compressed_owner(name)
        assert placements[name] == placements[owner] == placements[name + ".raw_ring"]
    main = {g.layer_names[0] for g in groups if g.kv_cache_spec.block_size == 2 * B}
    assert main and main <= set(layout.main_dcp_owners)


@pytest.mark.parametrize("tp", [1])
def test_main_kv_dcp_needs_tp_pairs(monkeypatch, tp):
    cfg = dcp_config(monkeypatch, tp=8)
    cfg.parallel_config.tensor_parallel_size = tp
    with pytest.raises(ValueError, match="even tensor_parallel_size"):
        pooled_cache_specs(cfg)


def test_main_kv_dcp_rejects_an_unsupported_prefill_tile_at_init(monkeypatch):
    """DCP prefill needs dcp x page rows in the paired-page kernel's tiles; the
    spec build fails with the reason instead of the first prefill crashing."""
    from vllm_torchtpu.kernels.qwen4_exp import block_sparse_gqa_prefill

    pooled_cache_specs(dcp_config(monkeypatch, compressed=True))
    monkeypatch.setattr(block_sparse_gqa_prefill, "PAIRED_KV_TILES", ())
    with pytest.raises(ValueError, match="paired-page kernel"):
        pooled_cache_specs(dcp_config(monkeypatch, compressed=True))


def test_main_kv_dcp_pool_geometry_keeps_the_page(monkeypatch):
    """The unified pool's page shape comes from a one-row-per-token attention
    spec, or from the split spec's B stored rows: never 2B rows."""
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_torchtpu.kv_cache_materializer import _pool_attention_geometry

    layout, specs = pooled_cache_specs(dcp_config(monkeypatch, compressed=True))
    B = layout.block_size
    target, draft = layout.main_dcp_owners[0], "mtp.layers.48.self_attn"
    mamba = next(s for s in specs.values() if isinstance(s, MambaSpec))
    config = NS(kv_cache_groups=[NS(kv_cache_spec=mamba)])

    def group(gid, name):
        return NS(kv_cache_spec=specs[name], kv_cache_group_id=gid, backend="pallas")

    spec, _, kernel = _pool_attention_geometry(
        config, [[group(0, target)], [group(1, draft)]], {0: 2 * B, 1: B}
    )
    assert spec is specs[draft] and kernel == B
    spec, _, kernel = _pool_attention_geometry(config, [[group(0, target)]], {0: 2 * B})
    assert (spec.block_size, spec.tokens_per_state, kernel) == (B, 1, B)
    assert spec.page_size_bytes == layout.page_bytes
    assert replace(spec, block_size=2 * B, tokens_per_state=2) == specs[target]


@pytest.mark.parametrize("dcp", ["1", "2"])
def test_main_kv_dcp_allocation_and_prefix_hits_align_to_scheduler_blocks(
    monkeypatch, dcp
):
    """Main KV takes one page per 2B tokens, every other group one per B; a
    repeated prompt hits at a scheduler-block (2B) multiple."""
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.request import Request

    cfg = dcp_config(monkeypatch, compressed=True, dcp=dcp)
    layout, specs = pooled_cache_specs(cfg)
    B, D = layout.block_size, layout.main_dcp
    cfg.cache_config.block_size = B
    cfg.cache_config.mamba_block_size = B
    groups = get_kv_cache_groups(cfg, specs)
    native = get_kv_cache_config_from_groups(cfg, groups, 1024**3)
    scheduler = generate_scheduler_kv_cache_config([native])
    scheduler_block, hash_block = resolve_kv_cache_block_sizes(scheduler, cfg)
    assert (scheduler_block, hash_block) == (D * B, B)
    context = cfg.model_config.max_model_len
    manager = KVCacheManager(
        scheduler,
        max_model_len=context,
        scheduler_block_size=scheduler_block,
        hash_block_size=hash_block,
        max_in_flight_tokens=context,
        enable_caching=True,
    )
    init_none_hash(sha256)
    hasher = get_request_block_hasher(hash_block, sha256)
    prompt = list(range(5 * B + 7))

    def request(rid):
        return Request(rid, prompt, SamplingParams(max_tokens=1), None, block_hasher=hasher)

    first = request("a")
    for offset in range(0, len(prompt), scheduler_block):
        chunk = min(scheduler_block, len(prompt) - offset)
        assert manager.allocate_slots(first, chunk) is not None
        first.num_computed_tokens += chunk
    for g, m in zip(scheduler.kv_cache_groups, manager.coordinator.single_type_managers):
        spec = g.kv_cache_spec
        if isinstance(spec, MambaSpec) or g.layer_names[0].endswith(".raw_ring"):
            continue
        blocks = len(m.req_to_blocks["a"])
        assert blocks == -(-len(prompt) // spec.block_size), g.layer_names
    manager.free(first)
    second = request("b")
    _, hit, *_ = manager.get_computed_blocks(second)
    assert hit > 0 and hit % scheduler_block == 0, (hit, scheduler_block)
    assert hit <= len(prompt) - 1
