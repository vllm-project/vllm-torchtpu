# SPDX-License-Identifier: Apache-2.0
"""The MTP draft runs its own QSA selection (VLLM_TPU_QSA_DRAFT_SHARED_SELECTION
unset): module wiring under main-KV DCP with the draft's KV split
(VLLM_TPU_QSA_MTP_KV_DCP).

- The draft binds no shared buffers and no shared ops; its rows and all-token
  steps run its own indexer.
- Without compressed-key DCP: the plain DCP ops (the draft's rows op over its
  own selection).
"""

import pytest
import torch
from qwen4_exp_test_utils import q4exp_text_config as attention_config

from vllm_torchtpu.models.vllm.qwen4_exp import qsa as qsa_mod
from vllm_torchtpu.models.vllm.qwen4_exp.qsa import Qwen4ExpQSA

TARGET = "model.layers.3.self_attn"
DRAFT = "mtp.layers.0.self_attn"
FAMILY = (
    "VLLM_TPU_QSA_MAIN_KV_DCP",
    "VLLM_TPU_QSA_MTP_KV_DCP",
    "VLLM_TPU_QSA_COMPRESSED_DCP",
    "VLLM_TPU_QSA_COMPRESSED_DCP_LOCAL_MERGE",
    "VLLM_TPU_QSA_COMPRESSED_DCP_PACKED_GATHER",
    "VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD",
    "VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD_MIN_ROWS",
    "VLLM_TPU_QSA_DRAFT_SHARED_SELECTION",
    "VLLM_TPU_MTP_DRAFT_SKIP_INDEXER_WRITES",
    "VLLM_TPU_QSA_DCP_MERGE",
    "VLLM_TPU_MEGAKERNEL",
)


@pytest.fixture(autouse=True)
def cpu_vllm_config_context():
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield


class Group:
    def __init__(self, size, rank):
        self.world_size, self.rank_in_group = size, rank

    def all_gather(self, x, dim=0):
        return torch.cat([x] * self.world_size, dim=dim)

    def all_reduce(self, x):
        return x


def _env(monkeypatch, **values):
    for k in FAMILY:
        monkeypatch.delenv(k, raising=False)
    base = {"VLLM_TPU_QSA_MAIN_KV_DCP": "4", "VLLM_TPU_QSA_MTP_KV_DCP": "1"}
    for k, v in {**base, **values}.items():
        monkeypatch.setenv(k, v)


def _module(monkeypatch, prefix, rank=5):
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: rank
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 8
    )
    import vllm.distributed

    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: Group(8, rank))
    monkeypatch.setattr(
        qsa_mod, "main_kv_dcp_group", lambda size: Group(size, rank % size)
    )
    with torch.device("cpu"):
        module = Qwen4ExpQSA(
            config=attention_config(),
            tp_size=8,
            tp_rank=rank,
            max_model_len=8192,
            pooled=True,
            max_query_len=4,
            max_num_seqs=64,
            prefix=prefix,
        )
        module.bind_pool(torch.zeros(16, 128, dtype=torch.uint8))
    return module


def _own_selection(module):
    assert module._shared_ops is None and module._shared_skip_ops is None
    for name in ("_selection_source", "_selection_rows", "_selection_sink"):
        assert getattr(module, name, None) is None, name


def test_draft_binds_its_own_indexer_without_compressed_dcp(monkeypatch):
    _env(monkeypatch)
    draft = _module(monkeypatch, DRAFT)
    assert draft.main_kv_dcp == 4 and draft._draft_dcp
    assert not draft._compressed_dcp
    _own_selection(draft)
    assert draft._rows_op is not None and draft._dcp_op is not None
    target = _module(monkeypatch, TARGET)
    assert not target._compressed_dcp
    _own_selection(target)


def test_draft_binds_its_own_compressed_dcp_ops(monkeypatch):
    """Under VLLM_TPU_QSA_COMPRESSED_DCP the draft's rows op (step 0) and its
    all-token op (the fused loop's steps) are the draft compressed-DCP ops: its
    own owned-group indexer, the pair merge, the per-row attention."""
    from vllm_torchtpu.layers.adapter.custom_ops import qsa_op

    _env(monkeypatch, VLLM_TPU_QSA_COMPRESSED_DCP="1")
    built = []
    real = qsa_op.build_pooled_qsa_draft_compressed_dcp_op

    def spy(pair_group, size, *, with_rows):
        built.append((int(pair_group.world_size), size, with_rows))
        return real(pair_group, size, with_rows=with_rows)

    monkeypatch.setattr(qsa_op, "build_pooled_qsa_draft_compressed_dcp_op", spy)
    draft = _module(monkeypatch, DRAFT)
    assert built == [(4, 4, True), (4, 4, False)], built
    assert draft._compressed_dcp and draft._draft_dcp
    _own_selection(draft)
    assert draft._rows_op.func.__name__ == "run"
    assert draft._rows_op.keywords["dcp_rank"] is draft.dcp_rank
    assert draft._rows_op.keywords["kv_heads"] == draft.num_kv_heads
    assert draft._dcp_op.keywords["kv_heads"] == draft.num_kv_heads
    built.clear()
    target = _module(monkeypatch, TARGET)
    assert built == [] and target._compressed_dcp
    _own_selection(target)


def test_skip_indexer_writes_needs_the_shared_selection(monkeypatch):
    _env(monkeypatch, VLLM_TPU_MTP_DRAFT_SKIP_INDEXER_WRITES="1")
    with pytest.raises(
        ValueError, match="VLLM_TPU_MTP_DRAFT_SKIP_INDEXER_WRITES needs"
    ):
        _module(monkeypatch, DRAFT)


def _dispatch(monkeypatch, module, tokens, rows=None, slots=64):
    from types import SimpleNamespace as NS

    from vllm_torchtpu.models.vllm.qwen4_exp.qsa import QSAMetadata

    calls = []

    def recorder(name):
        def op(*args, **kwargs):
            calls.append((name, len(args), kwargs))
            n = tokens if rows is None else len(rows)
            return torch.zeros(n, 8), torch.zeros(n, 4, dtype=torch.int32)

        return op

    for name in ("_dcp_op", "_rows_op", "_op"):
        setattr(module, name, recorder(name))
    module.q_proj = torch.nn.Identity()
    module.k_proj = torch.nn.Identity()
    module.v_proj = torch.nn.Identity()
    module.indexer.index_qk_proj = torch.nn.Identity()
    table = torch.zeros((slots, 4), dtype=torch.int32)
    per_layer = {
        module.prefix + ".raw_ring": NS(
            block_tables=torch.zeros((slots, 1), dtype=torch.int32)
        ),
        module.main_cache_name: NS(block_tables=table),
        module.compressed_cache_name: NS(block_tables=table),
    }
    monkeypatch.setattr(
        qsa_mod, "get_forward_context", lambda: NS(attn_metadata=per_layer)
    )
    meta = QSAMetadata(
        query_start_loc=torch.zeros(slots + 1, dtype=torch.int32),
        context_lens=torch.zeros(slots, dtype=torch.int32),
        state_slots=torch.zeros(slots, dtype=torch.int32),
        main_block_table=table,
        compressed_block_table=table,
    )
    hidden = torch.zeros(tokens, 2560, dtype=torch.bfloat16)
    module.attend_with_indices(
        hidden, torch.zeros(tokens, dtype=torch.int64), meta, rows=rows
    )
    assert len(calls) == 1, calls
    return calls[0]


@pytest.mark.parametrize("compressed", ["0", "1"])
def test_every_draft_step_calls_its_own_indexer_op(monkeypatch, compressed):
    """Step 0 (draft rows) takes the rows op and each loop step the all-token
    op, both with the step's own projections; no step reads a carried or
    shared selection operand."""
    _env(monkeypatch, VLLM_TPU_QSA_COMPRESSED_DCP=compressed)
    draft = _module(monkeypatch, DRAFT)
    rows = torch.arange(64, dtype=torch.int64) * 4 + 3
    name, nargs, kwargs = _dispatch(monkeypatch, draft, 256, rows=rows)
    assert name == "_rows_op" and nargs == 17, (name, nargs)  # 16 operands + rows
    name, nargs, kwargs = _dispatch(monkeypatch, draft, 64)
    assert name == "_dcp_op" and nargs == 16, (name, nargs)  # no shared operand
    assert kwargs["dcp_rank"] is draft.dcp_rank
