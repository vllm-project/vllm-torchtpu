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
