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
"""NemotronH's RPA v3 settings (`adapter/attention.py`)."""

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import attention

# Per rank at TP8: 4 q heads over 1 KV head, head_dim 128, page 128, 1024 pages
# per request (max-model-len 131072), 32 requests.
_SHAPE = (jnp.bfloat16, jnp.bfloat16, 4, 1, 128, 128, 8192, 32, 1024)


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(rpa, "get_tpu_version", lambda: 7)
    monkeypatch.setattr(rpa, "get_default_block_sizes", rpa.get_default_block_sizes)
    attention.patch_rpa_block_sizes()


def test_decode_block_is_capped(patched):
    sizes = rpa.get_default_block_sizes(*_SHAPE, case=rpa.RpaCase.DECODE)
    assert sizes == {"bq_sz": 1, "bkv_sz": 6144, "bq_csz": 1, "bkv_csz": 6144}


def test_mixed_query_compute_block_is_capped_and_prefill_unchanged(monkeypatch):
    monkeypatch.setattr(rpa, "get_tpu_version", lambda: 7)
    before = {
        case: rpa.get_default_block_sizes(*_SHAPE, case=case)
        for case in (rpa.RpaCase.MIXED, rpa.RpaCase.PREFILL)
    }
    monkeypatch.setattr(rpa, "get_default_block_sizes", rpa.get_default_block_sizes)
    attention.patch_rpa_block_sizes()
    assert (
        rpa.get_default_block_sizes(*_SHAPE, case=rpa.RpaCase.PREFILL)
        == (before[rpa.RpaCase.PREFILL])
    )
    mixed = rpa.get_default_block_sizes(*_SHAPE, case=rpa.RpaCase.MIXED)
    assert mixed == {**before[rpa.RpaCase.MIXED], "bq_csz": 128}


def test_short_sequences_keep_their_default(patched):
    # 4 pages per request: the default block (512 tokens) is already below the cap.
    shape = (*_SHAPE[:-1], 4)
    sizes = rpa.get_default_block_sizes(*shape, case=rpa.RpaCase.DECODE)
    assert sizes["bkv_sz"] == sizes["bkv_csz"] == 512


def test_patch_installs_once(patched):
    wrapper = rpa.get_default_block_sizes
    attention.patch_rpa_block_sizes()
    assert rpa.get_default_block_sizes is wrapper


def test_decode_qkv_is_enabled(monkeypatch):
    from vllm_torchtpu.layers.core import attention_interface

    monkeypatch.setattr(attention_interface, "DECODE_QKV_FROM_PROJECTION", False)
    attention.enable_decode_qkv()
    assert attention_interface.DECODE_QKV_FROM_PROJECTION
