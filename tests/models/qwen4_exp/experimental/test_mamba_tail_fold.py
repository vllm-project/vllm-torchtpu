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
"""CPU checks of the experimental `mamba_tail_fold` helpers."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.models.qwen4_exp.experimental import mamba_tail_fold as mtf
from vllm_torchtpu.models.qwen4_exp.experimental import plan


def test_prefill_checkpoint_of_masks_dead_rows():
    md = SimpleNamespace(
        mamba_prefill_ckpt_offsets=torch.tensor([0, 256, 512, 128, 64, 999]),
        mamba_prefill_ckpt_indices=torch.tensor([7, -1, 3, 0, 5, 9]),
    )
    offsets, blocks = mtf.prefill_checkpoint_of(md, 5)
    assert offsets.dtype == blocks.dtype == torch.int32
    # Live only with offset > 0 and a block >= 0; dead rows get (0, block 0).
    assert offsets.tolist() == [0, 0, 512, 128, 64]
    assert blocks.tolist() == [0, 0, 3, 0, 5]


@pytest.mark.parametrize(
    "missing", ["mamba_prefill_ckpt_offsets", "mamba_prefill_ckpt_indices"]
)
def test_prefill_checkpoint_of_none_without_metadata(missing):
    fields = {
        "mamba_prefill_ckpt_offsets": torch.zeros(2),
        "mamba_prefill_ckpt_indices": torch.zeros(2),
    }
    fields[missing] = None
    assert mtf.prefill_checkpoint_of(SimpleNamespace(**fields), 2) is None


@pytest.mark.parametrize(
    "unit, chunk_pair, want",
    [
        (0, False, 1024),  # off: the block itself
        (1024, True, 1024),  # the block itself
        (256, False, 256),
        (256, True, 256),
        (128, False, 128),
        (128, True, ValueError),  # not a multiple of the 256-row paired tile
        (64, False, ValueError),  # not a multiple of the 128-row tile
        (384, False, ValueError),  # does not divide the block
    ],
)
def test_fold_unit(unit, chunk_pair, want):
    with plan.override(
        VLLM_TPU_MAMBA_TAIL_FOLD_UNIT=unit, TPU_GDN_CHUNK_PAIR=chunk_pair
    ):
        if want is ValueError:
            with pytest.raises(ValueError, match="VLLM_TPU_MAMBA_TAIL_FOLD_UNIT"):
                mtf.fold_unit(1024)
        else:
            assert mtf.fold_unit(1024) == want


def _cfg(dcp=1, pcp=1):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp, prefill_context_parallel_size=pcp
        )
    )


@pytest.mark.parametrize(
    "cfg, main_kv_dcp, allow_dcp, want",
    [
        (_cfg(), 1, False, None),
        (_cfg(), 2, False, "VLLM_TPU_QSA_MAIN_KV_DCP=2"),
        (_cfg(), 2, True, None),  # VLLM_TPU_MAMBA_TAIL_FOLD_DCP allows main-KV DCP
        (_cfg(dcp=2), 1, True, "decode_context_parallel_size=2"),
        (_cfg(pcp=2), 1, True, "prefill_context_parallel_size=2"),
    ],
)
def test_fold_blocked_by_context_parallel(cfg, main_kv_dcp, allow_dcp, want):
    with plan.override(VLLM_TPU_MAMBA_TAIL_FOLD_DCP=allow_dcp):
        assert mtf.fold_blocked_by_context_parallel(cfg, main_kv_dcp) == want


@pytest.mark.parametrize("unit, expected_alignment", [(0, 1024), (256, 256)])
def test_with_prefill_checkpoint_updates_manager_config(unit, expected_alignment):
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import MambaSpec

    base = MambaManager.layer_config(
        MambaSpec(
            block_size=1024,
            shapes=((4, 128), (8, 64, 32)),
            dtypes=(torch.bfloat16, torch.float32),
        ),
        enable_prefix_caching=True,
        num_speculative_blocks=1,
    )
    with plan.override(VLLM_TPU_MAMBA_TAIL_FOLD_UNIT=unit, TPU_GDN_CHUNK_PAIR=False):
        updated = mtf.with_prefill_checkpoint(base)
    assert updated.spec == base.spec
    assert updated.manager_config.manager_cls is MambaManager
    params = updated.manager_config.params
    assert params.enable_prefix_caching is True
    assert params.num_speculative_blocks == 1
    assert params.num_prefill_checkpoint_blocks == 1
    assert params.prefill_checkpoint_alignment == expected_alignment
