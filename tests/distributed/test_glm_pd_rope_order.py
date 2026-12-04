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
"""P/D: the cached rope channel order must enter the GLM layout fingerprint.

The decode permutes the q and k_pe rope projection columns into half-split
order after load (TPU_MLA_ROPE_NEOX_PERMUTE, and TPU_INDEXER_ROPE_NEOX_PERMUTE
for the indexer key; both on by default), so its MLA cache holds P k_pe. A
producer without the permute caches k_pe in the checkpoint's interleaved order.
The pages have the same geometry, so both legs fingerprint alike, and the
decode reads the producer's rope bytes in the wrong channel order: every loaded
token's rope score is wrong while its latent (nope) bytes are right.

Intended home: tests/distributed/ of the decode tree (it imports helpers from
test_glm_pp_dcp_sal.py next to it). Fails on 6a4b7c595f (the fingerprint has no
rope-order input); passes with rope-order-fingerprint.patch.
"""

from unittest.mock import patch

import pytest
import torch
import vllm.model_executor.custom_op as custom_op_mod
from vllm.config.compilation import CompilationConfig, CompilationMode
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as rlf
from vllm_torchtpu.layers.adapter.custom_ops import mla_attention_op as mla_op

from .test_glm_pp_dcp_sal import (
    GOLDEN_SAL_FINGERPRINT,
    GOLDEN_SAL_PAYLOAD,
    PAGE,
    STAGE_LAYERS,
    _glm_layout_getter,
    _glm_versions,
    _stage_manifest,
)

_MOD = "vllm_torchtpu.distributed.kv_transfer.tpu_connector"
ROPE = 64
GLM_ROPE_THETA = 8_000_000.0  # GLM-5.2 config rope_parameters (rope_type default)


def _fingerprint(layers, **rope_order):
    return rlf.measured_glm_layout_fingerprint(
        _stage_manifest(layers, sal=True),
        page_tokens=PAGE,
        layout_getter=_glm_layout_getter,
        package_version=_glm_versions,
        hash_indexer=False,
        indexer_seq_along_lane=True,
        **rope_order,
    )


def test_interleaved_rope_keeps_the_cross_tree_golden():
    # A peer caching the interleaved order declares nothing: the producer
    # tree, which has no permute, keeps fingerprinting as it does today.
    for layers in (STAGE_LAYERS[0], STAGE_LAYERS[7], range(79)):
        fingerprint, payload = _fingerprint(
            layers, mla_rope_half_split=False, indexer_rope_half_split=False
        )
        assert payload == GOLDEN_SAL_PAYLOAD
        assert fingerprint == GOLDEN_SAL_FINGERPRINT


@pytest.mark.parametrize(
    ("mla_half", "indexer_half"), [(True, True), (True, False), (False, True)]
)
def test_half_split_decode_never_pairs_with_an_interleaved_producer(
    mla_half, indexer_half
):
    # Mode 2 arm A v2: both legs logged 668dd54c..., the decode read producer
    # rope bytes as P k_pe, and the continuation was wrong.
    producer, _ = _fingerprint(STAGE_LAYERS[0])
    decode, payload = _fingerprint(
        range(79), mla_rope_half_split=mla_half, indexer_rope_half_split=indexer_half
    )
    assert decode != producer
    assert payload.get("mla_rope_order") == ("half_split" if mla_half else None)
    assert payload.get("indexer_rope_order") == ("half_split" if indexer_half else None)


class _FakeIndexer(torch.nn.Module):
    pass


def test_rope_order_is_read_from_the_permuted_layers(monkeypatch):
    # The connector reads the order the layers actually cache (the flag a
    # layer sets once its post-load permute ran), not the env's intent.
    monkeypatch.setattr(mla_op, "VllmTPUIndexer", _FakeIndexer)
    model = torch.nn.Module()
    model.attn = torch.nn.Module()
    model.attn.indexer = _FakeIndexer()
    assert tc._glm_rope_half_split(model) == (False, False)
    model.attn._rope_neox_permuted = True
    assert tc._glm_rope_half_split(model) == (True, False)
    model.attn.indexer._rope_neox_permuted = True
    assert tc._glm_rope_half_split(model) == (True, True)
    # No model to read: the env's intent stands in (errs toward refusing).
    with (
        patch(f"{_MOD}.tpu_envs.TPU_MLA_ROPE_NEOX_PERMUTE", True),
        patch(f"{_MOD}.tpu_envs.TPU_INDEXER_ROPE_NEOX_PERMUTE", False),
    ):
        assert tc._glm_rope_half_split(None) == (True, False)


def _glm_rope():
    """GLM-5.2's MLA rope as vLLM builds it on both pins: GPT-J style."""
    cfg = CompilationConfig(mode=CompilationMode.NONE, custom_ops=["none"])
    with patch.object(custom_op_mod, "get_cached_compilation_config", lambda: cfg):
        return RotaryEmbedding(
            head_size=ROPE,
            rotary_dim=ROPE,
            max_position_embeddings=4096,
            base=GLM_ROPE_THETA,
            is_neox_style=False,
            dtype=torch.float32,
        )


def test_permuted_decode_misreads_interleaved_rope_bytes():
    # Why the declaration is needed. q at the decode's first computed position
    # (4, the last token of the 5-token capital probe), keys at 0..3 (the
    # loaded tokens).
    rope = _glm_rope()
    assert mla_op.rope_half_split_supported(rope, ROPE)  # the decode permutes GLM
    perm = mla_op.mla_rope_half_split_perm(ROPE)
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(4, 1, ROPE, generator=gen)
    k = torch.randn(4, 1, ROPE, generator=gen)
    q_pos = torch.full((4,), 4)
    k_pos = torch.arange(4)

    def gptj(pos, x):
        return rope.forward_native(pos, x.clone(), x.clone())[1]

    def neox(pos, x):
        return mla_op.rope_half_split(rope, pos, x.clone(), x.clone())[1]

    reference = (gptj(q_pos, q) * gptj(k_pos, k)).sum(-1)
    producer_k = gptj(k_pos, k)  # interleaved, as the producer caches it
    decode_q = neox(q_pos, q[..., perm])  # permuted projections, NeoX rope
    decode_native_k = neox(k_pos, k[..., perm])  # P k_pe, as the decode caches it
    torch.testing.assert_close((decode_q * decode_native_k).sum(-1), reference)
    torch.testing.assert_close((decode_q * producer_k[..., perm]).sum(-1), reference)
    cross = (decode_q * producer_k).sum(-1)
    assert (cross - reference).abs().max() > 0.5 * reference.abs().max()
