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
"""Unit tests for MoE chunk pipelining, mathematical derivation, and contract checks."""

import inspect
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed import tpu_communicator
from vllm_torchtpu.layers.adapter.fused_moe import fused_moe_gmm
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    calculate_moe_chunks,
    combine_parts,
    enable_pipelined_collective_and_compute,
    pipelined_fused_moe_gmm,
)
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a16 import (  # noqa: E501
    VllmCompressedTensorsW4A16MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_mxfp4 import (  # noqa: E501
    VllmCompressedTensorsW4ANMxfp4MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU
from vllm_torchtpu.layers.adapter.quantization.mxfp4 import VllmMxfp4MoEMethod
from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4MoEMethod
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedFusedMoEMethod,
)


def _make_mock_moe_config():
    return SimpleNamespace(
        experts_per_token=8,
        is_sequence_parallel=False,
        moe_parallel_config=SimpleNamespace(use_ep=False),
        group_size=32,
    )


def test_env_var_default_and_override():
    """Verify TPU_MOE_COLLECTION_CHUNK_SIZE default is 0 and parses positive ints."""
    with patch.dict(os.environ, {}, clear=True):
        assert envs.TPU_MOE_COLLECTION_CHUNK_SIZE == 0

    with patch.dict(os.environ, {"TPU_MOE_COLLECTION_CHUNK_SIZE": "16384"}):
        assert envs.TPU_MOE_COLLECTION_CHUNK_SIZE == 16384

    with patch.dict(os.environ, {"TPU_MOE_COLLECTION_CHUNK_SIZE": "0"}):
        assert envs.TPU_MOE_COLLECTION_CHUNK_SIZE == 0


def test_enable_pipelined_collective_and_compute():
    """Verify enable_pipelined_collective_and_compute reflects
    TPU_MOE_COLLECTION_CHUNK_SIZE > 0."""
    with patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 0):
        assert enable_pipelined_collective_and_compute() is False

    with patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 16384):
        assert enable_pipelined_collective_and_compute() is True


def test_enable_pipelined_collective_allows_pcp():
    """Verify PCP does not disable MoE collective chunking."""
    with patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 16384):
        assert enable_pipelined_collective_and_compute() is True


@pytest.mark.parametrize(
    "method_cls",
    [
        VllmFp8MoEMethodTPU,
        VllmUnquantizedFusedMoEMethod,
        VllmMxfp4MoEMethod,
        VllmNvfp4MoEMethod,
        VllmCompressedTensorsW4A16MoEMethod,
        VllmCompressedTensorsW4ANMxfp4MoEMethod,
    ],
)
def test_supports_internal_mk_property(method_cls):
    """Verify supports_internal_mk is True when chunk_size > 0, False when 0 across
    all 6 quantization classes."""
    prop = method_cls.supports_internal_mk
    assert isinstance(prop, property)

    with patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 0):
        assert prop.fget(None) is False

    with patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 16384):
        assert prop.fget(None) is True


def test_calculate_moe_chunks_math():
    """Verify chunk calculation: N_chunk = ceil((DP * S) / C),
    S_chunk = S // N_chunk."""
    # S=8192, DP=4, C=16384 -> T_global=32768 -> N_chunk=2, S_chunk=4096
    num_chunks, chunk_size_local = calculate_moe_chunks(
        seq_len=8192, parallel_size=4, chunk_size=16384
    )
    assert num_chunks == 2
    assert chunk_size_local == 4096

    # S=4096, DP=4, C=16384 -> T_global=16384 -> N_chunk=1, S_chunk=4096
    num_chunks, chunk_size_local = calculate_moe_chunks(
        seq_len=4096, parallel_size=4, chunk_size=16384
    )
    assert num_chunks == 1
    assert chunk_size_local == 4096

    # S=4096, DP=8, C=16384 -> T_global=32768 -> N_chunk=2, S_chunk=2048
    num_chunks, chunk_size_local = calculate_moe_chunks(
        seq_len=4096, parallel_size=8, chunk_size=16384
    )
    assert num_chunks == 2
    assert chunk_size_local == 2048

    # Sub-threshold: S=1024, DP=4, C=16384 -> T_global=4096 -> N_chunk=1, S_chunk=1024
    num_chunks, chunk_size_local = calculate_moe_chunks(
        seq_len=1024, parallel_size=4, chunk_size=16384
    )
    assert num_chunks == 1
    assert chunk_size_local == 1024

    # Non-multiple global:
    # S=3072, DP=8, C=16384 -> T_global=24576 -> N_chunk=2, S_chunk=1536
    num_chunks, chunk_size_local = calculate_moe_chunks(
        seq_len=3072, parallel_size=8, chunk_size=16384
    )
    assert num_chunks == 2
    assert chunk_size_local == 1536

    # Non-multiple global:
    # S=8000, DP=4, C=16384 -> T_global=32000 -> N_chunk=2, S_chunk=4000
    num_chunks, chunk_size_local = calculate_moe_chunks(
        seq_len=8000, parallel_size=4, chunk_size=16384
    )
    assert num_chunks == 2
    assert chunk_size_local == 4000

    # Zero/Empty sequence length guard
    num_chunks, chunk_size_local = calculate_moe_chunks(
        seq_len=0, parallel_size=4, chunk_size=16384
    )
    assert num_chunks == 1
    assert chunk_size_local == 0


def test_calculate_moe_chunks_validation_errors():
    """Verify invalid token/chunk geometries raise clear ValueErrors."""
    # Local tokens (5001) with DP=4, C=16384 -> T=20004 -> N_chunk=2, but 5001 % 2 != 0
    with pytest.raises(ValueError, match="not divisible by chunk count"):
        calculate_moe_chunks(seq_len=5001, parallel_size=4, chunk_size=16384)

    # Local tokens (3) with DP=4, C=6 -> T=12 -> N_chunk=2, but 3 % 2 != 0
    with pytest.raises(ValueError, match="not divisible by chunk count"):
        calculate_moe_chunks(seq_len=3, parallel_size=4, chunk_size=6)


class _MockCollectiveGroup:
    """Mock collective group tracking calls and verifying order."""

    def __init__(self, world_size=4, rank=0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.call_log = []

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        self.call_log.append(("all_gather", tensor.shape, tensor.dtype))
        # Replicate along dim=0 across world_size
        return torch.cat([tensor] * self.world_size, dim=dim)

    def reduce_scatter(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        self.call_log.append(("reduce_scatter", tensor.shape, tensor.dtype))
        chunks = tensor.chunk(self.world_size, dim=dim)
        return chunks[self.rank_in_group]


def test_pipelined_moe_execution_flow_and_numerical_parity():
    """Verify pipelined execution interleaving collectives and compute with
    numerical parity."""
    dp_group = _MockCollectiveGroup(world_size=4, rank=0)
    seq_len = 8192
    hidden_dim = 128
    topk = 2
    num_experts = 4

    # Dummy inputs
    hidden_states = torch.randn(seq_len, hidden_dim, dtype=torch.bfloat16)
    topk_weights = torch.ones(seq_len, topk, dtype=torch.bfloat16) / topk
    topk_ids = torch.zeros(seq_len, topk, dtype=torch.int32)

    # Dummy weights
    w1 = torch.randn(num_experts, hidden_dim, hidden_dim * 2, dtype=torch.bfloat16)
    w2 = torch.randn(num_experts, hidden_dim * 2, hidden_dim, dtype=torch.bfloat16)

    def mock_kernel_fn(hidden_states, *args, **kwargs):
        # Linear compute for parity check: hs * 2.0
        return hidden_states * 2.0

    with (
        patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 16384),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.get_pcp_group",
            return_value=None,
        ),
        patch(
            "vllm_torchtpu.distributed.tpu_communicator.get_dp_group",
            return_value=dp_group,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.fused_moe_gmm",
            side_effect=mock_kernel_fn,
        ),
    ):
        out = pipelined_fused_moe_gmm(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            experts_start=None,
            topk=topk,
            activation="silu",
        )

    # Output shape should match original local hidden_states (S, H)
    assert out.shape == (seq_len, hidden_dim)

    # Numerical parity check: each token should be exactly hs * 2.0
    torch.testing.assert_close(out, hidden_states * 2.0)

    # Call log should record 2 all-gathers (for hidden_states, topk_weights, topk_ids)
    # and 2 reduce-scatters
    ag_calls = [c for c in dp_group.call_log if c[0] == "all_gather"]
    rs_calls = [c for c in dp_group.call_log if c[0] == "reduce_scatter"]
    # Rows + one packed routing buffer per chunk * 2 chunks = 4 all_gather calls
    assert len(ag_calls) == 4
    # 1 tensor reduce-scattered per chunk * 2 chunks = 2 reduce_scatter calls
    assert len(rs_calls) == 2


def test_pcp_uses_chunk_pipeline_and_not_dp_collectives():
    """Verify PCP selects its own group and executes multiple MoE chunks."""
    pcp_group = _MockCollectiveGroup(world_size=4, rank=0)
    dp_group = _MockCollectiveGroup(world_size=1, rank=0)
    seq_len = 8192
    hidden_dim = 16
    topk = 2
    hidden_states = torch.randn(seq_len, hidden_dim, dtype=torch.bfloat16)
    topk_weights = torch.ones(seq_len, topk, dtype=torch.bfloat16) / topk
    topk_ids = torch.zeros(seq_len, topk, dtype=torch.int32)

    def mock_kernel_fn(hidden_states, *args, **kwargs):
        return hidden_states * 2.0

    with (
        patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 16384),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.get_pcp_group",
            return_value=pcp_group,
        ),
        patch(
            "vllm_torchtpu.distributed.tpu_communicator.get_dp_group",
            return_value=dp_group,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.fused_moe_gmm",
            side_effect=mock_kernel_fn,
        ),
    ):
        out = pipelined_fused_moe_gmm(
            hidden_states=hidden_states,
            w1=torch.empty(0),
            w2=torch.empty(0),
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            experts_start=None,
            topk=topk,
            activation="silu",
        )

    torch.testing.assert_close(out, hidden_states * 2.0)
    # Rows + one packed routing buffer per chunk * 2 chunks.
    assert len([c for c in pcp_group.call_log if c[0] == "all_gather"]) == 4
    assert len([c for c in pcp_group.call_log if c[0] == "reduce_scatter"]) == 2
    assert dp_group.call_log == []


def test_fp8_all_gather_is_off_by_default():
    """The flag is opt-in: nothing quantizes the gather unless it is set."""
    with patch.dict(os.environ, {}, clear=True):
        assert envs.TPU_MOE_FP8_ALL_GATHER is False


def test_fp8_all_gather_alone_claims_the_collectives():
    """The fp8 method has to own the gather to be the one quantizing it.

    Chunk pipelining is off here, so this is the flag's own doing: without it
    vLLM would issue the all-gather itself, in the activations' full width,
    and the layer would never see the tokens before the wire.
    """
    prop = VllmFp8MoEMethodTPU.supports_internal_mk
    with (
        patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 0),
        patch.object(envs, "TPU_MOE_FP8_ALL_GATHER", True),
    ):
        assert prop.fget(None) is True

    # No other method reads the flag, so none of them changes hands over it.
    for method_cls in (
        VllmUnquantizedFusedMoEMethod,
        VllmMxfp4MoEMethod,
        VllmNvfp4MoEMethod,
        VllmCompressedTensorsW4A16MoEMethod,
        VllmCompressedTensorsW4ANMxfp4MoEMethod,
    ):
        with (
            patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 0),
            patch.object(envs, "TPU_MOE_FP8_ALL_GATHER", True),
        ):
            assert method_cls.supports_internal_mk.fget(None) is False


def _run_with_fp8_all_gather(
    hidden_states, *, group, chunk_size=0, fp8_all_gather=True, w1=None
):
    """Drive pipelined_fused_moe_gmm with an identity kernel.

    Standing in for the real kernel with the identity lets the assertions be
    about what the pipeline handed it: the gather is the only thing the flag
    touches, so a kernel that returns its input turns the whole call into a
    round trip of the activations through the wire.
    """
    seq_len, hidden_dim = hidden_states.shape
    topk = 2
    calls = []

    def mock_kernel_fn(**kwargs):
        calls.append(kwargs)
        return kwargs["hidden_states"]

    with (
        patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", chunk_size),
        patch.object(envs, "TPU_MOE_FP8_ALL_GATHER", fp8_all_gather),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.get_pcp_group",
            return_value=None,
        ),
        patch(
            "vllm_torchtpu.distributed.tpu_communicator.get_dp_group",
            return_value=group,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.fused_moe_gmm",
            side_effect=mock_kernel_fn,
        ),
    ):
        out = pipelined_fused_moe_gmm(
            hidden_states=hidden_states,
            w1=torch.empty(0) if w1 is None else w1,
            w2=torch.empty(0),
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            topk_weights=torch.ones(seq_len, topk, dtype=hidden_states.dtype) / topk,
            topk_ids=torch.zeros(seq_len, topk, dtype=torch.int32),
            experts_start=None,
            topk=topk,
            activation="silu",
        )
    assert out.shape == (seq_len, hidden_dim)
    return out, calls


def test_fp8_all_gather_puts_eight_bit_rows_on_the_wire():
    group = _MockCollectiveGroup(world_size=4, rank=0)
    hidden_states = torch.randn(64, 1536, dtype=torch.bfloat16)

    out, calls = _run_with_fp8_all_gather(hidden_states, group=group)

    # The rows cross as int8 -- the same eight bits as fp8, in a dtype every
    # collective backend carries -- next to one f32 scale per row. The routing
    # tensors gathered after them keep their own dtypes and are not the point.
    gathers = [(c[1], c[2]) for c in group.call_log if c[0] == "all_gather"]
    assert gathers[0] == (hidden_states.shape, torch.int8)
    assert gathers[1] == ((64, 1), torch.float32)
    assert not [
        dtype
        for shape, dtype in gathers
        if shape == hidden_states.shape and dtype is not torch.int8
    ]

    # The narrow form stops at the wire: the kernel is handed the activations
    # back in their own dtype and full width, exactly as it would be with the
    # flag off, so nothing downstream has to know the gather was quantized.
    kwargs = calls[0]
    assert kwargs["hidden_states"].shape == (64 * 4, 1536)
    assert kwargs["hidden_states"].dtype is torch.bfloat16

    # e4m3 keeps four mantissa bits, so a round trip lands within 1/32.
    torch.testing.assert_close(
        out, hidden_states, rtol=1.0 / 32, atol=float(hidden_states.abs().max()) / 32
    )


def test_fp8_all_gather_takes_a_hidden_size_no_block_would_divide():
    """Per-row scales make the hidden size the gather's business, not a
    precondition: 576 is not a multiple of any width the gmm blocks in, and it
    still crosses whole, unpadded, one scale per row."""
    group = _MockCollectiveGroup(world_size=2, rank=0)
    hidden_states = torch.randn(8, 576, dtype=torch.bfloat16)

    out, calls = _run_with_fp8_all_gather(hidden_states, group=group)

    gathers = [(c[1], c[2]) for c in group.call_log if c[0] == "all_gather"]
    assert gathers[0] == ((8, 576), torch.int8)
    assert gathers[1] == ((8, 1), torch.float32)
    assert calls[0]["hidden_states"].shape == (16, 576)
    torch.testing.assert_close(
        out, hidden_states, rtol=1.0 / 32, atol=float(hidden_states.abs().max()) / 32
    )


def test_fp8_all_gather_restores_every_chunk_of_the_pipeline():
    """Each chunk is quantized and restored against its own rows.

    Two chunks are in flight at once here, and each carries a scale derived
    from its own tokens. Restoring a chunk against the other one's scale would
    leave the concatenated output nowhere near the input.
    """
    group = _MockCollectiveGroup(world_size=4, rank=0)
    hidden_states = torch.randn(64, 512, dtype=torch.bfloat16)
    # 64 local tokens * 4 ranks / 128 = 2 chunks.
    out, calls = _run_with_fp8_all_gather(hidden_states, group=group, chunk_size=128)

    assert len(calls) == 2
    for kwargs in calls:
        assert kwargs["hidden_states"].shape == (32 * 4, 512)
        assert kwargs["hidden_states"].dtype is torch.bfloat16

    torch.testing.assert_close(
        out, hidden_states, rtol=1.0 / 32, atol=float(hidden_states.abs().max()) / 32
    )


def test_fp8_all_gather_declines_on_a_single_rank():
    """Nothing crosses the wire on one rank, so rounding would buy nothing."""
    group = _MockCollectiveGroup(world_size=1, rank=0)
    hidden_states = torch.randn(64, 512, dtype=torch.bfloat16)

    out, calls = _run_with_fp8_all_gather(hidden_states, group=group)

    assert not [
        c for c in group.call_log if c[0] == "all_gather" and c[2] is torch.int8
    ]
    assert calls[0]["hidden_states"].dtype is torch.bfloat16
    # Declining means no rounding at all, so this is exact, not approximate.
    assert torch.equal(out, hidden_states)


def test_fp8_all_gather_off_leaves_the_gather_in_full_width():
    group = _MockCollectiveGroup(world_size=4, rank=0)
    hidden_states = torch.randn(64, 128, dtype=torch.bfloat16)

    out, calls = _run_with_fp8_all_gather(
        hidden_states, group=group, fp8_all_gather=False
    )

    assert [c[2] for c in group.call_log if c[0] == "all_gather"][0] is torch.bfloat16
    assert calls[0]["hidden_states"].dtype is torch.bfloat16
    assert torch.equal(out, hidden_states)


@pytest.mark.parametrize("chunk_size", [0, 128])
def test_fp8_all_gather_keeps_bf16_for_fp4_weights(chunk_size):
    """DP 4 with native fp4 experts (W4A16): gmm keeps bf16 activations for
    them, so the gather must not round the rows to fp8 either, in the
    single-chunk and the pipelined path. Control: fp8 weights take the int8
    wire (a hidden size that does not pack keeps it)."""
    hidden_states = torch.randn(64, 384, dtype=torch.bfloat16)
    w1_fp4 = torch.empty((2, 384, 8), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)

    group = _MockCollectiveGroup(world_size=4, rank=0)
    with patch("vllm_torchtpu.layers.adapter.pipelined_fused_moe.logger") as logger:
        out, calls = _run_with_fp8_all_gather(
            hidden_states, group=group, chunk_size=chunk_size, w1=w1_fp4
        )
    # The skip is logged once per layer call (info_once dedups per process).
    skips = [
        c
        for c in logger.info_once.call_args_list
        if "TPU_MOE_FP8_ALL_GATHER=1 is skipped" in c.args[0]
    ]
    assert len(skips) == 1 and skips[0].args[1:] == ("DP", 4)
    gathered = [c[2] for c in group.call_log if c[0] == "all_gather"]
    assert torch.int8 not in gathered and gathered[0] is torch.bfloat16
    assert all(c["hidden_states"].dtype is torch.bfloat16 for c in calls)
    assert torch.equal(out, hidden_states)

    control = _MockCollectiveGroup(world_size=4, rank=0)
    with patch(
        "vllm_torchtpu.layers.adapter.pipelined_fused_moe.logger"
    ) as control_logger:
        _run_with_fp8_all_gather(
            hidden_states,
            group=control,
            chunk_size=chunk_size,
            w1=torch.empty((2, 384, 16), dtype=torch.float8_e4m3fn),
        )
    assert not [
        c
        for c in control_logger.info_once.call_args_list
        if "TPU_MOE_FP8_ALL_GATHER=1 is skipped" in c.args[0]
    ]
    assert torch.int8 in [c[2] for c in control.call_log if c[0] == "all_gather"]


@pytest.mark.parametrize("chunk_size", [0, 128])
def test_fp8_all_gather_hands_fp8_rows_to_the_kernel(chunk_size):
    """FP8 weights over a hidden size that packs: each rank's rows are
    quantized once, gathered as int32 rows with 1-D float32 scales (packed with
    the routing tensors), and handed to the kernel that way, in the single-chunk
    and the pipelined path."""
    seq_len, hidden_dim, topk = 64, 512, 2
    hidden_states = torch.randn(seq_len, hidden_dim, dtype=torch.bfloat16)
    group = _MockCollectiveGroup(world_size=4, rank=0)
    calls = []

    def mock_quantize(hs):
        return (
            torch.zeros(hs.shape[0], hs.shape[1] // 4, dtype=torch.int32),
            torch.ones(hs.shape[0], dtype=torch.float32),
        )

    def mock_kernel_fn(**kwargs):
        calls.append(kwargs)
        rows = kwargs["hidden_states"]
        return torch.zeros(rows.shape[0], rows.shape[1] * 4, dtype=kwargs["act_dtype"])

    with (
        patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", chunk_size),
        patch.object(envs, "TPU_MOE_FP8_ALL_GATHER", True),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.get_pcp_group",
            return_value=None,
        ),
        patch(
            "vllm_torchtpu.distributed.tpu_communicator.get_dp_group",
            return_value=group,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.quantize_rows_for_moe",
            side_effect=mock_quantize,
        ),
        # The weights' and the permute's checks read the TPU's MXU, fp8 and
        # SparseCore support.
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe._gmm_takes_fp8_rows",
            return_value=True,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe._sc_gathers_fp8_rows",
            return_value=True,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.fused_moe_gmm",
            side_effect=mock_kernel_fn,
        ),
    ):
        out = pipelined_fused_moe_gmm(
            hidden_states=hidden_states,
            w1=torch.empty((2, hidden_dim, 16), dtype=torch.float8_e4m3fn),
            w2=torch.empty(0),
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            topk_weights=torch.ones(seq_len, topk, dtype=torch.bfloat16) / topk,
            topk_ids=torch.zeros(seq_len, topk, dtype=torch.int32),
            experts_start=None,
            topk=topk,
            activation="silu",
        )

    assert out.shape == (seq_len, hidden_dim) and out.dtype == torch.bfloat16
    gathered = [c[1:] for c in group.call_log if c[0] == "all_gather"]
    # Per chunk: the rows, then one flat buffer of weights, ids and scales.
    words = seq_len // len(calls) * (topk + topk + 1)
    assert gathered[:2] == [
        ((seq_len // len(calls), hidden_dim // 4), torch.int32),
        ((words,), torch.int32),
    ]
    assert {dtype for _, dtype in gathered} == {torch.int32}
    assert calls
    for call in calls:
        assert call["hidden_states"].dtype is torch.int32
        assert call["lhs_scale"].shape == (call["hidden_states"].shape[0],)
        assert call["act_dtype"] is torch.bfloat16


class TestMoEForwardPrecisionBranches:
    """Tests protecting apply_monolithic call paths and signature parity across all MoE
    precision methods."""

    def test_fused_moe_and_pipelined_signature_parity(self):
        """Ensure fused_moe_gmm and pipelined_fused_moe_gmm maintain
        signature parity (apart from pipelined-only collective flags).

        Prevents changes to fused_moe_gmm parameter list that break
        pipelined_fused_moe_gmm.
        """
        sig_fused = inspect.signature(fused_moe_gmm)
        sig_pipelined = inspect.signature(pipelined_fused_moe_gmm)

        pipelined_only = {"is_sequence_parallel", "max_combine_parts"}
        # The pipeline passes these for the rows it gathers itself, and the
        # combine parts for the reduce-scatters it runs.
        fused_only = {"lhs_scale", "act_dtype", "combine_parts", "combine_groups"}
        pipelined_shared = [
            k for k in sig_pipelined.parameters if k not in pipelined_only
        ]
        fused_shared = [k for k in sig_fused.parameters if k not in fused_only]
        assert fused_shared == pipelined_shared, (
            "Signature parameter mismatch between "
            f"fused_moe_gmm ({list(sig_fused.parameters.keys())}) "
            f"and pipelined_fused_moe_gmm ({list(sig_pipelined.parameters.keys())})."
        )

    def test_pipelined_fused_moe_rejects_invalid_row_info_shape(self):
        """row_info passed to pipelined_fused_moe_gmm must be a 1-D local mask
        matching hidden_states.shape[0]."""
        with pytest.raises(ValueError, match="1-D local row_info mask"):
            pipelined_fused_moe_gmm(
                hidden_states=torch.randn(4, 64, dtype=torch.bfloat16),
                w1=torch.empty(0),
                w2=torch.empty(0),
                w1_scale=None,
                w2_scale=None,
                w1_bias=None,
                w2_bias=None,
                topk_weights=torch.ones(4, 2, dtype=torch.bfloat16) * 0.5,
                topk_ids=torch.zeros(4, 2, dtype=torch.int32),
                experts_start=None,
                topk=2,
                activation="silu",
                skip_padded_tokens=True,
                row_info=torch.zeros(2, dtype=torch.bool),
            )

    def test_pipelined_fused_moe_rejects_row_info_with_sequence_parallel(self):
        """pipelined_fused_moe_gmm rejects row_info when is_sequence_parallel=True."""
        with pytest.raises(NotImplementedError, match="is_sequence_parallel=True"):
            pipelined_fused_moe_gmm(
                hidden_states=torch.randn(4, 64, dtype=torch.bfloat16),
                w1=torch.empty(0),
                w2=torch.empty(0),
                w1_scale=None,
                w2_scale=None,
                w1_bias=None,
                w2_bias=None,
                topk_weights=torch.ones(4, 2, dtype=torch.bfloat16) * 0.5,
                topk_ids=torch.zeros(4, 2, dtype=torch.int32),
                experts_start=None,
                topk=2,
                activation="silu",
                skip_padded_tokens=True,
                row_info=torch.tensor([False, False, True, True], dtype=torch.bool),
                is_sequence_parallel=True,
            )

    @pytest.mark.parametrize(
        "chunk_size, world_size, per_rank_valid_counts",
        [
            # Single-rank: skips all_gather and forwards the local mask.
            (1024, 1, [5]),
            # Multi-rank, single chunk: gathers distinct per-rank masks once.
            (1024, 4, [5, 0, 8, 2]),
            # Multi-rank, 2 chunks of 4 local rows: slices gathered masks per chunk.
            (16, 4, [6, 0, 8, 3]),
        ],
        ids=["single_rank", "single_chunk_dp4", "multi_chunk_dp4"],
    )
    def test_pipelined_fused_moe_row_info_gather_and_chunk_slicing(
        self, chunk_size, world_size, per_rank_valid_counts
    ):
        """Pipelined MoE skips all_gather at world_size=1, gathers the boolean
        row_info mask once (as int8) at world_size>1, and slices per chunk."""
        seq_len, hidden_dim, topk = 8, 16, 2
        per_rank_masks = [
            [i >= valid for i in range(seq_len)] for valid in per_rank_valid_counts
        ]
        num_chunks = (
            1
            if world_size == 1 or seq_len * world_size <= chunk_size
            else (seq_len * world_size + chunk_size - 1) // chunk_size
        )
        chunk_local = seq_len // num_chunks
        expected_seen_row_infos = [
            [
                flag
                for rank_mask in per_rank_masks
                for flag in rank_mask[c * chunk_local : (c + 1) * chunk_local]
            ]
            for c in range(num_chunks)
        ]

        class _AsymmetricGroup(_MockCollectiveGroup):
            def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
                self.call_log.append(("all_gather", tensor.shape, tensor.dtype))
                if tensor.shape == (seq_len,) and tensor.dtype == torch.int8:
                    return torch.cat(
                        [torch.tensor(m, dtype=torch.int8) for m in per_rank_masks],
                        dim=0,
                    )
                return torch.cat([tensor] * self.world_size, dim=dim)

        dp_group = _AsymmetricGroup(world_size=world_size, rank=0)
        seen_row_infos: list[list[bool]] = []

        def mock_kernel_fn(**kwargs):
            ri = kwargs["row_info"]
            assert ri is not None and ri.dtype == torch.bool
            seen_row_infos.append(ri.tolist())
            return kwargs["hidden_states"]

        with (
            patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", chunk_size),
            patch(
                "vllm_torchtpu.layers.adapter.pipelined_fused_moe.get_pcp_group",
                return_value=None,
            ),
            patch(
                "vllm_torchtpu.distributed.tpu_communicator.get_dp_group",
                return_value=dp_group,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.pipelined_fused_moe.fused_moe_gmm",
                side_effect=mock_kernel_fn,
            ),
        ):
            out = pipelined_fused_moe_gmm(
                hidden_states=torch.randn(seq_len, hidden_dim, dtype=torch.bfloat16),
                w1=torch.empty(0),
                w2=torch.empty(0),
                w1_scale=None,
                w2_scale=None,
                w1_bias=None,
                w2_bias=None,
                topk_weights=torch.ones(seq_len, topk, dtype=torch.bfloat16) / topk,
                topk_ids=torch.zeros(seq_len, topk, dtype=torch.int32),
                experts_start=torch.zeros((), dtype=torch.int32),
                topk=topk,
                activation="silu",
                skip_padded_tokens=True,
                row_info=torch.tensor(per_rank_masks[0], dtype=torch.bool),
            )

        assert out.shape == (seq_len, hidden_dim)
        assert seen_row_infos == expected_seen_row_infos
        ag_calls = [c for c in dp_group.call_log if c[0] == "all_gather"]
        if world_size == 1:
            assert ag_calls == []
        else:
            row_info_gathers = [
                c for c in ag_calls if c[1] == (seq_len,) and c[2] == torch.int8
            ]
            assert len(row_info_gathers) == 1

    @pytest.mark.parametrize("pipelined", [False, True])
    def test_fp8_apply_monolithic_dispatches_with_exact_kwargs(self, pipelined):
        """Verify FP8 apply_monolithic passes identical valid
        kwargs to both branches."""
        layer = MagicMock()
        layer._experts_start = torch.zeros((), dtype=torch.int32)
        layer.w13_weight = torch.randn(4, 64, 128, dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        layer.w2_weight = torch.randn(4, 64, 64, dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        layer.w13_weight_scale_inv = torch.ones(4, 1, 1, 128, dtype=torch.float32)
        layer.w2_weight_scale_inv = torch.ones(4, 1, 1, 64, dtype=torch.float32)
        layer.w13_bias = torch.zeros(4, 1, 128, dtype=torch.float32)
        layer.w2_bias = torch.zeros(4, 1, 64, dtype=torch.float32)
        layer.moe_config.experts_per_token = 2
        layer.moe_config.is_sequence_parallel = True
        layer.moe_config.moe_parallel_config.use_ep = False

        method = MagicMock(spec=VllmFp8MoEMethodTPU)
        # Exercise GMM dispatch; an unset mock attribute would be truthy.
        method._use_adaptive_fused_moe = False
        method._tpu_activation_str = "silu"
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        router_logits = torch.randn(4, 8, dtype=torch.bfloat16)
        topk_weights = torch.ones(4, 2, dtype=torch.bfloat16) * 0.5
        topk_ids = torch.zeros(4, 2, dtype=torch.int32)

        mock_fused = MagicMock(return_value=x)
        mock_pipelined = MagicMock(return_value=x)
        mock_zero_padding = MagicMock(return_value=(topk_ids, topk_weights))

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.fp8.moe_routing.route",
                return_value=(topk_weights, topk_ids),
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.fp8.enable_pipelined_collective_and_compute",
                return_value=pipelined,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.fp8.fused_moe_gmm",
                mock_fused,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.fp8.pipelined_fused_moe_gmm",
                mock_pipelined,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.fp8.token_padding.zero_routing_weights_for_padding",
                mock_zero_padding,
            ),
            patch.object(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True),
        ):
            out = VllmFp8MoEMethodTPU.apply_monolithic(method, layer, x, router_logits)

        assert out is x
        mock_zero_padding.assert_called_once()
        assert mock_zero_padding.call_args.kwargs["is_sequence_parallel"] is True
        called_mock = mock_pipelined if pipelined else mock_fused
        called_mock.assert_called_once()
        call_kwargs = called_mock.call_args.kwargs
        if pipelined:
            assert call_kwargs["is_sequence_parallel"] is True
        target_fn = pipelined_fused_moe_gmm if pipelined else fused_moe_gmm
        bound = inspect.signature(target_fn).bind(**call_kwargs)
        assert bound.arguments["hidden_states"] is x
        assert bound.arguments["w1"] is layer.w13_weight

    @pytest.mark.parametrize("pipelined", [False, True])
    def test_unquantized_apply_monolithic_dispatches_with_exact_kwargs(self, pipelined):
        """Verify unquantized apply_monolithic passes identical valid
        kwargs to both branches."""
        layer = MagicMock()
        layer._experts_start = torch.zeros((), dtype=torch.int32)
        layer.w13_weight = torch.randn(4, 64, 128, dtype=torch.bfloat16)
        layer.w2_weight = torch.randn(4, 128, 64, dtype=torch.bfloat16)
        layer.w13_bias = torch.zeros(4, 1, 128, dtype=torch.float32)
        layer.w2_bias = torch.zeros(4, 1, 64, dtype=torch.float32)
        layer.moe_config.experts_per_token = 2
        layer.moe_config.is_sequence_parallel = True

        method = MagicMock()
        method._tpu_activation_str = "silu"
        method._skip_padded_tokens = False
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        router_logits = torch.randn(4, 8, dtype=torch.bfloat16)
        topk_weights = torch.ones(4, 2, dtype=torch.bfloat16) * 0.5
        topk_ids = torch.zeros(4, 2, dtype=torch.int32)

        mock_fused = MagicMock(return_value=x)
        mock_pipelined = MagicMock(return_value=x)

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.unquantized.moe_routing.route",
                return_value=(topk_weights, topk_ids),
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.unquantized.enable_pipelined_collective_and_compute",
                return_value=pipelined,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.unquantized.fused_moe_gmm",
                mock_fused,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.unquantized.pipelined_fused_moe_gmm",
                mock_pipelined,
            ),
        ):
            out = VllmUnquantizedFusedMoEMethod._forward_monolithic_tpu(
                method, layer, x, router_logits
            )

        assert out is x
        called_mock = mock_pipelined if pipelined else mock_fused
        called_mock.assert_called_once()
        call_kwargs = called_mock.call_args.kwargs
        if pipelined:
            assert call_kwargs["is_sequence_parallel"] is True
        target_fn = pipelined_fused_moe_gmm if pipelined else fused_moe_gmm
        bound = inspect.signature(target_fn).bind(**call_kwargs)
        assert bound.arguments["hidden_states"] is x
        assert bound.arguments["w1"] is layer.w13_weight
        assert bound.arguments["skip_padded_tokens"] is False
        assert bound.arguments["row_info"] is None

    @pytest.mark.parametrize("pipelined", [False, True])
    def test_mxfp4_apply_monolithic_dispatches_with_exact_kwargs(self, pipelined):
        """Verify MXFP4 forward monolithic passes identical valid
        kwargs to both branches."""
        layer = MagicMock()
        layer._experts_start = torch.zeros((), dtype=torch.int32)
        layer.w13_weight = torch.randn(4, 64, 128, dtype=torch.bfloat16)
        layer.w2_weight = torch.randn(4, 128, 64, dtype=torch.bfloat16)
        layer.w13_weight_scale = torch.ones(4, 1, 1, dtype=torch.float32)
        layer.w2_weight_scale = torch.ones(4, 1, 1, dtype=torch.float32)
        layer.w13_bias = None
        layer.w2_bias = None
        layer.moe_config.experts_per_token = 2
        layer.moe_config.is_sequence_parallel = True

        method = MagicMock()
        method._tpu_activation_str = "silu"
        method.rhs_quant_dtype = None
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        router_logits = torch.randn(4, 8, dtype=torch.bfloat16)
        topk_weights = torch.ones(4, 2, dtype=torch.bfloat16) * 0.5
        topk_ids = torch.zeros(4, 2, dtype=torch.int32)

        mock_fused = MagicMock(return_value=x)
        mock_pipelined = MagicMock(return_value=x)

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.mxfp4.moe_routing.route",
                return_value=(topk_weights, topk_ids),
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.mxfp4.enable_pipelined_collective_and_compute",
                return_value=pipelined,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.mxfp4.fused_moe_gmm",
                mock_fused,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.mxfp4.pipelined_fused_moe_gmm",
                mock_pipelined,
            ),
        ):
            out = VllmMxfp4MoEMethod._forward_monolithic_tpu(
                method, layer, x, router_logits
            )

        assert out is x
        called_mock = mock_pipelined if pipelined else mock_fused
        called_mock.assert_called_once()
        call_kwargs = called_mock.call_args.kwargs
        if pipelined:
            assert call_kwargs["is_sequence_parallel"] is True
        target_fn = pipelined_fused_moe_gmm if pipelined else fused_moe_gmm
        bound = inspect.signature(target_fn).bind(**call_kwargs)
        assert bound.arguments["hidden_states"] is x
        assert bound.arguments["w1"] is layer.w13_weight

    @pytest.mark.parametrize("pipelined", [False, True])
    def test_nvfp4_apply_monolithic_dispatches_with_exact_kwargs(self, pipelined):
        """Verify NVFP4 apply_monolithic passes identical valid
        kwargs to both branches."""
        layer = MagicMock()
        layer._experts_start = torch.zeros((), dtype=torch.int32)
        layer.w13_weight = torch.randn(4, 64, 128, dtype=torch.bfloat16)
        layer.w2_weight = torch.randn(4, 128, 64, dtype=torch.bfloat16)
        layer.w13_weight_scale = torch.ones(4, 1, 1, dtype=torch.float32)
        layer.w2_weight_scale = torch.ones(4, 1, 1, dtype=torch.float32)
        layer.moe_config.experts_per_token = 2
        layer.moe_config.is_sequence_parallel = True

        method = MagicMock(spec=VllmNvfp4MoEMethod)
        # Exercise GMM dispatch; an unset mock attribute would be truthy.
        method._use_adaptive_fused_moe = False
        method._tpu_activation_str = "silu"
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        router_logits = torch.randn(4, 8, dtype=torch.bfloat16)
        topk_weights = torch.ones(4, 2, dtype=torch.bfloat16) * 0.5
        topk_ids = torch.zeros(4, 2, dtype=torch.int32)

        mock_fused = MagicMock(return_value=x)
        mock_pipelined = MagicMock(return_value=x)

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.route",
                return_value=(topk_weights, topk_ids),
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.enable_pipelined_collective_and_compute",
                return_value=pipelined,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.fused_moe_gmm",
                mock_fused,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.pipelined_fused_moe_gmm",
                mock_pipelined,
            ),
        ):
            out = VllmNvfp4MoEMethod.apply_monolithic(method, layer, x, router_logits)

        assert out is x
        called_mock = mock_pipelined if pipelined else mock_fused
        called_mock.assert_called_once()
        call_kwargs = called_mock.call_args.kwargs
        if pipelined:
            assert call_kwargs["is_sequence_parallel"] is True
        target_fn = pipelined_fused_moe_gmm if pipelined else fused_moe_gmm
        bound = inspect.signature(target_fn).bind(**call_kwargs)
        assert bound.arguments["hidden_states"] is x
        assert bound.arguments["w1"] is layer.w13_weight

    @pytest.mark.parametrize("pipelined", [False, True])
    def test_w4a16_apply_monolithic_dispatches_with_exact_kwargs(self, pipelined):
        """Verify compressed tensors W4A16 apply_monolithic passes identical valid
        kwargs to both branches."""
        layer = MagicMock()
        layer.activation = "silu"
        layer.moe_config = _make_mock_moe_config()
        layer.moe_config.is_sequence_parallel = True
        layer._experts_start = torch.zeros((), dtype=torch.int32)
        layer.w13_weight_packed = torch.randn(4, 64, 128, dtype=torch.bfloat16)
        layer.w2_weight_packed = torch.randn(4, 128, 64, dtype=torch.bfloat16)
        layer.w13_weight_scale = torch.ones(4, 1, 1, dtype=torch.float32)
        layer.w2_weight_scale = torch.ones(4, 1, 1, dtype=torch.float32)

        method = MagicMock(spec=VllmCompressedTensorsW4A16MoEMethod)
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        router_logits = torch.randn(4, 8, dtype=torch.bfloat16)
        topk_weights = torch.ones(4, 8, dtype=torch.bfloat16) * 0.125
        topk_ids = torch.zeros(4, 8, dtype=torch.int32)

        mock_fused = MagicMock(return_value=x)
        mock_pipelined = MagicMock(return_value=x)

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a16.moe_routing.route",
                return_value=(topk_weights, topk_ids),
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a16.enable_pipelined_collective_and_compute",
                return_value=pipelined,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a16.fused_moe_gmm",
                mock_fused,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a16.pipelined_fused_moe_gmm",
                mock_pipelined,
            ),
        ):
            out = VllmCompressedTensorsW4A16MoEMethod.apply_monolithic(
                method, layer, x, router_logits
            )

        assert out is x
        called_mock = mock_pipelined if pipelined else mock_fused
        called_mock.assert_called_once()
        call_kwargs = called_mock.call_args.kwargs
        if pipelined:
            assert call_kwargs["is_sequence_parallel"] is True
        target_fn = pipelined_fused_moe_gmm if pipelined else fused_moe_gmm
        bound = inspect.signature(target_fn).bind(**call_kwargs)
        assert bound.arguments["hidden_states"] is x
        assert bound.arguments["w1"] is layer.w13_weight_packed

    @pytest.mark.parametrize("pipelined", [False, True])
    def test_w4an_mxfp4_apply_monolithic_dispatches_with_exact_kwargs(self, pipelined):
        """Verify compressed tensors W4AN_MXFP4 apply_monolithic passes identical valid
        kwargs to both branches."""
        layer = MagicMock()
        layer._experts_start = torch.zeros((), dtype=torch.int32)
        layer.w13_weight = torch.randn(4, 64, 128, dtype=torch.bfloat16)
        layer.w2_weight = torch.randn(4, 128, 64, dtype=torch.bfloat16)
        layer.w13_weight_scale = torch.ones(4, 1, 1, dtype=torch.float32)
        layer.w2_weight_scale = torch.ones(4, 1, 1, dtype=torch.float32)
        layer.moe_config.experts_per_token = 2
        layer.moe_config.is_sequence_parallel = True

        # Exercise the real apply_with_routing helper, not a MagicMock child.
        method = VllmCompressedTensorsW4ANMxfp4MoEMethod.__new__(
            VllmCompressedTensorsW4ANMxfp4MoEMethod
        )
        method._tpu_activation_str = "silu"
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        router_logits = torch.randn(4, 8, dtype=torch.bfloat16)
        topk_weights = torch.ones(4, 2, dtype=torch.bfloat16) * 0.5
        topk_ids = torch.zeros(4, 2, dtype=torch.int32)

        mock_fused = MagicMock(return_value=x)
        mock_pipelined = MagicMock(return_value=x)
        mock_zero_padding = MagicMock(return_value=(topk_ids, topk_weights))

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_mxfp4.moe_routing.route",
                return_value=(topk_weights, topk_ids),
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_mxfp4.enable_pipelined_collective_and_compute",
                return_value=pipelined,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_mxfp4.fused_moe_gmm",
                mock_fused,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_mxfp4.pipelined_fused_moe_gmm",
                mock_pipelined,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_mxfp4.token_padding.zero_routing_weights_for_padding",
                mock_zero_padding,
            ),
        ):
            out = VllmCompressedTensorsW4ANMxfp4MoEMethod.apply_monolithic(
                method, layer, x, router_logits
            )

        assert out is x
        mock_zero_padding.assert_called_once()
        assert mock_zero_padding.call_args.kwargs["is_sequence_parallel"] is True
        called_mock = mock_pipelined if pipelined else mock_fused
        called_mock.assert_called_once()
        call_kwargs = called_mock.call_args.kwargs
        if pipelined:
            assert call_kwargs["is_sequence_parallel"] is True
        target_fn = pipelined_fused_moe_gmm if pipelined else fused_moe_gmm
        bound = inspect.signature(target_fn).bind(**call_kwargs)
        assert bound.arguments["hidden_states"] is x
        assert bound.arguments["w1"] is layer.w13_weight


def test_pipelined_moe_single_chunk_dp_greater_than_one():
    """Verify pipelined MoE execution when num_chunks == 1 with DP > 1."""
    dp_group = _MockCollectiveGroup(world_size=4, rank=0)
    seq_len = 1024
    hidden_dim = 64
    topk = 2
    num_experts = 4

    hidden_states = torch.randn(seq_len, hidden_dim, dtype=torch.bfloat16)
    topk_weights = torch.ones(seq_len, topk, dtype=torch.bfloat16) * 0.5
    topk_ids = torch.zeros(seq_len, topk, dtype=torch.int32)
    w1 = torch.randn(num_experts, hidden_dim, hidden_dim * 2, dtype=torch.bfloat16)
    w2 = torch.randn(num_experts, hidden_dim * 2, hidden_dim, dtype=torch.bfloat16)

    def mock_kernel_fn(hidden_states, *args, **kwargs):
        return hidden_states * 3.0

    with (
        patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 16384),
        patch(
            "vllm_torchtpu.distributed.tpu_communicator.get_dp_group",
            return_value=dp_group,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.fused_moe_gmm",
            side_effect=mock_kernel_fn,
        ),
    ):
        out = pipelined_fused_moe_gmm(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            experts_start=None,
            topk=topk,
            activation="silu",
        )

    assert out.shape == (seq_len, hidden_dim)
    torch.testing.assert_close(out, hidden_states * 3.0)

    # In single-chunk mode (num_chunks=1): 2 all_gathers (hs, then weights and
    # ids packed) and 1 reduce_scatter
    ag_calls = [c for c in dp_group.call_log if c[0] == "all_gather"]
    rs_calls = [c for c in dp_group.call_log if c[0] == "reduce_scatter"]
    assert len(ag_calls) == 2
    assert len(rs_calls) == 1


def _combine_parts_patches(serves=True, parts=2, min_tokens=256):
    pfm = "vllm_torchtpu.layers.adapter.pipelined_fused_moe"
    return (
        patch.object(envs, "TPU_MOE_COMBINE_PARTS", parts),
        patch.object(envs, "TPU_MOE_COMBINE_PART_MIN_TOKENS", min_tokens),
        patch.object(envs, "USE_MOE_SPARSE_CORE", True),
        patch(f"{pfm}.splits_moe_combine", return_value=serves),
        patch(f"{pfm}._onehot_permute_threshold", return_value=0),
    )


@pytest.mark.parametrize(
    ("seq_len", "serves", "parts", "expected"),
    [
        (1024, True, 2, 2),
        (1024, True, 4, 4),
        (512, True, 2, 2),
        (256, True, 2, 1),  # 128 tokens per part: under the minimum
        (64, True, 2, 1),
        (1024, False, 2, 1),  # a part's reduce-scatter would not run on hierrs_tc
        (1024, True, 1, 1),
        (1024, True, 0, 1),
        (1024, True, 8, 4),  # capped by what the caller prebuilt
    ],
)
def test_combine_parts_splits_only_large_calls_hierrs_serves(
    seq_len, serves, parts, expected
):
    group = _MockCollectiveGroup(world_size=16, rank=0)
    p = _combine_parts_patches(serves=serves, parts=parts)
    with p[0], p[1], p[2], p[3], p[4]:
        got = combine_parts(
            seq_len,
            group,
            topk=8,
            hidden_size=6144,
            act_dtype=torch.bfloat16,
            max_parts=4,
        )
    assert got == expected


@pytest.mark.parametrize("serves", [True, False])
def test_pipelined_moe_reduce_scatters_each_combine_part(serves):
    """With combine parts the kernel returns one output per part, each part is
    reduce-scattered on its own, and the rank's slices are concatenated.
    Without, the call is the prebuilt single-output op's (one group)."""
    world, seq_len, hidden_dim, topk = 4, 1024, 64, 2
    dp_group = _MockCollectiveGroup(world_size=world, rank=1)
    hidden_states = torch.randn(seq_len, hidden_dim, dtype=torch.bfloat16)
    topk_weights = torch.full((seq_len, topk), 0.5, dtype=torch.bfloat16)
    topk_ids = torch.zeros(seq_len, topk, dtype=torch.int32)
    w1 = torch.randn(4, hidden_dim, hidden_dim * 2, dtype=torch.bfloat16)
    w2 = torch.randn(4, hidden_dim * 2, hidden_dim, dtype=torch.bfloat16)
    seen = {}

    def mock_kernel_fn(hidden_states, *args, combine_parts, combine_groups, **kwargs):
        seen.update(parts=combine_parts, groups=combine_groups)
        if combine_parts == 1:
            return hidden_states * 2
        # Rank r's gathered rows are distinguishable: (r + 1) x its input.
        rows = hidden_states.reshape(world, seq_len, -1) * torch.arange(
            1, world + 1, dtype=hidden_states.dtype
        ).reshape(world, 1, 1)
        blocks = rows.reshape(world, combine_parts, seq_len // combine_parts, -1)
        return [
            blocks[:, p].reshape(-1, hidden_states.shape[-1])
            for p in range(combine_parts)
        ]

    p = _combine_parts_patches(serves=serves)
    with (
        p[0],
        p[1],
        p[2],
        p[3],
        p[4],
        patch(
            "vllm_torchtpu.distributed.tpu_communicator.get_dp_group",
            return_value=dp_group,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.fused_moe_gmm",
            side_effect=mock_kernel_fn,
        ),
    ):
        out = pipelined_fused_moe_gmm(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            experts_start=torch.tensor(0, dtype=torch.int32),
            topk=topk,
            activation="silu",
            max_combine_parts=2,
        )

    rs_calls = [c for c in dp_group.call_log if c[0] == "reduce_scatter"]
    if serves:
        assert seen == {"parts": 2, "groups": world}
        assert [c[1] for c in rs_calls] == [(seq_len * world // 2, hidden_dim)] * 2
    else:
        assert seen == {"parts": 1, "groups": 1}
        assert [c[1] for c in rs_calls] == [(seq_len * world, hidden_dim)]
    # Rank 1 gets its own tokens, in order, from the two parts.
    torch.testing.assert_close(out, hidden_states * 2)


def test_pipelined_moe_dp_size_one_no_collectives():
    """Verify pipelined MoE bypasses collectives when DP == 1 or dp_group is None."""
    seq_len = 1024
    hidden_dim = 64
    topk = 2
    num_experts = 4

    hidden_states = torch.randn(seq_len, hidden_dim, dtype=torch.bfloat16)
    topk_weights = torch.ones(seq_len, topk, dtype=torch.bfloat16) * 0.5
    topk_ids = torch.zeros(seq_len, topk, dtype=torch.int32)
    w1 = torch.randn(num_experts, hidden_dim, hidden_dim * 2, dtype=torch.bfloat16)
    w2 = torch.randn(num_experts, hidden_dim * 2, hidden_dim, dtype=torch.bfloat16)

    def mock_kernel_fn(hidden_states, *args, **kwargs):
        return hidden_states * 1.5

    # Case 1: dp_group is None
    with (
        patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 16384),
        patch(
            "vllm_torchtpu.distributed.tpu_communicator.get_dp_group",
            return_value=None,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.fused_moe_gmm",
            side_effect=mock_kernel_fn,
        ),
    ):
        out = pipelined_fused_moe_gmm(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            experts_start=None,
            topk=topk,
            activation="silu",
        )
    assert out.shape == (seq_len, hidden_dim)
    torch.testing.assert_close(out, hidden_states * 1.5)

    # Case 2: dp_group world_size == 1
    dp_group_1 = _MockCollectiveGroup(world_size=1, rank=0)
    with (
        patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 16384),
        patch(
            "vllm_torchtpu.distributed.tpu_communicator.get_dp_group",
            return_value=dp_group_1,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.fused_moe_gmm",
            side_effect=mock_kernel_fn,
        ),
    ):
        out = pipelined_fused_moe_gmm(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            experts_start=None,
            topk=topk,
            activation="silu",
        )
    assert out.shape == (seq_len, hidden_dim)
    torch.testing.assert_close(out, hidden_states * 1.5)
    assert len(dp_group_1.call_log) == 0


def test_pipelined_moe_with_none_routing_tensors():
    """Verify pipelining works cleanly when topk_weights or topk_ids are None."""
    dp_group = _MockCollectiveGroup(world_size=4, rank=0)
    seq_len = 8192
    hidden_dim = 64
    num_experts = 4

    hidden_states = torch.randn(seq_len, hidden_dim, dtype=torch.bfloat16)
    w1 = torch.randn(num_experts, hidden_dim, hidden_dim * 2, dtype=torch.bfloat16)
    w2 = torch.randn(num_experts, hidden_dim * 2, hidden_dim, dtype=torch.bfloat16)

    def mock_kernel_fn(
        hidden_states, topk_weights=None, topk_ids=None, *args, **kwargs
    ):
        assert topk_weights is None
        assert topk_ids is None
        return hidden_states * 2.0

    with (
        patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 16384),
        patch(
            "vllm_torchtpu.distributed.tpu_communicator.get_dp_group",
            return_value=dp_group,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.fused_moe_gmm",
            side_effect=mock_kernel_fn,
        ),
    ):
        out = pipelined_fused_moe_gmm(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            topk_weights=None,
            topk_ids=None,
            experts_start=None,
            topk=2,
            activation="silu",
        )

    assert out.shape == (seq_len, hidden_dim)
    torch.testing.assert_close(out, hidden_states * 2.0)
    # 1 tensor gathered per chunk * 2 chunks = 2 all_gather calls
    ag_calls = [c for c in dp_group.call_log if c[0] == "all_gather"]
    rs_calls = [c for c in dp_group.call_log if c[0] == "reduce_scatter"]
    assert len(ag_calls) == 2
    assert len(rs_calls) == 2


def test_pipelined_moe_four_stage_pipeline():
    """Verify pipelining with 4 chunks exercises multi-iteration
    pipeline steady state."""
    dp_group = _MockCollectiveGroup(world_size=4, rank=0)
    # S=16384, DP=4, C=16384 -> T_global=65536 -> N_chunk=4, S_chunk=4096
    seq_len = 16384
    hidden_dim = 64
    topk = 2
    num_experts = 4

    hidden_states = torch.randn(seq_len, hidden_dim, dtype=torch.bfloat16)
    topk_weights = torch.ones(seq_len, topk, dtype=torch.bfloat16) * 0.5
    topk_ids = torch.zeros(seq_len, topk, dtype=torch.int32)
    w1 = torch.randn(num_experts, hidden_dim, hidden_dim * 2, dtype=torch.bfloat16)
    w2 = torch.randn(num_experts, hidden_dim * 2, hidden_dim, dtype=torch.bfloat16)

    def mock_kernel_fn(hidden_states, *args, **kwargs):
        return hidden_states * 4.0

    with (
        patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 16384),
        patch(
            "vllm_torchtpu.distributed.tpu_communicator.get_dp_group",
            return_value=dp_group,
        ),
        patch(
            "vllm_torchtpu.layers.adapter.pipelined_fused_moe.fused_moe_gmm",
            side_effect=mock_kernel_fn,
        ),
    ):
        out = pipelined_fused_moe_gmm(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            experts_start=None,
            topk=topk,
            activation="silu",
        )

    assert out.shape == (seq_len, hidden_dim)
    torch.testing.assert_close(out, hidden_states * 4.0)
    ag_calls = [c for c in dp_group.call_log if c[0] == "all_gather"]
    rs_calls = [c for c in dp_group.call_log if c[0] == "reduce_scatter"]
    # (rows + one packed routing buffer) * 4 chunks = 8 all_gather calls
    assert len(ag_calls) == 8
    # 4 reduce_scatter calls
    assert len(rs_calls) == 4


@pytest.mark.parametrize("dp_size", [1, 2])
def test_sequence_parallel_moe_pipelines_over_ep_group(dp_size):
    """Sequence-parallel MoE chunks the EP-group all-gather/reduce-scatter
    at both DP=1 and DP>1."""
    from vllm_torchtpu.layers.adapter import pipelined_fused_moe as pfm

    ep_group = _MockCollectiveGroup(world_size=8, rank=0)
    dp_group = _MockCollectiveGroup(world_size=dp_size, rank=0)
    seq_len = 1024  # this rank's SP shard of an 8192-token step
    hidden_dim = 16
    topk = 2
    hidden_states = torch.randn(seq_len, hidden_dim, dtype=torch.bfloat16)
    topk_weights = torch.ones(seq_len, topk, dtype=torch.bfloat16) / topk
    topk_ids = torch.zeros(seq_len, topk, dtype=torch.int32)

    with (
        patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 2048),
        patch.object(pfm, "get_pcp_group", return_value=None),
        patch.object(tpu_communicator, "get_dp_group", return_value=dp_group),
        patch.object(tpu_communicator, "get_ep_group", return_value=ep_group),
        patch.object(
            pfm,
            "fused_moe_gmm",
            side_effect=lambda hidden_states, **kw: hidden_states * 2.0,
        ),
    ):
        assert pfm._get_moe_collective_group(is_sequence_parallel=True)[1] == "EP"
        out = pipelined_fused_moe_gmm(
            hidden_states=hidden_states,
            w1=torch.empty(0),
            w2=torch.empty(0),
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            experts_start=None,
            topk=topk,
            activation="silu",
            is_sequence_parallel=True,
        )

    torch.testing.assert_close(out, hidden_states * 2.0)
    # 8192 / 2048 = 4 chunks: hidden + packed weights and ids, 1 RS each.
    assert len([c for c in ep_group.call_log if c[0] == "all_gather"]) == 8
    assert len([c for c in ep_group.call_log if c[0] == "reduce_scatter"]) == 4
    assert dp_group.call_log == []


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_chunks", [1, 3])
def test_sequence_parallel_moe_gathers_exact_routing_tensors(weight_dtype, num_chunks):
    """Non-uniform weights and distinct non-zero int32 expert IDs arrive at
    fused_moe_gmm bit-for-bit with preserved dtypes across 1 and multiple chunks."""
    from vllm_torchtpu.layers.adapter import pipelined_fused_moe as pfm

    ep_size = 4
    seq_len = 6  # divisible by 1 and 3
    hidden_dim = 8
    topk = 3
    chunk_size = (seq_len * ep_size) // num_chunks

    ep_group = _MockCollectiveGroup(world_size=ep_size, rank=1)
    dp_group = _MockCollectiveGroup(world_size=1, rank=0)
    hidden_states = torch.arange(seq_len * hidden_dim, dtype=torch.bfloat16).reshape(
        seq_len, hidden_dim
    )
    topk_weights = (
        torch.arange(1, seq_len * topk + 1, dtype=torch.float32).reshape(seq_len, topk)
        / 32.0
    ).to(weight_dtype)
    topk_ids = torch.arange(10, 10 + seq_len * topk, dtype=torch.int32).reshape(
        seq_len, topk
    )

    captured: list[tuple[torch.Tensor, torch.Tensor]] = []

    def capture_kernel(hidden_states, topk_weights, topk_ids, **_kw):
        captured.append((topk_weights.clone(), topk_ids.clone()))
        return hidden_states

    with (
        patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", chunk_size),
        patch.object(pfm, "get_pcp_group", return_value=None),
        patch.object(tpu_communicator, "get_dp_group", return_value=dp_group),
        patch.object(tpu_communicator, "get_ep_group", return_value=ep_group),
        patch.object(pfm, "fused_moe_gmm", side_effect=capture_kernel),
    ):
        pipelined_fused_moe_gmm(
            hidden_states=hidden_states,
            w1=torch.empty(0),
            w2=torch.empty(0),
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            experts_start=None,
            topk=topk,
            activation="silu",
            is_sequence_parallel=True,
        )

    assert len(captured) == num_chunks
    chunk_local = seq_len // num_chunks
    for idx, (got_w, got_ids) in enumerate(captured):
        exp_w = torch.cat(
            [topk_weights[idx * chunk_local : (idx + 1) * chunk_local]] * ep_size,
            dim=0,
        )
        exp_ids = torch.cat(
            [topk_ids[idx * chunk_local : (idx + 1) * chunk_local]] * ep_size,
            dim=0,
        )
        assert got_w.dtype == weight_dtype
        assert got_ids.dtype == torch.int32
        assert torch.equal(got_w, exp_w)
        assert torch.equal(got_ids, exp_ids)


def test_sequence_parallel_moe_chunks_by_the_sharded_fixed_buckets():
    """Under fixed draft buckets, a sequence-parallel layer counts chunks from
    each TP rank's shard of the buckets, not from the unsharded buckets."""
    from vllm_torchtpu.layers.adapter import pipelined_fused_moe as pfm

    ep_group = _MockCollectiveGroup(world_size=8, rank=0)
    seq_len = 512  # this rank's shard of the 4096-token bucket
    topk = 2
    hidden_states = torch.randn(seq_len, 16, dtype=torch.bfloat16)

    with (
        patch.object(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 2048),
        patch.object(pfm, "get_pcp_group", return_value=None),
        patch.object(pfm, "get_tp_group", return_value=_MockCollectiveGroup(8, 0)),
        patch.object(tpu_communicator, "get_ep_group", return_value=ep_group),
        patch.object(
            pfm,
            "fused_moe_gmm",
            side_effect=lambda hidden_states, **kw: hidden_states * 2.0,
        ),
        pfm.fixed_moe_collection_chunks([32, 64, 512, 4096]),
    ):
        out = pipelined_fused_moe_gmm(
            hidden_states=hidden_states,
            w1=torch.empty(0),
            w2=torch.empty(0),
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            topk_weights=torch.ones(seq_len, topk, dtype=torch.bfloat16) / topk,
            topk_ids=torch.zeros(seq_len, topk, dtype=torch.int32),
            experts_start=None,
            topk=topk,
            activation="silu",
            is_sequence_parallel=True,
        )

    torch.testing.assert_close(out, hidden_states * 2.0)
    # Shards [4, 8, 64, 512]: 512 * 8 / 2048 = 2 chunks. The unsharded
    # buckets would give 4096 * 8 / 2048 = 16.
    assert len([c for c in ep_group.call_log if c[0] == "reduce_scatter"]) == 2


def test_replicated_layer_keeps_dp_group_under_sp_model():
    """A non-SP layer (speculative drafter) in an SP model must not use the EP group."""
    from vllm_torchtpu.layers.adapter import pipelined_fused_moe as pfm

    with (
        patch.object(pfm, "get_pcp_group", return_value=None),
        patch.object(
            tpu_communicator, "get_dp_group", return_value=_MockCollectiveGroup(1, 0)
        ),
        patch.object(
            tpu_communicator, "get_ep_group", return_value=_MockCollectiveGroup(8, 0)
        ),
    ):
        assert pfm._get_moe_collective_group(is_sequence_parallel=False)[1] == "DP"


def test_fixed_chunk_count_honors_the_chunk_size_at_the_largest_bucket():
    from vllm_torchtpu.layers.adapter import pipelined_fused_moe as pfm

    # PCP8, 4096 tokens per rank at the top: 32768 gathered, 4096 per chunk.
    buckets = [512, 1024, 1536, 2048, 4096]
    assert pfm.fixed_chunk_count(buckets, 8, 4096) == 8
    # A count the buckets cannot all split into rises to the next common
    # divisor, so the largest gather stays under the chunk size: 8 chunks of
    # 512 and 768 gathered tokens, not 4 of 1024 and 1536.
    assert pfm.fixed_chunk_count([512, 768], 8, 1024) == 8
    # 24 chunks are needed and 32 is the next count both buckets split into.
    assert pfm.fixed_chunk_count([256, 384], 8, 128) == 32
    # No common divisor is large enough (384 needed, 128 at most): the
    # greatest one is used and the largest gather exceeds the chunk size.
    assert pfm.fixed_chunk_count([256, 384], 8, 8) == 128
    assert pfm.fixed_chunk_count(buckets, 1, 4096) == 1
    assert pfm.fixed_chunk_count(buckets, 8, 0) == 1
    assert pfm.fixed_chunk_count([], 8, 4096) == 1


def test_fixed_chunk_collection_splits_every_bucket_alike(monkeypatch):
    from vllm_torchtpu.layers.adapter import pipelined_fused_moe as pfm

    monkeypatch.setattr(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 4096)
    assert pfm.collection_chunks(2048, 8) == (4, 512)
    with pfm.fixed_moe_collection_chunks([512, 1024, 2048, 4096]):
        assert pfm.collection_chunks(4096, 8) == (8, 512)
        assert pfm.collection_chunks(512, 8) == (8, 64)
        # A single rank gathers nothing and keeps one chunk.
        assert pfm.collection_chunks(512, 1) == (1, 512)
    assert pfm.collection_chunks(2048, 8) == (4, 512)


def test_fixed_chunk_buckets_scales_for_sequence_parallel_moe(monkeypatch):
    """Under sequence-parallel MoE, fixed_moe_collection_chunks holds unsharded
    per-DP-rank buckets B while each TP rank holds B // tp_size rows."""
    from vllm_torchtpu.layers.adapter import pipelined_fused_moe as pfm

    monkeypatch.setattr(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 2048)
    monkeypatch.setattr(pfm, "get_tp_group", lambda: _MockCollectiveGroup(8, 0))
    # Unsharded step buckets B=[32, 64, ..., 4096] at DP=1, TP=8, EP=8:
    # local shard lengths are [4, 8, ..., 512], max global = 4096 -> 2 chunks.
    with pfm.fixed_moe_collection_chunks([32, 64, 512, 4096]):
        assert pfm.collection_chunks(512, 8, is_sequence_parallel=True) == (2, 256)
        assert pfm.collection_chunks(4, 8, is_sequence_parallel=True) == (2, 2)

    # A bucket that does not split evenly across TP never reaches here:
    # `_configure_sequence_parallel_moe` drops it from the compile sizes.
    with pfm.fixed_moe_collection_chunks([16, 20]), pytest.raises(AssertionError):
        pfm.collection_chunks(2, 8, is_sequence_parallel=True)

    # DP=2, TP=4, EP=8: scaling uses tp_size (4), not parallel_size (8), so
    # local shard lengths are [4, 8, ..., 1024]. Max global = 8192 needs 4
    # chunks; 2 is the most that leaves the 4-row shard 2 rows per chunk.
    monkeypatch.setattr(pfm, "get_tp_group", lambda: _MockCollectiveGroup(4, 0))
    with pfm.fixed_moe_collection_chunks([16, 32, 64, 512, 4096]):
        assert pfm.collection_chunks(1024, 8, is_sequence_parallel=True) == (2, 512)
        assert pfm.collection_chunks(4, 8, is_sequence_parallel=True) == (2, 2)


def test_sequence_parallel_fixed_chunks_never_split_a_shard_into_single_rows(
    monkeypatch,
):
    """A one-row chunk pins the draft's single trace to the bucket it was
    traced at, so the smallest shard keeps at least two rows per chunk."""
    from vllm_torchtpu.layers.adapter import pipelined_fused_moe as pfm

    monkeypatch.setattr(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 256)
    monkeypatch.setattr(pfm, "get_tp_group", lambda: _MockCollectiveGroup(8, 0))
    # Shards [2, 4, ..., 128]: 4 chunks are needed at the top, but the
    # 2-row shard only splits into 1-row chunks, so nothing is chunked.
    with pfm.fixed_moe_collection_chunks([16, 32, 64, 128, 256, 512, 1024]):
        assert pfm.collection_chunks(2, 8, is_sequence_parallel=True) == (1, 2)
        assert pfm.collection_chunks(128, 8, is_sequence_parallel=True) == (1, 128)
    # Shards [8, 16, 128]: 4 chunks leave the smallest shard 2 rows each.
    with pfm.fixed_moe_collection_chunks([64, 128, 1024]):
        assert pfm.collection_chunks(8, 8, is_sequence_parallel=True) == (4, 2)
    assert pfm.fixed_chunk_count([8, 16, 128], 8, 64, min_chunk_rows=2) == 4
    assert pfm.fixed_chunk_count([8, 16, 128], 8, 64) == 8
    assert pfm.fixed_chunk_count([3, 9], 8, 8, min_chunk_rows=2) == 1


def test_fixed_chunk_count_row_floor_uses_the_smallest_bucket():
    """The smallest bucket bounds the count, not the buckets' common divisor."""
    from vllm_torchtpu.layers.adapter import pipelined_fused_moe as pfm

    # gcd(16, 24) = 8 < 16. Eight chunks are needed (24 * 8 / 24) and leave
    # 2 and 3 rows, so the floor of 2 allows them.
    assert pfm.fixed_chunk_count([16, 24], 8, 24, min_chunk_rows=2) == 8
    # A floor of 3 rules 8 out (16 / 8 = 2 rows) and 4 is the next divisor.
    assert pfm.fixed_chunk_count([16, 24], 8, 24, min_chunk_rows=3) == 4
    # A floor above the smallest bucket leaves nothing to split.
    assert pfm.fixed_chunk_count([16, 24], 8, 24, min_chunk_rows=17) == 1
