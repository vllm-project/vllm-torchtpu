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
import unittest
from unittest.mock import MagicMock

import torch

from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.utils import (  # noqa: E501
    get_cpu_weight_loader_hook,
    requantize_int4_to_fp4_weights,
    requantize_int4_weights,
)
from vllm_torchtpu.layers.core.quantization import unpack_uint8_to_fp4

_NIBBLE_SHIFTS = torch.arange(8, dtype=torch.int32) * 4


def _pack_int4(signed: torch.Tensor) -> torch.Tensor:
    """Signed int4 values [N, K] -> packed int32 [N, K/8]."""
    nibbles = ((signed + 8) & 0xF).to(torch.int32).reshape(signed.shape[0], -1, 8)
    return (nibbles << _NIBBLE_SHIFTS).sum(dim=-1, dtype=torch.int32)


def _unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    nibbles = (packed.unsqueeze(-1) >> _NIBBLE_SHIFTS) & 0xF
    return (nibbles - 8).reshape(packed.shape[0], -1)


def _tiny_and_normal_blocks() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    signed = torch.zeros(2, 32, dtype=torch.int32)
    # Row 0: one non-zero next to zeros, with a scale so small that the
    # requantized block scale is a float32 subnormal and 1 / scale overflows.
    signed[0, 0] = 1
    signed[1] = torch.arange(32, dtype=torch.int32) % 15 - 7
    scale = torch.tensor([[1e-40], [0.5]], dtype=torch.float32)
    return signed, _pack_int4(signed), scale


class TestGetTpuCpuWeightLoaderHook(unittest.TestCase):
    def test_hook_creation_and_execution(self):
        # Mock layer
        layer = MagicMock()
        layer._map_global_expert_id_to_local_expert_id = (
            lambda x: x
        )  # Identity map for testing

        orig_loader = MagicMock()
        tp_size = 2
        tp_rank = 0

        hook = get_cpu_weight_loader_hook(layer, orig_loader, tp_size, tp_rank)

        self.assertTrue(callable(hook))

        # Test fallback
        param = MagicMock()
        param.shape = (4, 10, 8)  # Unused for fallback
        loaded_weight = torch.ones(10, 10)
        weight_name = "some_other_weight"

        res = hook(param, loaded_weight, weight_name, shard_id="", expert_id=0)
        self.assertTrue(orig_loader.called)

        # Test main weight loading
        orig_loader.reset_mock()
        param = torch.nn.Parameter(torch.empty(4, 16, 16, dtype=torch.float16))
        # Expected untransposed shape: (4, 16, 16)

        weight_name = "w13_weight_packed"
        # Since tp_size=2, tp_rank=0, we expect the first half of dim 0 to be taken.
        # loaded_weight shape should have dim 0 divisible by tp_size
        # (e.g. 16 -> 8 loaded per rank)
        loaded_weight = torch.ones((16, 16), dtype=torch.float16) * 2.0

        # Call hook for w1
        res = hook(param, loaded_weight, weight_name, shard_id="w1", expert_id=1)
        self.assertTrue(res)
        self.assertFalse(orig_loader.called)
        self.assertTrue(hasattr(param, "_cpu_scratch"))

        # param._cpu_scratch should have shape (4, 16, 16)
        scratch = param._cpu_scratch
        self.assertEqual(scratch.shape, (4, 16, 16))

        # Check that the data is loaded into the correct offset
        # loaded_per_rank is 16 // 2 = 8. weight_shard is 8x16.
        # offset for w1 is 0.
        # It copies to scratch.data[expert_id, offset:offset+8, :]
        self.assertEqual(scratch.data[1, 0:8, :].mean().item(), 2.0)

        # Call hook for w3
        loaded_weight = torch.ones((16, 16), dtype=torch.float16) * 3.0
        res = hook(param, loaded_weight, weight_name, shard_id="w3", expert_id=1)
        self.assertTrue(res)
        self.assertFalse(orig_loader.called)

        # offset for w3 is scratch.shape[1] // 2 = 16 // 2 = 8
        self.assertEqual(scratch.data[1, 8:16, :].mean().item(), 3.0)

    def test_non_main_weight_forwards_global_expert_id_under_ep(self):
        layer = MagicMock()
        layer._map_global_expert_id_to_local_expert_id = (
            lambda e: e - 4 if e >= 4 else -1
        )
        seen = []

        def _orig_loader(param, loaded, name, shard_id, expert_id):
            seen.append((name, shard_id, expert_id))
            return True

        hook = get_cpu_weight_loader_hook(layer, _orig_loader, tp_size=1, tp_rank=0)
        param = torch.nn.Parameter(torch.empty(4, 2), requires_grad=False)
        self.assertTrue(hook(param, torch.zeros(2), "w13_weight_shape", "w1", 5))
        self.assertEqual(seen, [("w13_weight_shape", "w1", 5)])
        self.assertFalse(hook(param, torch.zeros(2), "w13_weight_shape", "w1", 1))

    def test_weight_scale_scratch_preserves_loaded_dtype(self):
        layer = MagicMock()
        layer._map_global_expert_id_to_local_expert_id = lambda e: e
        hook = get_cpu_weight_loader_hook(layer, None, tp_size=1, tp_rank=0)
        param = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16))
        param._orig_shape = (2, 4, 8)
        loaded = torch.ones((4, 4), dtype=torch.float32) * 0.12345678
        self.assertTrue(hook(param, loaded, "w13_weight_scale", "w1", 0))
        self.assertEqual(param._cpu_scratch.dtype, torch.float32)
        torch.testing.assert_close(
            param._cpu_scratch.data[0, :4, :], loaded, atol=0, rtol=0
        )


class TestRequantizeInt4SubnormalBlockScale(unittest.TestCase):
    def test_int4_block_quantizes_to_zeros(self):
        signed, packed, scale = _tiny_and_normal_blocks()

        out, new_scale = requantize_int4_weights(packed, scale, 32, 32)

        self.assertTrue(torch.isfinite(new_scale).all())
        unpacked = _unpack_int4(out)
        self.assertTrue(torch.equal(unpacked[0], torch.zeros(32, dtype=torch.int32)))
        self.assertTrue(torch.equal(unpacked[1], signed[1]))

    def test_int4_to_fp4_block_keeps_zeros(self):
        signed, packed, scale = _tiny_and_normal_blocks()

        out, fp4_scale = requantize_int4_to_fp4_weights(packed, scale, 32, 32)

        self.assertTrue(torch.isfinite(fp4_scale).all())
        # Zero elements times an overflowed 1 / scale were NaN, which mapped
        # to the largest FP4 code instead of zero.
        self.assertFalse(out.view(torch.uint8)[0].any())
        # The normal block still round-trips within one FP4 step.
        dequantized = unpack_uint8_to_fp4(out.view(torch.uint8)[1]) * fp4_scale[1]
        torch.testing.assert_close(
            dequantized,
            signed[1].float() * scale[1],
            rtol=0,
            atol=fp4_scale[1].item(),
        )


if __name__ == "__main__":
    unittest.main()
