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
"""Qwen3.5-397B pool manifests for the kernel-page Raiden tests
(test_raiden_pd_kernel_page.py), with the block size and the GDN state dtypes
as parameters. test_seq_on_lane.py builds its manifests with
raiden_test_utils.seq_on_lane_manifest."""

import types

from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden import seq_on_lane as sol

from .raiden_test_utils import FakeTensor

# The physical layout (minor-to-major order, tiles, element bits) of a v7x
# seq-on-lane fp8 FA pool, as measured on a v7x chip on 2026-08-22.
SOL_LAYOUT = ((4, 3, 2, 1, 0), ((4, 128), (4, 1)), 8)

# Qwen3.5-397B's GDN heads (16 key and 64 value heads of dim 128) on one rank
# of a TP8 engine.
TP8_GDN = rpm.GdnHeadGeometry(
    local_key_heads=2, local_value_heads=8, key_head_dim=128, value_head_dim=128
)

_ITEMSIZE = {"torch.bfloat16": 2, "torch.float32": 4}


def qwen35_manifest(
    fa_shape,
    gdn_geometry,
    *,
    num_kv_heads,
    builder=sol.build_qwen35_pool_manifest_sol,
    block_size=8192,
    conv_dtype="torch.bfloat16",
    ssm_dtype="torch.float32",
):
    """The pool manifest ``builder`` gives one fp8 FA layer of ``fa_shape``
    (head_dim 256) and one GDN layer, with ``block_size``-token blocks and the
    GDN conv and SSM states in ``conv_dtype`` and ``ssm_dtype``."""
    fa_name = "model.layers.3.self_attn.attn"
    gdn_name = "model.layers.0.linear_attn"
    tokens = fa_shape[0] * fa_shape[4]
    blocks = tokens // block_size
    conv = FakeTensor(
        (blocks, 3, gdn_geometry.conv_dim), _ITEMSIZE[conv_dtype], dtype=conv_dtype
    )
    ssm = FakeTensor(
        (blocks, gdn_geometry.local_value_heads, 128, 128),
        _ITEMSIZE[ssm_dtype],
        dtype=ssm_dtype,
    )
    named = {
        fa_name: FakeTensor(fa_shape, 1, dtype="torch.float8_e4m3fn"),
        gdn_name: (conv, ssm),
    }
    groups = (
        types.SimpleNamespace(
            layer_names=(fa_name,),
            kv_cache_spec=types.SimpleNamespace(
                block_size=block_size, num_kv_heads=num_kv_heads, head_size=256
            ),
        ),
        types.SimpleNamespace(
            layer_names=(gdn_name,), kv_cache_spec=types.SimpleNamespace()
        ),
    )
    return builder(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=(),
        gdn_geometry=gdn_geometry,
    )
