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
"""The GDN window log's plan regions (VLLM_TPU_GDN_WINDOW_LOG)."""

import jax.numpy as jnp
import pytest

from vllm_torchtpu.models.qwen4_exp.experimental.gdn_attention import (
    _build_v3_pool_state_plan,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3 import (
    config as gdn_v3_config,
)

# Decode rank at TP8: 2 key heads and 6 value heads of 128, conv dim 1280,
# kernel 4, FP32 state and conv, 512-row FP8 pages of 1 KiB rows.
SERVED = dict(
    conv_dim=1280,
    n_v=6,
    d_k=128,
    d_v=128,
    kernel_size=4,
    pool_block_tokens=512,
    qk_pair_layout=False,
    recurrent_state_dtype=jnp.float32,
    conv_state_dtype=jnp.float32,
)


def _pool(rows=512):
    return jnp.zeros((2, rows, 1, 4, 256), dtype=jnp.float8_e4m3fn)


def test_flag_off_plan_has_no_log():
    plan = _build_v3_pool_state_plan(_pool(), **SERVED)
    assert plan.log is None and plan.log_conv is None


def test_served_geometry_matches_the_kernel_contract():
    plan = _build_v3_pool_state_plan(_pool(), **SERVED, log_positions=3, n_kq=2)
    assert (plan.conv.row0, plan.conv.nrows) == (384, 16)
    assert plan.log == gdn_v3_config.StateRegion(
        kb0=0,
        nblocks=1,
        row0=400,
        nrows=14,
        view_dtype=jnp.float32,
        lane_split=2,
        rows_used=27,
    )
    assert plan.log_conv == gdn_v3_config.StateRegion(
        kb0=0,
        nblocks=1,
        row0=414,
        nrows=15,
        view_dtype=jnp.float32,
        lane_split=1,
        rows_used=15,
    )
    gdn_v3_config.validate_log_plan(
        plan,
        log_positions=3,
        num_kq_heads=2,
        num_v_heads=6,
        kq_head_dim=128,
        v_head_dim=128,
        dim_size=1280,
        block_rows=512,
        raw_lanes=256,
        raw_row_bytes=1024,
    )


def test_log_that_overruns_the_page_is_refused():
    # 12 draft positions: 54 log rows + 60 conv-input rows after row 400.
    with pytest.raises(ValueError, match=r"needs rows \[400, 514\)"):
        _build_v3_pool_state_plan(_pool(), **SERVED, log_positions=12, n_kq=2)


def test_qk_pair_conv_layout_is_refused():
    # TP4 geometry: a rank's Q rows span two 256-lane rows, so the pair layout
    # permutes the conv rows.
    geometry = dict(
        SERVED, conv_dim=2560, n_v=12, qk_pair_layout=True, pool_block_tokens=1024
    )
    with pytest.raises(ValueError, match="QK pair"):
        _build_v3_pool_state_plan(_pool(1024), **geometry, log_positions=3, n_kq=4)
