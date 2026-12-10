# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_PLE_PREFILL_GATE: the gate ops bind_pool builds cover every row
tile gate_tile can pick, so the traced forward only looks one up."""

from vllm_torchtpu.kernels.qwen4_exp.ple_prefill import GATE_ROW_TILES, gate_tile


def test_gate_row_tiles_cover_every_step():
    picked = {
        gate_tile(tokens, 4 * 2560, 2560) for tokens in range(1, 16385)
    } - {0}
    assert picked <= set(GATE_ROW_TILES)
    assert picked == set(GATE_ROW_TILES)
