# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill's weight builders take every source in one orientation: the
stock arrays [in, out], the checkpoint and the draft's ``main_proj`` [out,
in]. A source in the other orientation is refused, not packed."""

import json

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_weights as pw
from vllm_torchtpu.megakernel.deepseek_v41.kernels import draft, prefill_attn

pytestmark = pytest.mark.cpu_test


def _fp8(rng, shape):
    return rng.standard_normal(shape).astype(jnp.float8_e4m3fn)


def test_main_proj_takes_out_in_and_refuses_other_shapes():
    w = _fp8(np.random.default_rng(0), (draft.HIDDEN, draft.FEATURES))
    in_out = draft.main_proj_in_out(w)
    assert in_out.shape == (draft.FEATURES, draft.HIDDEN)
    np.testing.assert_array_equal(in_out.view(np.uint8), w.T.view(np.uint8))
    assert draft.main_proj_in_out(in_out) is in_out
    spec = draft.DraftSpec(requests=1, ranks=8)
    with pytest.raises(ValueError):
        draft.pack_main_proj(spec, w, np.ones(draft.HIDDEN), 0)
    with pytest.raises(ValueError):
        draft.main_proj_in_out(w[:, : draft.HIDDEN])


@pytest.mark.parametrize("group", [None, 3])
def test_pack_out_refuses_transposed(group):
    rng = np.random.default_rng(1)
    k = prefill_attn.WB_K
    wo_a, wo_b = (
        _fp8(rng, (prefill_attn.GROUP_IN, k)),
        _fp8(rng, (k, prefill_attn.HIDDEN)),
    )
    sa, sb = np.ones(k, np.float32), np.ones(prefill_attn.HIDDEN, np.float32)
    out = prefill_attn.pack_out(wo_a, sa, wo_b, sb, group=group)
    assert out["wa"].shape[1:] == (prefill_attn.GROUP_IN, prefill_attn.O_LORA)
    with pytest.raises(ValueError):
        prefill_attn.pack_out(wo_a.T, sa, wo_b, sb, group=group)
    with pytest.raises(ValueError):
        prefill_attn.pack_out(wo_a, sa, wo_b.T, sb, group=group)


def test_shared_full_refuses_transposed():
    rng = np.random.default_rng(2)
    ranks, w, hidden = 8, 288, prefill_attn.HIDDEN
    up = _fp8(rng, (ranks, hidden, 2 * w))
    up_s = np.ones((ranks, 2 * w), np.float32)
    down = (_fp8(rng, (ranks * w, hidden)), np.ones(hidden, np.float32))
    parts = {
        pw.SHARED + "gate_up_proj.weight": up,
        pw.SHARED + "gate_up_proj.weight_scale": up_s,
    }
    out = pw.shared_full(parts, down)
    assert out["s_w13"].shape == (hidden, 2 * ranks * w)
    with pytest.raises(ValueError):
        pw.shared_full(
            {**parts, pw.SHARED + "gate_up_proj.weight": np.swapaxes(up, 1, 2)}, down
        )
    with pytest.raises(ValueError):
        pw.shared_full(parts, (down[0].T, down[1]))


def _checkpoint(path, name, weight, scale):
    from safetensors.torch import save_file

    save_file(
        {name + ".weight": weight, name + ".scale": scale}, str(path / "a.safetensors")
    )
    index = {
        "weight_map": {
            name + ".weight": "a.safetensors",
            name + ".scale": "a.safetensors",
        }
    }
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    config = {"quantization_config": {"weight_block_size": [32, 32]}}
    (path / "config.json").write_text(json.dumps(config))
    return pw.Checkpoint(str(path))


def test_checkpoint_linear_reads_out_in(tmp_path):
    rng = np.random.default_rng(3)
    out, k, name = 64, 96, "layers.0.attn.wo_b"
    w = torch.from_numpy(rng.standard_normal((out, k)).astype(np.float32))
    scale = torch.from_numpy(
        rng.uniform(0.5, 2, (out // 32, k // 32)).astype(np.float32)
    )
    reader = _checkpoint(tmp_path, name, w.to(torch.float8_e4m3fn), scale)
    q, s = pw.checkpoint_linear(reader, name, out)
    assert q.shape == (k, out) and s.shape == (out,)
    blocks = scale.repeat_interleave(32, 0).repeat_interleave(32, 1)
    want = w.to(torch.float8_e4m3fn).float() * blocks
    got = q.astype(np.float32) * s[None, :]
    np.testing.assert_allclose(got, want.numpy().T, rtol=0.07, atol=1e-3)
    with pytest.raises(ValueError):
        pw.checkpoint_linear(reader, name, k)
