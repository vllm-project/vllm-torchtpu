# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark context operands from the stock draft model: its main_proj
stored [out, in] packs as the decode program's draft packs it."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_weights as pw
from vllm_torchtpu.megakernel.deepseek_v41.kernels import draft, prefill_dspark

pytestmark = pytest.mark.cpu_test


def _params(**arrays):
    return lambda: list(arrays.items())


def test_main_proj_stored_out_in_packs_its_rank_window():
    rng = np.random.default_rng(0)
    hidden, kv, fp8 = draft.HIDDEN, 512, torch.float8_e4m3fn
    main_in_out = rng.standard_normal((draft.FEATURES, hidden)).astype(np.float32)
    weight = torch.from_numpy(main_in_out.T.copy()).to(torch.float8_e4m3fn)  # [out, in]
    scale = torch.from_numpy(rng.uniform(0.5, 2, hidden).astype(np.float32))
    layer = SimpleNamespace(
        named_parameters=_params(
            **{
                "attn.fused_wqa_wkv.weight": torch.zeros(hidden, 1280 + kv).to(fp8),
                "attn.fused_wqa_wkv.weight_scale": torch.ones(1280 + kv),
                "attn.kv_norm.weight": torch.ones(kv, dtype=torch.bfloat16),
            }
        ),
        named_buffers=_params(),
    )
    top = {
        "model.main_proj.weight": weight,
        "model.main_proj.weight_scale": scale,
        "model.main_norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
    }
    model = SimpleNamespace(
        model=SimpleNamespace(layers=[layer] * 3),
        named_parameters=_params(**top),
        named_buffers=_params(),
    )
    spec = prefill_dspark.ContextSpec(
        rows=128, ranks=8, shard_of_rank=(0, 1, 6, 7, 2, 3, 4, 5)
    )
    for rank in (0, 2, 7):
        got = pw.context_families(spec, model, rank)
        want_w, want_s = draft.pack_main_proj(
            spec.draft,
            weight.float().numpy().T.astype(np.float32),
            scale.numpy(),
            spec.draft.shard(rank),
        )
        np.testing.assert_array_equal(
            np.asarray(got["ctx_main_w"][0], np.float32), np.asarray(want_w, np.float32)
        )
        np.testing.assert_array_equal(got["ctx_main_s"][0], want_s)


def test_the_kernel_spec_places_the_windows_the_engine_packs():
    from vllm_torchtpu.megakernel.deepseek_v41 import prefill_stack as ps

    shards = (0, 1, 6, 7, 2, 3, 4, 5)
    kernel = ps.context_spec(
        SimpleNamespace(decoder=128, window=2048, shard_of_rank=shards)
    )
    packing = prefill_dspark.ContextSpec(rows=128, ranks=8, shard_of_rank=shards)
    assert kernel.draft == packing.draft
    # The kernel's placement (prefill_dspark.Context) of every rank's packed
    # window rebuilds the whole product.
    rng = np.random.default_rng(1)
    w = rng.standard_normal((draft.FEATURES, draft.HIDDEN)).astype(np.float32)
    x = rng.standard_normal((4, draft.FEATURES)).astype(np.float32)
    d = kernel.draft
    parts = [
        x
        @ draft.pack_main_proj(
            packing.draft, w, np.ones(draft.HIDDEN), packing.draft.shard(r)
        )[0]
        for r in range(8)
    ]
    source = {d.shard(r): r for r in range(8)}
    pieces = []
    for shard in range(8):
        offset = shard * d.main_columns - d.main_window_start(shard)
        pieces.append(parts[source[shard]][:, offset : offset + d.main_columns])
    np.testing.assert_allclose(
        np.concatenate(pieces, axis=1), x @ w, rtol=1e-5, atol=1e-3
    )


def test_every_placed_family_follows_the_spec_pairing():
    from vllm_torchtpu.megakernel.deepseek_v41 import prefill_stack as ps

    shards = (0, 1, 6, 7, 2, 3, 4, 5)
    spec = ps.PrefillSpec(window=2048, pool=None, decoder=128, shard_of_rank=shards)
    families = ("moe", "engram", "decoder_moe", "context")
    assert ps.placements(spec) == dict.fromkeys(families, shards)
    plain = ps.placements(ps.PrefillSpec(window=2048, pool=None))
    assert plain == dict.fromkeys(("moe", "engram"), tuple(range(8)))
