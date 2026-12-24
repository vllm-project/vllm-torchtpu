# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The attention DP2 GQA DSpark draft (kernels.dspark_dp2): which draft a
decoder runs (draft_attention_dp), each DP2 rank's weights from the TP32 shard
files, and the ring and vocabulary exchanges between the two layouts."""

import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from vllm_torchtpu.megakernel import backend
from vllm_torchtpu.megakernel.kimi_k3.draft import draft_attention_dp
from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark_dp2

pytestmark = pytest.mark.cpu_test


def _decode_config(extra):
    return types.SimpleNamespace(
        load_config=types.SimpleNamespace(
            load_format="megakernel",
            model_loader_extra_config={"presharded": "/p", **extra},
        ),
        kv_transfer_config=types.SimpleNamespace(
            is_kv_producer=False, is_kv_consumer=True
        ),
        model_config=None,
        speculative_config=None,
    )


def test_draft_attention_dp_loader_key():
    assert backend.draft_attention_dp(_decode_config({"attention_dp": 2})) is None
    for value in (1, 2):
        config = _decode_config({"attention_dp": 2, "draft_attention_dp": value})
        assert backend.draft_attention_dp(config) == value
    with pytest.raises(ValueError, match="draft_attention_dp=2"):
        backend.draft_attention_dp(_decode_config({"draft_attention_dp": 2}))


@pytest.mark.parametrize(
    "requested, decoder_dp, block, expected",
    [
        (None, 1, False, 1),
        (None, 2, False, 2),  # the default under attention DP2
        (None, 2, True, 1),  # block verification samples its drafts: TP32
        (None, 4, False, 1),
        (1, 2, False, 1),
        (2, 2, False, 2),
    ],
)
def test_draft_attention_dp_choice(requested, decoder_dp, block, expected):
    assert draft_attention_dp(requested, decoder_dp, block) == expected


def test_draft_attention_dp_rejects():
    with pytest.raises(ValueError):
        draft_attention_dp(2, 1)
    with pytest.raises(ValueError):
        draft_attention_dp(4, 4)
    with pytest.raises(NotImplementedError, match="greedy only"):
        draft_attention_dp(2, 2, block_verification=True)


def test_aux_reads_cover_exactly_the_fc_pieces():
    hidden = 7168
    for local_host, spans in enumerate(dspark_dp2.aux_reads(hidden)):
        read = {
            (layer, column)
            for layer, lo, columns in spans
            for column in range(lo, lo + columns, dspark_dp2.FC_PIECE)
        }
        pieces = dspark_dp2.fc_aux_pieces(local_host, hidden)
        assert read == set(pieces) and len(pieces) == len(read)
    # The two hosts read disjoint halves of the five aux layers.
    assert dspark_dp2.aux_reads(hidden) == (
        ((0, 0, 7168), (1, 0, 7168), (2, 0, 3584)),
        ((2, 3584, 3584), (3, 0, 7168), (4, 0, 7168)),
    )


def _tagged_read(source, name):
    """A fake TP32 shard of ``name``: small arrays whose entries name ``source``
    (``o`` keeps its eight 896-column blocks, each tagged with its block)."""
    shapes = {
        "q": (1, 4, 192),
        "kv": (1, 4, 128),
        "gate": (1, 4, 512),
        "up": (1, 4, 512),
        "down": (1, 512, 4),
        "fc": (4, 896),
        "lm_head": (4, 5120),
        "embed": (5120, 4),
        "w2t": (2, 5120),
        "qnorm": (1, 1, 192),
    }
    if name == "o":
        blocks = np.arange(8, dtype=np.float32)[None, None, :, None] + 100 * source
        return np.broadcast_to(blocks, (1, 192, 8, 896)).reshape(1, 192, 7168)
    return np.full(shapes.get(name, (1, 4)), source, np.float32)


@pytest.mark.parametrize("rank", [0, 5, 13, 16, 26, 31])
def test_dp2_rank_weights_take_their_tp32_sources(rank):
    w = dspark_dp2.dp2_rank_weights(
        types.SimpleNamespace(head_dim=64), _tagged_read, rank
    )
    i, lane, host = rank % 16, rank % 8, (rank // 8) % 2
    # KV head i and its six query heads: TP32 ranks 2i and 2i + 1
    assert w["q"].shape[-1] == 384 and set(w["q"][..., :192].flat) == {2 * i}
    assert set(w["q"][..., 192:].flat) == {2 * i + 1} and set(w["kv"].flat) == {2 * i}
    # o: each source's 896-column blocks in this rank's lane order
    for half, source in enumerate((2 * i, 2 * i + 1)):
        o = np.asarray(w["o"][0, 192 * half, :], np.float32).reshape(8, 896)[:, 0]
        assert o.tolist() == [100 * source + (lane ^ k ^ source % 8) for k in range(8)]
    # MLP: this rank's and its twin's TP32 channels
    for name in ("gate", "up"):
        assert (
            w[name][..., :512].min() == rank and w[name][..., 512:].min() == rank ^ 16
        )
    assert w["down"][:, :512].min() == rank and w["down"][:, 512:].min() == rank ^ 16
    # fc: this host's two TP32 quarters at this lane
    assert [w["fc"][k].min() for k in range(2)] == [
        8 * (2 * host + k) + lane for k in range(2)
    ]
    # vocabulary: TP32 shards i and i + 16
    assert w["lm_head"][:, :5120].min() == i and w["lm_head"][:, 5120:].min() == i + 16
    assert w["embed"][:5120].min() == i and w["embed"][5120:].min() == i + 16
    assert w["w2t"][:, :5120].min() == i and w["w2t"][:, 5120:].min() == i + 16
    assert w["head_select"].shape == (6, 384, 128) and w["head_place"].shape == (
        6,
        128,
        384,
    )


def test_dp2_rank_weights_skip_the_shared_head():
    w = dspark_dp2.dp2_rank_weights(
        types.SimpleNamespace(head_dim=64),
        _tagged_read,
        3,
        skip=dspark_dp2.SHARED_NAMES,
    )
    assert not set(dspark_dp2.SHARED_NAMES) & set(w)


def _exchanges_on_32_ranks():
    """(32 CPU devices) ring_to_dp2 and twin_vocab against their layouts."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()[:32]), ("tp",))
    rank = jnp.arange(32, dtype=jnp.int32)[:, None]

    def run(fn):
        return np.asarray(
            jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=P("tp"), out_specs=P("tp")))(
                rank
            )
        )

    # TP32 ring: rank r holds KV head r // 2 (and the parity r % 2 of the pair)
    ring = run(
        lambda r: dspark_dp2.ring_to_dp2(jnp.concatenate((r // 2, r % 2), axis=1))
    )
    assert ring[:, 0].tolist() == [r % 16 for r in range(32)]  # DP2: KV head r % 16
    assert ring[:, 1].tolist() == [r // 16 for r in range(32)]  # group g from parity g
    # vocabulary: rank r holds TP32 shard r; DP2 rank r holds shards r % 16, r % 16 + 16
    vocab = run(lambda r: dspark_dp2.twin_vocab(r, axis=1))
    assert vocab.tolist() == [[r % 16, r % 16 + 16] for r in range(32)]


def test_ring_and_vocabulary_exchanges():
    root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=32",
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    code = (
        "from tests.megakernel.kimi_k3.test_dspark_dp2 import _exchanges_on_32_ranks; "
        "_exchanges_on_32_ranks()"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
