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
"""Wiring of the GDN decode paths: the keyword each path's op passes reaches
the fused conv1d + GDN kernel call through the layer functions, the
kernel's name says which verify-window kernel the wrapper builds, and
gdn_paired_heads forms every dot of that kernel over two value heads of one
key head."""

import re
from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.gdn.v3 import config, window_tile, wrapper
from vllm_torchtpu.layers.adapter.custom_ops import gdn_attention_op
from vllm_torchtpu.layers.core import gdn_attention

pytestmark = pytest.mark.cpu_test

N_KQ, N_V, D, KERNEL_SIZE = 4, 32, 128, 4
DIM = N_KQ * D * 2 + N_V * D
BLOCK_ROWS = 256

# The kernel keywords of the pooled GDN op's decode paths and two-slot
# checkpoints.
POOLED_KEYWORDS = (
    "window_tile",
    "packed_tokens",
    "single_launch",
    "paired_heads",
    "two_slot_ckpts",
)


@pytest.fixture
def kernel_kwargs(monkeypatch) -> dict:
    """The keywords the next call reaches fused_conv1d_gdn with; the shard
    map runs its body directly."""
    seen = {}

    def fused_conv1d_gdn(*args, **kwargs):
        seen.update(kwargs)
        return args[3], None

    monkeypatch.setattr(gdn_attention, "_is_seq_along_lane_pool", lambda: False)
    monkeypatch.setattr(
        gdn_attention.gdn_v3_wrapper, "fused_conv1d_gdn", fused_conv1d_gdn
    )
    monkeypatch.setattr(jax, "shard_map", lambda fn, **_kwargs: fn)
    monkeypatch.setattr(gdn_attention, "get_mesh_shape_product", lambda *_args: 1)
    return seen


def _pooled_call(**keywords):
    gdn_attention_op.gdn_attention_pooled_core_tpu(
        *([None] * 3),
        jnp.zeros((2, BLOCK_ROWS, 4, 128), jnp.float8_e4m3fn),
        jnp.zeros((DIM, 1, KERNEL_SIZE)),
        *([None] * 7),
        mesh=None,
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D,
        d_v=D,
        kernel_size=KERNEL_SIZE,
        pool_block_tokens=BLOCK_ROWS,
        recurrent_state_dtype=jnp.dtype(jnp.float32),
        **keywords,
    )


@pytest.mark.parametrize("keyword", POOLED_KEYWORDS)
def test_each_pooled_path_reaches_the_kernel(kernel_kwargs, keyword):
    _pooled_call(**{keyword: True})
    for other in POOLED_KEYWORDS:
        assert kernel_kwargs[other] is (other == keyword)


@pytest.mark.parametrize("keywords", [{}, dict.fromkeys(POOLED_KEYWORDS, False)])
def test_pooled_paths_stay_off_unless_set(kernel_kwargs, keywords):
    _pooled_call(**keywords)
    for keyword in POOLED_KEYWORDS:
        assert kernel_kwargs[keyword] is False


@pytest.mark.parametrize("on", [False, True])
def test_window_tile_reaches_the_dense_kernel(kernel_kwargs, on):
    gdn_attention_op.gdn_attention_core_tpu(
        *([None] * 3),
        jnp.zeros((2, KERNEL_SIZE - 1, DIM)),
        jnp.zeros((2, N_V, D, D)),
        jnp.zeros((DIM, 1, KERNEL_SIZE)),
        *([None] * 7),
        mesh=None,
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D,
        d_v=D,
        kernel_size=KERNEL_SIZE,
        num_spec_tokens=3,
        window_tile=on,
    )
    assert kernel_kwargs["window_tile"] is on


def _verify_jaxpr(n_kq: int = N_KQ, n_v: int = N_V, **keywords) -> str:
    """The jaxpr of a pooled verify call (one core, 4 sequences of 4-token
    windows, batched segment only). Traced only, from the unjitted wrapper so
    that every call runs it: an abstract chip stands in for a device."""
    dim = (2 * n_kq + n_v) * D
    seqs, tokens = 4, 16
    sds = jax.ShapeDtypeStruct
    bf16, i32 = jnp.bfloat16, jnp.int32
    args = dict(
        qkv=sds((tokens, dim), bf16),
        b=sds((tokens, n_v), bf16),
        a=sds((tokens, n_v), bf16),
        states=sds((1 + seqs * 4, 2304, 4, 128), jnp.float8_e4m3fn),
        conv_weight=sds((dim, 1, KERNEL_SIZE), bf16),
        a_log=sds((n_v,), jnp.float32),
        dt_bias=sds((n_v,), jnp.float32),
        query_start_loc=sds((seqs + 1,), i32),
        state_indices=sds((seqs,), i32),
        distribution=sds((3,), i32),
        seq_lens=sds((seqs,), i32),
        read_offsets=sds((seqs,), i32),
        ckpt_indices=sds((seqs, 4), i32),
    )

    def call(args):
        return wrapper.fused_conv1d_gdn.__wrapped__(
            conv_bias=None,
            n_kq=n_kq,
            n_v=n_v,
            d_k=D,
            d_v=D,
            kernel_size=KERNEL_SIZE,
            recurrent_dtype=jnp.dtype(jnp.bfloat16),
            conv_dtype=jnp.dtype(jnp.float32),
            num_spec_tokens=3,
            batched_only=True,
            **keywords,
            **args,
        )

    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        return str(jax.make_jaxpr(call)(args))


def _kernel_names(jaxpr: str) -> set[str]:
    return set(re.findall(r"name=(fused_conv1d_gdn_\w+)", jaxpr))


@pytest.mark.parametrize(
    ("n_kq", "n_v", "fits"),
    [(4, 32, True), (2, 8, False)],  # 12 qkv rows fill no whole registers
)
def test_window_tile_names_its_verify_kernel(monkeypatch, n_kq, n_v, fits):
    """window_tile=True builds the "_wt" kernel where the heads fit it, and
    otherwise keeps inner_kernel's kernel and logs that once."""
    logger = MagicMock()
    monkeypatch.setattr(wrapper, "logger", logger)
    (off,) = _kernel_names(_verify_jaxpr(n_kq, n_v))
    assert off.endswith("_w4")
    logger.info_once.assert_not_called()
    (on,) = _kernel_names(_verify_jaxpr(n_kq, n_v, window_tile=True))
    assert on == (off + "_wt" if fits else off)
    assert logger.info_once.called is not fits


def _cfg(n_kq: int, n_v: int, paired: bool) -> config.GDNConfig:
    f32 = jnp.dtype(jnp.float32)
    return config.GDNConfig(
        mode=config.GDNMode.BATCHED,
        dtypes=config.Dtypes(
            act_in=f32,
            act_out=jnp.dtype(jnp.bfloat16),
            compute=f32,
            recurrent_state=f32,
            conv_state=f32,
        ),
        batch_size=8,
        dim_size=(2 * n_kq + n_v) * D,
        kernel_size=KERNEL_SIZE,
        tile_size=2,
        num_kq_heads=n_kq,
        num_v_heads=n_v,
        kq_head_dim=D,
        v_head_dim=D,
        window_size=4,
        window_tile=True,
        paired_heads=paired,
    )


@pytest.mark.parametrize(
    ("n_kq", "n_v", "paired", "groups"),
    [
        # Key head 1 of 4: value heads 8-15, head j of the first half with
        # head j of the second, or one per dot.
        (4, 32, True, [(8, 12), (9, 13), (10, 14), (11, 15)]),
        (4, 32, False, [(head,) for head in range(8, 16)]),
        (4, 8, True, [(2, 3)]),
        # An odd count per key head (a TP split of the value heads): one head
        # per dot.
        (4, 12, True, [(3,), (4,), (5,)]),
        (8, 8, True, [(1,)]),
    ],
)
def test_value_heads_pair_within_their_key_head(n_kq, n_v, paired, groups):
    assert window_tile._head_groups(_cfg(n_kq, n_v, paired), 1) == groups


@pytest.mark.parametrize("paired", [False, True])
def test_kernel_name_marks_paired_windows(paired):
    cfg = _cfg(4, 32, paired)
    assert cfg.get_kernel_name().endswith("_pairs") is paired


def test_switch_pairs_every_dot_of_the_window_kernel():
    two_slot = dict(two_slot_ckpts=True, packed_tokens=True)
    off = _verify_jaxpr(**two_slot, paired_heads=False)
    on = _verify_jaxpr(**two_slot, paired_heads=True)
    (off_name,), (on_name,) = (_kernel_names(t) for t in (off, on))
    assert off_name.endswith("_w4_wt_packed_2slot")
    assert on_name == off_name + "_pairs"
    # Window positions, pending-token replays and boundary recomputes alike:
    # one dot per two value heads.
    assert off.count("dot_general") == 2 * on.count("dot_general") > 0
