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
"""Muse Spark perception: construction, weights, embedding merge and vision."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.models.vllm.muse_spark_test_utils import (
    text_config,
    text_vllm_config,
    vision_config,
)
from vllm_torchtpu.models.vllm.muse_spark.multimodal import (
    MuseSparkForConditionalGeneration,
)


@pytest.fixture(scope="module", autouse=True)
def _cpu_platform_without_tpu_device():
    """CPU CI registers no TPU device type with PyTorch, so there the vLLM
    configs and the Gloo groups from `dist_ctx` must use the CPU device.

    Module-scoped and autouse so it is in place before `dist_ctx`; TPU hosts
    keep the real platform for the TPU-marked tests.
    """
    with pytest.MonkeyPatch.context() as patch:
        try:
            torch.device("tpu")
        except RuntimeError:
            from vllm.platforms import current_platform

            patch.setattr(current_platform, "device_name", "cpu")
            patch.setattr(current_platform, "device_type", "cpu")
        yield


class ReferenceAttention(nn.Module):
    def __init__(self, num_heads, head_size, scale, **kwargs):
        super().__init__()
        self.scale = scale

    def forward(self, q, k, v, cu_seqlens, **kwargs):
        positions = torch.arange(q.shape[1])
        segments = (positions[None] >= cu_seqlens[:, None]).sum(0)
        mask = segments[:, None] == segments[None, :]
        scores = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)
        weights = (scores * self.scale).masked_fill(~mask, -torch.inf).softmax(-1)
        return (weights @ v.transpose(1, 2)).transpose(1, 2)


def _omni_vllm_config(
    *,
    image=1,
    video=1,
    audio=1,
    cudagraph_mm_encoder=False,
    compile_mm_encoder=False,
    **parallel,
):
    """The text tests' tiny config plus vision and audio towers."""
    text = text_config()
    limits = {"image": image, "video": video, "audio": audio}
    mm_config = SimpleNamespace(get_limit_per_prompt=lambda modality: limits[modality])
    audio_config = SimpleNamespace(
        out_hidden_size=text.hidden_size,
        patch_sizes=[2, 3],
        conv_kernel_size=3,
        hidden_sizes=[4, 8],
        depths=[1, 1],
        mlp_ratio=2.0,
        rms_norm_eps=1e-6,
    )
    config = text_vllm_config(
        text,
        parallel=parallel,
        hf_config=SimpleNamespace(
            text_config=text,
            vision_config=vision_config(),
            audio_config=audio_config,
            projector_hidden_size=48,
        ),
        model="meta-models/muse-spark-test",
        revision=None,
        get_multimodal_config=lambda: mm_config,
    )
    config.compilation_config.cudagraph_mm_encoder = cudagraph_mm_encoder
    config.compilation_config.compile_mm_encoder = compile_mm_encoder
    config.scheduler_config = SimpleNamespace(
        max_num_seqs=4, max_num_encoder_input_tokens=64
    )
    config.use_v2_model_runner = False
    config.kernel_config = SimpleNamespace(linear_backend="auto")
    return config


@pytest.fixture
def build_omni(dist_ctx, monkeypatch):
    """Construct MuseSparkForConditionalGeneration from a tiny config.

    The text stack's attention and experts are stubs. On CPU, NaViT uses
    `ReferenceAttention` and the audio tower torch's RMSNorm; on TPU both keep
    the production modules.
    """
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.models.muse_spark.common import audio as upstream_audio
    from vllm.models.muse_spark.common import vision as upstream_vision
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_torchtpu.models.vllm.muse_spark import model, multimodal

    monkeypatch.setattr(model, "Attention", lambda *args, **kwargs: nn.Module())
    monkeypatch.setattr(
        model,
        "FusedMoEFactory",
        lambda **_: SimpleNamespace(routed_experts=nn.Module()),
    )
    processor = {"image_processor": {"max_image_tokens": 64}}
    monkeypatch.setattr(
        multimodal, "get_processor_config", lambda *args, **kwargs: processor
    )

    def build(vllm_config, *, device="cpu"):
        cpu = device == "cpu"
        with pytest.MonkeyPatch.context() as patch:
            if cpu:
                patch.setattr(upstream_vision, "MMEncoderAttention", ReferenceAttention)
                patch.setattr(upstream_audio, "RMSNorm", nn.RMSNorm)
                patch.setattr(torch.accelerator, "is_available", lambda: False)
            context = (
                VllmConfig(device_config=DeviceConfig("cpu")) if cpu else VllmConfig()
            )
            # vLLM's CustomOps (on TPU, NaViT's attention and the audio norms)
            # read the platform's op settings from the model's config.
            for name in ("custom_ops", "enabled_custom_ops", "disabled_custom_ops"):
                value = getattr(context.compilation_config, name)
                setattr(vllm_config.compilation_config, name, value)
            with (
                set_current_vllm_config(context),
                set_default_torch_dtype(vllm_config.model_config.dtype),
            ):
                omni = MuseSparkForConditionalGeneration(vllm_config=vllm_config)
        if cpu:
            for module in omni.modules():
                if isinstance(module, LinearBase):
                    module.cpu_linear = torch.nn.functional.linear
        return omni

    build.processor = processor
    return build


def _randomize(model, seed=63, std=0.15):
    torch.manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, std)
    return model


def _process_weights(model):
    """What the model loader runs on every module after loading."""
    for module in model.modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            quant_method.process_weights_after_loading(module)
    return model


def _image_model(build_omni, dtype=torch.float32):
    """A random model as the loader leaves it, in `dtype` (the model builds in
    BF16, the only dtype Muse serves)."""
    # Keep graph specializations independent across tests.
    torch._dynamo.reset()
    model = _randomize(build_omni(_omni_vllm_config())).eval()
    if dtype != torch.bfloat16:
        model.to(dtype)
    return _process_weights(model)


def _replay_config(dtype, budgets):
    return SimpleNamespace(
        compilation_config=SimpleNamespace(
            encoder_cudagraph_token_budgets=budgets,
            encoder_cudagraph_max_token_budget=None,
            encoder_cudagraph_max_vision_items_per_batch=4,
            encoder_cudagraph_max_frames_per_batch=0,
        ),
        model_config=SimpleNamespace(
            dtype=dtype,
            multimodal_config=SimpleNamespace(
                mm_encoder_tp_mode="weights", get_limit_per_prompt=lambda _: 0
            ),
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )


def _replay_manager(model, monkeypatch, dtype):
    """An MMEncoderManager on CPU whose compiles a counting backend records."""
    from vllm_torchtpu.runner.mm_encoder_manager import MMEncoderManager

    graphs = []

    def counting_backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compile_fn = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: compile_fn(
            fn, backend=counting_backend, fullgraph=True, dynamic=False
        ),
    )
    manager = MMEncoderManager(
        _replay_config(dtype, [4, 16, 64]), torch.device("cpu"), model
    )
    return manager, graphs


@pytest.mark.parametrize("cudagraph_mm_encoder", [False, True])
def test_init_builds_towers_in_model_dtype_without_global_precision(
    build_omni, cudagraph_mm_encoder
):
    """The towers build in the model dtype, the audio encoder sharded across TP
    ranks like NaViT, and the global matmul precision stays unchanged."""
    from vllm.model_executor.layers.linear import LinearBase

    precision = torch.get_float32_matmul_precision()
    omni = build_omni(_omni_vllm_config(cudagraph_mm_encoder=cudagraph_mm_encoder))

    assert torch.get_float32_matmul_precision() == precision
    assert {p.dtype for p in omni.model.vision_tower.parameters()} == {torch.bfloat16}
    assert omni.model.vision_projection.weight.dtype == torch.bfloat16
    audio_linears = [
        m for m in omni.model.audio_tower.modules() if isinstance(m, LinearBase)
    ]
    assert audio_linears and not any(m.disable_tp for m in audio_linears)


@pytest.mark.parametrize(("audio", "compiles"), [(1, 1), (0, 0)])
def test_init_wraps_audio_encoder_in_a_static_tpu_compile(
    build_omni, monkeypatch, audio, compiles
):
    calls = []
    monkeypatch.setattr(
        torch, "compile", lambda fn, **kwargs: calls.append(kwargs) or fn
    )
    build_omni(_omni_vllm_config(audio=audio, compile_mm_encoder=True))
    expected = {"backend": "tpu", "fullgraph": True, "dynamic": False}
    assert calls == [expected] * compiles


def test_init_requires_max_image_tokens(build_omni):
    build_omni.processor["image_processor"].pop("max_image_tokens")
    with pytest.raises(ValueError, match="image_processor.max_image_tokens"):
        build_omni(_omni_vllm_config())


def test_max_image_tokens_sizes_rope_table_and_replay_buckets(build_omni):
    omni = build_omni(_omni_vllm_config())
    tower = omni.model.vision_tower
    # 64 tokens of 2x2 merges: sqrt(256) + 1 = 17 rows and columns, not the
    # 129 of upstream's fixed 4096 tokens.
    assert tower.max_rope_grid_h == tower.max_rope_grid_w == 17
    assert tower.precomputed_freqs_cis.shape[:2] == (17, 17)
    assert omni.get_encoder_cudagraph_budget_range(None) == (64, 64)


@pytest.mark.parametrize(
    ("limits", "disabled"),
    [
        ({"image": 0, "video": 0, "audio": 0}, {"vision", "audio"}),
        ({"image": 1, "video": 0, "audio": 0}, {"audio"}),
        ({"image": 0, "video": 0, "audio": 1}, {"vision"}),
    ],
    ids=["text_only", "image_only", "audio_only"],
)
def test_disabled_towers_are_placeholders_whose_weights_are_skipped(
    build_omni, limits, disabled
):
    from vllm.model_executor.models.utils import StageMissingLayer

    omni = build_omni(_omni_vllm_config(**limits))
    towers = {
        "vision": ("vision_tower", "vision_projection"),
        "audio": ("audio_tower",),
    }
    for group, names in towers.items():
        for name in names:
            module = getattr(omni.model, name)
            assert isinstance(module, StageMissingLayer) == (group in disabled), name
    state = omni.state_dict()
    for group in disabled:
        for name in towers[group]:
            assert not any(key.startswith(f"model.{name}.") for key in state)

    weights = [
        ("model.vision_projection.weight", torch.ones(64, 48)),
        ("model.audio_tower.proj.weight", torch.ones(64, 8)),
    ]
    loaded = omni.load_weights(weights)

    expected = set()
    if "vision" not in disabled:
        expected.add("model.vision_projection.weight")
    if "audio" not in disabled:
        expected.add("model.audio_tower.o_proj.weight")
    assert loaded == expected
    if "audio" in disabled:
        omni.precompile_audio_encoder(max_step_tokens=64)


@pytest.mark.parametrize("vision_dp", [False, True], ids=["tp_vision", "dp_vision"])
@pytest.mark.parametrize("audio", [0, 1], ids=["text_only", "audio_only"])
def test_replay_is_not_built_when_vision_is_disabled(build_omni, audio, vision_dp):
    """Encoder replay serves images only; with images and video disabled its
    manager would warm a placeholder tower, and data-parallel vision encoding
    (--mm-encoder-tp-mode data) is no reason to refuse startup."""
    from vllm_torchtpu.runner.mm_encoder_manager import maybe_create_mm_encoder_manager

    config = _omni_vllm_config(image=0, video=0, audio=audio, cudagraph_mm_encoder=True)
    omni = build_omni(config)
    omni._use_vision_dp = vision_dp

    assert maybe_create_mm_encoder_manager(config, torch.device("cpu"), omni) is None


@pytest.mark.parametrize(
    ("limits", "cudagraph", "message"),
    [
        ({"video": 1, "audio": 0}, True, "supports image inputs only"),
        ({"video": 0, "audio": 1}, True, "supports image inputs only"),
        ({"video": 0, "audio": 0}, False, "require cudagraph_mm_encoder=True"),
    ],
    ids=["video", "audio", "image_without_replay"],
)
def test_dp_attention_with_ep_rejects_unsupported_inputs_at_startup(
    build_omni, limits, cudagraph, message
):
    config = _omni_vllm_config(
        cudagraph_mm_encoder=cudagraph,
        data_parallel_size=2,
        enable_expert_parallel=True,
        **limits,
    )
    with pytest.raises(ValueError, match=message):
        build_omni(config)


def test_dp_attention_with_ep_accepts_images_through_replay(build_omni):
    config = _omni_vllm_config(
        video=0,
        audio=0,
        cudagraph_mm_encoder=True,
        data_parallel_size=2,
        enable_expert_parallel=True,
    )
    assert build_omni(config).use_ep


def test_checkpoint_names_load_into_the_tower_parameters(build_omni):
    """Each renamed checkpoint tensor lands in its own parameter. Values are
    distinct per tensor and position, so a swapped or transposed destination
    fails; FP32 keeps them exact."""
    omni = build_omni(_omni_vllm_config()).float()
    params = dict(omni.named_parameters())
    layer = "model.vision_tower.encoder.layers.0"
    qkv = f"{layer}.attn.qkv_proj.weight"
    renames = {
        "model.vision_tower.patch_embedder.patch_embedding.weight": (
            "model.vision_tower.conv1_linear.weight"
        ),
        "model.vision_tower.patch_embedder.position_embedding_table.weight": (
            "model.vision_tower.positional_embedding_vlm"
        ),
        "model.vision_tower.layers.0.attn.proj.weight": f"{layer}.attn.out_proj.weight",
        "model.vision_tower.layers.0.norm1.weight": f"{layer}.ln_1.weight",
        "model.vision_tower.layers.0.mlp.fc1.weight": f"{layer}.mlp.c_fc.weight",
        "model.vision_adapter.fc2.weight": "model.vision_tower.adapter.c_proj.weight",
        "model.vision_projection.weight": "model.vision_projection.weight",
        "model.audio_tower.proj.weight": "model.audio_tower.o_proj.weight",
    }
    rows, cols = params[qkv].shape[0] // 3, params[qkv].shape[1]
    shapes = {name: params[target].shape for name, target in renames.items()}
    shapes |= {
        f"model.vision_tower.layers.0.attn.{p}_proj.weight": (rows, cols) for p in "qkv"
    }
    checkpoint = {
        name: torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(
            shape
        )
        + 10_000 * index
        for index, (name, shape) in enumerate(shapes.items())
    }

    loaded = omni.load_weights(checkpoint.items())

    assert loaded == {*renames.values(), qkv}
    for name, target in renames.items():
        torch.testing.assert_close(params[target], checkpoint[name], rtol=0, atol=0)
    stacked = [
        checkpoint[f"model.vision_tower.layers.0.attn.{p}_proj.weight"] for p in "qkv"
    ]
    torch.testing.assert_close(params[qkv], torch.cat(stacked), rtol=0, atol=0)


@torch.inference_mode()
def test_embedding_merge_replaces_placeholders_in_the_text_embedding(build_omni):
    """Media rows replace placeholders after the text path's tok_embeddings_norm,
    and the merge keeps its FP32 residual dtype."""
    omni = _randomize(build_omni(_omni_vllm_config()))
    ids = torch.tensor([1, 2, 3, 4, 0])
    mask = torch.tensor([False, True, False, True, False])
    media = torch.randn(2, 64).to(torch.bfloat16)
    text = omni.model.language_model.embed_input_ids(ids)

    actual = omni.embed_input_ids(ids, [media[:1], media[1:]], is_multimodal=mask)
    # The TPU runner passes an empty list for text-only prefill/decode chunks.
    text_only = omni.embed_input_ids(ids, [], is_multimodal=torch.zeros_like(mask))

    assert actual.dtype == text.dtype == torch.float32
    torch.testing.assert_close(text_only, text, rtol=0, atol=0)
    expected = text.clone()
    expected[mask] = media.float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_video_clips_encode_through_the_tower_and_projection(build_omni):
    omni = _process_weights(_randomize(build_omni(_omni_vllm_config()), seed=5))
    clip = torch.randn(4, 3, 8, 12, dtype=torch.float32)

    (embedding,) = omni.embed_multimodal(videos=[clip])

    # Two 2-frame clips of 4x6 patches, merged 2x2: 2 * 6 tokens.
    assert embedding.shape == (12, 64) and embedding.dtype == torch.bfloat16
    expected = omni._project_vision(omni.model.vision_tower([clip]))
    torch.testing.assert_close(embedding, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_navit_matches_upstream_forward(build_omni):
    from vllm.models.muse_spark.common.vision import NaViT as UpstreamNaViT

    tower = _image_model(build_omni).model.vision_tower
    images = [torch.randn(3, 12, 20), torch.randn(3, 8, 8), torch.randn(4, 3, 8, 12)]
    torch.testing.assert_close(
        tower(images), UpstreamNaViT.forward(tower, images), rtol=2e-5, atol=2e-6
    )


def test_replay_names_the_flag_and_head_count_under_data_parallel_vision(build_omni):
    model = build_omni(_omni_vllm_config(cudagraph_mm_encoder=True))
    model._use_vision_dp = True
    message = r"--mm-encoder-tp-mode weights.*4 attention heads"
    with pytest.raises(ValueError, match=message):
        model.get_encoder_cudagraph_config()


@torch.inference_mode()
def test_multi_frame_image_items_are_rejected_on_both_paths(build_omni):
    model = _image_model(build_omni)
    clip = torch.randn(2, 3, 8, 8)
    with pytest.raises(ValueError, match=r"Expected \[C, H, W\] image items"):
        model.encoder_eager_forward({"images": [clip]})
    with pytest.raises(ValueError, match=r"Expected \[C, H, W\] image items"):
        model.get_encoder_cudagraph_item_specs({"images": [clip]})


@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [(torch.float32, 2e-5, 2e-6), (torch.bfloat16, 1e-2, 1e-2)],
    ids=["fp32", "bf16"],
)
@torch.inference_mode()
def test_bucket_replay_matches_eager_per_image(
    build_omni, monkeypatch, dtype, rtol, atol
):
    """Images of varied geometry share one bucket: each matches its own eager
    encode (the padding's attention boundaries keep images apart), and an
    output stays unchanged by later replays."""
    model = _image_model(build_omni, dtype)
    manager, graphs = _replay_manager(model, monkeypatch, dtype)
    saved = None
    for grids in ([(2, 14), (2, 6)], [(6, 6)], [(4, 10), (2, 2)], [(10, 4)]):
        images = [torch.randn(3, h * 2, w * 2) for h, w in grids]
        expected = [model.encoder_eager_forward({"images": [im]}) for im in images]
        actual = manager.execute({"images": images})
        assert [a.dtype for a in actual] == [dtype] * len(images)
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=rtol, atol=atol)
        if saved is None:
            saved = (actual[0], actual[0].clone())
        torch.testing.assert_close(*saved, rtol=0, atol=0)
    assert len(graphs) == 1 and manager.graph_misses == 0


@torch.inference_mode()
def test_elongated_image_fills_the_largest_replay_bucket(build_omni, monkeypatch):
    """A 1x64-token image fills the 64-token bucket with the most attention
    windows per patch: 32 of the 36 the bucket reserves (patches / (window x
    merge) + images)."""
    model = _image_model(build_omni)
    manager, _ = _replay_manager(model, monkeypatch, torch.float32)
    image = torch.randn(3, 4, 256)
    windows = model.model.vision_tower.prepare_buffers([image])["sparse_cu_seqlens"]
    expected = model.encoder_eager_forward({"images": [image]})

    (actual,) = manager.execute({"images": [image]})

    assert windows.numel() - 1 == 32
    assert manager.graph_hits == 1 and manager.graph_misses == 0
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


@torch.inference_mode()
def test_precompiled_buckets_replay_new_geometry_without_recompilation(
    build_omni, monkeypatch
):
    model = _image_model(build_omni)
    manager, graphs = _replay_manager(model, monkeypatch, torch.float32)
    assert manager.supports_modality("image")
    assert not manager.supports_modality("video")
    assert not manager.supports_modality("audio")
    # The counting backend executes synchronously on CPU.
    monkeypatch.setattr(
        "vllm_torchtpu.runner.mm_encoder_manager.synchronize_tensors",
        lambda *args, **kwargs: None,
    )
    manager.precompile_vision_encoder()
    assert len(graphs) == 3
    for height, width in ((2, 2), (6, 6), (8, 10), (2, 14), (10, 8)):
        image = torch.randn(3, height * 2, width * 2)
        expected = model.encoder_eager_forward({"images": [image]})
        (actual,) = manager.execute({"images": [image]})
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    assert len(graphs) == 3


@torch.inference_mode()
def test_chunk_budget_bounds_each_tower_forward(build_omni, monkeypatch):
    """With MM_ENCODER_FRAME_CHUNK_PATCH_SIZE set, each NaViT forward stays
    within it, videos split between temporal clips, and the output is the
    tower's over all items at once."""
    monkeypatch.setenv("MM_ENCODER_FRAME_CHUNK_PATCH_SIZE", "48")
    model = _image_model(build_omni)
    assert model._vision_forward_patches == 48
    tower = model.model.vision_tower
    # Four 2-frame clips of 4x6 patches (24 each), then a 4x4-patch image (16).
    items = [torch.randn(8, 3, 8, 12), torch.randn(3, 8, 8)]
    expected = tower(items)
    forwards = []
    forward = tower.forward

    def record(visions):
        forwards.append(sum(model._get_patch_count(v) * 4 for v in visions))
        return forward(visions)

    monkeypatch.setattr(tower, "forward", record)

    actual = model._run_vision_tower(items)

    assert forwards == [48, 48, 16]
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


@torch.inference_mode()
def test_dp_sharded_navit_gathers_every_rank_in_input_order(build_omni, monkeypatch):
    from vllm_torchtpu.models.vllm.muse_spark import multimodal

    model = _image_model(build_omni)
    images = [torch.randn(3, h, w) for h, w in ((8, 8), (12, 20), (4, 4), (8, 12))]
    expected = model.model.vision_tower(images)
    # isolated_all_gather's eager path, with a stand-in for the TP group.
    monkeypatch.setattr("vllm_torchtpu.utils.synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(multimodal, "get_tensor_model_parallel_world_size", lambda: 2)
    local = {}

    def run(rank, gather):
        group = SimpleNamespace(all_gather=gather)
        monkeypatch.setattr(multimodal, "get_tensor_model_parallel_rank", lambda: rank)
        monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: group)
        return model._run_dp_sharded_navit(images)

    for rank in (0, 1):
        run(rank, lambda x, dim, rank=rank: local.setdefault(rank, x).repeat(2, 1))
    gathered = torch.cat((local[0], local[1]))
    for rank in (0, 1):
        actual = run(rank, lambda x, dim: gathered)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


def _vision_items():
    generator = torch.Generator().manual_seed(21)
    return [
        torch.randn(3, 12, 20, generator=generator),
        torch.randn(3, 8, 8, generator=generator),
        torch.randn(4, 3, 8, 12, generator=generator),
    ]


@pytest.fixture
def tpu_and_reference_image_models(build_omni):
    """The same BF16 weights on CPU with reference attention and on TPU with
    the flash attention kernel; the RoPE tables stay FP32, as in serving."""
    torch._dynamo.reset()
    reference = _randomize(build_omni(_omni_vllm_config())).eval()
    model = build_omni(_omni_vllm_config(), device="tpu").eval()
    model.load_state_dict({k: v.clone() for k, v in reference.state_dict().items()})
    return _process_weights(reference), _process_weights(model.to("tpu"))


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("budget", "forwards"), [(0, 1), (48, 3)], ids=["whole", "chunked"]
)
@torch.inference_mode()
def test_tpu_tower_with_flash_attention_matches_cpu_reference(
    tpu_and_reference_image_models, monkeypatch, budget, forwards
):
    """Images and a video clip through NaViT with the TPU flash attention, in
    one forward or under a 48-patch MM_ENCODER_FRAME_CHUNK_PATCH_SIZE (60, 16
    and 48 patches), whose forwards are each enqueued without waiting."""
    from vllm_torchtpu.models.vllm.muse_spark import multimodal

    reference, model = tpu_and_reference_image_models
    model._vision_forward_patches = budget
    tower, synchronize = model.model.vision_tower, multimodal.synchronize_tensors
    calls = []
    monkeypatch.setattr(
        tower, "forward", lambda v, f=tower.forward: calls.append("forward") or f(v)
    )
    monkeypatch.setattr(
        multimodal,
        "synchronize_tensors",
        lambda t, wait=True: calls.append(f"sync wait={wait}") or synchronize(t, wait),
    )
    items = _vision_items()
    expected = reference.model.vision_tower(items).float()

    actual = model._run_vision_tower([x.to("tpu") for x in items]).cpu().float()

    chunked = ["forward", "sync wait=False"] * forwards
    assert calls == (chunked if budget else ["forward"])
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)
    assert (actual - expected).abs().mean() < 1e-2


@pytest.mark.tpu_test
@torch.inference_mode()
def test_tpu_bucket_replay_matches_tpu_eager(tpu_and_reference_image_models):
    from vllm_torchtpu.runner.mm_encoder_manager import MMEncoderManager

    _, model = tpu_and_reference_image_models
    config = _replay_config(torch.bfloat16, [16, 64])
    manager = MMEncoderManager(config, torch.device("tpu"), model)
    images = [x.to("tpu") for x in _vision_items()[:2]]
    expected = [model.encoder_eager_forward({"images": [x]}).cpu() for x in images]

    actual = [x.cpu() for x in manager.execute({"images": images})]

    assert manager.graph_hits == 2 and manager.graph_misses == 0
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)
