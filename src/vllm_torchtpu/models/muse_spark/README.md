# Muse Spark Open (`muse_spark`)

Self-contained TPU model directory for `meta-models/Muse-Spark-1.2-816B-A42B-open`
and its NVFP4 checkpoint `meta-models/Muse-Spark-1.2-816B-A42B-NVFP4-open`
(`MuseSparkForCausalLM`, `MuseSparkForConditionalGeneration`).

- **Support tier**: `Experimental`
- **Owners**: `@majunze2001`, `@Nanfang-Li`, `@yiw-wang`
- **Tracking issue**:
  [#4330](https://github.com/vllm-project/vllm-torchtpu/issues/4330)

## Directory Layout

- `__init__.py`: `register()`, which registers both architectures with vLLM by
  module path.
- `model.py`: the text model (`MuseSparkForCausalLM`), with DP attention and TP
  or DP×TP EP experts.
- `layers.py`: RMSNorms, plus reference and layout helpers.
- `weights.py`: CPU reference decoding of rank-local NVFP4 expert weights.
- `multimodal.py`: the text, vision and audio model
  (`MuseSparkForConditionalGeneration`).
- `vision.py`: the NaViT vision tower.
- `vision_replay.py`: bucketed encoder replay of the image encoder.
- `audio.py`: the waveform AutoEncoder.

## Coordination

Check and claim work items on
[#4330](https://github.com/vllm-project/vllm-torchtpu/issues/4330) before
starting new work on this model. Changes that need hooks in shared core
directories land first as standalone shared PRs.
