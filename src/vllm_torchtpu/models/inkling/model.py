"""InklingForConditionalGeneration: gs://cloud-devkit/ckpt/hf/thinkingmachines/Inkling-NVFP4.

Built from library blocks wherever vllm-torchtpu already has them; a block that
is new to this model gets its kernel under kernels/ and a float64 oracle test
under validation/. Nothing here imports experimental/.
"""

from . import variants  # noqa: F401  (the supported variants)


class InklingForConditionalGeneration:
    """Placeholder until the bring-up lands: the model class vLLM registers."""

    variant = "default"
