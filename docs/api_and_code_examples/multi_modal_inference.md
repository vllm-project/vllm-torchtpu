# Multi Modal Inference

The following code example demonstrates how to run multi-modal inference on TPU using vLLM.

```python
--8<-- "examples/multi_modal_inference.py"
```

[View source on GitHub :material-open-in-new:](https://github.com/vllm-project/vllm-torchtpu/blob/main/examples/multi_modal_inference.py){ .md-button }

## Serving large images and videos

`vllm serve --enable-shm-tensor-arena` (off by default) passes each large
pixel tensor from EngineCore to the TP workers through a shared-memory arena
instead of pickling it into the message: 8 slots of 256 MiB in `/dev/shm`.
Each engine has its own arena: vLLM checks at its start that `/dev/shm` has
2 GiB free, and a slot's pages are allocated when it is first written, so an
engine holds up to 2 GiB there once its first 8 large items have passed. Give
the container 2 GiB of free `/dev/shm` for each data-parallel engine on the
host (`docker run --shm-size`, or a memory-backed `emptyDir` on Kubernetes)
before turning it on. On TPU the arena write and the workers'
concatenation of a batch's items run on several host threads.
