// q38pb-prefill: Qwen3.8-2.4T (92 layers, dummy weights) prefill runs of vllm-torchtpu on one Exos tpu7x slice, with
// every value taken from the job (KEY=VALUE after the recipe name). The values, the arm syntax and the checks are
// described in q38pb-prefill.libsonnet. launch.sh (docs/qwen38-prefill-baseline in vllm-torchtpu, branch
// yinlin/q38-max-baseline) creates such jobs from a map-dir.
(import 'q38pb-prefill.libsonnet')()
