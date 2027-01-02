// q38-prefill-fp8: the FP8 points of the Qwen3.8-2.4T v7 prefill dashboard, 32 chips (one Exos tpu7x 2x4x4 slice; the
// FP8 experts do not fit 16 chips). Dummy-weight routing is uniform (VLLM_MOE_ROUTING_SIMULATION_STRATEGY), as on
// the chart. Both arms carry the chart switches and the streamed FP8 expert weights
// (MOE_FUSED_EP_V2_FP8_STREAM):
//   pp8pcp8-fubest      PP8 x PCP8 (one host per stage), at the chart's concurrencies (W1 20 32 48, W2 10 20 32 48);
//   pp4pcp16-fucubebest PP4 x PCP16 on 2x2x2 cube stages (NODE_ORDER=auto takes the order from the first arm's chip
//                       placement) at 12 16 24, for reference.
// Each workload runs its arm's whole list. Every value that shapes the numbers is fixed (q38pb-measured.libsonnet;
// BOOT_TIMEOUT, PROF*, AUTO_ORDER_FALLBACK and RUNNER_GROUP* stay open); the job may repeat one but not change it.
// When the chip placement does not decode, the cube arm is skipped (ARM_SKIPPED) and the job still completes. With a
// map-dir from make_mapdir.sh:
//   cdk job create --cluster cdk-tpu-exos --map-dir <dir>:server:/root/inputs q38-prefill-fp8
// or launch.sh q38-prefill-fp8, which renders it and checks the map-dir, the overlay and the slice first.
local m = import 'q38pb-measured.libsonnet';
local uniform = '@VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random';
(import 'q38pb-prefill.libsonnet')(recipe='q38-prefill-fp8', preset=m.common {
  SLICE: '2x4x4',
  MODELS: m.model('dummy-92L-fp8'),
  ARMS: std.join(' ', [
    'pp8pcp8@fubest' + uniform + m.switches_fp8 + '@CONCS=10,20,32,40,48',
    'pp4pcp16@fucubebest@NODE_ORDER=auto' + uniform + m.switches_fp8 + '@CONCS=12,16,24',
  ]),
})
