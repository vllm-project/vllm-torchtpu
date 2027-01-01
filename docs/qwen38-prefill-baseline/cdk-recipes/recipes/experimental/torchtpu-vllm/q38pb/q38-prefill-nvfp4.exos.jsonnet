// q38-prefill-nvfp4: the NVFP4 points of the Qwen3.8-2.4T v7 prefill dashboard, 16 chips (one Exos tpu7x 4x4 slice).
//   pp4pcp8-best     PP4 x PCP8 with the chart switches, at the chart's concurrencies (W1 12 16 20 32, W2 5 10 12 16
//                    20; each workload runs all seven);
//   pp4pcp8-default  the same layout with the switches at their defaults (off), for reference.
// Every value that shapes the numbers is fixed (q38pb-measured.libsonnet; BOOT_TIMEOUT, PROF*, AUTO_ORDER_FALLBACK
// and RUNNER_GROUP* stay open); the job may repeat one but not change it. With a map-dir from make_mapdir.sh:
//   cdk job create --cluster cdk-tpu-exos --map-dir <dir>:server:/root/inputs q38-prefill-nvfp4
// or launch.sh q38-prefill-nvfp4, which renders it and checks the map-dir, the overlay and the slice first.
local m = import 'q38pb-measured.libsonnet';
(import 'q38pb-prefill.libsonnet')(recipe='q38-prefill-nvfp4', preset=m.common {
  SLICE: '4x4',
  MODELS: m.model('dummy-92L-nvfp4'),
  ARMS: std.join(' ', [
    'pp4pcp8@best' + m.switches + '@CONCS=5,10,12,14,16,20,32',
    'pp4pcp8@default@CONCS=5,12,16,32',
  ]),
})
