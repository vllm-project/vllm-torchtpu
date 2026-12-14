// infx-qwen38-flash-agentx-disagg — Qwen3.8-Flash-Next-FP8 P/D disaggregation (prefill and
// decode on two tpu7x hosts, Raiden stage-3 KV transfer), measured with the AgentX trace replay.
//
//   prefill : one 2x2x1 host, TP x DP = 8 with EP8 (TP1 / DP8 by default), kv_producer.
//   decode  : a second 2x2x1 host, the same TP, kv_consumer.
//   front   : ROUTER=proxy, examples/disagg/toy_proxy_server.py in a CPU pod of its own (:10000);
//             ROUTER=llmd, the llm-d Router (Envoy :8081 + EPP) plus the routing sidecar on each
//             decode pod. PREFILL_REPLICAS / DECODE_REPLICAS pods per leg (xPyD).
//   bench   : cdk.agentx, the client, dataset and parser of infx-qwen38-flash-agentx. The replay
//             goes to the front end; $VLLM_URL, its /health wait and the request-timing scrape
//             point at prefill pod 0.
//
//     cdk recipe render infx-qwen38-flash-agentx-disagg
//     cdk job create infx-qwen38-flash-agentx-disagg CLIENT_CONCURRENCIES=8 FAST=true
//     cdk job create infx-qwen38-flash-agentx-disagg CLIENT_CONCURRENCIES="16 4" DURATION=1800
//     cdk job create infx-qwen38-flash-agentx-disagg ENABLE_XPROF=true CLIENT_CONCURRENCIES=4
//     cdk job create infx-qwen38-flash-agentx-disagg PIPELINE_PARALLEL_SIZE_PREFILL=8 \
//       NUM_PREFILL_SERVERS=2 NUM_DECODE_SERVERS=4 ROUTER=llmd EPP_PROFILE=pd-soft-affinity ...
//     cdk job create infx-qwen38-flash-agentx-disagg TENSOR_PARALLEL_SIZE=8 ...  # see "Serving topology"
//     ... --map-dir <vllm-torchtpu tree>:prefill:/root/cloud-devkit/vllm-torchtpu \
//         --map-dir <vllm-torchtpu tree>:decode:/root/cloud-devkit/vllm-torchtpu
//     cdk job create infx-qwen38-flash-agentx-disagg EVAL_ONLY=true <the served run's variables>  # GSM8K
//
// EVAL_ONLY=true runs cdk.eval's accuracy check (GSM8K, or EVAL_TASK=longbench_v2) through the
// front end instead of the replay; RUN_EVAL=true runs it after the replay. Either defaults
// SYNTHETIC_ACCEPTANCE_LENGTH to 0, so drafts are verified against the target. Default cluster only.
//
// HILLCLIMB_CAPTURE=true adds what a hill-climbing round reads from a served run to whatever the
// other variables set: ENABLE_XPROF with PROFILE_RANKS=0,2,3,4,6 (PROFILE_DURATION_SECONDS per
// sample, 10 by default). An explicit PROFILE_RANKS wins.
//
// Exos: the same recipe and variables with --cluster cdk-tpu-exos, one prefill and DECODE_REPLICAS
// decodes (see "The JobSet" at the end). At 1P1D the jobs keep their names (prefill, decode), so the
// --map-dir lines above apply; at 1PnD the decodes are decode, decode1, ..., so map with '*':
//     cdk job create infx-qwen38-flash-agentx-disagg --cluster cdk-tpu-exos CLIENT_CONCURRENCIES=16 ...
//     cdk job create infx-qwen38-flash-agentx-disagg --cluster cdk-tpu-exos DECODE_REPLICAS=2 ... \
//       --map-dir "<vllm-torchtpu tree>:*:/root/cloud-devkit/vllm-torchtpu"
//
// The structure follows qwen3.5-397b-pd-agentx (the two legs as data, one server function
// called twice) and glm52-fp8-pd-agentx (cdk.agentx's benchJob driven through the toy proxy).
//
// What the image allows. qwen4_exp disaggregates only through its own connector,
// Qwen4ExpRaidenConnector (vllm_torchtpu/models/qwen4_exp/experimental/pd_connector.py),
// and models/qwen4_exp/experimental/config.py admits a P/D
// engine only at TP1 / DP8 with expert parallelism (vllm-torchtpu e7c69fe71 widens that to any
// TP x DP = 8; see "Serving topology" below), the unified FP8 pool, prefix caching off (the
// branch below lifts this) and none of the TPU_RAIDEN_*_ADMISSION flags; the connector also
// refuses MTP, PP and CP. So this
// is NOT the single-host shape (TP8 / DP1, MTP3, prefix caching on), and none of
// infx-qwen38-flash-agentx's tuned stack carries over by default: those flags were measured at
// TP8 with MTP and the concurrency-dependent auto rules assume it. What is carried over is the
// model's base server env (MoE kernels, QSA pool layout and decode tiling, RoPE and runner
// flags). Stack flags go in through EXTRA_SERVER_ENV (both legs) or
// PREFILL_EXTRA_SERVER_ENV / DECODE_EXTRA_SERVER_ENV.
//
// Prefix caching is off on both legs by default, so every AgentX turn re-prefills its whole
// context: the numbers are not comparable with the single-host curve, which runs at ~93% prefix
// hits. It is a per-leg switch on vllm-torchtpu caojx/qwen38-flash-agentx-disagg after
// "qwen4_exp PD: prefix caching on either leg" (the default image refuses it):
//   PREFILL_ENABLE_PREFIX_CACHING=true  the prefill leg reuses cached prefixes and ships the
//                                       running state of its align-mode state tables.
//   DECODE_ENABLE_PREFIX_CACHING=true   the decode leg adopts its local prefix and pulls only the
//                                       suffix (TPU_RAIDEN_PREFIX_AWARE_LOAD=1, set with it; needs a
//                                       tpu-sync reshard client with SUPPORTS_DST_SKIP_BYTES, or
//                                       every partially hit load fails and is recomputed locally).
//   ENABLE_PREFIX_CACHING=true          both.

local agentx = import 'cdk.agentx';
local cdk = import 'cdk.common';
local eval = import 'cdk.eval';
local llmd = import 'cdk.llmd';

// --- General & container images ---------------------------------------------
local jobName = cdk.var('JOB_NAME', 'qwen3.8-flash-agentx-disagg');
// The single-host default image: vllm-torchtpu f1161cd65, which carries the qwen4_exp P/D
// connector. All three server containers (prefill, decode, proxy) run it, so the Raiden wire
// format cannot mismatch between the legs.
local serverImage = cdk.var('SERVER_IMAGE', 'us-central1-docker.pkg.dev/cloud-tpu-inference-test/inferencex/vllm:dongruizi-qwen38-flash-hostfinal-f1161cd65');
local clientImage = cdk.var('CLIENT_IMAGE', 'us-central1-docker.pkg.dev/cloud-tpu-inference-test/inferencex/inferencex-agentx:inferencex_bench_sep22');
local modelName = cdk.var('MODEL_NAME', 'Qwen/Qwen3.8-Flash-Next-FP8');

// Q38_STD (q38 team standard, 2026-11-24): Q38_STD=q38-1124 (the default) turns on the standard defaults marked "Q38_STD";
// Q38_STD=legacy renders exactly as before. Every value is a DEFAULT only; a car that passes the variable renders as
// before. Most apply only to the served P/D shape (a pipeline prefill feeding a TP > 1 decode).
local q38StdName = cdk.var('Q38_STD', 'q38-1124');
assert std.member(['q38-1124', 'legacy'], q38StdName) : 'Q38_STD must be q38-1124 or legacy, got "%s"' % q38StdName;
local q38Std = q38StdName != 'legacy';
local q38StdPd = q38Std && cdk.numVar('PIPELINE_PARALLEL_SIZE_PREFILL', 1) > 1
  && std.parseJson(cdk.var('TENSOR_PARALLEL_SIZE_DECODE', cdk.var('TENSOR_PARALLEL_SIZE', '1'))) > 1;
// Decode pool in 512 KiB blocks (TP8 page_bytes=524288). 108544 = 53 GiB = 56.91 GB keeps >= 1 GiB runtime HBM headroom
// on the q38 B1 form with its next stack member; 114688 = 60.13 GB (the 60 GB target) needs a band with the room.
local q38StdDecodePoolBlocks = cdk.numVar('Q38_STD_DECODE_POOL_BLOCKS', 108544);
assert q38StdDecodePoolBlocks % 1024 == 0 && q38StdDecodePoolBlocks >= 65536 && q38StdDecodePoolBlocks <= 122880 :
  'Q38_STD_DECODE_POOL_BLOCKS must be a multiple of 1024 in [65536, 122880], got %d' % q38StdDecodePoolBlocks;
local q38StdPrefillPoolBytes = '64424509440';  // 60 GiB, with QWEN4_EXP_STATIC_POOL_FILL=1
local q38StdDecodeStagingBytes = '8589934592';
local q38StdHostTierBytes = '500000000000';  // prefill host KV tier, victim policy
// SERVE_ENABLE_THINKING: the served chat template's default thinking mode (InferenceX serves this model thinking ON).
local q38ServeThinking = cdk.boolVar('SERVE_ENABLE_THINKING', q38Std);

// Refused by the image's P/D path (see the header); failing here beats failing at engine init.
assert !cdk.boolVar('MTP', false) : 'MTP=true: Qwen4ExpRaidenConnector requires speculative decoding off on the producer; DECODE_MTP=true runs it on the decode leg';
// DECODE_MTP=true: MTP on the decode leg only (vllm-torchtpu "decode-only MTP behind a staged
// decode"). The producer ships no draft KV, so the draft's prompt KV starts empty: meant for
// synthetic rejection sampling, which accepts drafts at a fixed mean length whatever they hold.
// SYNTHETIC_ACCEPTANCE_LENGTH defaults to 2.32, the InferenceX golden acceptance length for
// MTP k=3 (counts the bonus token), as infx-qwen38-flash-agentx does; before this it was 3.32
// (golden + 1), which overstates throughput: pass SYNTHETIC_ACCEPTANCE_LENGTH=3.32 to reproduce
// those sheets. MTP_NUM_SPECULATIVE_TOKENS 3; SYNTHETIC_ACCEPTANCE_LENGTH=0 keeps real acceptance.
// EVAL_ONLY / RUN_EVAL default it to 0: synthetic acceptance takes drafts unchecked, so a score
// under it says nothing about the model. cdk.eval refuses a nonzero value with them.
local decodeMtp = cdk.boolVar('DECODE_MTP', q38StdPd);  // Q38_STD
// q38 F2: PREFILL_MTP_DRAFT_KV=true runs prefill-only MTP (K=1) on the producer's last stage so it
// ships the draft layer's KV; both legs get QWEN4_EXP_PD_DRAFT_KV=1. Needs DECODE_MTP=true.
// Default false: renders identically when unset.
local prefillMtpDraftKv = cdk.boolVar('PREFILL_MTP_DRAFT_KV', false);
assert !prefillMtpDraftKv || decodeMtp : 'PREFILL_MTP_DRAFT_KV=true needs DECODE_MTP=true';
local decodeMtpTokens = cdk.numVar('MTP_NUM_SPECULATIVE_TOKENS', 3);
// Q38_STD: golden acceptance length by k (2.32 at k=3, as before; 2.06 at k=2); other k pass it explicitly.
local q38GoldenAl = if decodeMtpTokens == 3 then '2.32' else if decodeMtpTokens == 2 then '2.06' else '';
assert !q38Std || !decodeMtp || eval.active || q38GoldenAl != '' || cdk.rawVar('SYNTHETIC_ACCEPTANCE_LENGTH', '') != '' :
  'Q38_STD: no golden acceptance length for MTP_NUM_SPECULATIVE_TOKENS=%d; pass SYNTHETIC_ACCEPTANCE_LENGTH' % decodeMtpTokens;
local decodeSyntheticAcceptance =
  local v = cdk.rawVar('SYNTHETIC_ACCEPTANCE_LENGTH', if eval.active then '0' else if q38Std then q38GoldenAl else '2.32');
  if v == '0' then '' else v;
local decodeSpeculativeConfig =
  if !decodeMtp then ''
  else if decodeSyntheticAcceptance != '' && std.parseJson(decodeSyntheticAcceptance) > decodeMtpTokens + 1 then
    error 'SYNTHETIC_ACCEPTANCE_LENGTH=%s exceeds MTP_NUM_SPECULATIVE_TOKENS+1=%d' % [decodeSyntheticAcceptance, decodeMtpTokens + 1]
  else '{"method":"mtp","num_speculative_tokens":%d%s}' % [
    decodeMtpTokens,
    if decodeSyntheticAcceptance == '' then ''
    else ',"rejection_sample_method":"synthetic","synthetic_acceptance_length":%s' % decodeSyntheticAcceptance,
  ];

// --- TPU shape ---------------------------------------------------------------
local chipsPerHost = 4;
local accelerator = 'tpu7x';
local topology = '2x2x1';

// --- Request path and pool sizes (as qwen3.5-397b-pd-agentx) ------------------
// PREFILL_REPLICAS / DECODE_REPLICAS (or NUM_PREFILL_SERVERS / NUM_DECODE_SERVERS) pods per leg,
// one host each: xPyD. ROUTER=proxy (default): the toy proxy in a CPU pod of its own spreads
// requests over every pod of each leg (PROXY_* variables reach it as env). ROUTER=llmd: the llm-d
// Router (Envoy + EPP, file-discovery) as its own job and the llm-d routing sidecar on every decode
// pod; EPP_PROFILE picks a cdk.llmd preset (default pd-soft-affinity, as ix-tpu-pd-cand4-llmd-oct28)
// with its EPP_* knobs, EPP_CONFIG_PATCH / EPP_CONFIG_JSON as escape hatches. Replica i > 0 of a leg
// registers with Raiden as <role>-<i>-engine.
local router = cdk.var('ROUTER', 'proxy');
// Q38_STD: decode routing sticky by a request header is not allowed; sticky needs PROXY_AFFINITY_KEY=opener.
assert !q38Std || cdk.var('PROXY_DECODE_ROUTING', '') != 'sticky' || cdk.var('PROXY_AFFINITY_KEY', '') == 'opener' :
  'Q38_STD: PROXY_DECODE_ROUTING=sticky routes by a request header unless PROXY_AFFINITY_KEY=opener (header-sticky routing is not allowed); pass PROXY_AFFINITY_KEY=opener, or Q38_STD=legacy';
local useLlmd =
  if router == 'llmd' then true
  else if router == 'proxy' then false
  else error 'ROUTER must be proxy or llmd, got "%s"' % router;
local prefillReplicas = cdk.numVar('PREFILL_REPLICAS', cdk.numVar('NUM_PREFILL_SERVERS', 1));
local decodeReplicas = cdk.numVar('DECODE_REPLICAS', cdk.numVar('NUM_DECODE_SERVERS', 1));
assert prefillReplicas >= 1 && decodeReplicas >= 1 : 'PREFILL_REPLICAS and DECODE_REPLICAS must be at least 1';
local eppProfile = cdk.var('EPP_PROFILE', 'pd-soft-affinity');
// Per-chip throughput is divided by every host's chips.
local tpuChips = cdk.numVar('TPU_CHIPS', chipsPerHost * (prefillReplicas + decodeReplicas));

// --- Serving topology, per leg (as qwen3.5-397b-pd-agentx) ---------------------
// TENSOR_PARALLEL_SIZE_<ROLE> / DATA_PARALLEL_SIZE_<ROLE> (falling back to TENSOR_PARALLEL_SIZE /
// DATA_PARALLEL_SIZE) and PIPELINE_PARALLEL_SIZE_PREFILL, the names qwen3.5-397b-pd-agentx uses.
// One host per leg: prefill TP x DP x PP = 8, decode TP x DP = 8 (one core each). Two ways to
// move the KV, both whole pages:
//
//   Matching TP (PIPELINE_PARALLEL_SIZE_PREFILL=1): producer TP rank k ships its pages to decode
//     TP rank k; both legs run the same TP, and the Raiden transfer parallelism is that TP.
//     TP1 / DP8 is the default and the only P/D layout the image's config.py admits. TP8 / DP1 is
//     the single-host shape (PLE tables and paired main KV sharded over TP).
//   Pipeline prefill (PIPELINE_PARALLEL_SIZE_PREFILL=8), Qwen3.5's prefill: PP8 x TP1 stages, EP
//     off, one Raiden transfer unit per stage (transfer parallelism = the producer's PCP x TP x PP,
//     as in qwen3.5-397b-pd-agentx); each stage ships its own layers' pages and the TP1 decode
//     (DP8) pairs them by per-layer tag (TPU_RAIDEN_POOL_TAGS_PER_LAYER=1 on both legs). The decode
//     must be TP1: a TP1 stage's pages are the per-layer encoding a TP1 decode holds.
//     PREFILL_VLLM_PP_LAYER_PARTITION sets the split (default even, 6 layers a stage).
//
// Anything but TP1 / DP8 needs vllm-torchtpu branch caojx/qwen38-flash-agentx-disagg (488bbb5fc
// on: qwen4_exp pipeline stages, any TP x DP x PP = 8 P/D engine, the pipeline producer),
// shipped with --map-dir to both legs until it is in an image:
//   --map-dir <tree>:prefill:/root/cloud-devkit/vllm-torchtpu --map-dir <tree>:decode:/root/cloud-devkit/vllm-torchtpu
local ppPrefill = cdk.numVar('PIPELINE_PARALLEL_SIZE_PREFILL', 1);
local pipelinePrefill = ppPrefill > 1;
// PREFILL_CONTEXT_PARALLEL_SIZE_PREFILL: prefill context parallelism inside each pipeline stage
// (PP4 x PCP2 = 8 cores). qwen4_exp runs every step's tokens on each PCP rank and splits QSA main
// KV by token over them (128-token units) and the routed experts (EP over the stage); each PCP
// rank is a Raiden transfer unit, staged by the decode (QWEN4_EXP_PD_PRODUCER_PCP). Needs the
// vllm-torchtpu PCP commits (24dddba79 on) and a torch_tpu that builds Pallas meshes over a
// pipeline stage (platforms/pp_validation.py).
local pcpPrefill = cdk.numVar('PREFILL_CONTEXT_PARALLEL_SIZE_PREFILL', 1);
local tpFor(role) = std.parseJson(cdk.var('TENSOR_PARALLEL_SIZE_%s' % std.asciiUpper(role), cdk.var('TENSOR_PARALLEL_SIZE', '1')));
// PIPELINE_PARALLEL_SIZE_DECODE: a pipelined decode (e.g. PP4 x DP2, TP1 stages) behind the
// pipeline prefill; each decode stage pulls the producer stages' pages of its own layers by
// per-layer pool tag. Needs a vllm-torchtpu with the pipelined Qwen PD consumer.
local ppDecode = cdk.numVar('PIPELINE_PARALLEL_SIZE_DECODE', 1);
local ppFor(role) = if role == 'prefill' then ppPrefill else ppDecode;
local pcpFor(role) = if role == 'prefill' then pcpPrefill else 1;
local dpFor(role) = std.parseJson(cdk.var(
  'DATA_PARALLEL_SIZE_%s' % std.asciiUpper(role),
  cdk.var('DATA_PARALLEL_SIZE', std.toString(8 / (tpFor(role) * ppFor(role) * pcpFor(role))))
));
local shapeFor(role) =
  local s = { tp: tpFor(role), dp: dpFor(role), pp: ppFor(role), pcp: pcpFor(role) };
  // 24 attention heads, 8 cores.
  if !std.member([1, 2, 4, 8], s.tp) then error '%s TP must be 1, 2, 4 or 8, got %d' % [role, s.tp]
  else if s.tp * s.dp * s.pp * s.pcp != 8 then
    error 'each leg is one 8-core host: %s TP x DP x PP x PCP must be 8, got %d x %d x %d x %d' % [role, s.tp, s.dp, s.pp, s.pcp]
  else if s.pcp > 1 && (s.pp == 1 || s.tp != 1 || s.dp != 1) then
    error 'prefill PCP runs inside TP1 pipeline stages (PP x PCP = 8), got TP %d DP %d PP %d PCP %d' % [s.tp, s.dp, s.pp, s.pcp]
  else s;
local prefillShape = shapeFor('prefill');
local decodeShape =
  local d = shapeFor('decode');
  if !pipelinePrefill && d.tp != prefillShape.tp then
    error 'matching-TP transfer ships TP rank k to TP rank k: TENSOR_PARALLEL_SIZE_PREFILL=%d and _DECODE=%d must match' % [prefillShape.tp, d.tp]
  else if pipelinePrefill && prefillShape.tp != 1 then
    error 'pipeline stages run TP1 (as Qwen3.5), got TENSOR_PARALLEL_SIZE_PREFILL=%d' % prefillShape.tp
  else if d.pp > 1 && !pipelinePrefill then
    error 'PIPELINE_PARALLEL_SIZE_DECODE=%d needs a pipeline prefill (per-layer pool tags)' % d.pp
  else if d.pp > 1 && d.tp != 1 then
    error 'decode pipeline stages run TP1, got TENSOR_PARALLEL_SIZE_DECODE=%d' % d.tp
  else d;
local raidenTransferParallelism = prefillShape.tp * prefillShape.pp * prefillShape.pcp;
// DECODE_CONTEXT_PARALLEL_SIZE_DECODE (qwen3.5-397b-pd-agentx's name): the decode's KV split. For
// Qwen3.8 that is the model's own main-KV DCP (VLLM_TPU_QSA_MAIN_KV_DCP): the TP ranks sharing a
// KV head split each request's main KV by token; vLLM's decode_context_parallel_size stays 1.
// 2 or 4, within the TP ranks sharing one of the 2 KV heads (TP / 2): TP8 takes up to 4 (Qwen3.5's
// TP8 + DCP4), TP4 up to 2. DCP4 needs vllm-torchtpu e1581678c (main-KV DCP groups of 4).
local dcpDecode =
  local d = cdk.numVar('DECODE_CONTEXT_PARALLEL_SIZE_DECODE', if q38Std && pipelinePrefill && decodeShape.tp == 8 then 4 else 1);  // Q38_STD
  local headRanks = std.max(1, decodeShape.tp / 2);
  if d == 1 then 1
  else if !std.member([2, 4], d) then error 'Qwen3.8 decode DCP supports 1, 2 or 4, got DECODE_CONTEXT_PARALLEL_SIZE_DECODE=%d' % d
  else if headRanks % d != 0 then error 'decode DCP %d needs %d TP ranks per KV head (decode TP %d gives %d)' % [d, d, decodeShape.tp, headRanks]
  else d;
// A TP>1 decode behind TP1 pipeline stages receives whole TP1 pages into a staging carrier and
// repacks its slice (vllm-torchtpu qwen4_exp/pd_staging.py): Qwen3.5's TP8 + DCP and DP x TP2
// decodes. QWEN4_EXP_PD_STAGING_BYTES (DECODE_QWEN4_EXP_PD_STAGING_BYTES) sizes that carrier.
local stagedDecode = pipelinePrefill && decodeShape.tp > 1;

// --- Sizing, shared by both legs ----------------------------------------------
local maxModelLen = cdk.numVar('MAX_MODEL_LEN', 262144);
// QSA's compressed-key and raw-ring layout is built around 128-token pages.
local blockSize = 128;
// The decode's prefix-hit alignment, for the aligned handoff of a caching decode (see serverEnv):
// its main-KV table entry, 512-token pages at TP8 times VLLM_TPU_QSA_MAIN_KV_DCP. Other decode TP
// sizes page differently; pass HANDOFF_ALIGN_TOKENS for them (a wrong value only costs hits).
local handoffAlignTokens = std.parseJson(cdk.var(
  'HANDOFF_ALIGN_TOKENS',
  std.toString(if q38Std && stagedDecode then 1 else if decodeShape.tp == 8 then 512 * std.max(dcpDecode, 1) else 0),  // Q38_STD: 1
));
local legVar(role, name, default) = cdk.var('%s_%s' % [std.asciiUpper(role), name], cdk.var(name, default));
local legNumVar(role, name, default) = std.parseJson(legVar(role, name, std.toString(default)));
local concurrencies = agentx.parseConcurrencies(cdk.var('CLIENT_CONCURRENCIES', '8'));

// --- qwen4_exp model config ---------------------------------------------------
// Per leg; <ROLE>_<NAME> first, as everywhere. The PLE (engram) tables stay on HBM, sharded over
// all 8 ranks of a leg: over TP at DP1, as on the single host, and across DP otherwise, since at
// TP1 with embedding_across_dp=false every DP engine stages the whole ~95 GiB table (rows x 160 x
// BF16), 8 x 95 GiB of host RAM per leg (both legs OOMKilled at weight load in
// j-7f4deae7-8a69-4f74-ac47) and more than one core's HBM. A pipeline stage cannot shard it: the
// stage holding the PLE layer keeps it in host memory instead (PLE_CPU_OFFLOAD).
local qwen4ExpConfig(role, shape) = {
  engram_config: {
    cpu_offload: std.asciiLower(legVar(role, 'PLE_CPU_OFFLOAD', if shape.pp > 1 then 'true' else 'false')) == 'true',
    dp_shared_memory: false,
    embedding_across_dp: std.asciiLower(legVar(role, 'PLE_EMBEDDING_ACROSS_DP', if shape.dp > 1 && shape.pp == 1 then 'true' else 'false')) == 'true',
  },
  hc_prefill_full_tile: cdk.numVar('HC_PREFILL_FULL_TILE', 128),
  hc_prefill_norm_tile: cdk.numVar('HC_PREFILL_NORM_TILE', 128),
  hc_prefill_up_tile: cdk.numVar('HC_PREFILL_UP_TILE', 128),
};
// Escape hatch: replaces the whole JSON above, verbatim (ADDITIONAL_CONFIG or <ROLE>_ADDITIONAL_CONFIG).
// Pool layout. Part of the Raiden layout fingerprint, so one value for both legs.
// Main-KV pairing (the single-host default) packs two layers into the padding head slots of an
// FP8 row, which needs one KV head per device: on at TP >= 2 (2 KV heads), off at TP1, where a
// device holds both (pool_layout.py; both legs died on it at engine config in
// j-2ef10a7b-9cdd-43ec-9eb8). Compressed-key packing has no such bound, but a packed group spans
// consecutive layers, which a pipeline split would cut, so it is off with a pipeline prefill.
local qwen4ExpPackCompressedK = cdk.var('QWEN4_EXP_PACK_COMPRESSED_K', if pipelinePrefill then '0' else '1');
// The staged decode repacks into unpaired main-KV pages (the pipeline producer's layout).
// A staged decode behind a pipeline prefill repacks every load into its own pool, so its compressed
// keys may pack (vllm-torchtpu "packed compressed keys on a staged decode"): 1/8-filled pages become
// whole ones. Not part of the fingerprint there, which the producer-geometry staging carrier sets.
local decodePackCompressedK = cdk.var('DECODE_QWEN4_EXP_PACK_COMPRESSED_K', if q38Std && pipelinePrefill then '1' else qwen4ExpPackCompressedK);  // Q38_STD
assert decodePackCompressedK == qwen4ExpPackCompressedK || pipelinePrefill :
  'DECODE_QWEN4_EXP_PACK_COMPRESSED_K differs from the prefill leg only behind a pipeline prefill';
assert !decodeMtp || (pipelinePrefill && (decodeShape.tp >= 2 || decodeShape.pp > 1)) :
  'DECODE_MTP=true needs a pipeline prefill and a staged TP>=2 decode (or a pipelined decode)';
local qwen4ExpPackMainKv = cdk.var('QWEN4_EXP_PACK_MAIN_KV', if decodeShape.tp >= 2 && !pipelinePrefill then '1' else '0');

// --- Startup: ROX PVC weights, per-role GCS compile cache ----------------------
// FAST_STARTUP=true (enabled by default; pass FAST_STARTUP=false to opt out or customize) enforces
// dedicated ROX PVC weights, /dev/shm + GCS compile cache, pre-startup runtime guardrails, and
// background client dataset_mmap prewarm while prefill/decode boot.
local startup = agentx.fastStartupConfig(
  recipe='infx-qwen38-flash-agentx-disagg',
  modelName=modelName,
  canonicalModel='Qwen/Qwen3.8-Flash-Next-FP8',
  fallbackModelSource='pvc',
  fastPvc='cdk-qwen38-flash-fp8-weights-hdml-rox-pvc',
  backupPvc='cdk-qwen38-flash-fp8-weights-rox-pvc',
  fallbackPvc='cdk-qwen38-flash-fp8-weights-rox-pvc',
  defaultCompileCacheEnabled=true,
  defaultUseGcsTokenizer=true,
  alwaysUseGcsDataset=true,
  fallbackEphemeralStorage='64Gi',
);
local fastStartup = startup.fastStartup;
local parallelPrecompileMode(role) = legVar(role, 'PARALLEL_PRECOMPILE', if fastStartup then 'claims' else 'rotate');
// Under FAST_STARTUP=true, enable the persistent helper compile cache (#3425),
// claim-scheduled precompile peer replay (#3423), and content-addressed TPU
// artifact store (#3207).
local additionalConfig(role, shape) = legVar(
  role,
  'ADDITIONAL_CONFIG',
  std.manifestJsonMinified(
    { qwen4_exp: qwen4ExpConfig(role, shape) }
    + (if fastStartup then {
         helper_compile_cache: true,
         tpu_artifact_store: true,
         [if parallelPrecompileMode(role) == 'claims' then 'peer_replay_scheduler']: 'claims',
       } else {})
  )
);
local isCustomModel = startup.isCustomModel;
local modelSource = startup.modelSource;
local sharedCachePvc = startup.sharedCachePvc;
local mountPvc = startup.usePvc;
local compileCacheEnabled = startup.compileCacheEnabled;
local compileCacheGcs = startup.compileCacheGcs;
local compileCacheTag = startup.compileCacheTag;
local compileCacheRefresh = startup.compileCacheRefresh;
local devSingleBucket = startup.devSingleBucket;
local ephemeralStorage = startup.ephemeralStorage;
local ephemeralStorageLimit = cdk.var('EPHEMERAL_STORAGE_LIMIT', '200Gi');
local enableRuntimeGuardrails = startup.enableRuntimeGuardrails;
local clientParallelDataset = startup.clientParallelDataset;
local useGcsTokenizer = startup.useGcsTokenizer;
local gcsDatasetCache = startup.gcsDatasetCache;
// STARTUP_ONLY=true (the default under the infx-qwen38-flash-agentx-disagg-startup recipe name):
// bring both legs up exactly as configured, send one request through the front end, report the
// startup time and exit; no replay. On Exos the bench is exos_vllm's BENCH_MODE=smoke (wait for
// both legs' /health, proxy probe, one completion, `startup_s` in the job result); on Cloud it is
// EXIT_ON_READY=true. With ENABLE_PERFETTO (default on) both clusters get the startup phase
// slices of serverTraceWatcher below.
local startupOnly = cdk.boolVar('STARTUP_ONLY', std.endsWith(cdk.recipeName, '-startup'));
local exitOnReady = startup.exitOnReady || startupOnly;

// --- cloud-tpu-shared-capacity-gsc ------------------------------------------------
// gsc has no weights PVC and no read-only-many volumes, and MODEL_SOURCE=gcs copies the 186 GB
// checkpoint into a memory-backed emptyDir, which with the prefill's host KV tier passes the
// 900Gi pod limit (the prefill is OOM-killed at weight load). Three switches make the same
// server run there; each is script or volume only, so serverEnv, serveArgs and the compile-cache
// key are unchanged, and each renders byte-identical when unset.
//
// WEIGHTS_GCSFUSE=true: the pre-staged checkpoint tree (gs://cloud-devkit/ckpt/hf) is a read-only
// GCSFuse CSI volume at /vllm-cache in place of the PVC, and the server pods request no
// ephemeral-storage (gsc refuses it). The FAST_STARTUP weight prefetch then reads the FUSE mount
// into the page cache before vLLM loads it; without it vLLM loads the FUSE checkpoint by page
// faults, which takes tens of minutes.
local weightsGcsfuse = cdk.boolVar('WEIGHTS_GCSFUSE', false);
assert !weightsGcsfuse || mountPvc : 'WEIGHTS_GCSFUSE=true replaces the weights PVC: leave MODEL_SOURCE unset (pvc) or auto';
local weightsVolume =
  if weightsGcsfuse then cdk.gcsVolume('vllm-shared-cache', bucket='cloud-devkit', onlyDir='ckpt/hf', readOnly=true)
  else agentx.sharedCacheVolume(sharedCachePvc);
// Q38_ACCEL_TYPE_PIN=true: gsc's dynamic-slicing webhook appends TPU_ACCELERATOR_TYPE=tpu7x-8 to
// every TPU container after serverEnv's tpu7x. vllm_torchtpu hashes that variable into the AOT
// compilation key, so a gsc leg misses every compile-cache entry built on the default cluster and
// compiles cold. The pin puts the recipe's value back on the first line of each server script.
local q38AccelPin = cdk.boolVar('Q38_ACCEL_TYPE_PIN', false);
local q38AccelPinBlock(role) = std.strReplace(std.strReplace(|||
  # q38 ACCEL PIN begin
  if [ "${TPU_ACCELERATOR_TYPE:-}" != "@ACC@" ]; then
    echo "[Q38AccelPin] role=@ROLE@ TPU_ACCELERATOR_TYPE=${TPU_ACCELERATOR_TYPE:-<unset>} -> @ACC@ (recipe value)"
    export TPU_ACCELERATOR_TYPE=@ACC@
  else
    echo "[Q38AccelPin] role=@ROLE@ TPU_ACCELERATOR_TYPE=@ACC@ unchanged"
  fi
  # q38 ACCEL PIN end
|||, '@ROLE@', role), '@ACC@', accelerator);
local q38AccelPinWrap(role, s) =
  if !q38AccelPin then s
  else
    assert std.substr(s, 0, 7) == 'set -x\n' : 'ACCEL PIN: the server script no longer starts with "set -x"';
    'set -x\n' + q38AccelPinBlock(role) + std.substr(s, 7, std.length(s) - 7);
// WEIGHTS_GCSFUSE_DRAFT_REWARM=true (needs WEIGHTS_GCSFUSE=true; prefill leg only): on a PP
// prefill the MTP drafter loads on the last stage after stage 0 has evicted the weight files from
// the page cache, so it reads cold from FUSE (76 min, against 3.9 min from a PVC). This block waits
// for that eviction, re-warms the shards that hold mtp.* tensors first and then the rest, stops
// when every PP rank and the drafter have loaded or the engine is ready, then evicts what it warmed.
local q38DraftRewarm = cdk.boolVar('WEIGHTS_GCSFUSE_DRAFT_REWARM', false);
assert !q38DraftRewarm || weightsGcsfuse : 'WEIGHTS_GCSFUSE_DRAFT_REWARM=true needs WEIGHTS_GCSFUSE=true';
local q38DraftRewarmBlock = |||
  # q38 DRAFT REWARM begin
  ( set +x
    _rw_t0=$(date +%s)
    while :; do
      if grep -a -q -E "\[tpu-model-loader\] Evicted [0-9]+ weight files" /tmp/cdk_server.log* 2>/dev/null; then break; fi
      if grep -a -q -E "Application startup complete" /tmp/cdk_server.log* 2>/dev/null; then echo "[Q38DraftRewarm] skipped: engine ready before any eviction"; exit 0; fi
      if [ $(( $(date +%s) - _rw_t0 )) -ge 7200 ]; then echo "[Q38DraftRewarm] skipped: no eviction line in 7200 s"; exit 0; fi
      sleep 1
    done
    echo "[Q38DraftRewarm] start dir=${_found_pvc_dir} ts=$(date +%s.%N)"
    python3 - "${_found_pvc_dir}" <<'Q38RW'
  import concurrent.futures as cf, glob, json, os, re, sys, threading, time
  d = sys.argv[1]; t0 = time.time(); stop = threading.Event(); why = ['']
  SEEN, LOADED, DRAFT = set(), set(), [False]
  def done():
      b = b''
      for p in sorted(glob.glob('/tmp/cdk_server.log*')):
          try:
              with open(p, 'rb') as f:
                  b += f.read()
          except OSError:
              continue
      if b'Application startup complete' in b:
          why[0] = 'engine ready'; return True
      SEEN.update(re.findall(rb'\((Worker_PP\d+) pid=', b))
      LOADED.update(re.findall(rb'\((Worker_PP\d+) pid=\d+\) INFO [^\n]*load_weights took', b))
      DRAFT[0] = DRAFT[0] or b'MTP draft step 0 runs' in b
      if SEEN and LOADED >= SEEN and DRAFT[0]:
          why[0] = 'all %d PP ranks loaded + drafter loaded' % len(SEEN); return True
      return False
  def watch():
      while not stop.is_set():
          if done():
              stop.set()
          time.sleep(1)
  try:
      wm = json.load(open(os.path.join(d, 'model.safetensors.index.json')))['weight_map']
  except Exception as e:
      print('[Q38DraftRewarm] skipped: no readable weight index (%s)' % e, flush=True)
      sys.exit(0)
  first = sorted({v for k, v in wm.items() if k.startswith('mtp.')})
  rest = sorted(set(wm.values()) - set(first))
  files = [os.path.join(d, f) for f in first + rest]
  red = [0]; lk = threading.Lock(); warmed = []
  def warm(p):
      if stop.is_set():
          return
      with lk:
          warmed.append(p)
      try:
          with open(p, 'rb', buffering=0) as f:
              while not stop.is_set():
                  b = f.read(16 << 20)
                  if not b:
                      break
                  with lk:
                      red[0] += len(b)
      except Exception as e:
          print('[Q38DraftRewarm] read error %s: %s' % (os.path.basename(p), e), flush=True)
  threading.Thread(target=watch, daemon=True).start()
  with cf.ThreadPoolExecutor(16) as ex:
      list(ex.map(warm, files))
  print('[Q38DraftRewarm] warmed %.1f GiB from %d of %d files (%d mtp-bearing first) in %.1f s; loads done: %s; PP ranks loaded %d of %d seen' % (
      red[0] / 2**30, len(warmed), len(files), len(first), time.time() - t0, stop.is_set(), len(LOADED), len(SEEN)), flush=True)
  while not stop.is_set():
      if done():
          break
      time.sleep(1)
  n = 0
  for p in warmed:
      try:
          fd = os.open(p, os.O_RDONLY)
          os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
          os.close(fd)
          n += 1
      except Exception:
          pass
  print('[Q38DraftRewarm] evicted %d warmed files at %.1f s (%s)' % (n, time.time() - t0, why[0]), flush=True)
  Q38RW
  ) &
  # q38 DRAFT REWARM end
|||;
local q38DraftRewarmAnchor = 'rm -f "$SERVER_LOG" "${SERVER_LOG}.1"\n';   // after the fresh-log rm, so a log left by an earlier container of the pod is never read
local q38DraftRewarmWrap(role, s) =
  if !q38DraftRewarm || role != 'prefill' then s
  else
    local parts = std.split(s, q38DraftRewarmAnchor);
    assert std.length(parts) == 2 : 'DRAFT REWARM: the server-log rm anchor occurs %d times in the prefill server script (want 1)' % (std.length(parts) - 1);
    parts[0] + q38DraftRewarmAnchor + q38DraftRewarmBlock + parts[1];
// PREFILL_COMPILE_CACHE_FREE=true (prefill leg only): a cold compile leaves ~60 GB of cache in
// CACHE_DIR, a tmpfs under /dev/shm that counts against the 900Gi pod limit, and it is still there
// ~25 s later when the 530 GB host KV tier registers. On gsc the prefill was OOM-killed at that
// registration. This block empties CACHE_DIR once every PP rank has logged its last warmup ('MTP
// prefill warmup at P=', or 'init engine (profile' as a fallback); nothing reads the cache after
// compile. It unsets CDK_COMPILE_CACHE_GCS_OBJ before the upload script, so that script does
// nothing and no partial archive is published. Only server logs newer than the arm marker count,
// so a log left by an earlier container of the pod never fires it. Script only: serverEnv,
// serveArgs and the compile-cache key are unchanged.
local q38CompileCacheFree = cdk.boolVar('PREFILL_COMPILE_CACHE_FREE', false);
local q38CompileCacheFreeBlock = |||
  # q38 PREFILL_COMPILE_CACHE_FREE: empty CACHE_DIR (tmpfs) once all @PP@ PP ranks finished warmup, before the host tier registers.
  unset CDK_COMPILE_CACHE_GCS_OBJ
  touch /tmp/q38ccf.armed
  _q38ccf_parent="${BASHPID:-}"
  (
    { set +x; } 2>/dev/null
    declare -A _q38ccf_seen=()
    _q38ccf_why=""
    while [ -z "${_q38ccf_why}" ]; do
      if [ -n "${_q38ccf_parent}" ] && ! kill -0 "${_q38ccf_parent}" 2>/dev/null; then exit 0; fi
      sleep 1
      _q38ccf_logs=""
      for _f in /tmp/cdk_server.log.1 /tmp/cdk_server.log; do
        if [ -f "${_f}" ] && [ "${_f}" -nt /tmp/q38ccf.armed ]; then _q38ccf_logs="${_q38ccf_logs} ${_f}"; fi
      done
      [ -n "${_q38ccf_logs}" ] || continue
      for _r in $(grep -a -h 'MTP prefill warmup at P=' ${_q38ccf_logs} 2>/dev/null | grep -o -E 'Worker_PP[0-9]+' | sort -u); do
        _q38ccf_seen[${_r}]=1
      done
      if [ "${#_q38ccf_seen[@]}" -ge @PP@ ]; then
        _q38ccf_why="all @PP@ PP ranks logged their last warmup"
      elif grep -a -q 'init engine (profile' ${_q38ccf_logs} 2>/dev/null; then
        _q38ccf_why="init engine done (${#_q38ccf_seen[@]} of @PP@ PP warmup lines seen)"
      fi
    done
    _q38ccf_kb0=$(du -sk "${CACHE_DIR}" 2>/dev/null | awk '{print $1}')
    find "${CACHE_DIR}" -mindepth 1 -maxdepth 1 ! -path "${TPU_LOG_DIR}" -exec rm -rf {} + 2>/dev/null
    _q38ccf_kb1=$(du -sk "${CACHE_DIR}" 2>/dev/null | awk '{print $1}')
    echo "Q38_CC_FREE $(date -u +%Y-%m-%dT%H:%M:%SZ) ${_q38ccf_why}: freed $(( (${_q38ccf_kb0:-0} - ${_q38ccf_kb1:-0}) / 1024 )) MiB of ${CACHE_DIR} ($(( ${_q38ccf_kb1:-0} / 1024 )) MiB left)"
  ) &
  echo "Q38_CC_FREE armed: ${CACHE_DIR} is emptied once @PP@ PP ranks finish warmup; compile-cache upload skipped"
|||;
local q38CompileCacheFreeWrap(leg, s) =
  if !q38CompileCacheFree || leg.role != 'prefill' then s
  else
    local anchor = std.rstripChars(agentx.compileCacheUploadScript('http://127.0.0.1:%d/health' % leg.port), '\n');
    local parts = std.split(s, anchor);
    assert std.length(parts) == 2 : 'PREFILL_COMPILE_CACHE_FREE: the compile-cache upload script occurs %d times in the prefill server script (want 1)' % (std.length(parts) - 1);
    parts[0] + agentx.fill(q38CompileCacheFreeBlock, { PP: ppPrefill }) + anchor + parts[1];

// --- Profiling ----------------------------------------------------------------
// HILLCLIMB_CAPTURE: see the header.
local hillclimbCapture = cdk.boolVar('HILLCLIMB_CAPTURE', false);
local enableXprof = hillclimbCapture || cdk.boolVar('ENABLE_XPROF', false);
local enablePerfetto = cdk.boolVar('ENABLE_PERFETTO', !q38StdPd);  // Q38_STD
local profileDurationSeconds = cdk.numVar('PROFILE_DURATION_SECONDS', 10);
local profileRanks = cdk.var('PROFILE_RANKS', if hillclimbCapture then '0,2,3,4,6' else std.join(',', [std.toString(i) for i in std.range(0, chipsPerHost - 1)]));

// --- Benchmark client & replay --------------------------------------------------
local fastMode = cdk.boolVar('FAST', false) || cdk.boolVar('FAST_MODE', false);
// DURATION, or BENCH_DURATION_S (qwen3.5-397b-pd-agentx's name): a custom replay length in seconds;
// under 900 the replay adds --unsafe-override. FAST=true BENCH_DURATION_S=180 for quick checks.
local durationVar = if cdk.rawVar('BENCH_DURATION_S', '') != '' then 'BENCH_DURATION_S' else 'DURATION';
local customDuration = cdk.rawVar(durationVar, '') != '';
local duration =
  if customDuration then cdk.numVar(durationVar)
  else if fastMode then 1200
  else 3600;
// Startup on both legs (weight load, DP8 compile) can pass an hour cold.
local healthTimeoutSeconds = cdk.numVar('HEALTH_TIMEOUT_S', 7200);
local benchName = cdk.var('BENCH_NAME', 'qwen3.8-flash-agentx-disagg-%dp%dd%s' % [
  prefillReplicas, decodeReplicas, if useLlmd then '-llmd-' + eppProfile else '',
]);
// The legs pair at startup, so a restart has to recreate the whole gang, and every restart
// re-runs the cold start. 0 by default: this path has no green run yet, and a real failure
// should stop with its logs rather than burn another start. job_manager still retries node
// preemptions on its own.
local maxRestarts = cdk.numVar('MAX_RESTARTS', 0);

local proxyPort = 10000;
// Model hidden size, for the hierarchical all-reduce threshold.
local hiddenSize = 2560;

// --- The two legs, as data ------------------------------------------------------
// Everything that differs between prefill and decode. Every <NAME> knob here also reads
// <ROLE>_<NAME> first (PREFILL_MAX_NUM_SEQS, DECODE_GPU_MEMORY_UTILIZATION, ...).
local leg(role, shape, port, kvRole, raidenPortBase, maxNumSeqs, maxNumBatchedTokens, replicas) = {
  role: role,
  replicas: replicas,
  tp: shape.tp,
  dp: shape.dp,
  pp: shape.pp,
  pcp: shape.pcp,
  // A pipeline stage's experts stay whole (Qwen3.5's PP prefill runs EP off); TP, DP and PCP
  // engines spread them (PCP over the stage's ranks).
  // TP1 pipeline stages without PCP hold all of their layers' experts; their DP replicas (a
  // PP4 x DP2 decode) run as independent engines, which needs EP off (no cross-DP collectives).
  expertParallel: shape.tp * shape.dp * shape.pcp > 1 && !(shape.pp > 1 && shape.tp == 1 && shape.pcp == 1),
  additionalConfig: additionalConfig(role, shape),
  port: port,
  kvRole: kvRole,
  raidenPortBase: raidenPortBase,
  // Per DP engine: eight of them share each leg's requests.
  maxNumSeqs: legNumVar(role, 'MAX_NUM_SEQS', maxNumSeqs),
  // The model caps a step at 8192 tokens.
  maxNumBatchedTokens:
    local t = legNumVar(role, 'MAX_NUM_BATCHED_TOKENS', maxNumBatchedTokens);
    if t < blockSize || t > 16384 then error '%s MAX_NUM_BATCHED_TOKENS must be in [%d, 16384] for qwen4_exp (above 8192 needs a tree that lifts the qwen4_exp S1 step check), got %d' % [role, blockSize, t]
    else t,
  gpuMemoryUtilization: legVar(role, 'GPU_MEMORY_UTILIZATION', '0.92'),
  // <ROLE>_ENABLE_PREFIX_CACHING / ENABLE_PREFIX_CACHING (see the header).
  prefixCaching:
    local v = legVar(role, 'ENABLE_PREFIX_CACHING', if q38Std && stagedDecode then 'true' else 'false');  // Q38_STD
    if !std.member(['true', 'false'], v) then error '%s ENABLE_PREFIX_CACHING must be true or false, got "%s"' % [role, v]
    else v == 'true',
  // 0 is "no cap": the pool is sized from free HBM. Emitted as 0 rather than left unset because
  // the runner's static sizing path reads an unset variable as a 48 GiB cap.
  // A staged decode (TP>1 behind pipeline stages) keeps unpaired main KV, so its static pool for
  // max-num-seqs full-context requests outgrows HBM (77.7 GB + reserve vs 69.3 GB free at TP8,
  // j-e692942c-0a86-477e-aec2); cap it at 48 GiB, which also leaves room for the staging carrier.
  maxPoolBytes: legVar(role, 'QWEN4_EXP_MAX_POOL_BYTES',  // Q38_STD pools
    if role == 'decode' && stagedDecode then (if q38Std && shape.tp == 8 then std.toString(q38StdDecodePoolBlocks * 524288) else '51539607552')
    else if role == 'prefill' && q38Std && stagedDecode then q38StdPrefillPoolBytes
    else '0'),
  // Pipeline stages before the last never see the sampled tokens async scheduling substitutes
  // (platforms/pp_validation.py), so a pipeline leg runs without it.
  asyncScheduling:
    local v = legVar(role, 'ASYNC_SCHEDULING', if shape.pp > 1 then 'false' else 'true') != 'false';
    if v && shape.pp > 1 then error '%s: pipeline stages need ASYNC_SCHEDULING=false' % role else v,
  ppLayerPartition: legVar(role, 'VLLM_PP_LAYER_PARTITION', ''),
  compileSizes: legVar(role, 'COMPILE_SIZES', ''),
  tokenBucketExtra: legVar(role, 'TPU_TOKEN_BUCKET_EXTRA', ''),
  vllmTpuMegakernel: legVar(role, 'VLLM_TPU_MEGAKERNEL', ''),
  extraVllmArgs: legVar(role, 'EXTRA_VLLM_ARGS', ''),
  // Q38_STD: PREFILL_HOST_TIER_BYTES / HOST_TIER_BYTES, the prefill's host KV tier (cpu_bytes_to_use per engine); '' or 0
  // is off; a PREFILL_EXTRA_VLLM_ARGS carrying its own --kv-transfer-config keeps it untouched.
  hostTierBytes:
    local v = if role == 'prefill' then legVar(role, 'HOST_TIER_BYTES', if q38Std && stagedDecode then q38StdHostTierBytes else '') else '';
    if v == '0' then '' else v,
  // <ROLE>_KV_CACHE_MEMORY_BYTES / KV_CACHE_MEMORY_BYTES: --kv-cache-memory-bytes, which skips the
  // memory-profiling run (a dummy forward at max-num-batched-tokens plus its torch.compile). Under
  // P/D both legs size a static unified pool and num_gpu_blocks_override replaces the profiled
  // block count, so the profile sizes nothing; pass the budget a profiled start logged ("KV budget
  // pin ... using N") to keep even the pre-override numbers. Needs vllm-torchtpu with "qwen4_exp:
  // kv_cache_memory_bytes skips profiling for a static pool".
  kvCacheMemoryBytes: legVar(role, 'KV_CACHE_MEMORY_BYTES', ''),
  libtpuExtraArgs: legVar(role, 'LIBTPU_EXTRA_ARGS', std.join(' ', [
    '--xla_tpu_dvfs_p_state=7',
    '--xla_tpu_use_enhanced_launch_barrier=true',
    '--xla_enable_async_all_gather=true',
    '--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true',
    '--xla_tpu_enable_sparse_core_collective_offload_all_gather=false',
  ])),
  // EXTRA_SERVER_ENV=NAME=VALUE[,NAME=VALUE...] for both legs, then <ROLE>_EXTRA_SERVER_ENV.
  extraServerEnv:
    local parse(s) = [
      std.splitLimit(kv, '=', 1)
      for kv in std.filter(function(x) x != '', std.split(s, ','))
    ];
    local pairs = parse(cdk.var('EXTRA_SERVER_ENV', '')) + parse(cdk.var('%s_EXTRA_SERVER_ENV' % std.asciiUpper(role), ''));
    assert std.length([p for p in pairs if std.length(p) != 2 || p[0] == '']) == 0
           : 'EXTRA_SERVER_ENV / %s_EXTRA_SERVER_ENV entries must look like NAME=VALUE' % std.asciiUpper(role);
    { [p[0]]: p[1] for p in pairs },
};

// Prefill: 8192-token chunks, the model's ceiling and the single-host default.
local prefill = leg('prefill', prefillShape, 8000, 'kv_producer', 27000, maxNumSeqs=8, maxNumBatchedTokens=8192, replicas=prefillReplicas);
// Decode: no prompt is prefilled here, so the step budget only has to hold the running set.
// At DP8, 8 seqs per engine, as prefill: the profile run sizes the unified pool for max_num_seqs
// full 262144-token requests, and at 16 that is 62.76 GB + an 8 GiB reserve against 62.05 GB of
// free HBM per core (j-1ed43c05-22ab-4e28-9d02; prefill's 8 sized 31.38 GB and went on). Raise it
// only with a shorter MAX_MODEL_LEN. At TP8 one engine spreads the pool over 8 cores; 16 is the
// single-host recipe's c8 value.
local decode = leg('decode', decodeShape, 7200, 'kv_consumer', 28000, maxNumSeqs=if decodeShape.dp == 1 then 16 else 8, maxNumBatchedTokens=2048, replicas=decodeReplicas);

// ---------------------------------------------------------------------------
// The servers
// ---------------------------------------------------------------------------

local q38HostTierOn(leg) =
  leg.hostTierBytes != '' && std.strReplace(leg.extraVllmArgs, '--kv-transfer-config', '') == leg.extraVllmArgs;  // contains-test via strReplace: std.findSubstr here cost ~12 s per render (cdk's limit is 30 s)
local kvTransferConfig(leg) =
  local pd = {
    kv_connector: 'Qwen4ExpRaidenConnector',
    kv_connector_module_path: 'vllm_torchtpu.models.qwen4_exp.experimental.pd_connector',
    kv_role: leg.kvRole,
    kv_port: 14579,
  };
  if !q38HostTierOn(leg) then std.manifestJsonMinified(pd)
  else std.manifestJsonMinified({
    kv_connector: 'TPUMultiConnector',
    kv_connector_module_path: 'vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector',
    kv_role: leg.kvRole,
    kv_port: 14579,
    kv_connector_extra_config: { connectors: [pd, {
      kv_connector: 'TPURaidenOffloadingConnector',
      kv_connector_module_path: 'vllm_torchtpu.offload.raiden_connector',
      kv_role: 'kv_both',
      kv_connector_extra_config: { cpu_bytes_to_use: std.parseJson(leg.hostTierBytes) },
    }] },
  });

local serveArgs(leg) = [
  '"${MODEL_DIR}"',
  '--served-model-name="$MODEL_NAME"',
  '--tensor-parallel-size=%d' % leg.tp,
  '--data-parallel-size=%d' % leg.dp,
  '--data-parallel-size-local=%d' % leg.dp,
  '--max-model-len=%d' % maxModelLen,
  '--quantization=fp8',
  '--max-num-batched-tokens=%d' % leg.maxNumBatchedTokens,
  '--max-num-seqs=%d' % leg.maxNumSeqs,
  '--host 0.0.0.0',
  '--port %d' % leg.port,
  if leg.asyncScheduling then '--async-scheduling' else '--no-async-scheduling',
  '--prefill-schedule-interval=%d' % cdk.numVar('PREFILL_SCHEDULE_INTERVAL', 1),
  if leg.prefixCaching then '--enable-prefix-caching' else '--no-enable-prefix-caching',
] + (if leg.role == 'decode' && decodeSpeculativeConfig != '' then ["--speculative-config '%s'" % decodeSpeculativeConfig] else [])
+ (if leg.role == 'prefill' && prefillMtpDraftKv then ["--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":1}'"] else []) + [
  '--gpu-memory-utilization=%s' % leg.gpuMemoryUtilization,
] + (if leg.kvCacheMemoryBytes != '' then ['--kv-cache-memory-bytes=%s' % leg.kvCacheMemoryBytes] else []) + [
  '--kv-cache-dtype=fp8',
  '--language-model-only',
  '--attention-backend CUSTOM',
  '--block-size %d' % blockSize,
  "--limit-mm-per-prompt '{\"image\":0,\"video\":0}'",
  "--default-chat-template-kwargs '{\"enable_thinking\":%s}'" % (if q38ServeThinking then 'true' else 'false'),
  '--tool-call-parser=qwen3_coder',
  '--reasoning-parser=qwen3',
  '--mamba-cache-mode align',
  '--trust-remote-code',
  '--enable-prompt-tokens-details',
  "--additional-config '%s'" % leg.additionalConfig,
  '--renderer-num-workers %d' % cdk.numVar('RENDERER_NUM_WORKERS', 4),
  "--kv-transfer-config '%s'" % kvTransferConfig(leg),
]
+ (if leg.pp > 1 then ['--pipeline-parallel-size=%d' % leg.pp] else [])
+ (if leg.pcp > 1 then [
     '--prefill-context-parallel-size=%d' % leg.pcp,
     // vLLM's PCP validation with the HND layout; qwen4_exp's main-KV split uses the same unit.
     '--cp-kv-cache-interleave-size=128',
   ] else [])
// A caching decode keeps a GDN checkpoint every alignment unit: its prefix hits must land on its
// main-KV table entry (handoffAlignTokens), and the default retention (0) keeps only the replay
// boundary, aligned to the finer state page, which drops the loaded state at the aligned handoff.
+ (if leg.role == 'decode' && leg.prefixCaching && handoffAlignTokens > 0
   then ['--prefix-cache-retention-interval=%d' % handoffAlignTokens] else [])
+ (if leg.expertParallel then ['--enable-expert-parallel'] else [])
+ agentx.compilationConfigArg(devSingleBucket, leg.compileSizes, leg.maxNumBatchedTokens)
+ (if enableXprof then agentx.profilerArgs('/dev/shm/xprof') else [])
+ (if leg.extraVllmArgs != '' then [leg.extraVllmArgs] else []);

// LIBTPU_INIT_ARGS as infx-qwen38-flash-agentx builds it with the fused EP kernel on (its async
// row gather turns on the async all-gather offload), then the leg's extra args; later flags win.
local libtpuInitArgs(leg) = std.join(' ', [
  '--xla_tpu_use_minor_sharding_for_major_trivial_input=true',
  '--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false',
  '--xla_tpu_ars_combiner_threshold_in_bytes=0',
  '--xla_tpu_enable_async_collective_merger=false',
  '--xla_enable_async_all_gather=true',
  '--xla_tpu_enable_sparse_core_collective_offload_all_gather=true',
  '--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=262144',
] + (if leg.libtpuExtraArgs != '' then [leg.libtpuExtraArgs] else []));

local serverEnv(leg) =
  { MODEL_NAME: modelName }
  + agentx.megascaleOff
  + cdk.jobSetNameEnv
  // TPU_PARALLEL_PRECOMPILE only by default (PARALLEL_PRECOMPILE=rotate): each rank compiles every
  // range, starting on a different one; peer replay and biggest-first stay off (glm52-fp8-pd-agentx
  // found peer replay refusing buckets on a P/D leg). PARALLEL_PRECOMPILE=peer (or
  // <ROLE>_PARALLEL_PRECOMPILE) adds TPU_PRECOMPILE_PEER_REPLAY + TPU_PRECOMPILE_BIGGEST_FIRST, as
  // infx-qwen38-flash-agentx runs: one rank of the host compiles each range and the others replay
  // its artifact, so the compile costs about the slowest range rather than the sum.
  // Not on a pipeline leg (refused below); on the TP8/EP8 decode it took engine init from 1283 s
  // to 877 s cold (j-5174a44f-7c39-4438-be6c vs j-285dc389-adb2-4f97-8c86).
  + (
    local pp = parallelPrecompileMode(leg.role);
    if pp == 'claims' then agentx.parallelPrecompileEnv(true, fullSuite=true, forceOverride=true, allowPeerReplay=true)
    else if pp == 'peer' && leg.pp > 1 then error '%s PARALLEL_PRECOMPILE=peer on a pipeline leg (PP%d): each stage compiles its own graph, so a rank waits for owners in other stages that never save it (j-5174a44f-7c39-4438-be6c hung); use DECODE_PARALLEL_PRECOMPILE=peer' % [leg.role, leg.pp]
    else if pp == 'peer' then agentx.parallelPrecompileEnv(true, fullSuite=true, forceOverride=true, allowPeerReplay=true)
    else if pp == 'rotate' then agentx.parallelPrecompileEnv(true, fullSuite=false, forceOverride=fastStartup, allowPeerReplay=false)
    else error '%s PARALLEL_PRECOMPILE must be rotate, peer or claims, got "%s"' % [leg.role, pp]
  )
  + {
    VLLM_LOGGING_LEVEL: cdk.var('VLLM_LOGGING_LEVEL', 'INFO'),
    [if enablePerfetto then 'VLLM_TPU_STARTUP_TRACE']: '1',
    LIBTPU_INIT_ARGS: cdk.var('LIBTPU_INIT_ARGS', libtpuInitArgs(leg)),
    TPU_ACCELERATOR_TYPE: accelerator,

    // --- device / topology (8 cores on one 2x2x1 tpu7x host, DP8 as qwen3.5-397b-pd-agentx) ---
    JAX_PLATFORMS: 'tpu,cpu',
    PJRT_DEVICE: 'TPU',
    VLLM_TARGET_DEVICE: 'tpu',
    TPU_TOPOLOGY: topology,
    TPU_CHIPS_PER_HOST_BOUNDS: '2,2,1',
    TPU_HOST_BOUNDS: '1,1,1',
    TPU_PROCESS_ADDRESSES: '',
    TPU_WORKER_HOSTNAMES: '',
    TPU_PROCESS_PORT: '',
    VLLM_DP_MASTER_IP: '127.0.0.1',
    DP_SCHED_ENABLED: cdk.var('DP_SCHED_ENABLED', '0'),
    DP_SCHED_BATCH_PREFILL: cdk.var('DP_SCHED_BATCH_PREFILL', '1'),
    TPU_TOKEN_BUCKET_LINEAR_UNTIL: cdk.numVar('TPU_TOKEN_BUCKET_LINEAR_UNTIL', 64),
    TPU_TOKEN_BUCKET_LINEAR_INTERVAL: cdk.numVar('TPU_TOKEN_BUCKET_LINEAR_INTERVAL', 16),
    [if leg.tokenBucketExtra != '' then 'TPU_TOKEN_BUCKET_EXTRA']: leg.tokenBucketExtra,
    [if leg.vllmTpuMegakernel != '' then 'VLLM_TPU_MEGAKERNEL']: leg.vllmTpuMegakernel,

    // --- qwen4_exp pool layout and sizing ---
    // The P/D path needs the unified pool, which infx-qwen38-flash-agentx turns on through
    // prefix caching; here it is on with prefix caching off.
    TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL: '1',
    QWEN4_EXP_PACK_COMPRESSED_K: if leg.role == 'decode' then decodePackCompressedK else qwen4ExpPackCompressedK,
    QWEN4_EXP_PACK_MAIN_KV: qwen4ExpPackMainKv,
    [if leg.maxPoolBytes != 'unset' then 'QWEN4_EXP_MAX_POOL_BYTES']: leg.maxPoolBytes,
    [if leg.prefixCaching then 'VLLM_TPU_MAMBA_CHECKPOINT_RETENTION']: legVar(leg.role, 'VLLM_TPU_MAMBA_CHECKPOINT_RETENTION', '1'),
    [if leg.prefixCaching then 'VLLM_TPU_MAMBA_DECODE_CHECKPOINT']: legVar(leg.role, 'VLLM_TPU_MAMBA_DECODE_CHECKPOINT', '1'),
    VLLM_TPU_QSA_DECODE_QUERY_BLOCK: cdk.var('VLLM_TPU_QSA_DECODE_QUERY_BLOCK', '4'),
    [if leg.role == 'decode' && dcpDecode > 1 then 'VLLM_TPU_QSA_MAIN_KV_DCP']: std.toString(dcpDecode),
    [if prefillMtpDraftKv then 'QWEN4_EXP_PD_DRAFT_KV']: '1',
    [if leg.role == 'decode' && stagedDecode && pcpPrefill > 1 then 'QWEN4_EXP_PD_PRODUCER_PCP']:
      std.toString(pcpPrefill),
    [if leg.role == 'decode' && stagedDecode && legVar(leg.role, 'QWEN4_EXP_PD_STAGING_BYTES', if q38Std then q38StdDecodeStagingBytes else '') != '' then 'QWEN4_EXP_PD_STAGING_BYTES']:
      legVar(leg.role, 'QWEN4_EXP_PD_STAGING_BYTES', if q38Std then q38StdDecodeStagingBytes else ''),
    // Q38_STD members: prefill static pool fill, host tier policy when the recipe owns the tier, and no JAX compilation cache.
    [if leg.role == 'prefill' && q38Std && stagedDecode then 'QWEN4_EXP_STATIC_POOL_FILL']: legVar(leg.role, 'QWEN4_EXP_STATIC_POOL_FILL', '1'),
    [if q38HostTierOn(leg) then 'VLLM_TPU_OFFLOAD_TIER_POLICY']: legVar(leg.role, 'VLLM_TPU_OFFLOAD_TIER_POLICY', 'victim'),
    // Q38_STD: bounded host staging (6 leases, as B1 at 500e9 and B3 at 530e9); 0, the code default, keeps a full host
    // mirror of every pool (about 8 x 60 GiB), which with a 500e9 tier would overrun the ~900 GiB prefill host.
    [if leg.role == 'prefill' && q38Std && stagedDecode then 'QWEN4_EXP_PD_STAGING_LEASES']: legVar(leg.role, 'QWEN4_EXP_PD_STAGING_LEASES', '6'),
    [if q38Std && stagedDecode then 'JAX_ENABLE_COMPILATION_CACHE']: legVar(leg.role, 'JAX_ENABLE_COMPILATION_CACHE', 'false'),
    VLLM_TPU_QSA_DECODE_KV_BLOCK: cdk.var('VLLM_TPU_QSA_DECODE_KV_BLOCK', '3328'),
    // QSA sparse prefill kernel switches (vllm-torchtpu envs.py), off unless asked for:
    // PREFILL_LEAN skips the FP8 key guard the score mask already covers (bit-identical);
    // PREFILL_BF16_MXU feeds the MXU BF16 operands (exact QK, probabilities as two BF16 terms).
    [if cdk.boolVar('PREFILL_LEAN', false) then 'VLLM_TPU_QSA_PREFILL_LEAN']: '1',
    [if cdk.boolVar('PREFILL_BF16_MXU', false) then 'VLLM_TPU_QSA_PREFILL_BF16_MXU']: '1',
    VLLM_KV_CACHE_LAYOUT: cdk.var('VLLM_KV_CACHE_LAYOUT', 'NHD'),
    // config.py rejects block-major KV for qwen4_exp.
    VLLM_TPU_BLOCK_MAJOR_KV: '0',

    // --- model / kernel config: infx-qwen38-flash-agentx's base server env ---
    MODEL_IMPL_TYPE: 'vllm',
    HF_HUB_OFFLINE: '1',
    HF_HOME: if mountPvc then '/vllm-cache' else '/root/.cache/huggingface',
    TF_CPP_MIN_LOG_LEVEL: cdk.var('TF_CPP_MIN_LOG_LEVEL', '3'),
    VLLM_XLA_CHECK_RECOMPILATION: '0',
    VLLM_ENGINE_READY_TIMEOUT_S: cdk.numVar('VLLM_ENGINE_READY_TIMEOUT_S', 7200),
    // uvicorn closes an idle keep-alive connection after this many seconds (vLLM's default is 5);
    // the proxy's backend pool expires its own connections well inside it.
    VLLM_HTTP_TIMEOUT_KEEP_ALIVE: cdk.numVar('VLLM_HTTP_TIMEOUT_KEEP_ALIVE', 600),
    FUSED_MOE_DECODE_KERNEL: cdk.var('FUSED_MOE_DECODE_KERNEL', '1'),
    FUSED_MOE_DECODE_KERNEL_MAX_TOKENS: cdk.var('FUSED_MOE_DECODE_KERNEL_MAX_TOKENS', '256'),
    [if cdk.var('FUSED_MOE_DECODE_KERNEL_FOLD', 'xla') != 'off' then 'FUSED_MOE_DECODE_KERNEL_FOLD']: cdk.var('FUSED_MOE_DECODE_KERNEL_FOLD', 'xla'),
    // MOE_FUSED_EP_KERNEL_IMPL=none (or PREFILL_/DECODE_MOE_FUSED_EP_KERNEL_IMPL for one leg): an EP leg on the grouped-matmul MoE (vLLM's explicit
    // all-gather / reduce-scatter) instead of a fused EP kernel.
    local fusedImpl = legVar(leg.role, 'MOE_FUSED_EP_KERNEL_IMPL', 'adaptive'),
    local fusedEp = leg.expertParallel && fusedImpl != 'none',
    USE_MOE_FUSED_EP_KERNEL: if fusedEp then '1' else '0',
    // Selecting an implementation turns the fused EP kernel on, so an EP-less leg leaves it unset.
    [if leg.expertParallel && legVar(leg.role, 'MOE_FUSED_EP_KERNEL_IMPL', 'adaptive') != 'none' then 'MOE_FUSED_EP_KERNEL_IMPL']: fusedImpl,
    MOE_FUSED_EP_KERNEL_MIN_TOKENS: cdk.var('MOE_FUSED_EP_KERNEL_MIN_TOKENS', '1024'),
    // Off with the fused EP kernel, as in infx-qwen38-flash-agentx.
    TPU_ATTN_MOE_OVERLAP: '0',
    TPU_MOE_SEQUENCE_PARALLEL: '0',
    TPU_TP_HIERARCHICAL_ALL_REDUCE_MIN_TOKENS: '0',
    TPU_MOE_ROUTER_TOPK: cdk.var('TPU_MOE_ROUTER_TOPK', 'rowmax'),
    TPU_MOE_SKIP_PADDED_TOKENS: cdk.var('TPU_MOE_SKIP_PADDED_TOKENS', '1'),
    TPU_MOE_SINGLE_SORT: cdk.var('TPU_MOE_SINGLE_SORT', '1'),
    TPU_MOE_DENSE_EXPERT_THRESHOLD: cdk.var('TPU_MOE_DENSE_EXPERT_THRESHOLD', '0'),
    USE_MOE_SPARSE_CORE: cdk.var('USE_MOE_SPARSE_CORE', '1'),
    ONEHOT_MOE_PERMUTE_THRESHOLD: cdk.var('ONEHOT_MOE_PERMUTE_THRESHOLD', '2048'),
    RAGGED_GATHER_REDUCE_VERSION: cdk.var('RAGGED_GATHER_REDUCE_VERSION', 'v3'),
    USE_BATCHED_RPA_LONGCTX: cdk.var('USE_BATCHED_RPA_LONGCTX', '1'),
    TPU_RPA_DECODE_BATCHED: cdk.var('TPU_RPA_DECODE_BATCHED', '1'),
    TPU_ROPE_CACHE_TRUNCATE: cdk.var('TPU_ROPE_CACHE_TRUNCATE', '1'),
    TPU_ROPE_CACHE_ROW_MAJOR: cdk.var('TPU_ROPE_CACHE_ROW_MAJOR', '1'),
    TPU_ENABLE_GDN_DYNAMIC_TILING: cdk.var('TPU_ENABLE_GDN_DYNAMIC_TILING', '1'),
    TPU_SAMPLER_TOPK_CANDIDATES: cdk.var('TPU_SAMPLER_TOPK_CANDIDATES', '64'),
    VLLM_TPU_FAST_TOKEN_SUBSTITUTION: cdk.var('VLLM_TPU_FAST_TOKEN_SUBSTITUTION', '1'),
    VLLM_TPU_REASONING_COUNT_SKIP_TOOLS: cdk.var('VLLM_TPU_REASONING_COUNT_SKIP_TOOLS', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_ADMIT_OFF']: cdk.var('VLLM_TPU_ADMIT_OFF', '4'),
    [if leg.role == 'decode' then 'VLLM_TPU_DEFER_FIN']: cdk.var('VLLM_TPU_DEFER_FIN', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_FANIN_LATE']: cdk.var('VLLM_TPU_FANIN_LATE', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_PREPROC_IN_WAIT']: cdk.var('VLLM_TPU_PREPROC_IN_WAIT', '2'),
    [if leg.role == 'decode' then 'VLLM_TPU_NEWREQ_BLKARR']: cdk.var('VLLM_TPU_NEWREQ_BLKARR', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_PAM_INCR']: cdk.var('VLLM_TPU_PAM_INCR', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_GC_WORKER']: cdk.var('VLLM_TPU_GC_WORKER', '100'),
    [if leg.role == 'decode' then 'VLLM_TPU_HD_REQVEC']: cdk.var('VLLM_TPU_HD_REQVEC', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_HD_STAGE_CPU']: cdk.var('VLLM_TPU_HD_STAGE_CPU', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_L6_SEED_SPEC']: cdk.var('VLLM_TPU_L6_SEED_SPEC', '1'),
    [if leg.role == 'decode' then 'TPU_NO_CODE_FUNCTIONS_MAX_TOKENS']: cdk.var('TPU_NO_CODE_FUNCTIONS_MAX_TOKENS', '64'),
    [if leg.role == 'decode' then 'VLLM_TPU_PINNED_TOKEN_COPY']: cdk.var('VLLM_TPU_PINNED_TOKEN_COPY', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_FUSED_READ_OFFSET_UPDATE']: cdk.var('VLLM_TPU_FUSED_READ_OFFSET_UPDATE', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_POSTFWD_FUSED']: cdk.var('VLLM_TPU_POSTFWD_FUSED', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_FAST_COMPILED_CALL']: cdk.var('VLLM_TPU_FAST_COMPILED_CALL', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_FAST_CALL_GUARD_MEMO']: cdk.var('VLLM_TPU_FAST_CALL_GUARD_MEMO', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_FAST_CALL_DROP_GLOBAL_STATE']: cdk.var('VLLM_TPU_FAST_CALL_DROP_GLOBAL_STATE', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_GIL_SWITCH_INTERVAL_US']: cdk.var('VLLM_TPU_GIL_SWITCH_INTERVAL_US', '200'),
    [if leg.role == 'decode' then 'VLLM_TPU_KV_DECODE_FAST_PATH']: cdk.var('VLLM_TPU_KV_DECODE_FAST_PATH', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_STEADY_DECODE_METADATA']: cdk.var('VLLM_TPU_STEADY_DECODE_METADATA', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_STEADY_METADATA_REUSE']: cdk.var('VLLM_TPU_STEADY_METADATA_REUSE', '1'),
    [if leg.role == 'decode' then 'QWEN4_EXP_PD_DEFER_LOAD_SUBMIT']: cdk.var('QWEN4_EXP_PD_DEFER_LOAD_SUBMIT', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_BLOCK_TABLE_PACK_DELTA']: cdk.var('VLLM_TPU_BLOCK_TABLE_PACK_DELTA', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_PREFLAT_FWD_ARGS']: cdk.var('VLLM_TPU_PREFLAT_FWD_ARGS', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_DIRECT_DISPATCH']: cdk.var('VLLM_TPU_DIRECT_DISPATCH', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_HOST_TOKEN_LISTS']: cdk.var('VLLM_TPU_HOST_TOKEN_LISTS', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_SAMPLING_COPIES_WHOLE']: cdk.var('VLLM_TPU_SAMPLING_COPIES_WHOLE', '1'),
    [if leg.role == 'decode' then 'QWEN4_EXP_PD_REPACK_SHAPE']: cdk.var('QWEN4_EXP_PD_REPACK_SHAPE', '8192:8192:36'),
    [if leg.role == 'decode' then 'VLLM_TPU_DRAFT_SEED_EXTRAS']: cdk.var('VLLM_TPU_DRAFT_SEED_EXTRAS', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_DRAFT_CARRY_FUSED']: cdk.var('VLLM_TPU_DRAFT_CARRY_FUSED', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_FAST_METADATA_BUILD']: cdk.var('VLLM_TPU_FAST_METADATA_BUILD', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_TOKEN_PADDING_REUSE']: cdk.var('VLLM_TPU_TOKEN_PADDING_REUSE', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_QSA_DCP_ONE_GATHER']: cdk.var('VLLM_TPU_QSA_DCP_ONE_GATHER', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_QSA_DECODE_KV_BLOCK_ONE_WINDOW']: cdk.var('VLLM_TPU_QSA_DECODE_KV_BLOCK_ONE_WINDOW', '6656'),
    [if leg.role == 'decode' then 'VLLM_TPU_SPEC_TAIL_COMPILED']: cdk.var('VLLM_TPU_SPEC_TAIL_COMPILED', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_DRAFT_ASM_FOLD']: cdk.var('VLLM_TPU_DRAFT_ASM_FOLD', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_DRAFT_ASM_ONE']: cdk.var('VLLM_TPU_DRAFT_ASM_ONE', '1'),
    [if leg.role == 'decode' then 'VLLM_TPU_DRAFT_ASM_CAP']: cdk.var('VLLM_TPU_DRAFT_ASM_CAP', '1'),
    [if leg.role == 'decode' then 'QWEN4_EXP_PD_REPACK_L2']: cdk.var('QWEN4_EXP_PD_REPACK_L2', '1'),
    [if leg.role == 'prefill' then 'QWEN4_EXP_HOST_TIER_POLICY']: cdk.var('QWEN4_EXP_HOST_TIER_POLICY', 'victim'),
    TPU_EVICT_WEIGHTS_PAGE_CACHE: cdk.var('TPU_EVICT_WEIGHTS_PAGE_CACHE', 'true'),
    RAIDEN_NUMA_POLICY: cdk.var('RAIDEN_NUMA_POLICY', 'preferred'),
    BASE_RESULT_DIR: '/root/cloud-devkit/results',

    // --- Raiden stage-3 KV transfer, store mode (as qwen3.5-397b-pd-agentx's DP8 legs) ---
    TPU_KV_RESHARD_TRANSPORT: 'raiden',
    TPU_RAIDEN_RESHARD_IMPL: 'store',
    TPU_RAIDEN_CLIENT_IMPL: 'cpp',
    // The producer's TP ranks are its transfer units, and the consumer expects the same count.
    TPU_RAIDEN_TRANSFER_PARALLELISM: std.toString(raidenTransferParallelism),
    // The decode TP; emitted only when it is not the default of 1, as qwen3.5-397b-pd-agentx does.
    [if decodeShape.tp != 1 then 'TPU_RAIDEN_DST_SHARDS']: std.toString(decodeShape.tp),
    // A pipeline producer's stages each register their own layers' pools; both peers pair them by
    // layer (qwen3.5-397b-pd-agentx's TPU_RAIDEN_POOL_TAGS_PER_LAYER=1).
    [if pipelinePrefill then 'TPU_RAIDEN_POOL_TAGS_PER_LAYER']: '1',
    [if leg.ppLayerPartition != '' then 'VLLM_PP_LAYER_PARTITION']: leg.ppLayerPartition,
    // Pinned, so the GDN conv layout is the single-host one at every TP. env_override.py would
    // pick the pair layout at a transfer degree >= 8; that layout exists for Qwen3.5's head-sharded
    // spans, and this connector moves whole pages either way.
    TPU_GDN_CONV_QK_PAIR_LAYOUT: cdk.var('TPU_GDN_CONV_QK_PAIR_LAYOUT', '0'),
    TPU_RAIDEN_ADVERTISE_HOST: { valueFrom: { fieldRef: { fieldPath: 'status.podIP' } } },
    TPU_RAIDEN_RESHARD_PORT_BASE: leg.raidenPortBase,
    TPU_RAIDEN_STORE_DISPATCH_PORT_BASE: leg.raidenPortBase + 100,
    CONTROLLER_PORT: leg.raidenPortBase,
    TPU_RAIDEN_JOB_NAME: leg.role,
    // Replica i > 0 renames itself <role>-<i>-engine in the server script.
    TPU_RAIDEN_ENGINE_ID: '%s-engine' % leg.role,
    [if leg.replicas > 1 then 'JOBSET_JOB_INDEX']: { valueFrom: { fieldRef: { fieldPath: "metadata.labels['jobset.sigs.k8s.io/job-index']" } } },
    TPU_KV_TRANSFER_NAMESPACE: leg.role,
    // A tripwire, not a knob: over it a prompt silently skips the transfer.
    TPU_RAIDEN_MAX_TRANSFER_TOKENS: maxModelLen,
    TPU_RAIDEN_ASYNC_COMPLETE: legVar(leg.role, 'TPU_RAIDEN_ASYNC_COMPLETE', '1'),
    // A caching decode must pull only the suffix of its local prefix: without suffix loads a
    // partially hit request's load fails and the decode recomputes the request.
    [if leg.role == 'decode' && leg.prefixCaching then 'TPU_RAIDEN_PREFIX_AWARE_LOAD']: '1',
    // A caching decode can only hit where it holds a GDN checkpoint, and a loaded request leaves
    // one only if the handoff ends on its block boundary: the prefill stops on a multiple of the
    // decode's prefix-hit alignment and the decode recomputes the rest (<= that many tokens).
    [if leg.role == 'prefill' && decode.prefixCaching then 'TPU_RAIDEN_HANDOFF_ALIGN_TOKENS']: std.toString(handoffAlignTokens),
    TPU_ENABLE_D2H_TRANSFER: '1',
    TPU_HMA_D2H_COPY_IMPL: 'device_put',
    TPU_HMA_MIN_DONE_RECVING_BATCH: '1',
    TPU_HMA_MAX_DONE_RECVING_BATCH: '1',
    TPU_HMA_MAX_INFLIGHT_D2H_SENDS: '1',
    TPU_HMA_MAX_INFLIGHT_PULLS: '8',
    TPU_MAX_HOST_KV_BUFFER_SIZE: '64',
    TPU_P2P_WAIT_PULL_TIMEOUT: cdk.var('TPU_P2P_WAIT_PULL_TIMEOUT', '300'),
    TPU_KV_SHM_POOL_GB: '8',
    TPU_KV_TRANSFER_PORT: '9100',
    TPU_SIDE_CHANNEL_PORT: '9600',
    // 4 GiB on both legs, as the single host (env_override.py picks 16 GiB for Raiden when unset):
    // each of a leg's 8 workers maps its own buffer in host RAM, so 12 GiB a worker less is ~96 GiB
    // a host, room for the prefill's host KV tier (TPURaidenOffloadingConnector); benliangw-test-1115
    // ran the prefill at 4 GiB. <ROLE>_ or the plain var overrides.
    TPU_PREMAPPED_BUFFER_SIZE: legVar(leg.role, 'TPU_PREMAPPED_BUFFER_SIZE', '4294967296'),
    TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES: legVar(leg.role, 'TPU_PREMAPPED_BUFFER_SIZE', '4294967296'),

    // --- startup: checkpoint and compile cache (cdk.agentx) ---
    MODEL_SOURCE: modelSource,
    COMPILE_CACHE_GCS: compileCacheGcs,
    COMPILE_CACHE_TAG: compileCacheTag,
    COMPILE_CACHE_REFRESH: if compileCacheRefresh then 'true' else 'false',
  }
  + agentx.compileCacheEnv('/dev/shm/compile-cache/' + leg.role, compileCacheEnabled, forceOverride=fastStartup)
  // Perfetto reads the PJRT client's own log lines, which are off by default.
  + (if enablePerfetto then {
       TPU_VMODULE: cdk.var('TPU_VMODULE', 'tpu_pjrt_client=1,pjrt_stream_executor_client=1,tpu_pjrt_compiler_utils=1'),
       TPU_STDERR_LOG_LEVEL: '0',
     } else {})
  + (if enablePerfetto || enableXprof then { TPU_PJRT_EVENT_TRACE_ENABLE: '1' } else {})
  + leg.extraServerEnv;

local xprofMirror(leg) = agentx.fill(
  |||
    XPROF_OUT="/cdk-outputs/outputs/xprof"
    XPROF_JOB_OUT="/cdk-outputs/outputs/${CDK_JOB_ID}-@ROLE@"
    mkdir -p "$XPROF_OUT" "$XPROF_JOB_OUT"
    (
      while true; do
        sleep 15
        find /dev/shm/xprof -name '*.xplane.pb' -exec cp -n {} "$XPROF_OUT/" \; 2>/dev/null || true
        find /dev/shm/xprof -name '*.xplane.pb' -exec cp -n {} "$XPROF_JOB_OUT/" \; 2>/dev/null || true
      done
    ) &
  |||,
  { ROLE: leg.role }
);

// Which code is serving, published once per job from the prefill leg (both legs run one image).
local provenanceBlock = |||
  if command -v result-updater >/dev/null 2>&1; then
    PROV_SRC="/root/cloud-devkit/vllm-torchtpu"
    PROV_VLLM="$(pip show vllm 2>/dev/null | awk '/^Version:/{print $2}')"
    PROV_RAIDEN="$(pip show tpu-sync-torch 2>/dev/null | awk '/^Version:/{print $2}')"
    PROV_COMMIT="$(git -C "$PROV_SRC" rev-parse HEAD 2>/dev/null)"
    PROV_PENDING="$(git -C "$PROV_SRC" status --porcelain 2>/dev/null | wc -l)"
    PROV_JSON="$(python3 -c "import json,sys; c=sys.argv[1]; n=sys.argv[4]; print(json.dumps({'provenance':{'vllm_version':sys.argv[2] or 'unknown','raiden_version':sys.argv[3] or 'unknown','vllm_torchtpu_commit':c or 'unknown','vllm_torchtpu_dirty':(int(n)>0) if c else None}}))" "$PROV_COMMIT" "$PROV_VLLM" "$PROV_RAIDEN" "$PROV_PENDING")"
    echo "Provenance: ${PROV_JSON}"
    result-updater -a "${PROV_JSON}" || echo "WARNING: result-updater failed for provenance"
  fi
|||;

// The compile-cache key: everything that changes what the leg compiles.
local compileCacheKeySpec(leg) = std.manifestJsonMinified({
  model: modelName,
  role: leg.role,
  args: serveArgs(leg),
  env: {
    [k]: serverEnv(leg)[k]
    for k in std.objectFields(serverEnv(leg))
    if (std.isString(serverEnv(leg)[k]) || std.isNumber(serverEnv(leg)[k]))
       // Cache plumbing (refresh, bucket, tag) decides where the archive lives, not what
       // compiles; COMPILE_CACHE_REFRESH=true otherwise seeds a key normal runs never read.
       && !std.startsWith(k, 'COMPILE_CACHE_')
  },
});

// Perfetto slices for the server's startup, from vLLM's own log lines (there is no other hook into
// the engine's phases). cdk's trace generator turns `trace-start-event` / `trace-end-event` pairs
// and `trace-event: ... ts=<us> dur=<us>` lines in any archived container log into slices. Each leg
// is its own process (pid=vllm-<role>); its threads:
//   server        : vllm-<role>, the whole server script.
//   startup       : copy-ckpt, compile-cache-pull (cdk.agentx), then server-startup, from `vllm serve`
//                   to "Application startup complete".
//   phase         : server-startup split into back-to-back phases, each stamped when the watcher
//                   sees the log line that opens it, so together they cover server-startup with no
//                   gaps:
//                     py-import             `vllm serve` until the API server's first log line
//                     api-config            arg/config resolution until the EngineCore starts
//                     worker-spawn-tpu-init worker processes + TPU runtime/distributed init
//                     weight-load           "Loading model from scratch" .. "Loading weights took"
//                     profile-run           post-load fix-ups + the profiling dummy run (and its
//                                           torch.compile on a cold cache)
//                     kv-cache-sampler      KV cache sizing/allocation, KV connector, sampler graphs
//                     backbone-compile      "Compiling model backbone" .. "Compilation finished"
//                     post-compile-warmup   remaining warmup until init engine returns
//                     api-finalize          init engine returned until "Application startup complete"
//   engine        : weight-load, then engine-init-compile-cache-<hit|miss> (profile run, KV cache,
//                   warmup), back-dated from the durations vLLM logs when each phase ends.
//   compile       : compile, the compilation share of engine init, placed at its end.
//   torch-compile : torch.compile-<n>, one slice per "torch.compile took X s" (back-dated, clamped
//                   so consecutive slices never overlap).
//   handoff-pp<r> : handoff-warmup-pp<r>, each PP rank's "Pipeline hand-off warmup" (prefill only),
//                   one thread per rank because the ranks finish together and would overlap.
// Only the first engine's lines are used (and, for worker lines that gate phases, only worker rank 0):
// at DP8 every engine prints its own, and overlapping slices on one thread do not render.
local serverTraceWatcher = |||
  (
    { set +x; set +e; } 2>/dev/null
    _cc=miss; [ "${CDK_COMPILE_CACHE_HIT:-0}" = "1" ] && _cc=hit
    # A complete slice ending now, back-dated by the duration (seconds) vLLM reports.
    _tx() {
      local now_us dur_us
      now_us=$(date +%s%6N)
      dur_us=$(awk -v s="$3" 'BEGIN { printf "%d", s * 1000000 }')
      echo "trace-event: name=$1 ts=$(( now_us - dur_us )) dur=${dur_us} pid=vllm-@ROLE@ tid=$2"
    }
    # Close the open phase (if any) and open phase $1 (if non-empty), both stamped now.
    _ph() {
      local now; now=$(date +%s.%N)
      [ -n "$_ph_name" ] && echo "trace-end-event: name=${_ph_name} ts=${now} pid=vllm-@ROLE@ tid=phase"
      _ph_name="$1"
      [ -n "$_ph_name" ] && echo "trace-start-event: name=${_ph_name} ts=${now} pid=vllm-@ROLE@ tid=phase"
    }
    # Back-dated torch.compile slice; its start is clamped to the previous one's end.
    _tc_n=0; _tc_last=0
    _txc() {
      local now_us dur_us ts
      now_us=$(date +%s%6N)
      dur_us=$(awk -v s="$1" 'BEGIN { printf "%d", s * 1000000 }')
      ts=$(( now_us - dur_us ))
      if [ "$ts" -lt "$_tc_last" ]; then dur_us=$(( now_us - _tc_last )); ts=$_tc_last; fi
      _tc_last=$now_us; _tc_n=$(( _tc_n + 1 ))
      echo "trace-event: name=torch.compile-${_tc_n} ts=${ts} dur=${dur_us} pid=vllm-@ROLE@ tid=torch-compile"
    }
    _ph_name=""
    _ph py-import
    for _ in $(seq 1 120); do [ -f "$SERVER_LOG" ] && break; sleep 1; done
    _w=0; _e=0; _a=0; _s=0; _ld=0; _pr=0; _bb=0; _bf=0
    # Per-worker weight loads, one thread per worker (load-<worker>): target-weight-load from its
    # "Loading model from scratch" to its first "Expert parameters written to the device", then
    # (a leg with a draft model, @DRAFT@=1) draft-weight-load to the second. The stragglers show.
    declare -A _wn
    _draft=@DRAFT@
    # @EXOS@=1: exos_vllm's runai streamer logs no "Loading weights took", so worker rank 0's
    # expert-written lines close the weight-load phase instead.
    _exos=@EXOS@
    tail -F -n +1 "$SERVER_LOG" 2>/dev/null | while IFS= read -r line; do
      # Worker rank 0 (TP/PP/DP naming); phase gates use only its lines so rank skew cannot reorder them.
      _r0=0
      case "$line" in
        "(Worker_TP0 "*|"(Worker_TP0_"*|"(Worker_PP0 "*|"(Worker_PP0_"*|"(Worker_DP0 "*|"(Worker_DP0_TP0"*) _r0=1 ;;
      esac
      case "$line" in
        "(Worker"*"Loading model from scratch"*)
          _wk=${line%% pid=*}; _wk=${_wk#(}
          echo "trace-start-event: name=target-weight-load ts=$(date +%s.%N) pid=vllm-@ROLE@ tid=load-${_wk}" ;;
        "(Worker"*"Expert parameters written to the device"*)
          _wk=${line%% pid=*}; _wk=${_wk#(}; _n=$(( ${_wn[$_wk]:-0} + 1 )); _wn[$_wk]=$_n
          _now=$(date +%s.%N)
          if [ "$_n" = 1 ]; then
            echo "trace-end-event: name=target-weight-load ts=${_now} pid=vllm-@ROLE@ tid=load-${_wk}"
            [ "$_draft" = 1 ] && echo "trace-start-event: name=draft-weight-load ts=${_now} pid=vllm-@ROLE@ tid=load-${_wk}"
          elif [ "$_n" = 2 ] && [ "$_draft" = 1 ]; then
            echo "trace-end-event: name=draft-weight-load ts=${_now} pid=vllm-@ROLE@ tid=load-${_wk}"
          fi
          if [ "$_exos" = 1 ] && [ "$_r0" = 1 ] && [ "$_w" = 0 ]; then
            if [ "$_n" = 1 ] && [ "$_draft" = 1 ]; then _ph draft-weight-load
            elif [ "$_n" = "$(( _draft + 1 ))" ]; then _ph profile-run
            fi
          fi ;;
      esac
      case "$line" in
        "(APIServer pid="*)
          [ "$_a" = 0 ] && { _a=1; _ph api-config; } ;;
        *"Initializing a V1 LLM engine"*)
          [ "$_s" = 0 ] && { _s=1; _ph worker-spawn-tpu-init; } ;;
        *"Loading model from scratch"*)
          [ "$_ld" = 0 ] && { _ld=1; _ph weight-load; } ;;
        *"Loading weights took "*" seconds"*)
          [ "$_w" = 1 ] && continue; _w=1
          s=${line##*Loading weights took }; _tx weight-load engine "${s%% seconds*}"
          _ph profile-run ;;
        *"Initial profiling/warmup run took"*)
          [ "$_r0" = 1 ] && [ "$_pr" = 0 ] && { _pr=1; _ph kv-cache-sampler; } ;;
        *"Compiling model backbone"*)
          [ "$_r0" = 1 ] && [ "$_bb" = 0 ] && { _bb=1; _ph backbone-compile; } ;;
        *"Compilation finished in "*)
          [ "$_r0" = 1 ] && [ "$_bb" = 1 ] && [ "$_bf" = 0 ] && { _bf=1; _ph post-compile-warmup; } ;;
        *"torch.compile took "*" s in total"*)
          [ "$_r0" = 1 ] && { s=${line##*torch.compile took }; _txc "${s%% s in total*}"; } ;;
        "(Worker_PP"*"Pipeline hand-off warmup: "*" buckets in "*)
          r=${line#(Worker_PP}; r=${r%% *}; s=${line##* buckets in }
          _tx "handoff-warmup-pp${r}" "handoff-pp${r}" "${s%% s*}" ;;
        *"init engine (profile, create kv cache, warmup model) took "*)
          [ "$_e" = 1 ] && continue; _e=1
          s=${line##*warmup model) took }; c=${line##*compilation: }
          _tx "engine-init-compile-cache-${_cc}" engine "${s%% s*}"
          case "$line" in *"compilation: "*) _tx compile compile "${c%% s*}" ;; esac
          _ph api-finalize ;;
        *"Application startup complete"*)
          _ph ""
          echo "trace-end-event: name=server-startup ts=$(date +%s.%N) pid=vllm-@ROLE@ tid=startup"
          break ;;
      esac
    done
  ) &
|||;

local traceWatcherFor(leg, exos) = agentx.fill(serverTraceWatcher, {
  ROLE: leg.role,
  DRAFT: if leg.role == 'decode' && decodeSpeculativeConfig != '' then 1 else 0,
  EXOS: if exos then 1 else 0,
});

// The same watcher on an Exos leg: exos_vllm's script tees `vllm serve` into /tmp/vllm_serve.log
// and stamps its own vllm-<leg> slice just before launching it, so start the watcher there.
local exosTraceWatcher(leg) =
  '\nSERVER_LOG=/tmp/vllm_serve.log\n'
  + 'echo "trace-start-event: name=server-startup ts=$(date +%%s.%%N) pid=vllm-%s tid=startup"\n' % leg.role
  + traceWatcherFor(leg, exos=true);

local fastProvenanceAndGuardrail(leg) =
  local raw = agentx.startupNoticeScript('infx-qwen38-flash-agentx-disagg', fastStartup=fastStartup) + '\n'
              + std.strReplace(
                agentx.runtimeGuardrailScript(requireTpuSync=true, checkPaw=false),
                'server.log.fatal',
                '%s.log.fatal' % leg.role
              );
  if leg.role == 'prefill' then raw
  else std.strReplace(raw, 'command -v result-updater >/dev/null 2>&1', 'false');

// --- Raiden wheel -----------------------------------------------------------------
// RAIDEN_WHEEL=<file> downloads gs://cloud-devkit/wheels/<file> and installs it in place of the
// image's tpu-sync-torch on both server legs, so the PD producer and consumer run one build,
// before anything imports Raiden. Empty, the default, keeps the image's wheel and renders
// nothing. The filename stays out of the server env and so out of the compile-cache key: Raiden
// compiles no device program.
local raidenWheel = cdk.var('RAIDEN_WHEEL', '');
local raidenWheelScript = if raidenWheel == '' then '' else agentx.fill(
  |||
    RAIDEN_WHL="/root/wheels/@WHEEL@"
    mkdir -p /root/wheels
    python3 /tmp/cdk_gcs.py cp "gs://cloud-devkit/wheels/@WHEEL@" "$RAIDEN_WHL" \
      || { echo "RAIDEN_WHEEL: cannot download gs://cloud-devkit/wheels/@WHEEL@"; exit 1; }
    RAIDEN_OVERRIDE="/tmp/raiden_override"
    rm -rf "$RAIDEN_OVERRIDE" && mkdir -p "$RAIDEN_OVERRIDE"
    if command -v uv >/dev/null 2>&1; then
      uv pip install --target "$RAIDEN_OVERRIDE" --no-deps "$RAIDEN_WHL" || { echo "RAIDEN_WHEEL: install failed"; exit 1; }
    else
      python3 -m pip install --target "$RAIDEN_OVERRIDE" --no-deps "$RAIDEN_WHL" || { echo "RAIDEN_WHEEL: install failed"; exit 1; }
    fi
    export PYTHONPATH="${RAIDEN_OVERRIDE}${PYTHONPATH:+:$PYTHONPATH}"
    python3 -c "import tpu_sync; from tpu_sync.api.torch.kv_cache_manager import _torch_impl; _torch_impl(); print('RAIDEN_WHEEL loaded from:', tpu_sync.__file__)" \
      || { echo "RAIDEN_WHEEL: $RAIDEN_WHL does not import against the image's torch_tpu"; exit 1; }
  |||,
  { WHEEL: raidenWheel }
);

local serverScript(leg) = std.strReplace(agentx.fill(
  |||
    set -x
    if [ "${JOBSET_JOB_INDEX:-0}" != "0" ]; then
      export TPU_RAIDEN_ENGINE_ID="@ROLE@-${JOBSET_JOB_INDEX}-engine"
    fi@RAIDEN_WHEEL@
    mkdir -p /dev/shm/xprof || exit 1
    rm -f /tmp/libtpu* /dev/shm/libtpu* 2>/dev/null || true
    @XPROF_MIRROR@
    echo "trace-start-event: name=vllm-@ROLE@ ts=$(date +'%s.%N') pid=vllm-@ROLE@ tid=server"
    # Closed on every way out, the TERM the JobSet sends when the bench finishes included: an
    # open slice shows as [UNFINISHED] and hides when the server actually stopped.
    _vllm_trace_end() {
      [ -n "${_VLLM_TRACE_ENDED:-}" ] && return 0
      _VLLM_TRACE_ENDED=1
      echo "trace-end-event: name=vllm-@ROLE@ ts=$(date +'%s.%N') pid=vllm-@ROLE@ tid=server"
    }
    echo "LIBTPU_INIT_ARGS=${LIBTPU_INIT_ARGS}"
    @PROVENANCE@
    @CKPT_AND_COMPILE_CACHE@

    SERVER_LOG="/tmp/cdk_server.log"
    FATAL_LOG="${CDK_OUTPUT_DIR:-/tmp/cdk_output}/@ROLE@.log.fatal"
    rm -f "$SERVER_LOG" "${SERVER_LOG}.1"
    echo "trace-start-event: name=server-startup ts=$(date +'%s.%N') pid=vllm-@ROLE@ tid=startup"
    @TRACE_WATCHER@
    vllm serve \
      @SERVE_ARGS@ > >(python3 /tmp/cdk_gcs.py ring_tee "$SERVER_LOG") 2>&1 &
    VLLM_PID=$!
    trap 'kill -TERM "$VLLM_PID" 2>/dev/null || true; sleep 1; kill -KILL "$VLLM_PID" 2>/dev/null || true; _vllm_trace_end; exit 0' TERM INT
    @WATCHDOG@
    VLLM_EXIT_CODE=0
    wait "$VLLM_PID" || VLLM_EXIT_CODE=$?
    @FATAL_ON_EXIT@

    _vllm_trace_end
    exit ${VLLM_EXIT_CODE}
  |||,
  {
    ROLE: leg.role,
    // On the `fi` line, so a run without RAIDEN_WHEEL renders the script unchanged.
    RAIDEN_WHEEL: if raidenWheelScript == '' then '' else '\n' + std.rstripChars(raidenWheelScript, '\n'),
    XPROF_MIRROR: if enableXprof then std.rstripChars(xprofMirror(leg), '\n') else '',
    PROVENANCE:
      if fastStartup || enableRuntimeGuardrails then std.rstripChars(fastProvenanceAndGuardrail(leg), '\n')
      else if leg.role == 'prefill' then std.rstripChars(provenanceBlock, '\n') else '',
    CKPT_AND_COMPILE_CACHE: startup.ckptAndCompileCacheScript(
      serverImage,
      compileCacheKeySpec(leg),
      healthUrl='http://127.0.0.1:%d/health' % leg.port,
      role=leg.role,
      fallbackHf=true,
    ),
    SERVE_ARGS: std.join(' \\\n  ', serveArgs(leg)),
    TRACE_WATCHER: if enablePerfetto then std.rstripChars(traceWatcherFor(leg, exos=false), '\n') else '',
    WATCHDOG: std.rstripChars(cdk.serverFatalWatchdog('VLLM_PID', '$SERVER_LOG', '$FATAL_LOG'), '\n'),
    FATAL_ON_EXIT: std.rstripChars(agentx.snapshotFatalOnExit('VLLM_EXIT_CODE', '$SERVER_LOG', '$FATAL_LOG'), '\n'),
  }
// cdk.agentx's own startup markers (copy-ckpt, compile-cache-pull) say pid=vllm, which puts both
// legs on one process track; move them onto this leg's.
), 'pid=vllm tid=vllm', 'pid=vllm-%s tid=startup' % leg.role);

// vm.max_map_count and the vfio DMA entry limit, which Raiden's pinned host buffers exceed at
// their node defaults (as in qwen3.5-397b-pd-agentx).
local tpuNodeSetup = {
  initContainers: [{
    name: 'tpu-node-setup',
    image: 'busybox',
    securityContext: { privileged: true },
    command: ['/bin/sh', '-c'],
    args: [|||
      sysctl -w vm.max_map_count=8388608
      if [ -f /sys/module/vfio_iommu_type1/parameters/dma_entry_limit ]; then
        echo 2000000 > /sys/module/vfio_iommu_type1/parameters/dma_entry_limit
      fi
    |||],
  }],
};

local serverJob(leg, sidecars=[]) = cdk.job(
  name=leg.role,
  replicas=leg.replicas,
  ttlSeconds=900,
  podSpec=cdk.tpuNodeSelector(accelerator, topology)
          + tpuNodeSetup
          + { terminationGracePeriodSeconds: 180 },
  volumes=[
    agentx.hfTokenVolume(),
    agentx.memoryVolume('huggingface-storage'),
    agentx.memoryVolume('dshm'),
    agentx.memoryVolume('tmp-volume'),
    agentx.memoryVolume('cache-volume'),
    agentx.memoryVolume('triton-volume'),
    agentx.memoryVolume('var-tmp-volume'),
  ] + (if mountPvc then [weightsVolume] else []),
  containers=[
    cdk.container(
      name='vllm-tpu-' + leg.role,
      image=serverImage,
      script=agentx.dedupGcsHelper(q38DraftRewarmWrap(leg.role, q38AccelPinWrap(leg.role, q38CompileCacheFreeWrap(leg, serverScript(leg)))), viaEnv=true),
      env=serverEnv(leg) + {
        _CDK_GCS_B64: agentx.cdkGcsB64,
        [if fastStartup || enableRuntimeGuardrails then 'ENABLE_RUNTIME_GUARDRAILS']: if enableRuntimeGuardrails then 'true' else 'false',
        [if cdk.var('EXPECTED_TORCHTPU_COMMIT', '') != '' then 'EXPECTED_TORCHTPU_COMMIT']: cdk.var('EXPECTED_TORCHTPU_COMMIT', ''),
      },
      resources=cdk.tpuResources(
        chipsPerHost,
        cpu='200',
        memory='900Gi',
        ephemeralStorage=if weightsGcsfuse then null else ephemeralStorage,
        ephemeralStorageLimit=if weightsGcsfuse then null else ephemeralStorageLimit,
      ),
      volumeMounts=[
        agentx.mount('huggingface-storage', '/root/.cache/huggingface/'),
        agentx.hfTokenMount(),
        agentx.mount('tmp-volume', '/tmp'),
        agentx.mount('cache-volume', '/root/.cache'),
        agentx.mount('triton-volume', '/root/.triton'),
        agentx.mount('var-tmp-volume', '/var/tmp'),
        agentx.mount('dshm', '/dev/shm'),
      ] + (if mountPvc then [agentx.sharedCacheMount()] else []),
    ) + {
      // The TPU driver needs direct device access, and Raiden pins its premapped host
      // buffers, which needs IPC_LOCK.
      securityContext: { privileged: true, capabilities: { add: ['IPC_LOCK'] } },
      ports: [{ containerPort: leg.port }],
    },
  ] + sidecars,
);

// ---------------------------------------------------------------------------
// The proxy
// ---------------------------------------------------------------------------

// Every pod of each leg as the JobSet's headless service names them ('${JS_NAME}' expands in the
// pods' shells).
local prefillHosts = [cdk.host('prefill', replica=i) for i in std.range(0, prefillReplicas - 1)];
local decodeHosts = [cdk.host('decode', replica=i) for i in std.range(0, decodeReplicas - 1)];

local proxyJob = cdk.job(
  name='proxy',
  containers=[
    cdk.container(
      name='vllm-tpu-proxy',
      image=serverImage,
      script=agentx.fill(
        |||
          ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
          set -e
          # The image's own tree, or a --map-dir overlay of it; the SSE content type for
          # aiperf's streaming requests is already in this source.
          for PROXY_SRC in /root/cloud-devkit/vllm-torchtpu/examples/disagg/toy_proxy_server.py \
                           /root/torchtpu-vllm/examples/disagg/toy_proxy_server.py \
                           /workspace/vllm-torchtpu/examples/disagg/toy_proxy_server.py; do
            [ -f "$PROXY_SRC" ] && break
          done
          [ -f "$PROXY_SRC" ] || { echo "FATAL: toy_proxy_server.py not found in the image" >&2; exit 1; }
          echo "proxy: $PROXY_SRC"
          # uvicorn's 5 s default keep-alive closes idle client connections the replay reuses
          # after its gated waits ("Can not write request body"; see glm52-fp8-pd-agentx), so the
          # proxy runs with PROXY_CLIENT_KEEPALIVE_S instead.
          cat > /tmp/run_proxy.py <<'RUN_PROXY_EOF'
          import functools, os, runpy, sys
          import uvicorn
          uvicorn.run = functools.partial(uvicorn.run, timeout_keep_alive=int(sys.argv[1]))
          sys.argv = sys.argv[2:]
          sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
          runpy.run_path(sys.argv[0], run_name="__main__")
          RUN_PROXY_EOF
          exec python3 /tmp/run_proxy.py @KEEPALIVE_S@ "$PROXY_SRC" \
            --host 0.0.0.0 --port @PROXY_PORT@ \
            --prefiller-hosts @PREFILL@ --prefiller-ports @PREFILL_PORT@ \
            --decoder-hosts @DECODE@ --decoder-ports @DECODE_PORT@
        |||,
        {
          PROXY_PORT: proxyPort,
          PREFILL: std.join(' ', prefillHosts),
          PREFILL_PORT: std.join(' ', [std.toString(prefill.port) for _ in prefillHosts]),
          DECODE: std.join(' ', decodeHosts),
          DECODE_PORT: std.join(' ', [std.toString(decode.port) for _ in decodeHosts]),
          KEEPALIVE_S: cdk.numVar('PROXY_CLIENT_KEEPALIVE_S', 3600),
        }
      ),
      // Every PROXY_* recipe variable reaches the proxy as an env var of the same name (routing,
      // admission caps, keep-alive expiry: see toy_proxy_server.py).
      env=cdk.jobSetNameEnv + {
        [k]: cdk.var(k)
        for k in std.objectFields(cdk.vars)
        if std.startsWith(k, 'PROXY_') && k != 'PROXY_CLIENT_KEEPALIVE_S' && cdk.var(k, '') != ''
      },
      resources={ requests: { cpu: '8', memory: '16Gi' }, limits: { cpu: '16', memory: '32Gi' } },
    ) + { ports: [{ containerPort: proxyPort }] },
  ],
);

// --- llm-d Router (ROUTER=llmd), as qwen3.5-397b-pd-agentx -------------------------
// Envoy :8081 + EPP + endpoint resolver, CPU only. The resolver admits a prefill pod once its vLLM
// /health answers and a decode pod once vLLM :7200 does, registering the decode at the routing
// sidecar's :8000. TPURaidenConnector (and so Qwen4ExpRaidenConnector) answers the sidecar's nixlv2
// prefill handshake.
assert !useLlmd || (llmd.assertEngineKeepAlive(prefill.role, cdk.numVar('VLLM_HTTP_TIMEOUT_KEEP_ALIVE', 600))
                    && llmd.assertEngineKeepAlive(decode.role, cdk.numVar('VLLM_HTTP_TIMEOUT_KEEP_ALIVE', 600)));
local eppConfig = llmd.eppConfig(
  eppProfile,
  llmd.knobs({ approxMaxPrefixTokens: cdk.numVar('EPP_APPROX_MAX_PREFIX_TOKENS', maxModelLen) }, cdk=cdk),
  customJson=cdk.rawVar('EPP_CONFIG_JSON', ''),
  patchJson=cdk.rawVar('EPP_CONFIG_PATCH', ''),
);
// Q38_STD under ROUTER=llmd: the same rule as the toy proxy's (no routing keyed on a request
// header). The EPP's session-affinity-filter and agent-identity plugins read the aiperf session
// headers (llmd.sessionHeaders), so a config that names either plugin or either header is refused.
// Header-free presets: pd-soft-affinity (sessaff-soft), sticky-approx, pd-default. Q38_STD=legacy
// re-runs a historic header-keyed point.
local eppHeaderKeyed =
  local plugins = std.get(eppConfig, 'plugins', []);
  std.length([p for p in plugins if std.member(['session-affinity-filter', 'agent-identity'], std.get(p, 'type', ''))]) > 0
  || std.length([h for h in llmd.sessionHeaders if std.length(std.findSubstr(h, std.asciiLower(std.manifestJson(eppConfig)))) > 0]) > 0;
assert !useLlmd || !q38Std || !eppHeaderKeyed :
  'Q38_STD: EPP_PROFILE=%s routes by a request header (session-affinity-filter / agent-identity / x-dynamo-*-session-id); use a header-free profile (pd-soft-affinity, sticky-approx, pd-default), or Q38_STD=legacy for a historic re-run' % eppProfile;
local routerJob = llmd.routerJob(
  eppConfig=eppConfig,
  prefillHosts=llmd.jobsetHosts(prefill.role, prefill.replicas, placeholder='{JS_NAME}'),
  decodeHosts=llmd.jobsetHosts(decode.role, decode.replicas, placeholder='{JS_NAME}'),
  prefillPort=prefill.port,
  decodePort=llmd.sidecarPort,
  decodeHealthPort=decode.port,
  eppImage=cdk.var('LLMD_EPP_IMAGE', llmd.defaultEppImage),
  envoyImage=cdk.var('LLMD_ENVOY_IMAGE', llmd.defaultEnvoyImage),
  resolverImage=cdk.var('LLMD_RESOLVER_IMAGE', llmd.defaultResolverImage),
  eppLogLevel=cdk.numVar('LLMD_EPP_V', 2),
);
local decodeSidecars = if !useLlmd then [] else [
  llmd.decodeSidecar(
    modelServerPort=decode.port,
    image=cdk.var('LLMD_SIDECAR_IMAGE', llmd.defaultSidecarImage),
    kvConnector=cdk.var('LLMD_SIDECAR_KV_CONNECTOR', 'nixlv2'),
    prefillMaxRetries=cdk.numVar('LLMD_SIDECAR_PREFILL_MAX_RETRIES', 2),
    prefillRetryBackoff=cdk.var('LLMD_SIDECAR_PREFILL_RETRY_BACKOFF', '200ms'),
  ),
];

// ---------------------------------------------------------------------------
// The client
// ---------------------------------------------------------------------------

local modeLine =
  if customDuration then
    'Bench: Mode = CUSTOM DURATION (AIPERF_EXPERIMENTAL_FAST=%s, duration=%ds)' % [if fastMode then '1' else '0', duration]
  else if fastMode then
    'Bench: Mode = FAST (AIPERF_EXPERIMENTAL_FAST=1, duration=1200s, warmup=1 req/lane)'
  else
    'Bench: Mode = CANONICAL (AIPERF_EXPERIMENTAL_FAST=0, duration=3600s, warmup=10 req/lane)';

local prelude = agentx.fill(
  |||
    # Perfetto: from the client's start until the front end answers the probe (closed in
    # datasetInit). A raw echo: the prelude runs before cdk.agentx defines emit_trace_event.
    { set +x; } 2>/dev/null
    echo "trace-start-event: name=wait-servers-ready ts=$(date +%s.%N) pid=bench tid=bench"
    set -x
    export TPU_PJRT_EVENT_TRACE_ENABLE="0"
    echo "Qwen3.8-Flash P/D AgentX: prefill @PREFILL_SHAPE@ (MNBT @PREFILL_MNBT@, seqs @PREFILL_SEQS@) -> decode @DECODE_SHAPE@ (MNBT @DECODE_MNBT@, seqs @DECODE_SEQS@), @CHIPS@ chips"
    PREFILL_HOSTS="@PREFILL_HOSTS@"
    DECODE_HOSTS="@DECODE_HOSTS@"
    # The first pod of each leg, for the paths that address one pod.
    PREFILL_URL="http://${PREFILL_HOSTS%% *}:@PREFILL_PORT@"
    DECODE_URL="http://${DECODE_HOSTS%% *}:@DECODE_PORT@"
    # The front end the replay goes to: the toy proxy, or the llm-d Router's Envoy listener.
    FRONT_URL="http://@FRONT@:@FRONT_PORT@"

    # Paths baked into the client image.
    export INFMAX_CONTAINER_WORKSPACE="/root/cloud-devkit/InferenceX"
    export AIPERF_DIR="/root/cloud-devkit/InferenceX/utils/aiperf"
    if [ -f "${INFMAX_CONTAINER_WORKSPACE}/benchmarks/runtime_settings.sh" ]; then
      source "${INFMAX_CONTAINER_WORKSPACE}/benchmarks/runtime_settings.sh"
    fi

    # Fast vs canonical mode; benchmark_lib.sh turns these into the replay's own flags.
    export AIPERF_EXPERIMENTAL_FAST="@FAST@"
    export DURATION="@DURATION@"
    echo "@MODE_LINE@"

    # No shared-cache PVC on the cpu-only pool, so the tokenizer is fast-synced from GCS
    # (falling back to HuggingFace).
    mkdir -p "$HF_HOME"
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    if [ -f /root/.cache/huggingface/token ]; then
      export HF_TOKEN="$(cat /root/.cache/huggingface/token | tr -d '\r\n')"
      export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
    fi

    export MODEL="@MODEL@"
    source "${INFMAX_CONTAINER_WORKSPACE}/benchmarks/benchmark_lib.sh"
    export AIPERF_HF_CLI="$(which hf 2>/dev/null || echo '/usr/local/bin/hf')"
    @SESSION_HEADERS@
    @TOKENIZER_SYNC@
  |||,
  {
    PREFILL_HOSTS: std.join(' ', prefillHosts),
    PREFILL_PORT: prefill.port,
    PREFILL_SHAPE: 'TP%d/DP%d/PP%d' % [prefill.tp, prefill.dp, prefill.pp],
    DECODE_SHAPE: if decode.pp > 1 then 'TP%d/DP%d/PP%d' % [decode.tp, decode.dp, decode.pp] else 'TP%d/DP%d' % [decode.tp, decode.dp],
    PREFILL_MNBT: prefill.maxNumBatchedTokens,
    PREFILL_SEQS: prefill.maxNumSeqs,
    DECODE_HOSTS: std.join(' ', decodeHosts),
    DECODE_PORT: decode.port,
    DECODE_MNBT: decode.maxNumBatchedTokens,
    DECODE_SEQS: decode.maxNumSeqs,
    FRONT: if useLlmd then cdk.host('router') else cdk.host('proxy'),
    FRONT_PORT: if useLlmd then llmd.listenerPort else proxyPort,
    // aiperf's session headers, which the EPP's session-affinity filters pin on (and its socket
    // timeouts for Envoy's paused large-body reads), as qwen3.5-397b-pd-agentx sets them.
    // Under Q38_STD the client does not send the session headers at all (no EPP plugin may read
    // them, see eppHeaderKeyed), as the toy proxy's opener key needs no header either.
    SESSION_HEADERS: if !useLlmd then '' else std.rstripChars(|||
      export AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID="%s"
      export AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING="0"
      export AIPERF_HTTP_TCP_USER_TIMEOUT="${AIPERF_HTTP_TCP_USER_TIMEOUT:-1000000}"
      export AIPERF_HTTP_TCP_KEEPIDLE="${AIPERF_HTTP_TCP_KEEPIDLE:-3600}"
      export AIPERF_HTTP_TCP_KEEPINTVL="${AIPERF_HTTP_TCP_KEEPINTVL:-60}"
      export AIPERF_HTTP_TCP_KEEPCNT="${AIPERF_HTTP_TCP_KEEPCNT:-100}"
    ||| % [if q38Std then 'false' else 'true'], '\n'),
    CHIPS: tpuChips,
    FAST: if fastMode then '1' else '0',
    DURATION: duration,
    MODE_LINE: modeLine,
    MODEL: modelName,
    TOKENIZER_SYNC: std.rstripChars(agentx.fastTokenizerSyncScript(enabled=useGcsTokenizer), '\n'),
  }
);

// Runs once $VLLM_URL (the prefill) answers /health: wait for the decode and the proxy, then
// send one request the way aiperf does, so a broken transfer fails here and not as a replay
// with zero successful requests.
local waitServersAndProbe = agentx.fill(
  |||
    # Each wait is its own slice, inside wait-servers-ready (opened in the prelude).
    wait_up() {
      local name="$1" url="$2" slice="$3" deadline=$(( $(date +%s) + @WAIT_S@ ))
      emit_trace_event start "$slice"
      until curl -sf "$url" > /dev/null; do@GUARDRAIL_POLL@
        [ "$(date +%s)" -ge "$deadline" ] && { emit_trace_event end "$slice"; emit_trace_event end wait-servers-ready; echo "RESULT: FAIL ($name not up after @WAIT_S@s)"; exit 1; }
        sleep 10
      done
      emit_trace_event end "$slice"
      echo "READY $name $(date -u +%FT%TZ)"
    }
    _i=0; for h in $PREFILL_HOSTS; do wait_up "prefill $h" "http://${h}:@PREFILL_PORT@/health" "wait-prefill-${_i}"; _i=$(( _i + 1 )); done
    _i=0; for h in $DECODE_HOSTS; do wait_up "decode $h" "http://${h}:@DECODE_PORT@/health" "wait-decode-${_i}"; _i=$(( _i + 1 )); done
    @FRONT_WAIT@
    PROBE_BODY='{"model":"@MODEL@","messages":[{"role":"user","content":"What is 2+3? Answer with one number."}],"max_tokens":8,"temperature":0,"stream":false}'
    PROXY_CODE=000
    emit_trace_event start front-probe
    for _ in $(seq 1 60); do
      PROXY_CODE=$(curl -s -m 300 -o /tmp/proxy_probe.out -w '%{http_code}' -H 'Content-Type: application/json' \
        -d "$PROBE_BODY" "${FRONT_URL}/v1/chat/completions" 2>/dev/null || echo 000)
      case "$PROXY_CODE" in 2??) break ;; esac
      sleep 10
    done
    emit_trace_event end front-probe
    emit_trace_event end wait-servers-ready
    echo "proxy probe http_code=${PROXY_CODE}: $(head -c 600 /tmp/proxy_probe.out 2>/dev/null)"
    case "$PROXY_CODE" in 2??) ;; *) echo "RESULT: FAIL (proxy probe: prefill -> decode)"; exit 1 ;; esac
  |||,
  {
    WAIT_S: healthTimeoutSeconds,
    MODEL: modelName,
    PREFILL_PORT: prefill.port,
    DECODE_PORT: decode.port,
    // The Router admits the endpoints itself; the probe below waits for it to route.
    FRONT_WAIT: if useLlmd then '' else 'wait_up proxy "${FRONT_URL}/healthcheck" wait-proxy',
    GUARDRAIL_POLL:
      if !(fastStartup || enableRuntimeGuardrails) then ''
      else |||

          if [ "${ENABLE_RUNTIME_GUARDRAILS:-true}" != "false" ] && [ -n "${JS_NAME:-}" ]; then
            for _ff in /cdk-outputs/outputs/${JS_NAME}-*/*/*/*.log.fatal; do
              if [ -s "$_ff" ]; then
                echo "FATAL: sibling server reported fatal error in $_ff; aborting client wait:" >&2
                tail -n 40 "$_ff" >&2 || true
                exit 1
              fi
            done
          fi
      |||,
  }
);

local traceDatasetInit = agentx.wekaDatasetInitScript(startupOpt=true, gcsDatasetCache=gcsDatasetCache);

local useParallelClientDataset = fastStartup || clientParallelDataset;
local datasetInit =
  if useParallelClientDataset then traceDatasetInit
  else waitServersAndProbe + '\n' + traceDatasetInit;

// build_replay_cmd points the replay at the loopback address, which cdk.agentx rewrites to
// $VLLM_HOST:$PORT, the prefill. Send it to the proxy instead, and refuse to run if anything
// still points elsewhere: a replay against the prefill alone would publish prefill-only numbers
// under this recipe's name.
local replayRewrites = [
  |||
    REPLAY_CMD="${REPLAY_CMD//http:\/\/${VLLM_HOST}:${PORT}/${FRONT_URL}}"
    case "$REPLAY_CMD" in
      *"${FRONT_URL}"*) ;;
      *) echo "RESULT: FAIL (replay command does not target the front end ${FRONT_URL})"; echo "REPLAY_CMD=$REPLAY_CMD"; exit 1 ;;
    esac
  |||,
] + (if !enablePerfetto then [] else [
  // Perfetto: aiperf's own sub-phases, which the benchmark-agentx / warmup / steady-eval slices
  // leave as gaps: its setup (dataset load, mmap store) before warmup, and the record processing
  // and export after the measured window (19.5 min at c600 in j-b9ebbdbd-00b4-4351-8556). Tails
  // this level's benchmark.log, as cdk.agentx's phase monitor does, on a thread of its own so its
  // slices never interleave with the bench thread's.
  if !useParallelClientDataset then |||
    (
      { set +x; set +e; } 2>/dev/null
      _log="${RESULT_DIR}/benchmark.log"; _c="${conc}"
      _ev() { echo "trace-$1-event: name=$2-c${_c} ts=$(date +%s.%N) pid=bench tid=aiperf"; }
      for _ in $(seq 1 600); do [ -f "$_log" ] && break; sleep 1; done
      [ -f "$_log" ] || exit 0
      _st=0
      timeout $(( ${DURATION:-3600} + 43200 )) tail -F -n +1 "$_log" 2>/dev/null | while IFS= read -r line; do
        case "${_st}:${line}" in
          0:*"Starting AIPerf System"*) _ev start aiperf-setup; _st=1 ;;
          1:*"Phase warmup (warmup) started"*|1:*"Phase profiling (profiling) started"*) _ev end aiperf-setup; _st=2 ;;
          2:*"Phase profiling (profiling) complete"*) _ev start records-processing; _st=3 ;;
          3:*"All results received"*) _ev end records-processing; _st=4 ;;
          4:*"Exporting all records"*) _ev start aiperf-export; _st=5 ;;
          5:*"Exporting console data"*) _ev end aiperf-export; break ;;
        esac
      done
    ) &
  ||| else |||
    if [ -n "${RESULT_DIR:-}" ]; then
      (
        { set +x; set +e; } 2>/dev/null
        _log="${RESULT_DIR}/benchmark.log"; _c="${conc}"
        _ev() { echo "trace-$1-event: name=$2-c${_c} ts=$(date +%s.%N) pid=bench tid=aiperf"; }
        for _ in $(seq 1 600); do [ -f "$_log" ] && break; sleep 1; done
        [ -f "$_log" ] || exit 0
        _st=0
        timeout $(( ${DURATION:-3600} + 43200 )) tail -F -n +1 "$_log" 2>/dev/null | while IFS= read -r line; do
          case "${_st}:${line}" in
            0:*"Starting AIPerf System"*) _ev start aiperf-setup; _st=1 ;;
            1:*"Phase warmup (warmup) started"*|1:*"Phase profiling (profiling) started"*) _ev end aiperf-setup; _st=2 ;;
            2:*"Phase profiling (profiling) complete"*) _ev start records-processing; _st=3 ;;
            3:*"All results received"*) _ev end records-processing; _st=4 ;;
            4:*"Exporting all records"*) _ev start aiperf-export; _st=5 ;;
            5:*"Exporting console data"*) _ev end aiperf-export; break ;;
          esac
        done
      ) &
    fi
  |||,
]) + agentx.durationRewrites(customDuration, duration);

local benchJob = agentx.benchJob(
  name='bench',
  host=cdk.host(prefill.role),
  port=prefill.port,
  image=clientImage,
  concurrencies=concurrencies,
  resultFilePrefix='qwen3.8_flash_tpu_v7x_pd_conc_',
  benchName=benchName,
  tpuChips=tpuChips,
  prelude=prelude,
  datasetInit=datasetInit,
  postReadyInit=if useParallelClientDataset then waitServersAndProbe else '',
  exports={
    // For client images whose benchmark_lib.sh reads it; the rewrite above covers the rest.
    AIPERF_SERVER_URL: '${FRONT_URL}',
    // Profile both legs: the start/stop calls go to every URL here. An export rather than pod
    // env, so the shell expands the hosts' ${JS_NAME}.
    [if enableXprof then 'XPROF_URLS']: '${PREFILL_URL} ${DECODE_URL}',
    KV_OFFLOADING: 'none',
    PRECISION: 'fp8',
    FRAMEWORK: 'vllm',
    IS_MULTINODE: 'true',
    TP: decodeShape.tp,
    EP_SIZE: decodeShape.tp * decodeShape.dp,
    REQUIRE_POWER: '0',
    PP_SIZE: std.toString(prefillShape.pp),
    PCP_SIZE: '1',
    DCP: dcpDecode,
  } + (
    // The eval's client goes to the front end. These apply after the /health wait on the
    // prefill ($VLLM_URL), so the wait and the scrapes still read the prefill.
    if !eval.active then {}
    else {
      VLLM_HOST: if useLlmd then cdk.host('router') else cdk.host('proxy'),
      PORT: if useLlmd then llmd.listenerPort else proxyPort,
    }
  ),
  // The prefill leg ($VLLM_URL) reports prefix hits only when it caches; MTP is off.
  scrapePrefixCache=prefill.prefixCaching,
  scrapeSpecDecode=false,
  // Queue / prefill / inference timing from the prefill leg ($VLLM_URL).
  scrapeRequestTiming=true,
  enableXprof=enableXprof,
  phaseTrace=enablePerfetto,
  profileDirs=['${CDK_OUTPUT_DIR:-/tmp/cdk_output}/xprof', '/cdk-outputs'],
  replayRewrites=replayRewrites,
  waitTimeoutSeconds=healthTimeoutSeconds,
  cooldownSeconds=cdk.numVar('COOLDOWN_SECONDS', 60),
  startupOpt=true,
  enableGuardrails=fastStartup || enableRuntimeGuardrails,
  // Under FAST_STARTUP=true, pre-stage/restore pre-tokenized aiperf dataset_mmap while prefill/decode boot.
  preinitDataset=useParallelClientDataset,
  exitOnReady=exitOnReady,
  fastStartup=fastStartup,
  env={
    HF_HOME: '/tmp/hf_cache',
    CLIENT_CONCURRENCIES: std.join(' ', [std.toString(c) for c in concurrencies]),
    AIPERF_EXPERIMENTAL_FAST: if fastMode then '1' else '0',
    DURATION: duration,
    GCS_DATASET_CACHE: gcsDatasetCache,
    USE_GCS_TOKENIZER: if useGcsTokenizer then 'true' else 'false',
    CLIENT_PARALLEL_DATASET: if useParallelClientDataset then 'true' else 'false',
    [if fastStartup || enableRuntimeGuardrails then 'ENABLE_RUNTIME_GUARDRAILS']: if enableRuntimeGuardrails then 'true' else 'false',
    [if enableXprof then 'PROFILE_RANKS']: profileRanks,
    [if enableXprof then 'PROFILE_DURATION_SECONDS']: profileDurationSeconds,
  },
  resources={
    // BENCH_EPHEMERAL_STORAGE: the bench pod's disk (request = limit). cloud-tpu-shared-capacity-gsc
    // refuses a CPU container above 40Gi; 32Gi is what the gsc runs pass.
    local disk = { 'ephemeral-storage': cdk.var('BENCH_EPHEMERAL_STORAGE', '64Gi') },
    requests: disk,
    limits: disk,
  },
  volumes=[
    agentx.hfTokenVolume(),
    agentx.memoryVolume('dshm'),
    agentx.memoryVolume('sidecar-tmp'),
  ],
  volumeMounts=[
    agentx.hfTokenMount(),
    agentx.mount('sidecar-tmp', '/tmp'),
    agentx.mount('dshm', '/dev/shm'),
  ],
);

// ---------------------------------------------------------------------------
// The JobSet: Cloud (GKE) or Exos (--cluster cdk-tpu-exos)
// ---------------------------------------------------------------------------

local cloudJobSet = cdk.jobSet(
  jobName,
  // The benchmark decides the outcome: when it finishes, both legs and the proxy go with it.
  successPolicy=cdk.succeedWhen(['bench']),
  // See MAX_RESTARTS above. BlockingRecreate tears the whole gang down before recreating it, so
  // a restarted leg never pairs with a survivor of the previous generation.
  failurePolicy={ restartStrategy: 'BlockingRecreate', maxRestarts: maxRestarts },
  jobs=[serverJob(prefill), serverJob(decode, sidecars=decodeSidecars)]
       + (if useLlmd then [routerJob] else [proxyJob])
       + [benchJob],
);

// On cdk-tpu-exos (`cdk job create infx-qwen38-flash-agentx-disagg --cluster cdk-tpu-exos ...`)
// the same legs run through exos_vllm.fromPdSpec, as the other Exos P/D recipes do: Borg linked
// runners are IPv6-only, have no PVCs or CSI drivers and no CPU-only pods, so exos_vllm owns the
// pods, the weight streaming from GCS, the proxy and the bench (a sidecar of the prefill pod), and
// this file contributes each leg's serveArgs and serverEnv. Every leg knob above (DECODE_MTP,
// <ROLE>_ENABLE_PREFIX_CACHING, PCP, HANDOFF_ALIGN_TOKENS, ...) therefore applies on both
// clusters. DECODE_REPLICAS=n (1PnD) runs n decodes, each its own one-host job named decode,
// decode1, ..., decode<n-1> (so --map-dir needs '*' or one line per decode job); the proxy spreads
// requests over them and decode i > 0 registers with Raiden as decode-<i>-engine, as on Cloud.
// What Exos does not take: more than one prefill, ROUTER=llmd, FAST_STARTUP's ROX PVCs, and a
// CLIENT_CONCURRENCIES sweep (the first value runs).
// <ROLE>_MODEL_PREFETCH=true (or MODEL_PREFETCH=true) on Exos: download the checkpoint once per
// host into tmpfs while the server boots, instead of every rank streaming its share from GCS.
// A TP8/EP8 decode rank streams all 58.6 GB of dense tensors plus 1/8 of the 120.8 GB of routed
// experts, so the host fetched ~610 GB for a 185.5 GB checkpoint (~320 s at the ~1.9 GB/s a host
// gets, j-7662701a-f332-4847-ad40). Here one background downloader (ranged GETs from 32 processes
// x 4 threads through the JSON API with the runner's metadata token; 1.55 GB/s on a 60-core VM
// where gcloud storage cp got 1.22, crc32c-verified) fetches every file once into
// EXOS_MODEL_PREFETCH_DIR, starting before `vllm serve` so it overlaps py-import, worker spawn
// and TPU init (slice model-prefetch); exos_vllm's loader patch waits for .prefetch_done and the
// ranks stream from local memory (on .prefetch_failed they stream from GCS as before). The copy
// is deleted once the leg answers /health. Fresh every job: a cold start, never a host cache.
// Needs ~190 GB of the host's tmpfs (725 GB, 905 GB RAM on the decode runner).
// <ROLE>_MODEL_PREFETCH_MATCH=<regex>: a partial prefetch, only the shard files holding a tensor
// whose name matches; the loader uses those local copies and streams every other file from GCS.
// For the prefill leg: layer 1 holds the PLE n-gram table, 51.2 GB of the 185.5 GB checkpoint in 33
// shard files (52.3 GB), so pipeline stage 0 streamed 68.6 GB against ~16 GB for the other stages
// (tools/ckpt-stages) and was the load straggler; PREFILL_MODEL_PREFETCH_MATCH='\\.ple\\.' holds
// 52 GB in tmpfs instead of the 186 GB full copy the prefill runner could not take.
local exosPrefetchMatch(leg) = legVar(leg.role, 'MODEL_PREFETCH_MATCH', '');
local exosPrefetch(leg) = legVar(leg.role, 'MODEL_PREFETCH', if fastStartup then 'true' else 'false') == 'true' || exosPrefetchMatch(leg) != '';
local exosPrefetchDir(leg) = '/dev/shm/exos-model-prefetch-%s' % leg.role;
local exosPrefetchEnv(leg) =
  if !exosPrefetch(leg) then {}
  else { EXOS_MODEL_PREFETCH_DIR: exosPrefetchDir(leg) }
       + (if exosPrefetchMatch(leg) != '' then { EXOS_PREFETCH_TENSOR_MATCH: exosPrefetchMatch(leg), EXOS_MODEL_PREFETCH_PARTIAL: '1' } else {});
local exosPrefetchStart(leg) = agentx.fill(|||
  # --- MODEL_PREFETCH: download the checkpoint once per host (@ROLE@) ---
  rm -rf "@DIR@"; mkdir -p "@DIR@"
  _exos_tools="${EXOS_TOOLS_DIR:-/exos/gcs/${EXOS_BUCKET:-cloud-devkit}/tools/exos}"
  cp -f "${_exos_tools}/exos_prefetch.py" /tmp/exos_prefetch.py \
    || { echo "exos-prefetch: missing ${_exos_tools}/exos_prefetch.py" >&2; exit 1; }
  (
    echo "trace-start-event: name=model-prefetch ts=$(date +%s.%N) pid=vllm-@ROLE@ tid=prefetch"
    if python3 /tmp/exos_prefetch.py "${MODEL}" "@DIR@"; then touch "@DIR@/.prefetch_done"; else echo "exos-prefetch: FAILED"; touch "@DIR@/.prefetch_failed"; fi
    echo "trace-end-event: name=model-prefetch ts=$(date +%s.%N) pid=vllm-@ROLE@ tid=prefetch"
  ) &
|||, { ROLE: leg.role, DIR: exosPrefetchDir(leg) });
// Drop the copy as soon as every rank has loaded its weights: determine_available_memory (the
// first "kv_cache_memory_bytes in cache_config" / "Memory statistics" line) runs only after
// load_model, the MTP draft included, has returned on all ranks. Holding it until /health kept
// ~186 GB of tmpfs through compile and KV allocation; with prefetch on the prefill leg too (which
// also holds the host KV tier) the prefill runner was lost 14 times (ExosRunnerLost,
// j-18ab9b3e-6178-4a22-a83c), and again with this early cleanup (j-407cbb8b-da09-471e-94e3), so
// prefetch is for the decode leg only (DECODE_MODEL_PREFETCH).
// /health is the fallback trigger.
local exosPrefetchCleanup(leg, port) = agentx.fill(|||

  # --- MODEL_PREFETCH: free the host copy once the weights are loaded (@ROLE@) ---
  (
    until grep -a -q -e "kv_cache_memory_bytes in cache_config is specified" -e "Memory statistics |" /tmp/vllm_serve.log 2>/dev/null \
      || python3 -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)' "http://[${MY_IP}]:@PORT@/health" >/dev/null 2>&1; do sleep 5; done
    rm -rf "@DIR@" && echo "exos-prefetch: removed @DIR@ after weight loading"
  ) &
|||, { ROLE: leg.role, DIR: exosPrefetchDir(leg), PORT: port });

local exosDefaultServerImage = 'us-central1-docker.pkg.dev/cloud-tpu-inference-test/vllm-tpu-rdna/torchtpu-vllm-prod:nightly-20261014';
local exosRawServerImg = if cdk.rawVar('SERVER_IMAGE', '') != '' then serverImage else cdk.var('IMAGE', serverImage);
local exosServerImage =
  if std.startsWith(exosRawServerImg, 'us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/') then exosDefaultServerImage
  else exosRawServerImg;

local exosJobSet =
  assert !useLlmd : 'ROUTER=llmd is not supported on cdk-tpu-exos; use ROUTER=proxy';
  assert prefillReplicas == 1 : 'cdk-tpu-exos supports one prefill (1PnD): PREFILL_REPLICAS=1';
  local exosVllm = import 'exos_vllm.libsonnet';
  // vLLM keeps the last --kv-transfer-config, so on Cloud a leg's <ROLE>_EXTRA_VLLM_ARGS
  // --kv-transfer-config '<json>' (e.g. TPUMultiConnector + TPURaidenOffloadingConnector) replaces
  // the recipe's. sanitizeServeArgs strips every --kv-transfer-config here, so carry that JSON over
  // as the leg's KV config instead of silently falling back to the plain Raiden connector.
  // TPURaidenOffloadingConnector's workers dial their controller at store_server_ip, falling back
  // to 127.0.0.1, which an IPv6-only linked runner cannot reach (AF_INET): every rank then probes
  // forever and the scheduler's registration barrier fails startup. Default it to [::1], in a
  // top-level connector or one nested in a TPUMultiConnector. Bracketed: the controller's gRPC
  // server listens on "<store_server_ip>:<port>" and the workers dial the same string, so a bare
  // ::1 gives "::1:51515", which gRPC cannot parse ("address lookup failed for ::1:51515" in
  // j-65d0d1ed-3271-4741-b84c); the workers' TCP probe strips the brackets itself.
  local exosOffloadIpv6(c) =
    local extra = std.get(c, 'kv_connector_extra_config', {});
    c + (
      if c.kv_connector == 'TPURaidenOffloadingConnector' then
        { kv_connector_extra_config: { store_server_ip: '[::1]' } + extra }
      else if std.objectHas(extra, 'connectors') then
        { kv_connector_extra_config: extra { connectors: std.map(exosOffloadIpv6, extra.connectors) } }
      else {}
    );
  local exosKvConfig(leg) =
    local x = std.stripChars(leg.extraVllmArgs, ' \t\n');
    local flag = "--kv-transfer-config '";
    if std.startsWith(x, flag) && std.endsWith(x, "'") then
      std.manifestJsonMinified(exosOffloadIpv6(std.parseJson(x[std.length(flag):std.length(x) - 1])))
    else if std.length(std.findSubstr('--kv-transfer-config', x)) > 0 then
      error '%s EXTRA_VLLM_ARGS: on cdk-tpu-exos --kv-transfer-config must be the whole value, as --kv-transfer-config \'<json>\'' % leg.role
    else std.manifestJsonMinified(exosOffloadIpv6(std.parseJson(kvTransferConfig(leg))));
  local exosBenchMode = cdk.var('BENCH_MODE', if startupOnly then 'smoke' else 'agentx');
  local exosConcurrencies = agentx.parseConcurrencies(
    cdk.var('CONCURRENCIES', cdk.var('CLIENT_CONCURRENCIES', cdk.var('CONCURRENCY', '8')))
  );
  // Qwen PD admits a transfer only when both legs digest the same loaded checkpoint tensors (the
  // layout fingerprint's semantics.checkpoint). exos_vllm's runai loader skips other pipeline
  // stages' layers, MTP tensors and non-local experts per rank, so on Exos every PP stage and the
  // decode digested a different subset and every load failed with "Layout fingerprint mismatch
  // between source and destination" (j-cc718d5f-c894-47dd-8b9d). Stream the full checkpoint to
  // every rank, as Cloud does.
  local exosLegEnv = { EXOS_WEIGHT_LOAD_FILTER: cdk.var('EXOS_WEIGHT_LOAD_FILTER', '0') };
  local exosProxyEnv = {
    [k]: cdk.var(k)
    for k in std.objectFields(cdk.vars)
    if std.startsWith(k, 'PROXY_') && cdk.var(k, '') != ''
  };
  exosVllm.fromPdSpec({
    name: cdk.var('JOB_NAME', 'infx-qwen38-flash-agentx-disagg'),
    slice: '2x4',
    hostsPerLeg: 1,
    // 1PnD: decode, decode1, ..., decode<n-1>, one replicatedJob each (see exos_vllm pdRecipe).
    decodeReplicas: decodeReplicas,
    glmRaidenDefaults: false,
    proxyProbe: true,
    startupTimeout: healthTimeoutSeconds,
    serverImage: exosServerImage,
    clientImage: clientImage,
    modelName: modelName,
    maxModelLen: maxModelLen,
    benchMode: exosBenchMode,
    concurrency: exosConcurrencies[0],
    isl: cdk.numVar('ISL', 8192),
    osl: cdk.numVar('OSL', 1024),
    rangeRatio: cdk.var('RANGE_RATIO', '0.8'),
    fast: fastMode,
    duration: duration,
    // An explicit WARMUP_REQUESTS_PER_LANE wins over the mode default, as cdk.agentx does on Cloud.
    warmupRequestsPerLane: cdk.numVar('AIPERF_WARMUP_REQUESTS_PER_LANE', cdk.numVar('WARMUP_REQUESTS_PER_LANE', if fastMode then 1 else 10)),
    loadFormat: cdk.var('LOAD_FORMAT', ''),
    prefillKvConfig: exosKvConfig(prefill),
    decodeKvConfig: exosKvConfig(decode),
    prefillArgs: exosVllm.sanitizeServeArgs(serveArgs(prefill), keepTp=true)
                 + (if prefill.dp > 1 then ['--data-parallel-address=::1'] else []),
    decodeArgs: exosVllm.sanitizeServeArgs(serveArgs(decode), keepTp=true)
                + (if decode.dp > 1 then ['--data-parallel-address=::1'] else []),
    prefillEnv: exosVllm.sanitizeServerEnv(serverEnv(prefill)) + exosLegEnv + exosPrefetchEnv(prefill) + {
      VLLM_DP_MASTER_IP: '::1',
      CONTROLLER_PORT: '27000',
    },
    decodeEnv: exosVllm.sanitizeServerEnv(serverEnv(decode)) + exosLegEnv + exosPrefetchEnv(decode) + {
      VLLM_DP_MASTER_IP: '::1',
      CONTROLLER_PORT: '28000',
    },
    extraEnvPrefill: cdk.var('EXTRA_ENV_PREFILL', ''),
    extraEnvDecode: cdk.var('EXTRA_ENV_DECODE', ''),
    serverEnv: {
      VLLM_ENGINE_READY_TIMEOUT_S: std.toString(cdk.numVar('VLLM_ENGINE_READY_TIMEOUT_S', 7200)),
      TP: std.toString(decodeShape.tp),
      DP: std.toString(decodeShape.tp * decodeShape.dp),
      DECODE_CONTEXT_PARALLEL_SIZE: std.toString(dcpDecode),
    } + exosProxyEnv,
  });

// EXOS_COMPILE_CACHE=true: a compile cache that outlives the job on Exos, where exos_vllm keeps
// every cache under /tmp/workspace on the runner and each job compiles from scratch (decode
// ~760-1100 s of compilation). The runner can write only its own job's outputs, so a job saves
// its cache there and a later job names it:
//   save    : on a miss, once the leg answers /health, tar EXOS_COMPILE_CACHE_DIRS (default the
//             XLA executables in tier3_cache plus the small KV-pin and model-info dirs; vLLM's
//             torch_compile_cache is ~90 GB a leg of per-rank AOT dumps and only spares Dynamo
//             tracing) to $CDK_OUTPUT_DIR/compile-cache/<leg>.tar with its key (slice
//             compile-cache-push), then a done marker; the prefill waits for both legs' markers
//             before it exits, so the save is never cut off.
//   restore : EXOS_COMPILE_CACHE_FROM=<job-id>, a job that saved one: before `vllm serve`, untar its
//             <leg>.tar into /tmp/workspace (slice compile-cache-pull; the seconds are added to the
//             smoke's startup_s).
// The default dirs need no key: tier3_cache is looked up by HLO fingerprint and compiler, so an
// entry another configuration or source tree compiled just never matches, and the KV pin is keyed
// by the compile hash. <leg>.key (image, serve args, env, max model length, and a hash of the
// mapped vllm-torchtpu Python sources) is written next to the tar and logged on restore, for the
// record only. Pointing EXOS_COMPILE_CACHE_DIRS at vLLM's torch_compile_cache is not covered by
// that argument.
local exosCompileCache =
  if cdk.rawVar('COMPILE_CACHE_ENABLED', '') != '' then cdk.rawVar('COMPILE_CACHE_ENABLED', '') == 'true'
  else if cdk.rawVar('EXOS_COMPILE_CACHE', '') != '' then cdk.rawVar('EXOS_COMPILE_CACHE', '') == 'true'
  else fastStartup;
local exosCompileCacheFrom = cdk.var('EXOS_COMPILE_CACHE_FROM', '');
local exosUseAgentxCache = exosCompileCache && exosCompileCacheFrom == '';
local exosCompileCacheDirs = cdk.var('EXOS_COMPILE_CACHE_DIRS', 'tier3_cache vllm_pd_cache/kv_budget_pin vllm_pd_cache/modelinfos');
local exosCacheKey(leg) = std.substr(std.md5(std.manifestJsonMinified([
  exosServerImage, serveArgs(leg), serverEnv(leg), maxModelLen,
  cdk.var('EXTRA_ENV_PREFILL', ''), cdk.var('EXTRA_ENV_DECODE', ''),
])), 0, 12);
local exosAgentxCacheKeySpec(leg) = 'exos-' + std.md5(std.manifestJsonMinified([
  'exos', exosServerImage, serveArgs(leg), serverEnv(leg), maxModelLen,
  cdk.var('EXTRA_ENV_PREFILL', ''), cdk.var('EXTRA_ENV_DECODE', ''),
]));
local exosAgentxCacheEnvList(leg, port) =
  local ns = cdk.rawVar('COMPILE_CACHE_NAMESPACE', '');
  local readShared = cdk.rawVar('COMPILE_CACHE_READ_SHARED', '');
  local seedObj = cdk.rawVar('COMPILE_CACHE_SEED_OBJ', '');
  [
    { name: 'CDK_CC_ROLE', value: leg.role },
    { name: 'CDK_CC_RECIPE', value: 'infx-qwen38-flash-agentx-disagg' },
    { name: 'CDK_CC_IMAGE', value: exosServerImage },
    { name: 'CDK_CC_KEY_SPEC_B64', value: std.base64(std.strReplace(exosAgentxCacheKeySpec(leg), '"', "'")) },
    { name: 'CDK_CC_HEALTH_PORT', value: std.toString(port) },
    { name: 'COMPILE_CACHE_GCS', value: compileCacheGcs },
    { name: 'COMPILE_CACHE_TAG', value: compileCacheTag },
    { name: 'COMPILE_CACHE_REFRESH', value: if compileCacheRefresh then 'true' else 'false' },
    { name: 'COMPILE_CACHE_NAMESPACE', value: if ns != '' then ns else cdk.user },
  ]
  + (if readShared != '' then [{ name: 'COMPILE_CACHE_READ_SHARED', value: readShared }] else [])
  + (if seedObj != '' then [{ name: 'COMPILE_CACHE_SEED_OBJ', value: seedObj }] else []);
local exosAgentxCacheWaitBeforeExit = |||

  # Wait for both legs' cdk.agentx compile-cache uploads before prefill exits.
  _cc_job="${CDK_JOB_ID:-}"; [ -n "$_cc_job" ] || { _cc_job=${CDK_OUTPUT_DIR#*/outputs/}; _cc_job=${_cc_job%%/*}; _cc_job=${_cc_job%-prefill-0}; }
  _cc_jobs_dir="/exos/gcs/${EXOS_BUCKET:-cloud-devkit}/jobs"
  if [ -n "${CDK_OUTPUT_DIR:-}" ] && [ -n "$_cc_job" ]; then
    echo "[CompileCache] waiting for both legs' uploads (job $_cc_job)"
    for _ in $(seq 1 180); do
      [ -e "${CDK_OUTPUT_DIR}/compile_cache_sync_host0.done" ] && ls "${_cc_jobs_dir}/${_cc_job}/outputs/"*-decode-0/*/vllm-pd/compile_cache_sync_host0.done >/dev/null 2>&1 && break
      sleep 5
    done
  fi
|||;
local exosCacheRestore(leg) = agentx.fill(|||
  # --- EXOS_COMPILE_CACHE: key, restore (@ROLE@) ---
  _cc_src=$(cd /root/cloud-devkit/vllm-torchtpu 2>/dev/null && find src -type f -name '*.py' 2>/dev/null | LC_ALL=C sort | xargs -r sha256sum | sha256sum | cut -c1-12)
  _CC_KEY="@KEY@-${_cc_src:-nosrc}"
  _CC_OUT="${CDK_OUTPUT_DIR:-/tmp/cdk_output}/compile-cache"
  _CC_JOBS="/exos/gcs/${EXOS_BUCKET:-cloud-devkit}/jobs"
  CDK_COMPILE_CACHE_HIT=0; _CC_PULL_S=0
  echo "compile-cache: @ROLE@ key ${_CC_KEY} from=@FROM@"
  if [ -n "@FROM@" ]; then
    _cc_src_dir=$(ls -d "${_CC_JOBS}/@FROM@/outputs/"*-@ROLE@-0/*/vllm-pd/compile-cache 2>/dev/null | head -1)
    if [ -n "${_cc_src_dir}" ] && [ -s "${_cc_src_dir}/@ROLE@.tar" ]; then
      echo "compile-cache: @ROLE@ restoring ${_cc_src_dir} (saved key $(cat "${_cc_src_dir}/@ROLE@.key" 2>/dev/null), this key ${_CC_KEY})"
      _cc_t0=$(date +%s.%N)
      echo "trace-start-event: name=compile-cache-pull ts=${_cc_t0} pid=vllm-@ROLE@ tid=startup"
      mkdir -p /tmp/workspace
      if tar -C /tmp/workspace -xf "${_cc_src_dir}/@ROLE@.tar"; then CDK_COMPILE_CACHE_HIT=1; else echo "compile-cache: @ROLE@ restore failed"; fi
      _cc_t1=$(date +%s.%N)
      echo "trace-end-event: name=compile-cache-pull ts=${_cc_t1} pid=vllm-@ROLE@ tid=startup"
      _CC_PULL_S=$(awk -v a="${_cc_t0}" -v b="${_cc_t1}" 'BEGIN { printf "%.1f", b - a }')
      du -sh /tmp/workspace/* 2>/dev/null | sed 's/^/compile-cache: restored /'
    else
      echo "compile-cache: @ROLE@ nothing to restore from @FROM@ (dir=${_cc_src_dir:-none} key=$(cat "${_cc_src_dir:-/nonexistent}/@ROLE@.key" 2>/dev/null))"
    fi
  fi
  echo "compile-cache: @ROLE@ hit=${CDK_COMPILE_CACHE_HIT} pull_s=${_CC_PULL_S}"
  export CDK_COMPILE_CACHE_HIT _CC_PULL_S _CC_KEY _CC_OUT _CC_JOBS
|||, { ROLE: leg.role, KEY: exosCacheKey(leg), FROM: exosCompileCacheFrom });
local exosCacheSave(leg, pidVar, port) = agentx.fill(|||

  # --- EXOS_COMPILE_CACHE: save on a miss (@ROLE@) ---
  (
    { set +x; set +e; } 2>/dev/null
    _cc_save() {
      [ "${CDK_COMPILE_CACHE_HIT:-0}" = 1 ] && return 0
      until python3 -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)' "http://[${MY_IP}]:@PORT@/health" >/dev/null 2>&1; do
        [ -d "/proc/${@PID@}" ] || return 0
        sleep 10
      done
      echo "trace-start-event: name=compile-cache-push ts=$(date +%s.%N) pid=vllm-@ROLE@ tid=cache"
      _dirs=""; for d in @DIRS@; do [ -e "/tmp/workspace/$d" ] && _dirs="$_dirs $d"; done
      du -sh $(for d in $_dirs; do echo "/tmp/workspace/$d"; done) 2>/dev/null | sed 's/^/compile-cache: saving /'
      if mkdir -p "${_CC_OUT}" && tar -C /tmp/workspace -cf "${_CC_OUT}/@ROLE@.tar" $_dirs; then
        echo "${_CC_KEY}" > "${_CC_OUT}/@ROLE@.key"
        echo "compile-cache: @ROLE@ saved $(du -h "${_CC_OUT}/@ROLE@.tar" 2>/dev/null | cut -f1) to ${_CC_OUT}"
      else
        echo "compile-cache: @ROLE@ save failed"
      fi
      echo "trace-end-event: name=compile-cache-push ts=$(date +%s.%N) pid=vllm-@ROLE@ tid=cache"
    }
    _cc_save
    mkdir -p "${_CC_OUT}" && touch "${_CC_OUT}/@ROLE@.done"
  ) &
|||, { ROLE: leg.role, PID: pidVar, PORT: port, DIRS: exosCompileCacheDirs });
// Before the prefill exits (which takes the decode down with it): both legs' saves are done. The
// decode's marker is read back through the bucket's gcsfuse mount.
local exosCacheWaitBeforeExit = |||

  # This job's id: CDK_JOB_ID, else from $CDK_OUTPUT_DIR (/cdk-outputs/outputs/<id>-<leg>-0/...).
  _cc_job="${CDK_JOB_ID:-}"; [ -n "$_cc_job" ] || { _cc_job=${CDK_OUTPUT_DIR#*/outputs/}; _cc_job=${_cc_job%%/*}; _cc_job=${_cc_job%-prefill-0}; }
  if [ -n "${_CC_OUT:-}" ] && [ -n "$_cc_job" ]; then
    echo "compile-cache: waiting for both legs' saves (job $_cc_job)"
    for _ in $(seq 1 180); do
      [ -e "${_CC_OUT}/prefill.done" ] && ls "${_CC_JOBS}/${_cc_job}/outputs/"*-decode-0/*/vllm-pd/compile-cache/decode.done >/dev/null 2>&1 && break
      sleep 10
    done
  fi
|||;

// EXOS_COLD_COMPILE_CACHE=true: a truly cold compile. exos_vllm puts every compile cache under the
// runner's /tmp/workspace, which outlives jobs: a job that lands on a runner where the same
// configuration compiled before finds its XLA executables in tier3_cache and starts partly warm
// (prefill backbone compile 355 s vs 671 s on one config). Point this leg's caches at a fresh
// directory of its own instead, and remove it once the server is down. The runner's shared caches
// are left alone.
local exosColdCache = cdk.boolVar('EXOS_COLD_COMPILE_CACHE', false);
local exosColdDir(leg) = '/tmp/workspace/cold-compile-cache-%s' % leg.role;
local exosColdStart(leg) = agentx.fill(|||
  # --- EXOS_COLD_COMPILE_CACHE: fresh compile caches for this leg (@ROLE@) ---
  rm -rf "@DIR@"; mkdir -p "@DIR@"
  export VLLM_CACHE_ROOT="@DIR@/vllm_pd_cache" VLLM_XLA_CACHE_PATH="@DIR@/vllm_pd_cache/xla_cache"
  export TORCH_TPU_CACHE_DIR="@DIR@/torch_tpu_cache" TORCHINDUCTOR_CACHE_DIR="@DIR@/inductor_cache"
  export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="@DIR@/tier3_cache" TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_ROOT="@DIR@/tier3_cache"
  export JAX_COMPILER_CACHE_DIR="@DIR@/jax_cache" JAX_COMPILATION_CACHE_DIR="@DIR@/jax_cache"
  mkdir -p "${VLLM_CACHE_ROOT}" "${VLLM_XLA_CACHE_PATH}" "${TORCH_TPU_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}" "${JAX_COMPILER_CACHE_DIR}"
  echo "cold-compile-cache: @ROLE@ caches under @DIR@"
|||, { ROLE: leg.role, DIR: exosColdDir(leg) });
local exosColdCleanup(leg) = '\nrm -rf "%s" && echo "cold-compile-cache: removed %s"\n' % [exosColdDir(leg), exosColdDir(leg)];

// When EXOS_COMPILE_CACHE=false (tar save/restore disabled), unset local Tier-3 cache
// to match GKE's COMPILE_CACHE_ENABLED=false behavior: Tier-2 already deduplicates within
// the host, while local Tier-3 duplicates executables in tmpfs RAM without cross-host sharing.
local exosDisableLocalTier3 = |||
  # --- Disable local tmpfs Tier-3 cache when EXOS_COMPILE_CACHE=false ---
  unset TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT TORCH_TPU_INTERNAL_TIER3_COMPILATION_CACHE_ROOT
|||;

// EXOS_MEMSTAT_EVERY_S=<n> (q38 annup2m, MXA24-MEMHOOK-1, 2026-12-11): a host-memory logger on every leg, OFF while the
// variable is unset (the render is then byte-identical to annup2's c6495a15 render). Set to an integer 10..3600, each
// leg's vllm-pd script starts one background loop right before its own `vllm serve` marker (prefill branch on the
// prefill job, decode branch on decode, decode1, ...). Every <n> s it appends ONE line to ${CDK_OUTPUT_DIR}/exos-hostmem.log
// in the Ben-lineage EXOS_HOSTMEM format, the file and line the PREFATAL-1 / HOST-MEMORY (floor >= 24 GiB) readers parse:
//   EXOS_HOSTMEM <UTC %FT%TZ> current=<cgroup memory.current> [cgroup anon/file/shmem] host_avail_kb=<MemAvailable kB> host_shmem_kb=<Shmem kB>
// Read-only (/proc/meminfo, /proc/self/cgroup, the cgroup memory files); xtrace off inside the loop; no env, argv or
// file other than that log changes; nothing starts when CDK_OUTPUT_DIR is unset.
local exosMemstatOn = cdk.rawVar('EXOS_MEMSTAT_EVERY_S', '') != '';
local exosMemstatEvery = if exosMemstatOn then cdk.numVar('EXOS_MEMSTAT_EVERY_S') else 0;
assert !exosMemstatOn || (exosMemstatEvery == std.floor(exosMemstatEvery) && exosMemstatEvery >= 10 && exosMemstatEvery <= 3600)
       : 'infx-qwen38-flash-agentx-disagg (annup2m): EXOS_MEMSTAT_EVERY_S must be unset or an integer from 10 to 3600';
local exosMemLogger = agentx.fill(|||
  # --- EXOS_MEMSTAT_EVERY_S=@EVERY@: host memory every @EVERY@ s -> ${CDK_OUTPUT_DIR}/exos-hostmem.log (EXOS_HOSTMEM lines; read-only) ---
  if [ -n "${CDK_OUTPUT_DIR:-}" ]; then
    ( { set +x; } 2>/dev/null
      _exos_cg="/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null | head -n 1)"
      [ -f "${_exos_cg}/memory.current" ] || _exos_cg=/sys/fs/cgroup
      while :; do
        echo "EXOS_HOSTMEM $(date -u +%FT%TZ) current=$(cat "${_exos_cg}/memory.current" 2>/dev/null) $(grep -E '^(anon|file|shmem) ' "${_exos_cg}/memory.stat" 2>/dev/null | tr '\n' ' ')host_avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) host_shmem_kb=$(awk '/^Shmem:/ {print $2}' /proc/meminfo)" >> "${CDK_OUTPUT_DIR}/exos-hostmem.log" 2>/dev/null
        sleep @EVERY@
      done ) &
  fi
|||, { EVERY: exosMemstatEvery });

// ENABLE_PERFETTO on Exos: the startup phase slices of serverTraceWatcher on both legs, started
// right after exos_vllm's own vllm-<leg> marker. Every leg's container carries the one script with
// both legs' branches, so both markers are replaced everywhere. EXOS_COMPILE_CACHE hooks in at the
// same marker (restore, before it), at the `vllm serve` PID (save) and before the prefill's exit.
local exosJobSetTraced =
  local marker(role) = 'echo "trace-start-event: name=vllm-%s ts=$(date +\'%%s.%%N\') pid=%s tid=%s"' % [role, role, role];
  local exitAnchor = '\nkill "${PROXY_PID}" "${SERVER_PID}" 2>/dev/null || true\n';
  local startupAnchor = 'export EXOS_STARTUP_S ACTIVE_DECODE_HOST ACTIVE_DECODE_IP';
  local exosAgentxInitStub =
    '\n. "${EXOS_TOOLS_DIR:-/exos/gcs/${EXOS_BUCKET:-cloud-devkit}/tools/exos}/cc_init.sh"\n';
  local exosAgentxUploadStub =
    '\n. "${EXOS_TOOLS_DIR:-/exos/gcs/${EXOS_BUCKET:-cloud-devkit}/tools/exos}/cc_upload.sh"\n';
  local roleCacheEdits(isPrefill) =
    if !exosCompileCache then []
    else if exosUseAgentxCache then (
      if isPrefill then [
        ['export SERVER_PID=$!', 'export SERVER_PID=$!' + exosAgentxUploadStub],
        [exitAnchor, exosAgentxCacheWaitBeforeExit + exitAnchor],
      ]
      else [
        ['DECODE_PID=$!', 'DECODE_PID=$!' + exosAgentxUploadStub],
      ]
    )
    else [
      ['export SERVER_PID=$!', 'export SERVER_PID=$!' + exosCacheSave(prefill, 'SERVER_PID', 25200)],
      ['DECODE_PID=$!', 'DECODE_PID=$!' + exosCacheSave(decode, 'DECODE_PID', 25100)],
      [exitAnchor, exosCacheWaitBeforeExit + exitAnchor],
      [startupAnchor, 'EXOS_STARTUP_S=$(awk -v a="${EXOS_STARTUP_S:-0}" -v b="${_CC_PULL_S:-0}" \'BEGIN { printf "%.1f", a + b }\')\n' + startupAnchor],
    ];
  local exosRaidenWheelScript = if raidenWheel == '' then '' else agentx.fill(
    |||
      # --- RAIDEN_WHEEL on Exos ---
      RAIDEN_WHL="/root/wheels/@WHEEL@"
      mkdir -p /root/wheels
      cp -f "/exos/gcs/${EXOS_BUCKET:-cloud-devkit}/wheels/@WHEEL@" "$RAIDEN_WHL" \
        || { echo "RAIDEN_WHEEL: cannot copy /exos/gcs/${EXOS_BUCKET:-cloud-devkit}/wheels/@WHEEL@"; exit 1; }
      RAIDEN_OVERRIDE="/tmp/raiden_override"
      rm -rf "$RAIDEN_OVERRIDE" && mkdir -p "$RAIDEN_OVERRIDE"
      if command -v uv >/dev/null 2>&1; then
        uv pip install --target "$RAIDEN_OVERRIDE" --no-deps "$RAIDEN_WHL" || { echo "RAIDEN_WHEEL: install failed"; exit 1; }
      else
        python3 -m pip install --target "$RAIDEN_OVERRIDE" --no-deps "$RAIDEN_WHL" || { echo "RAIDEN_WHEEL: install failed"; exit 1; }
      fi
      export PYTHONPATH="${RAIDEN_OVERRIDE}${PYTHONPATH:+:$PYTHONPATH}"
      python3 -c "import tpu_sync; from tpu_sync.api.torch.kv_cache_manager import _torch_impl; _torch_impl(); print('RAIDEN_WHEEL loaded from:', tpu_sync.__file__)" \
        || { echo "RAIDEN_WHEEL: $RAIDEN_WHL does not import against the image's torch_tpu"; exit 1; }
    |||,
    { WHEEL: raidenWheel }
  );
  local roleMarkerEdits(isPrefill) = [
    [
      marker(l.role),
      exosRaidenWheelScript
      + (if exosPrefetch(l) && (l.role == 'prefill') == isPrefill then exosPrefetchStart(l) else '')
      + (if exosColdCache then exosColdStart(l) else '')
      + (
        if exosUseAgentxCache then
          (if (l.role == 'prefill') == isPrefill then exosAgentxInitStub else '')
        else if exosCompileCache then exosCacheRestore(l)
        else exosDisableLocalTier3
      )
      + (if exosMemstatOn && (l.role == 'prefill') == isPrefill then exosMemLogger else '')
      + marker(l.role)
      + (if enablePerfetto then exosTraceWatcher(l) else ''),
    ]
    for l in [prefill, decode]
  ];
  local rolePrefetchEdits(isPrefill) =
    if isPrefill then
      (if exosPrefetch(prefill) then [['export SERVER_PID=$!', 'export SERVER_PID=$!' + exosPrefetchCleanup(prefill, 25200)]] else [])
    else
      (if exosPrefetch(decode) then [['DECODE_PID=$!', 'DECODE_PID=$!' + exosPrefetchCleanup(decode, 25100)]] else []);
  local decodeLogAnchor = '  cp -f /tmp/vllm_serve.log "${CDK_OUTPUT_DIR}/decode.log" 2>/dev/null || true\n  fi\n';
  local coldEdits = if !exosColdCache then [] else [
    [exitAnchor, exitAnchor + exosColdCleanup(prefill)],
    [decodeLogAnchor, decodeLogAnchor + exosColdCleanup(decode)],
  ];
  local inject(isPrefill, a) =
    std.foldl(function(acc, e) std.strReplace(acc, e[0], e[1]), roleMarkerEdits(isPrefill) + roleCacheEdits(isPrefill) + rolePrefetchEdits(isPrefill) + coldEdits, a);
  exosJobSet + {
    spec+: {
      replicatedJobs: [
        local isPrefill = rj.name == 'prefill';
        local legObj = if isPrefill then prefill else decode;
        local legPort = if isPrefill then 25200 else 25100;
        rj + { template+: { spec+: { template+: { spec+: {
          containers: [
            c
            + (if std.objectHas(c, 'args') then { args: std.map(function(a) inject(isPrefill, a), c.args) } else {})
            + (if exosUseAgentxCache && c.name == 'vllm-pd' then {
                 env: (if std.objectHas(c, 'env') then c.env else []) + exosAgentxCacheEnvList(legObj, legPort),
               } else {})
            for c in rj.template.spec.template.spec.containers
          ],
        } } } } }
        for rj in exosJobSet.spec.replicatedJobs
      ],
    },
  };

assert !(eval.active && cdk.isTpuExos) : 'EVAL_ONLY / RUN_EVAL run on the default cluster: on cdk-tpu-exos the bench comes from exos_vllm';

// q38 annup2mg1 (MXA28-G1HOOK-1 for MIDX-ADOPT-28, 2026-12-12; MAIN APPROVED 06:24:18Z R1) = annup2m d4d1b885 + ONE hook: the G1 block below, copied verbatim
// from q38-recipes-exos19cg1hh2 ...disagg.exos19ws.jsonnet 75e5c9b5 l.3726-3770 with q38xPcJobSet -> exosJobSetTraced (4 hits, the input JobSet), and the
// final expression's Exos branch reading q38xG1JobSet. Q38X_DECODE_ONEJOB unset = exosJobSetTraced unchanged = the annup2m render byte for byte.
// q38x G1 (EX64-G1-BUILD-1; plan G1_BUILD_PLAN_TEXT_v1_LOCKED 709aaff8 s.2): Q38X_DECODE_ONEJOB=true folds decode, decode1 .. decode<n-1>
// into ONE decode replicatedJob with replicas n (1PnD, PDCC-off). Unset ('') = exosJobSetTraced unchanged, so the render is byte-identical.
local q38xG1Var = cdk.var('Q38X_DECODE_ONEJOB', '');
assert q38xG1Var == '' || q38xG1Var == 'true' : "Q38X_DECODE_ONEJOB: must be '' or 'true', got '" + q38xG1Var + "'";
local q38xG1SetIdx(j, entry) = j + { template+: { spec+: { template+: { spec+: { containers: [
  c + (if std.objectHas(c, 'env') then { env: [if e.name == 'PD_DECODE_INDEX' then entry else e for e in c.env] } else {})
  for c in super.containers
] } } } } };
local q38xG1Cnt(x, pat) =
  if std.isString(x) then (std.length(x) - std.length(std.strReplace(x, pat, ''))) / std.length(pat)
  else if std.isArray(x) then std.foldl(function(a, e) a + q38xG1Cnt(e, pat), x, 0)
  else if std.isObject(x) then std.foldl(function(a, f) a + q38xG1Cnt(x[f], pat), std.objectFields(x), 0)
  else 0;
local q38xG1JobSet = if q38xG1Var != 'true' then exosJobSetTraced else
  local rjs = exosJobSetTraced.spec.replicatedJobs;
  local n = decodeReplicas;
  local names = [j.name for j in rjs];
  local want = ['prefill', 'decode'] + ['decode' + i for i in std.range(1, n - 1)];
  // step 1
  assert prefillReplicas == 1 && n >= 2 && n <= 9 : 'Q38X_DECODE_ONEJOB: needs PREFILL_REPLICAS == 1 and 2 <= DECODE_REPLICAS <= 9, got ' + prefillReplicas + ' / ' + n;
  assert names == want : 'Q38X_DECODE_ONEJOB: replicatedJob names ' + std.manifestJson(names) + ' != ' + std.manifestJson(want);
  local dec = rjs[1];
  local idxN = std.length([e for c in dec.template.spec.template.spec.containers for e in std.get(c, 'env', []) if e.name == 'PD_DECODE_INDEX']);
  assert idxN == 1 : 'Q38X_DECODE_ONEJOB: decode must carry exactly 1 PD_DECODE_INDEX env, has ' + idxN;
  // step 2
  local norm(j) = q38xG1SetIdx(j + { name: 'decode' }, { name: 'PD_DECODE_INDEX', value: '0' });
  local bad = [rjs[k].name for k in std.range(2, n) if std.manifestJson(norm(rjs[k])) != std.manifestJson(dec)];
  assert std.length(bad) == 0 : 'Q38X_DECODE_ONEJOB: legs differ from decode beyond name / PD_DECODE_INDEX (PDCC-on?): ' + std.manifestJson(bad);
  // step 3
  local idxRef = { name: 'PD_DECODE_INDEX', valueFrom: { fieldRef: { fieldPath: "metadata.labels['jobset.sigs.k8s.io/job-index']" } } };
  local js3 = exosJobSetTraced + { spec+: { replicatedJobs: [rjs[0], q38xG1SetIdx(dec, idxRef) + { replicas: n }] } };
  // step 4
  local olds = ['-decode' + i + '-0-0.' for i in std.range(1, n - 1)];
  local news = ['-decode-' + i + '-0.' for i in std.range(1, n - 1)];
  local rw(s) = std.foldl(function(acc, k) std.strReplace(acc, olds[k], news[k]), std.range(0, n - 2), s);
  local walk(x) =
    if std.isString(x) then rw(x)
    else if std.isArray(x) then std.map(walk, x)
    else if std.isObject(x) then { [f]: walk(x[f]) for f in std.objectFields(x) }
    else x;
  local oldN = [q38xG1Cnt(js3, p) for p in olds];
  local js4 = walk(js3);
  local newN = [q38xG1Cnt(js4, p) for p in news];
  assert std.length([k for k in std.range(0, n - 2) if oldN[k] < 1 || q38xG1Cnt(js3, news[k]) != 0 || q38xG1Cnt(js4, olds[k]) != 0 || newN[k] != oldN[k]]) == 0 : 'Q38X_DECODE_ONEJOB: hostname rewrite counts wrong: old ' + std.manifestJson(oldN) + ' new ' + std.manifestJson(newN);
  js4;
(if cdk.isTpuExos then q38xG1JobSet else cloudJobSet) + {
  // The prefill leg as configured by this file and its variables, for infx-qwen38-flash-bench
  // (ENGINE=disagg-prefill), which runs it as one offline engine: the PP8 pipeline prefill of
  // j-7a160f28-2fe2-46ac-b1d3 is PIPELINE_PARALLEL_SIZE_PREFILL=8 on both recipes. Hidden, so it
  // never reaches the rendered JobSet. Same fields as infx-qwen38-flash-agentx's `bench`.
  //   - No --kv-transfer-config: there is no decode to pull the pages, and a producer holds each
  //     finished prompt's KV until a pull or TPU_P2P_WAIT_PULL_TIMEOUT. qwen4_exp's config.py
  //     admits a pipeline engine without the connector (TP1 stages, unified pool,
  //     QWEN4_EXP_PACK_COMPRESSED_K=0, no MTP), which is what the leg already runs.
  //   - The Raiden env stays: env_override.py reserves its premapped host buffer from it and
  //     tpu_compiler.py keys compiles on TPU_RAIDEN_TRANSFER_PARALLELISM, so the engine matches the
  //     leg's even with nothing to transfer.
  //   - The PJRT per-execution logging ENABLE_PERFETTO turns on is dropped (millions of lines into
  //     the bench's pod.log, and no trace generator reads it there); BENCH_PJRT_LOGS=true keeps it.
  bench:: {
    local env = serverEnv(prefill),
    local pjrtLogKeys = ['TPU_VMODULE', 'TPU_STDERR_LOG_LEVEL', 'TPU_PJRT_EVENT_TRACE_ENABLE'],
    image: serverImage,
    modelName: modelName,
    serveArgs: std.filter(function(a) !std.startsWith(a, '--kv-transfer-config'), serveArgs(prefill)),
    serverEnv:
      if cdk.boolVar('BENCH_PJRT_LOGS', false) then env
      else { [k]: env[k] for k in std.objectFields(env) if !std.member(pjrtLogKeys, k) },
    // LIBTPU_INIT_ARGS is in the server env here; the bench script only needs a line to run.
    libtpuScript: '# LIBTPU_INIT_ARGS: from the prefill leg env\n',
    gpuMemoryUtilization: prefill.gpuMemoryUtilization,
    maxNumBatchedTokens: prefill.maxNumBatchedTokens,
    attentionBackend: 'CUSTOM',
    dataParallelSize: prefill.dp,
    ckptPvc: if mountPvc then sharedCachePvc else '',
  },
  // The decode leg the same way, for infx-qwen38-flash-bench ENGINE=disagg-decode: its serve
  // args (MTP, prefix caching, max-num-seqs, every DECODE_* knob) and its server env, as one
  // offline engine with no KV connector, so a steady decode bench sees exactly the leg's layout
  // (VLLM_TPU_QSA_MAIN_KV_DCP, QWEN4_EXP_INROW_COMPRESSED_K, ...). Connector-only host knobs
  // (QWEN4_EXP_PD_*) stay in the env and are inert without a connector.
  benchDecode:: {
    local env = serverEnv(decode),
    local pjrtLogKeys = ['TPU_VMODULE', 'TPU_STDERR_LOG_LEVEL', 'TPU_PJRT_EVENT_TRACE_ENABLE'],
    image: serverImage,
    modelName: modelName,
    serveArgs: std.filter(function(a) !std.startsWith(a, '--kv-transfer-config'), serveArgs(decode)),
    serverEnv:
      if cdk.boolVar('BENCH_PJRT_LOGS', false) then env
      else { [k]: env[k] for k in std.objectFields(env) if !std.member(pjrtLogKeys, k) },
    libtpuScript: '# LIBTPU_INIT_ARGS: from the decode leg env\n',
    gpuMemoryUtilization: decode.gpuMemoryUtilization,
    maxNumBatchedTokens: decode.maxNumBatchedTokens,
    attentionBackend: 'CUSTOM',
    dataParallelSize: decode.dp,
    ckptPvc: if mountPvc then sharedCachePvc else '',
    // DECODE_MODEL_PREFETCH on Exos, as the decode leg runs it: the bench starts this downloader
    // before the engine and adds the env, so every rank streams from /dev/shm instead of GCS.
    exosPrefetchSh:: if exosPrefetch(decode) then exosPrefetchStart(decode) else '',
    exosPrefetchEnv:: exosPrefetchEnv(decode),
    exosPrefetchDir:: if exosPrefetch(decode) then exosPrefetchDir(decode) else '',
  },
}
