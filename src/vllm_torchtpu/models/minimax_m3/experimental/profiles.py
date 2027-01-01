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
"""Named MiniMax M3 recipes: profile -> {slot: variants in order of preference}.

Every profile pins every slot of `variants.VARIANTS` (each knob to one named
value). `DEFAULT_PROFILE` is what plain `vllm serve` runs: every knob at the
default the former TPU_MINIMAX_M3_* variable had. Pick another one with
``--additional-config '{"model_plan": {"profile": "<name>"}}'``.

- ``agentx-disagg-prefill`` / ``agentx-disagg-decode``: the prefill and
  decode engines of the AgentX prefill/decode-disaggregated recipe.
- ``agentx-mixed``: the AgentX mixed (non-disaggregated) c32 recipe.
- ``agentx-disagg-decode-r1`` / ``agentx-disagg-prefill-r1``: the PD
  profiles plus the mixed-mode levers that hold at their DCP (`R1_DECODE`,
  `R1_PREFILL`); ``agentx-disagg-decode-r1-dcp4`` adds the levers that need
  at least two DCP groups (TP 8 / DCP 4), ``-dcp4-fused`` also the fused
  DCP-4 decode call.
- ``agentx-disagg-prefill-r1-c`` / ``agentx-disagg-decode-r1-wide-c``: the
  InferenceX-compliant PD pair (`COMPLIANT`): ``-r1`` / ``-r1-wide`` with no
  int8 reduce-scatter and no MSA index reuse.
  ``agentx-disagg-decode-r1-c``: the same for the non-wide ``-r1`` decode.
  ``agentx-disagg-decode-r1-wide-c-dt``: ``-r1-wide-c`` plus the exact D
  step cuts of `DTAIL_DECODE` (q on the vocab shards, wide-page staging DMA).
  ``agentx-disagg-decode-r1-wide-c-dt2``: ``-dt`` plus `DTAIL2_DECODE`
  (verify target logits as per-rank row blocks).
  ``agentx-disagg-decode-r1-wide-c-dt3``: ``-dt2`` plus `DTAIL3_DECODE`
  (bf16 RH all-reduce up to 512 rows).
  ``agentx-disagg-decode-r1-wide-c-dt4``: ``-dt3`` plus `DTAIL4_DECODE`
  (bonus rows as per-rank row blocks, sampled in the rejection sampler).
- ``agentx-disagg-prefill-pp``: the prefill engine as a PP 8 x TP 1
  pipeline (`_pipeline_prefill`).
- ``agentx-disagg-prefill-r1-c-r5`` / ``agentx-disagg-decode-r1-wide-c-dt3-r5``:
  ``-r1-c`` / ``-dt3`` plus the compliant r5 levers (`R5_PREFILL`,
  `R5_DECODE`): no int8 all-reduce / reduce-scatter, no index reuse.
  ``agentx-disagg-decode-r1-wide-c-dt3-r5-psum``: ``-dt3-r5`` with
  ``tp_ar_rh_bf16_rows`` 0 (512-row verify all-reduces on async XLA psum).
  ``agentx-disagg-decode-r1-wide-c-dt3-r5-fp8`` / ``-dt3-r5-psum-fp8``:
  ``-dt3-r5`` / ``-dt3-r5-psum`` with the e4m3 RH wire (``tp_ar_rh_wire``).
  ``agentx-disagg-prefill-r1-c-s2rs`` / ``-s2or`` / ``-s2`` (S2) and
  ``agentx-disagg-prefill-r1-c-r5-rsfp8``: ``-r1-c`` / ``-r1-c-r5`` with
  the e4m3 SP row reduce-scatter (``sp_qrs`` on, ``sp_qrs_payload`` e4m3)
  and / or ``sp_a2a_oproj`` replicate.
  ``agentx-disagg-decode-r1-wide-c-dt3-eq`` / ``-dt3-r5-eq``: ``-dt3`` /
  ``-dt3-r5`` with ``dcp_early_q_gather`` 1 (the DCP query all-gather
  issued ahead of the scoring op; same bits).
- ``agentx-disagg-decode-ddp3`` / ``agentx-disagg-decode-s18c2``: the D
  engines of the DDP3 and s18c2 decode recipes, as the decode tree ran them
  (`D_DECODE_RECIPE`, `D_DECODE_DEFAULTS`, `D_DECODE_ALWAYS`; recipe-side
  settings in the comment there: TPU_RAIDEN_STAGE3_WIRE_DMA, offload
  store_policy, spec verify defaults).

The agentx profiles hold the values those recipes set
(tests/models/minimax_m3/experimental/test_profile_recipes.py checks them);
their shared (non-MiniMax) environment variables stay in the recipes.
"""

DEFAULT_PROFILE = "default"

PROFILES: dict[str, dict[str, tuple[str, ...]]] = {
    "default": {
        "model": ("msa_sparse",),
        "draft": ("dspark",),
        "dcp4_fused_decode_max_tokens": ("0",),
        "dcp_candidates_slots": ("0",),
        "dcp_early_q_gather": ("0",),
        "dcp_exchange_async": ("off",),
        "dcp_exchange_direct": ("off",),
        "dcp_exchange_in_flight": ("8",),
        "dcp_exchange_sc": ("none",),
        "dcp_exchange_scales": ("off",),
        "dcp_fused_decode_max_tokens": ("0",),
        "dcp_fused_decode_opt": ("none",),
        "dcp_fused_decode_reuse": ("off",),
        "dcp_heads_fold_bf16": ("off",),
        "dcp_heads_fold_max_tokens": ("0",),
        "dcp_heads_merge_a2a_max_tokens": ("0",),
        "dcp_hp_decode_buckets": ("none",),
        "dcp_hp_decode_merge_a2a": ("off",),
        "dcp_hp_prefill_config": ("none",),
        "dcp_hp_round_factor": ("1",),
        "dcp_hp_round_ladder": ("none",),
        "dcp_hp_row_split": ("off",),
        "dcp_kv_gather_head_major": ("off",),
        "dcp_lse_planes": ("off",),
        "dcp_merge_a2a_max_tokens": ("0",),
        "dcp_merge_kernel_min_candidates": ("64",),
        "dcp_merge_lane_select": ("off",),
        "dcp_qcand_gather_max_tokens": ("0",),
        "decode_glue_k25": ("none",),
        "dspark_context_kv_cat": ("off",),
        "dspark_vp_q": ("off",),
        "raiden_wide_page_dma": ("off",),
        "spec_verify_logit_rows": ("off",),
        "spec_verify_bonus_rows": ("off",),
        "spec_verify_row_scoped_logits": ("off",),
        "sampler_mask_row_chunk": ("0",),
        "tp_ar_rh_bf16_rows": ("0",),
        "tp_ar_rh_wire": ("bf16",),
        "tp_ar_small_path": ("off",),
        "staging_fused_unpack": ("off",),
        "staging_fused_pack": ("off",),
        "dspark_one_kv_write": ("off",),
        "ffn_ag_pieces": ("1",),
        "ffn_ag_pieces_min_tokens": ("8192",),
        "fp8_cast_in_torch": ("off",),
        "fp8_cast_min_rows": ("0",),
        "fp8_cast_norm": ("off",),
        "fp8_cast_skip": ("shared_experts.gate_up_proj",),
        "fp8_draft_linears": ("off",),
        "fp8_linears": ("on",),
        "fp8_split_bf16": ("off",),
        "fp8_split_max_rows": ("0",),
        "fp8_split_min_rows": ("0",),
        "fp8_split_qkv_vmem": ("off",),
        "fp8_split_vmem_linears": ("none",),
        "fp8_w8a8_max_rows": ("0",),
        "fp8_w8a8_min_rows": ("0",),
        "fused_residual_ar": ("0",),
        "fused_residual_ar_e4m3": ("off",),
        "fused_residual_ar_fold": ("off",),
        "fused_residual_ar_qkv": ("off",),
        "fused_residual_ar_selftest_nonflat_tol": ("off",),
        "hp_exchange_overlap_indexer": ("off",),
        "index_fold_opt": ("none",),
        "indexer_col_lookup": ("off",),
        "indexer_decode_k21": ("none",),
        "indexer_decode_opt": ("none",),
        "indexer_k20": ("none",),
        "indexer_tile_clip": ("off",),
        "indexer_prescaled_keys": ("0",),
        "indexer_fp8_scores": ("0",),
        "indexer_fused_picks": ("off",),
        "indexer_large_pages_per_step": ("32",),
        "indexer_prefill_opt": ("none",),
        "indexer_v2": ("0",),
        "k29_glue": ("none",),
        "kv4_indexer_large_block_q": ("0",),
        "kv4_shared_scales": ("off",),
        "mega_moe_max_tokens": ("0",),
        "mega_moe_opts": ("none",),
        "msa_decode_one_call": ("0",),
        "msa_decode_opt": ("none",),
        "msa_decode_work_list_kernel": ("0",),
        "msa_fp4_write_rot_min_tokens": ("0",),
        "msa_index_reuse_decode": ("none",),
        "msa_index_split_max_tokens": ("0",),
        "msa_index_split_min_tokens": ("0",),
        "msa_local_kv_heads": ("off",),
        "msa_local_heads_glue": ("off",),
        "msa_local_heads_pairs_merge": ("off",),
        "nvfp4_dense": ("off",),
        "nvfp4_dense_linears": ("gate_up_proj,down_proj",),
        "nvfp4_dense_max_rows": ("0",),
        "nvfp4_dense_split": ("0",),
        "msa_max_free": ("off",),
        "msa_max_free_bound": ("75.0",),
        "msa_mxu_mask": ("off",),
        "msa_page_cache_sort": ("none",),
        "msa_page_cache_widths": ("none",),
        "msa_prefill_adaptive": ("none",),
        "msa_prefill_block_q": ("0",),
        "msa_prefill_fp8_opt": ("none",),
        "msa_prefill_k1": ("0",),
        "msa_prefill_k16": ("0",),
        "msa_prefill_k19": ("0",),
        "msa_prefill_k23": ("0",),
        "msa_prefill_k27": ("0",),
        "msa_prefill_page_cache": ("0",),
        "msa_prefill_page_cache_bf16": ("0",),
        "msa_prefill_page_cache_tile_pages": ("32",),
        "msa_prefill_pages_per_step": ("0",),
        "msa_prefill_pairs": ("0.0",),
        "msa_prefill_precision": ("none",),
        "msa_prefill_row_split": ("1",),
        "msa_prefill_width12": ("0",),
        "msa_prefill_widths": ("none",),
        "msa_write_runs_in_kernel_max_tokens": ("0",),
        "msa_wide_decode_max_tokens": ("0",),
        "norm_weight_hoist": ("off",),
        "pp_draft_kv_head_major": ("off",),
        "pp_register_ahead": ("off",),
        "pp_packed_staging_slots": ("1",),
        "pp_stage3_max_inflight_sends": ("0",),
        "pp_stage3_pack_after_forward": ("off",),
        "pp_dspark_handoff_async": ("off",),
        "pp_stage3_staging_lease_blocks": ("0",),
        "pp_stage3_pull_chunk_tokens": ("0",),
        "pp_ring_extra_steps": ("0",),
        "pp_max_long_running": ("0",),
        "pp_long_prompt_tokens": ("8192",),
        "page_table_smem_kib": ("0",),
        "stage3_pull_inflight_mib": ("0",),
        "pp_stage3_register_async": ("off",),
        "pp_stage3_register_workers": ("0",),
        "pp_stage3_pack_sync_deferred": ("off",),
        "pp_stage3_async_cleanup": ("off",),
        "pp_stage3_chunk_staging": ("0",),
        "staging_sched_finish": ("off",),
        "pp_draft_kv_window": ("0",),
        "pp_dspark_carry": ("off",),
        "pp_layer_partition": ("none",),
        "pt16": ("off",),
        "qk_norm_rope_block_tokens": ("0",),
        "shared_in_combine": ("off",),
        "shared_in_combine_min_tokens": ("4096",),
        "sp_a2a_e4m3": ("off",),
        "sp_a2a_oproj": ("off",),
        "sp_attn_pieces": ("off",),
        "sp_dense_ffn_per_piece": ("off",),
        "sp_e4m3_qkv": ("off",),
        "sp_e4m3_shared": ("off",),
        "sp_route_before_gather": ("off",),
        "local_e4m3_rows": ("off",),
        "k25_fold_max_rows": ("512",),
        "dcp_merge_whole_tiles": ("off",),
        "msa_work_list_max_tiles": ("128",),
        "msa_whole_page_copy": ("off",),
        "hp_skip_empty_decode_rows": ("off",),
        "qk_norm_rope_large_block": ("off",),
        "msa_decode_pair4": ("off",),
        "msa_decode_pair_widths": ("off",),
        "dcp_tile_picks": ("off",),
        "decode_q_prerotate": ("off",),
        "pp_prefill_q_prerotate": ("off",),
        "msa_decode_q_in_hbm": ("off",),
        "idx_prefill_picks_v2": ("off",),
        "sc_exchange_sched_group": ("off",),
        "msa_fp4_window_write": ("off",),
        "msa_prefill_pairs_v2": ("off",),
        "msa_prefill_pairs_unpack_hoist": ("off",),
        "msa_prefill_pairs_always": ("off",),
        "msa_pairs_fused_epilogue": ("off",),
        "msa_pairs_mask": ("off",),
        "moe_route_plan": ("off",),
        "moe_fold_partial_tiles": ("off",),
        "moe_fold_windows": ("off",),
        "moe_fold_untiled_all": ("off",),
        "moe_fold_small_buckets": ("off",),
        "moe_fold_dense_permute": ("off",),
        "sp_kv_first_min_tokens": ("0",),
        "sp_ffn_gather_pieces": ("on",),
        "sp_ffn_pieces": ("1",),
        "sp_ffn_pieces_min_tokens": ("4096",),
        "sp_fp8_attn_gather": ("off",),
        "sp_fp8_gather": ("off",),
        "sp_fused_norm": ("off",),
        "sp_hier_rs": ("off",),
        "sp_hier_rs_min_tokens": ("8192",),
        "sp_min_tokens": ("4096",),
        "sp_mode": ("off",),
        "sp_qrs": ("off",),
        "sp_qrs_min_tokens": ("2048",),
        "sp_qrs_parts": ("2",),
        "sp_qrs_payload": ("int8",),
        "sp_quant_pallas": ("off",),
        # D-lineage knobs (pd-main merge).
        "msa_decode_pair8": ("off",),
        "msa_decode_pv1": ("off",),
        "msa_work_list_v2": ("off",),
        "msa_decode_packed_ids": ("off",),
        "msa_decode_qk8_min_tokens": ("0",),
        "indexer_prefill_glue": ("none",),
        "dcp_stream_candidates": ("off",),
        "dcp_prefill_keys": ("off",),
        "dcp_merge_small_tiles": ("off",),
        "dcp_merge_net": ("off",),
        "msa_decode_pair_lean": ("off",),
        "dcp_heads_merge_rh_max_tokens": ("0",),
        "dcp_heads_merge_rh_i8_min_tokens": ("0",),
        "dcp_heads_merge_rh_cost_estimate": ("off",),
        "dcp_fused_comms": ("none",),
        "dcp_cand_exchange": ("none",),
        "dcp_q_gather_fp8": ("none",),
        "dcp_q_after_kv": ("off",),
        "dcp_lse_free_merge": ("off",),
        "dcp_hp_cand_words": ("off",),
        "dcp_hp_run_split_keys": ("off",),
        "dcp_q_send_exchange": ("off",),
        "dcp_hp_landed": ("off",),
        "dcp_hp_pairs_plan_ahead": ("off",),
        "msa_prefill_pairs_v3": ("off",),
        "dcp_pallas_gather": ("none",),
        "dcp_kv_owner_write": ("none",),
        "dcp_group_kv_proj": ("off",),
        "ar_norm_max_rows": ("0",),
        "ar_norm_min_rows": ("64",),
        "ar_norm_cost_estimate": ("off",),
        "ar_norm_o_proj": ("off",),
        "ar_norm_qkv": ("off",),
        "ar_norm_qkv_min_rows": ("256",),
        "ar_norm_qkv_max_rows": ("320",),
        "combine_rs": ("off",),
        "combine_rs_parts": ("4",),
        "dcp_gather_partners_min_bytes": ("0",),
        "fp8_widen_linears": ("none",),
        "fp8_widen_row_split": ("off",),
        "dcp_cand_q_one_gather": ("off",),
        "tp_ar_oneshot_rows": ("none",),
        "tp_ar_cost_estimate": ("off",),
        "pallas_cost_hint": ("none",),
        "pallas_cost_hint_rows": ("none",),
        "xla_dedup_min_bundles": ("none",),
        "xla_bucket_options": ("none",),
        "moe_fold_compact": ("none",),
        "moe_replica_assign_cost": ("off",),
        "sampler_topp_row_chunk": ("0",),
        "sampler_topp_search_probes": ("0",),
        "dcp_send_merge": ("none",),
        "dcp_send_merge_pairs": ("none",),
        "dcp_send_merge_tight_vmem": ("1-512",),
        "dcp_send_merge_pair_defer": ("none",),
        "dcp_send_merge_pair_send_first": ("none",),
        "dcp_send_merge_pair_early": ("none",),
        "dcp_send_merge_pair_chunks": ("none",),
        "dcp_send_merge_order_select": ("none",),
        "msa_decode_small_sets": ("none",),
        "msa_decode_small_sets_lean": ("none",),
        "msa_decode_whole_sets_min_tokens": ("256",),
        "msa_decode_work_list_in_call": ("none",),
        "fused_residual_ar_rh_epilogue": ("off",),
        "kv4_gather_min_tokens": ("0",),
        "moe_rs_pieces": ("1",),
        "moe_rs_pieces_min_tokens": ("8192",),
        "route_before_gather": ("off",),
        "router_weight_bf16": ("off",),
        "sp_ag_qkv_min_tokens": ("0",),
        "sp_fp4_gather": ("off",),
        "sp_gather_words": ("off",),
        "sp_oproj_exchange_min_tokens": ("0",),
        "sp_oproj_exchange_quant": ("off",),
        "sp_pingpong": ("1",),
        "sp_pingpong_min_tokens": ("8192",),
    },
    "agentx-disagg-prefill": {
        "model": ("msa_sparse",),
        "draft": ("dspark",),
        "dcp4_fused_decode_max_tokens": ("0",),
        "dcp_candidates_slots": ("6",),
        "dcp_early_q_gather": ("0",),
        "dcp_exchange_async": ("on",),
        "dcp_exchange_direct": ("off",),
        "dcp_exchange_in_flight": ("8",),
        "dcp_exchange_sc": ("2",),
        "dcp_exchange_scales": ("on",),
        "dcp_fused_decode_max_tokens": ("0",),
        "dcp_fused_decode_opt": ("none",),
        "dcp_fused_decode_reuse": ("off",),
        "dcp_heads_fold_bf16": ("off",),
        "dcp_heads_fold_max_tokens": ("0",),
        "dcp_heads_merge_a2a_max_tokens": ("0",),
        "dcp_hp_decode_buckets": ("8",),
        "dcp_hp_decode_merge_a2a": ("on",),
        "dcp_hp_prefill_config": ("8:64::1024",),
        "dcp_hp_round_factor": ("2",),
        "dcp_hp_round_ladder": ("none",),
        "dcp_hp_row_split": ("on",),
        "dcp_kv_gather_head_major": ("off",),
        "dcp_lse_planes": ("off",),
        "dcp_merge_a2a_max_tokens": ("0",),
        "dcp_merge_kernel_min_candidates": ("64",),
        "dcp_merge_lane_select": ("off",),
        "dcp_qcand_gather_max_tokens": ("0",),
        "decode_glue_k25": ("fold",),
        "dspark_context_kv_cat": ("on",),
        "dspark_vp_q": ("off",),
        "raiden_wide_page_dma": ("off",),
        "spec_verify_logit_rows": ("off",),
        "spec_verify_bonus_rows": ("off",),
        "spec_verify_row_scoped_logits": ("off",),
        "sampler_mask_row_chunk": ("0",),
        "tp_ar_rh_bf16_rows": ("0",),
        "tp_ar_rh_wire": ("bf16",),
        "tp_ar_small_path": ("off",),
        "staging_fused_unpack": ("off",),
        "staging_fused_pack": ("off",),
        "dspark_one_kv_write": ("on",),
        "ffn_ag_pieces": ("1",),
        "ffn_ag_pieces_min_tokens": ("8192",),
        "fp8_cast_in_torch": ("off",),
        "fp8_cast_min_rows": ("0",),
        "fp8_cast_norm": ("off",),
        "fp8_cast_skip": ("shared_experts.gate_up_proj",),
        "fp8_draft_linears": ("off",),
        "fp8_linears": ("on",),
        "fp8_split_bf16": ("on",),
        "fp8_split_max_rows": ("96",),
        "fp8_split_min_rows": ("0",),
        "fp8_split_qkv_vmem": ("off",),
        "fp8_split_vmem_linears": ("none",),
        "fp8_w8a8_max_rows": ("0",),
        "fp8_w8a8_min_rows": ("0",),
        "fused_residual_ar": ("0",),
        "fused_residual_ar_e4m3": ("off",),
        "fused_residual_ar_fold": ("off",),
        "fused_residual_ar_qkv": ("off",),
        "fused_residual_ar_selftest_nonflat_tol": ("off",),
        "hp_exchange_overlap_indexer": ("on",),
        "index_fold_opt": ("gather+compose+lookup",),
        "indexer_col_lookup": ("on",),
        "indexer_decode_k21": ("cw",),
        "indexer_decode_opt": ("noclamp+defer+lanes",),
        "indexer_k20": ("ds+fb",),
        "indexer_tile_clip": ("off",),
        "indexer_prescaled_keys": ("0",),
        "indexer_fp8_scores": ("0",),
        "indexer_fused_picks": ("off",),
        "indexer_large_pages_per_step": ("64",),
        "indexer_prefill_opt": ("unpair+chunk16",),
        "indexer_v2": ("0",),
        "k29_glue": ("none",),
        "kv4_indexer_large_block_q": ("1024",),
        "kv4_shared_scales": ("on",),
        "mega_moe_max_tokens": ("0",),
        "mega_moe_opts": ("none",),
        "msa_decode_one_call": ("1",),
        "msa_decode_opt": ("pair+rows",),
        "msa_decode_work_list_kernel": ("1",),
        "msa_fp4_write_rot_min_tokens": ("0",),
        "msa_index_reuse_decode": ("2",),
        "msa_index_split_max_tokens": ("0",),
        "msa_index_split_min_tokens": ("0",),
        "msa_local_kv_heads": ("off",),
        "msa_local_heads_glue": ("off",),
        "msa_local_heads_pairs_merge": ("off",),
        "nvfp4_dense": ("off",),
        "nvfp4_dense_linears": ("gate_up_proj,down_proj",),
        "nvfp4_dense_max_rows": ("0",),
        "nvfp4_dense_split": ("0",),
        "msa_max_free": ("on",),
        "msa_max_free_bound": ("77.0",),
        "msa_mxu_mask": ("on",),
        "msa_page_cache_sort": ("packed",),
        "msa_page_cache_widths": ("none",),
        "msa_prefill_adaptive": ("none",),
        "msa_prefill_block_q": ("32",),
        "msa_prefill_fp8_opt": ("none",),
        "msa_prefill_k1": ("split16+w56",),
        "msa_prefill_k16": ("1",),
        "msa_prefill_k19": ("1",),
        "msa_prefill_k23": ("srt64+rot",),
        "msa_prefill_k27": ("0",),
        "msa_prefill_page_cache": ("512",),
        "msa_prefill_page_cache_bf16": ("0",),
        "msa_prefill_page_cache_tile_pages": ("192",),
        "msa_prefill_pages_per_step": ("16",),
        "msa_prefill_pairs": ("3.5",),
        "msa_prefill_precision": ("qk8",),
        "msa_prefill_row_split": ("1",),
        "msa_prefill_width12": ("0",),
        "msa_prefill_widths": ("2/4/6/8/12",),
        "msa_write_runs_in_kernel_max_tokens": ("512",),
        "msa_wide_decode_max_tokens": ("0",),
        "norm_weight_hoist": ("on",),
        "pp_draft_kv_head_major": ("off",),
        "pp_register_ahead": ("off",),
        "pp_packed_staging_slots": ("1",),
        "pp_stage3_max_inflight_sends": ("0",),
        "pp_stage3_pack_after_forward": ("off",),
        "pp_dspark_handoff_async": ("off",),
        "pp_stage3_staging_lease_blocks": ("0",),
        "pp_stage3_pull_chunk_tokens": ("0",),
        "pp_ring_extra_steps": ("0",),
        "pp_max_long_running": ("0",),
        "pp_long_prompt_tokens": ("8192",),
        "page_table_smem_kib": ("0",),
        "stage3_pull_inflight_mib": ("0",),
        "pp_stage3_register_async": ("off",),
        "pp_stage3_register_workers": ("0",),
        "pp_stage3_pack_sync_deferred": ("off",),
        "pp_stage3_async_cleanup": ("off",),
        "pp_stage3_chunk_staging": ("0",),
        "staging_sched_finish": ("off",),
        "pp_draft_kv_window": ("0",),
        "pp_dspark_carry": ("off",),
        "pp_layer_partition": ("none",),
        "pt16": ("on",),
        "qk_norm_rope_block_tokens": ("0",),
        "shared_in_combine": ("on",),
        "shared_in_combine_min_tokens": ("4096",),
        "sp_a2a_e4m3": ("on",),
        "sp_a2a_oproj": ("gather",),
        "sp_attn_pieces": ("off",),
        "sp_dense_ffn_per_piece": ("off",),
        "sp_e4m3_qkv": ("on",),
        "sp_e4m3_shared": ("on",),
        "sp_route_before_gather": ("off",),
        "local_e4m3_rows": ("off",),
        "k25_fold_max_rows": ("512",),
        "dcp_merge_whole_tiles": ("off",),
        "msa_work_list_max_tiles": ("128",),
        "msa_whole_page_copy": ("off",),
        "hp_skip_empty_decode_rows": ("off",),
        "qk_norm_rope_large_block": ("off",),
        "msa_decode_pair4": ("off",),
        "msa_decode_pair_widths": ("off",),
        "dcp_tile_picks": ("off",),
        "decode_q_prerotate": ("off",),
        "pp_prefill_q_prerotate": ("off",),
        "msa_decode_q_in_hbm": ("off",),
        "idx_prefill_picks_v2": ("off",),
        "sc_exchange_sched_group": ("off",),
        "msa_fp4_window_write": ("off",),
        "msa_prefill_pairs_v2": ("off",),
        "msa_prefill_pairs_unpack_hoist": ("off",),
        "msa_prefill_pairs_always": ("off",),
        "msa_pairs_fused_epilogue": ("off",),
        "msa_pairs_mask": ("off",),
        "moe_route_plan": ("off",),
        "moe_fold_partial_tiles": ("off",),
        "moe_fold_windows": ("off",),
        "moe_fold_untiled_all": ("off",),
        "moe_fold_small_buckets": ("off",),
        "moe_fold_dense_permute": ("off",),
        "sp_kv_first_min_tokens": ("0",),
        "sp_ffn_gather_pieces": ("on",),
        "sp_ffn_pieces": ("1",),
        "sp_ffn_pieces_min_tokens": ("4096",),
        "sp_fp8_attn_gather": ("on",),
        "sp_fp8_gather": ("on",),
        "sp_fused_norm": ("on",),
        "sp_hier_rs": ("off",),
        "sp_hier_rs_min_tokens": ("8192",),
        "sp_min_tokens": ("1024",),
        "sp_mode": ("full",),
        "sp_qrs": ("on",),
        "sp_qrs_min_tokens": ("4096",),
        "sp_qrs_parts": ("4",),
        "sp_qrs_payload": ("int8",),
        "sp_quant_pallas": ("2k",),
        # D-lineage knobs (pd-main merge).
        "msa_decode_pair8": ("off",),
        "msa_decode_pv1": ("off",),
        "msa_work_list_v2": ("off",),
        "msa_decode_packed_ids": ("off",),
        "msa_decode_qk8_min_tokens": ("0",),
        "indexer_prefill_glue": ("none",),
        "dcp_stream_candidates": ("off",),
        "dcp_prefill_keys": ("off",),
        "dcp_merge_small_tiles": ("off",),
        "dcp_merge_net": ("off",),
        "msa_decode_pair_lean": ("off",),
        "dcp_heads_merge_rh_max_tokens": ("0",),
        "dcp_heads_merge_rh_i8_min_tokens": ("0",),
        "dcp_heads_merge_rh_cost_estimate": ("off",),
        "dcp_fused_comms": ("none",),
        "dcp_cand_exchange": ("none",),
        "dcp_q_gather_fp8": ("none",),
        "dcp_q_after_kv": ("off",),
        "dcp_lse_free_merge": ("off",),
        "dcp_hp_cand_words": ("off",),
        "dcp_hp_run_split_keys": ("off",),
        "dcp_q_send_exchange": ("off",),
        "dcp_hp_landed": ("off",),
        "dcp_hp_pairs_plan_ahead": ("off",),
        "msa_prefill_pairs_v3": ("off",),
        "dcp_pallas_gather": ("none",),
        "dcp_kv_owner_write": ("none",),
        "dcp_group_kv_proj": ("off",),
        "ar_norm_max_rows": ("0",),
        "ar_norm_min_rows": ("64",),
        "ar_norm_cost_estimate": ("off",),
        "ar_norm_o_proj": ("off",),
        "ar_norm_qkv": ("off",),
        "ar_norm_qkv_min_rows": ("256",),
        "ar_norm_qkv_max_rows": ("320",),
        "combine_rs": ("off",),
        "combine_rs_parts": ("4",),
        "dcp_gather_partners_min_bytes": ("0",),
        "fp8_widen_linears": ("none",),
        "fp8_widen_row_split": ("off",),
        "dcp_cand_q_one_gather": ("off",),
        "tp_ar_oneshot_rows": ("none",),
        "tp_ar_cost_estimate": ("off",),
        "pallas_cost_hint": ("none",),
        "pallas_cost_hint_rows": ("none",),
        "xla_dedup_min_bundles": ("none",),
        "xla_bucket_options": ("none",),
        "moe_fold_compact": ("none",),
        "moe_replica_assign_cost": ("off",),
        "sampler_topp_row_chunk": ("0",),
        "sampler_topp_search_probes": ("0",),
        "dcp_send_merge": ("none",),
        "dcp_send_merge_pairs": ("none",),
        "dcp_send_merge_tight_vmem": ("1-512",),
        "dcp_send_merge_pair_defer": ("none",),
        "dcp_send_merge_pair_send_first": ("none",),
        "dcp_send_merge_pair_early": ("none",),
        "dcp_send_merge_pair_chunks": ("none",),
        "dcp_send_merge_order_select": ("none",),
        "msa_decode_small_sets": ("none",),
        "msa_decode_small_sets_lean": ("none",),
        "msa_decode_whole_sets_min_tokens": ("256",),
        "msa_decode_work_list_in_call": ("none",),
        "fused_residual_ar_rh_epilogue": ("off",),
        "kv4_gather_min_tokens": ("0",),
        "moe_rs_pieces": ("1",),
        "moe_rs_pieces_min_tokens": ("8192",),
        "route_before_gather": ("off",),
        "router_weight_bf16": ("off",),
        "sp_ag_qkv_min_tokens": ("0",),
        "sp_fp4_gather": ("off",),
        "sp_gather_words": ("off",),
        "sp_oproj_exchange_min_tokens": ("0",),
        "sp_oproj_exchange_quant": ("off",),
        "sp_pingpong": ("1",),
        "sp_pingpong_min_tokens": ("8192",),
    },
    "agentx-disagg-decode": {
        "model": ("msa_sparse",),
        "draft": ("dspark",),
        "dcp4_fused_decode_max_tokens": ("0",),
        "dcp_candidates_slots": ("6",),
        "dcp_early_q_gather": ("0",),
        "dcp_exchange_async": ("on",),
        "dcp_exchange_direct": ("off",),
        "dcp_exchange_in_flight": ("8",),
        "dcp_exchange_sc": ("2",),
        "dcp_exchange_scales": ("on",),
        "dcp_fused_decode_max_tokens": ("0",),
        "dcp_fused_decode_opt": ("none",),
        "dcp_fused_decode_reuse": ("off",),
        "dcp_heads_fold_bf16": ("off",),
        "dcp_heads_fold_max_tokens": ("0",),
        "dcp_heads_merge_a2a_max_tokens": ("0",),
        "dcp_hp_decode_buckets": ("none",),
        "dcp_hp_decode_merge_a2a": ("on",),
        "dcp_hp_prefill_config": ("8:64::1024",),
        "dcp_hp_round_factor": ("2",),
        "dcp_hp_round_ladder": ("none",),
        "dcp_hp_row_split": ("on",),
        "dcp_kv_gather_head_major": ("off",),
        "dcp_lse_planes": ("off",),
        "dcp_merge_a2a_max_tokens": ("0",),
        "dcp_merge_kernel_min_candidates": ("64",),
        "dcp_merge_lane_select": ("off",),
        "dcp_qcand_gather_max_tokens": ("0",),
        "decode_glue_k25": ("fold",),
        "dspark_context_kv_cat": ("on",),
        "dspark_vp_q": ("off",),
        "raiden_wide_page_dma": ("off",),
        "spec_verify_logit_rows": ("off",),
        "spec_verify_bonus_rows": ("off",),
        "spec_verify_row_scoped_logits": ("off",),
        "sampler_mask_row_chunk": ("0",),
        "tp_ar_rh_bf16_rows": ("0",),
        "tp_ar_rh_wire": ("bf16",),
        "tp_ar_small_path": ("off",),
        "staging_fused_unpack": ("off",),
        "staging_fused_pack": ("off",),
        "dspark_one_kv_write": ("on",),
        "ffn_ag_pieces": ("1",),
        "ffn_ag_pieces_min_tokens": ("8192",),
        "fp8_cast_in_torch": ("off",),
        "fp8_cast_min_rows": ("0",),
        "fp8_cast_norm": ("off",),
        "fp8_cast_skip": ("shared_experts.gate_up_proj",),
        "fp8_draft_linears": ("off",),
        "fp8_linears": ("on",),
        "fp8_split_bf16": ("on",),
        "fp8_split_max_rows": ("96",),
        "fp8_split_min_rows": ("0",),
        "fp8_split_qkv_vmem": ("off",),
        "fp8_split_vmem_linears": ("none",),
        "fp8_w8a8_max_rows": ("0",),
        "fp8_w8a8_min_rows": ("0",),
        "fused_residual_ar": ("0",),
        "fused_residual_ar_e4m3": ("off",),
        "fused_residual_ar_fold": ("off",),
        "fused_residual_ar_qkv": ("off",),
        "fused_residual_ar_selftest_nonflat_tol": ("off",),
        "hp_exchange_overlap_indexer": ("on",),
        "index_fold_opt": ("gather+compose+lookup",),
        "indexer_col_lookup": ("on",),
        "indexer_decode_k21": ("cw",),
        "indexer_decode_opt": ("noclamp+defer+lanes",),
        "indexer_k20": ("ds+fb",),
        "indexer_tile_clip": ("off",),
        "indexer_prescaled_keys": ("0",),
        "indexer_fp8_scores": ("0",),
        "indexer_fused_picks": ("off",),
        "indexer_large_pages_per_step": ("64",),
        "indexer_prefill_opt": ("unpair+chunk16",),
        "indexer_v2": ("0",),
        "k29_glue": ("none",),
        "kv4_indexer_large_block_q": ("1024",),
        "kv4_shared_scales": ("on",),
        "mega_moe_max_tokens": ("0",),
        "mega_moe_opts": ("none",),
        "msa_decode_one_call": ("1",),
        "msa_decode_opt": ("pair+rows",),
        "msa_decode_work_list_kernel": ("1",),
        "msa_fp4_write_rot_min_tokens": ("0",),
        "msa_index_reuse_decode": ("2",),
        "msa_index_split_max_tokens": ("0",),
        "msa_index_split_min_tokens": ("0",),
        "msa_local_kv_heads": ("off",),
        "msa_local_heads_glue": ("off",),
        "msa_local_heads_pairs_merge": ("off",),
        "nvfp4_dense": ("off",),
        "nvfp4_dense_linears": ("gate_up_proj,down_proj",),
        "nvfp4_dense_max_rows": ("0",),
        "nvfp4_dense_split": ("0",),
        "msa_max_free": ("on",),
        "msa_max_free_bound": ("77.0",),
        "msa_mxu_mask": ("on",),
        "msa_page_cache_sort": ("packed",),
        "msa_page_cache_widths": ("none",),
        "msa_prefill_adaptive": ("none",),
        "msa_prefill_block_q": ("32",),
        "msa_prefill_fp8_opt": ("none",),
        "msa_prefill_k1": ("split16+w56",),
        "msa_prefill_k16": ("1",),
        "msa_prefill_k19": ("1",),
        "msa_prefill_k23": ("srt64+rot",),
        "msa_prefill_k27": ("0",),
        "msa_prefill_page_cache": ("512",),
        "msa_prefill_page_cache_bf16": ("0",),
        "msa_prefill_page_cache_tile_pages": ("192",),
        "msa_prefill_pages_per_step": ("16",),
        "msa_prefill_pairs": ("3.5",),
        "msa_prefill_precision": ("qk8",),
        "msa_prefill_row_split": ("1",),
        "msa_prefill_width12": ("0",),
        "msa_prefill_widths": ("2/4/6/8/12",),
        "msa_write_runs_in_kernel_max_tokens": ("512",),
        "msa_wide_decode_max_tokens": ("0",),
        "norm_weight_hoist": ("on",),
        "pp_draft_kv_head_major": ("off",),
        "pp_register_ahead": ("off",),
        "pp_packed_staging_slots": ("1",),
        "pp_stage3_max_inflight_sends": ("0",),
        "pp_stage3_pack_after_forward": ("off",),
        "pp_dspark_handoff_async": ("off",),
        "pp_stage3_staging_lease_blocks": ("0",),
        "pp_stage3_pull_chunk_tokens": ("0",),
        "pp_ring_extra_steps": ("0",),
        "pp_max_long_running": ("0",),
        "pp_long_prompt_tokens": ("8192",),
        "page_table_smem_kib": ("0",),
        "stage3_pull_inflight_mib": ("0",),
        "pp_stage3_register_async": ("off",),
        "pp_stage3_register_workers": ("0",),
        "pp_stage3_pack_sync_deferred": ("off",),
        "pp_stage3_async_cleanup": ("off",),
        "pp_stage3_chunk_staging": ("0",),
        "staging_sched_finish": ("off",),
        "pp_draft_kv_window": ("0",),
        "pp_dspark_carry": ("off",),
        "pp_layer_partition": ("none",),
        "pt16": ("on",),
        "qk_norm_rope_block_tokens": ("0",),
        "shared_in_combine": ("on",),
        "shared_in_combine_min_tokens": ("4096",),
        "sp_a2a_e4m3": ("on",),
        "sp_a2a_oproj": ("gather",),
        "sp_attn_pieces": ("off",),
        "sp_dense_ffn_per_piece": ("off",),
        "sp_e4m3_qkv": ("on",),
        "sp_e4m3_shared": ("on",),
        "sp_route_before_gather": ("off",),
        "local_e4m3_rows": ("off",),
        "k25_fold_max_rows": ("512",),
        "dcp_merge_whole_tiles": ("off",),
        "msa_work_list_max_tiles": ("128",),
        "msa_whole_page_copy": ("off",),
        "hp_skip_empty_decode_rows": ("off",),
        "qk_norm_rope_large_block": ("off",),
        "msa_decode_pair4": ("off",),
        "msa_decode_pair_widths": ("off",),
        "dcp_tile_picks": ("off",),
        "decode_q_prerotate": ("off",),
        "pp_prefill_q_prerotate": ("off",),
        "msa_decode_q_in_hbm": ("off",),
        "idx_prefill_picks_v2": ("off",),
        "sc_exchange_sched_group": ("off",),
        "msa_fp4_window_write": ("off",),
        "msa_prefill_pairs_v2": ("off",),
        "msa_prefill_pairs_unpack_hoist": ("off",),
        "msa_prefill_pairs_always": ("off",),
        "msa_pairs_fused_epilogue": ("off",),
        "msa_pairs_mask": ("off",),
        "moe_route_plan": ("off",),
        "moe_fold_partial_tiles": ("off",),
        "moe_fold_windows": ("off",),
        "moe_fold_untiled_all": ("off",),
        "moe_fold_small_buckets": ("off",),
        "moe_fold_dense_permute": ("off",),
        "sp_kv_first_min_tokens": ("0",),
        "sp_ffn_gather_pieces": ("on",),
        "sp_ffn_pieces": ("1",),
        "sp_ffn_pieces_min_tokens": ("4096",),
        "sp_fp8_attn_gather": ("on",),
        "sp_fp8_gather": ("on",),
        "sp_fused_norm": ("on",),
        "sp_hier_rs": ("off",),
        "sp_hier_rs_min_tokens": ("8192",),
        "sp_min_tokens": ("1024",),
        "sp_mode": ("full",),
        "sp_qrs": ("on",),
        "sp_qrs_min_tokens": ("4096",),
        "sp_qrs_parts": ("4",),
        "sp_qrs_payload": ("int8",),
        "sp_quant_pallas": ("2k",),
        # D-lineage knobs (pd-main merge).
        "msa_decode_pair8": ("off",),
        "msa_decode_pv1": ("off",),
        "msa_work_list_v2": ("off",),
        "msa_decode_packed_ids": ("off",),
        "msa_decode_qk8_min_tokens": ("0",),
        "indexer_prefill_glue": ("none",),
        "dcp_stream_candidates": ("off",),
        "dcp_prefill_keys": ("off",),
        "dcp_merge_small_tiles": ("off",),
        "dcp_merge_net": ("off",),
        "msa_decode_pair_lean": ("off",),
        "dcp_heads_merge_rh_max_tokens": ("0",),
        "dcp_heads_merge_rh_i8_min_tokens": ("0",),
        "dcp_heads_merge_rh_cost_estimate": ("off",),
        "dcp_fused_comms": ("none",),
        "dcp_cand_exchange": ("none",),
        "dcp_q_gather_fp8": ("none",),
        "dcp_q_after_kv": ("off",),
        "dcp_lse_free_merge": ("off",),
        "dcp_hp_cand_words": ("off",),
        "dcp_hp_run_split_keys": ("off",),
        "dcp_q_send_exchange": ("off",),
        "dcp_hp_landed": ("off",),
        "dcp_hp_pairs_plan_ahead": ("off",),
        "msa_prefill_pairs_v3": ("off",),
        "dcp_pallas_gather": ("none",),
        "dcp_kv_owner_write": ("none",),
        "dcp_group_kv_proj": ("off",),
        "ar_norm_max_rows": ("0",),
        "ar_norm_min_rows": ("64",),
        "ar_norm_cost_estimate": ("off",),
        "ar_norm_o_proj": ("off",),
        "ar_norm_qkv": ("off",),
        "ar_norm_qkv_min_rows": ("256",),
        "ar_norm_qkv_max_rows": ("320",),
        "combine_rs": ("off",),
        "combine_rs_parts": ("4",),
        "dcp_gather_partners_min_bytes": ("0",),
        "fp8_widen_linears": ("none",),
        "fp8_widen_row_split": ("off",),
        "dcp_cand_q_one_gather": ("off",),
        "tp_ar_oneshot_rows": ("none",),
        "tp_ar_cost_estimate": ("off",),
        "pallas_cost_hint": ("none",),
        "pallas_cost_hint_rows": ("none",),
        "xla_dedup_min_bundles": ("none",),
        "xla_bucket_options": ("none",),
        "moe_fold_compact": ("none",),
        "moe_replica_assign_cost": ("off",),
        "sampler_topp_row_chunk": ("0",),
        "sampler_topp_search_probes": ("0",),
        "dcp_send_merge": ("none",),
        "dcp_send_merge_pairs": ("none",),
        "dcp_send_merge_tight_vmem": ("1-512",),
        "dcp_send_merge_pair_defer": ("none",),
        "dcp_send_merge_pair_send_first": ("none",),
        "dcp_send_merge_pair_early": ("none",),
        "dcp_send_merge_pair_chunks": ("none",),
        "dcp_send_merge_order_select": ("none",),
        "msa_decode_small_sets": ("none",),
        "msa_decode_small_sets_lean": ("none",),
        "msa_decode_whole_sets_min_tokens": ("256",),
        "msa_decode_work_list_in_call": ("none",),
        "fused_residual_ar_rh_epilogue": ("off",),
        "kv4_gather_min_tokens": ("0",),
        "moe_rs_pieces": ("1",),
        "moe_rs_pieces_min_tokens": ("8192",),
        "route_before_gather": ("off",),
        "router_weight_bf16": ("off",),
        "sp_ag_qkv_min_tokens": ("0",),
        "sp_fp4_gather": ("off",),
        "sp_gather_words": ("off",),
        "sp_oproj_exchange_min_tokens": ("0",),
        "sp_oproj_exchange_quant": ("off",),
        "sp_pingpong": ("1",),
        "sp_pingpong_min_tokens": ("8192",),
    },
    "agentx-mixed": {
        "model": ("msa_sparse",),
        "draft": ("dspark",),
        "dcp4_fused_decode_max_tokens": ("0",),
        "dcp_candidates_slots": ("6",),
        "dcp_early_q_gather": ("0",),
        "dcp_exchange_async": ("on",),
        "dcp_exchange_direct": ("off",),
        "dcp_exchange_in_flight": ("8",),
        "dcp_exchange_sc": ("none",),
        "dcp_exchange_scales": ("on",),
        "dcp_fused_decode_max_tokens": ("256",),
        "dcp_fused_decode_opt": ("rows+mt+rls+one+pv1+g32",),
        "dcp_fused_decode_reuse": ("off",),
        "dcp_heads_fold_bf16": ("off",),
        "dcp_heads_fold_max_tokens": ("0",),
        "dcp_heads_merge_a2a_max_tokens": ("0",),
        "dcp_hp_decode_buckets": ("none",),
        "dcp_hp_decode_merge_a2a": ("off",),
        "dcp_hp_prefill_config": ("none",),
        "dcp_hp_round_factor": ("1",),
        "dcp_hp_round_ladder": ("none",),
        "dcp_hp_row_split": ("off",),
        "dcp_kv_gather_head_major": ("off",),
        "dcp_lse_planes": ("off",),
        "dcp_merge_a2a_max_tokens": ("0",),
        "dcp_merge_kernel_min_candidates": ("64",),
        "dcp_merge_lane_select": ("on",),
        "dcp_qcand_gather_max_tokens": ("0",),
        "decode_glue_k25": ("merge+fold",),
        "dspark_context_kv_cat": ("on",),
        "dspark_vp_q": ("off",),
        "raiden_wide_page_dma": ("off",),
        "spec_verify_logit_rows": ("off",),
        "spec_verify_bonus_rows": ("off",),
        "spec_verify_row_scoped_logits": ("off",),
        "sampler_mask_row_chunk": ("0",),
        "tp_ar_rh_bf16_rows": ("0",),
        "tp_ar_rh_wire": ("bf16",),
        "tp_ar_small_path": ("off",),
        "staging_fused_unpack": ("off",),
        "staging_fused_pack": ("off",),
        "dspark_one_kv_write": ("on",),
        "ffn_ag_pieces": ("1",),
        "ffn_ag_pieces_min_tokens": ("8192",),
        "fp8_cast_in_torch": ("off",),
        "fp8_cast_min_rows": ("0",),
        "fp8_cast_norm": ("off",),
        "fp8_cast_skip": ("shared_experts.gate_up_proj",),
        "fp8_draft_linears": ("off",),
        "fp8_linears": ("on",),
        "fp8_split_bf16": ("on",),
        "fp8_split_max_rows": ("96",),
        "fp8_split_min_rows": ("0",),
        "fp8_split_qkv_vmem": ("off",),
        "fp8_split_vmem_linears": (
            "qkv_proj@48-96;o_proj@48-48;gate_up_proj@48-48;down_proj@48-48",
        ),
        "fp8_w8a8_max_rows": ("0",),
        "fp8_w8a8_min_rows": ("0",),
        "fused_residual_ar": ("0",),
        "fused_residual_ar_e4m3": ("off",),
        "fused_residual_ar_fold": ("off",),
        "fused_residual_ar_qkv": ("off",),
        "fused_residual_ar_selftest_nonflat_tol": ("off",),
        "hp_exchange_overlap_indexer": ("on",),
        "index_fold_opt": ("heads",),
        "indexer_col_lookup": ("on",),
        "indexer_decode_k21": ("none",),
        "indexer_decode_opt": ("noclamp+defer+lanes+ds+spread+pages256+even",),
        "indexer_k20": ("ds+fb",),
        "indexer_tile_clip": ("off",),
        "indexer_prescaled_keys": ("0",),
        "indexer_fp8_scores": ("0",),
        "indexer_fused_picks": ("off",),
        "indexer_large_pages_per_step": ("64",),
        "indexer_prefill_opt": ("unpair+chunk16",),
        "indexer_v2": ("0",),
        "k29_glue": ("none",),
        "kv4_indexer_large_block_q": ("1024",),
        "kv4_shared_scales": ("on",),
        "mega_moe_max_tokens": ("0",),
        "mega_moe_opts": ("none",),
        "msa_decode_one_call": ("0",),
        "msa_decode_opt": ("none",),
        "msa_decode_work_list_kernel": ("1",),
        "msa_fp4_write_rot_min_tokens": ("2048",),
        "msa_index_reuse_decode": ("none",),
        "msa_index_split_max_tokens": ("224",),
        "msa_index_split_min_tokens": ("65",),
        "msa_local_kv_heads": ("off",),
        "msa_local_heads_glue": ("off",),
        "msa_local_heads_pairs_merge": ("off",),
        "nvfp4_dense": ("off",),
        "nvfp4_dense_linears": ("gate_up_proj,down_proj",),
        "nvfp4_dense_max_rows": ("0",),
        "nvfp4_dense_split": ("0",),
        "msa_max_free": ("on",),
        "msa_max_free_bound": ("75.0",),
        "msa_mxu_mask": ("on",),
        "msa_page_cache_sort": ("packed",),
        "msa_page_cache_widths": ("none",),
        "msa_prefill_adaptive": (
            "28:8:64:64:16.24.32.40.48.56.64;x94:8:96:64:8.16.24.32.40.48.56.64",
        ),
        "msa_prefill_block_q": ("16",),
        "msa_prefill_fp8_opt": ("none",),
        "msa_prefill_k1": ("split16+w56",),
        "msa_prefill_k16": ("1",),
        "msa_prefill_k19": ("1",),
        "msa_prefill_k23": ("0",),
        "msa_prefill_k27": ("0",),
        "msa_prefill_page_cache": ("512",),
        "msa_prefill_page_cache_bf16": ("0",),
        "msa_prefill_page_cache_tile_pages": ("64",),
        "msa_prefill_pages_per_step": ("32",),
        "msa_prefill_pairs": ("3.5",),
        "msa_prefill_precision": ("none",),
        "msa_prefill_row_split": ("1",),
        "msa_prefill_width12": ("0",),
        "msa_prefill_widths": ("2/4/6/8/12/16/20/24",),
        "msa_write_runs_in_kernel_max_tokens": ("512",),
        "msa_wide_decode_max_tokens": ("0",),
        "norm_weight_hoist": ("on",),
        "pp_draft_kv_head_major": ("off",),
        "pp_register_ahead": ("off",),
        "pp_packed_staging_slots": ("1",),
        "pp_stage3_max_inflight_sends": ("0",),
        "pp_stage3_pack_after_forward": ("off",),
        "pp_dspark_handoff_async": ("off",),
        "pp_stage3_staging_lease_blocks": ("0",),
        "pp_stage3_pull_chunk_tokens": ("0",),
        "pp_ring_extra_steps": ("0",),
        "pp_max_long_running": ("0",),
        "pp_long_prompt_tokens": ("8192",),
        "page_table_smem_kib": ("0",),
        "stage3_pull_inflight_mib": ("0",),
        "pp_stage3_register_async": ("off",),
        "pp_stage3_register_workers": ("0",),
        "pp_stage3_pack_sync_deferred": ("off",),
        "pp_stage3_async_cleanup": ("off",),
        "pp_stage3_chunk_staging": ("0",),
        "staging_sched_finish": ("off",),
        "pp_draft_kv_window": ("0",),
        "pp_dspark_carry": ("off",),
        "pp_layer_partition": ("none",),
        "pt16": ("off",),
        "qk_norm_rope_block_tokens": ("0",),
        "shared_in_combine": ("on",),
        "shared_in_combine_min_tokens": ("4096",),
        "sp_a2a_e4m3": ("on",),
        "sp_a2a_oproj": ("gather",),
        "sp_attn_pieces": ("off",),
        "sp_dense_ffn_per_piece": ("off",),
        "sp_e4m3_qkv": ("on",),
        "sp_e4m3_shared": ("on",),
        "sp_route_before_gather": ("off",),
        "local_e4m3_rows": ("off",),
        "k25_fold_max_rows": ("512",),
        "dcp_merge_whole_tiles": ("off",),
        "msa_work_list_max_tiles": ("128",),
        "msa_whole_page_copy": ("off",),
        "hp_skip_empty_decode_rows": ("off",),
        "qk_norm_rope_large_block": ("off",),
        "msa_decode_pair4": ("off",),
        "msa_decode_pair_widths": ("off",),
        "dcp_tile_picks": ("off",),
        "decode_q_prerotate": ("off",),
        "pp_prefill_q_prerotate": ("off",),
        "msa_decode_q_in_hbm": ("off",),
        "idx_prefill_picks_v2": ("off",),
        "sc_exchange_sched_group": ("off",),
        "msa_fp4_window_write": ("off",),
        "msa_prefill_pairs_v2": ("off",),
        "msa_prefill_pairs_unpack_hoist": ("off",),
        "msa_prefill_pairs_always": ("off",),
        "msa_pairs_fused_epilogue": ("off",),
        "msa_pairs_mask": ("off",),
        "moe_route_plan": ("off",),
        "moe_fold_partial_tiles": ("off",),
        "moe_fold_windows": ("off",),
        "moe_fold_untiled_all": ("off",),
        "moe_fold_small_buckets": ("off",),
        "moe_fold_dense_permute": ("off",),
        "sp_kv_first_min_tokens": ("0",),
        "sp_ffn_gather_pieces": ("on",),
        "sp_ffn_pieces": ("1",),
        "sp_ffn_pieces_min_tokens": ("4096",),
        "sp_fp8_attn_gather": ("on",),
        "sp_fp8_gather": ("on",),
        "sp_fused_norm": ("on",),
        "sp_hier_rs": ("off",),
        "sp_hier_rs_min_tokens": ("8192",),
        "sp_min_tokens": ("1024",),
        "sp_mode": ("full",),
        "sp_qrs": ("on",),
        "sp_qrs_min_tokens": ("4096",),
        "sp_qrs_parts": ("4",),
        "sp_qrs_payload": ("int8",),
        "sp_quant_pallas": ("2k",),
        # D-lineage knobs (pd-main merge).
        "msa_decode_pair8": ("off",),
        "msa_decode_pv1": ("off",),
        "msa_work_list_v2": ("off",),
        "msa_decode_packed_ids": ("off",),
        "msa_decode_qk8_min_tokens": ("0",),
        "indexer_prefill_glue": ("none",),
        "dcp_stream_candidates": ("off",),
        "dcp_prefill_keys": ("off",),
        "dcp_merge_small_tiles": ("off",),
        "dcp_merge_net": ("off",),
        "msa_decode_pair_lean": ("off",),
        "dcp_heads_merge_rh_max_tokens": ("0",),
        "dcp_heads_merge_rh_i8_min_tokens": ("0",),
        "dcp_heads_merge_rh_cost_estimate": ("off",),
        "dcp_fused_comms": ("none",),
        "dcp_cand_exchange": ("none",),
        "dcp_q_gather_fp8": ("none",),
        "dcp_q_after_kv": ("off",),
        "dcp_lse_free_merge": ("off",),
        "dcp_hp_cand_words": ("off",),
        "dcp_hp_run_split_keys": ("off",),
        "dcp_q_send_exchange": ("off",),
        "dcp_hp_landed": ("off",),
        "dcp_hp_pairs_plan_ahead": ("off",),
        "msa_prefill_pairs_v3": ("off",),
        "dcp_pallas_gather": ("none",),
        "dcp_kv_owner_write": ("none",),
        "dcp_group_kv_proj": ("off",),
        "ar_norm_max_rows": ("0",),
        "ar_norm_min_rows": ("64",),
        "ar_norm_cost_estimate": ("off",),
        "ar_norm_o_proj": ("off",),
        "ar_norm_qkv": ("off",),
        "ar_norm_qkv_min_rows": ("256",),
        "ar_norm_qkv_max_rows": ("320",),
        "combine_rs": ("off",),
        "combine_rs_parts": ("4",),
        "dcp_gather_partners_min_bytes": ("0",),
        "fp8_widen_linears": ("none",),
        "fp8_widen_row_split": ("off",),
        "dcp_cand_q_one_gather": ("off",),
        "tp_ar_oneshot_rows": ("none",),
        "tp_ar_cost_estimate": ("off",),
        "pallas_cost_hint": ("none",),
        "pallas_cost_hint_rows": ("none",),
        "xla_dedup_min_bundles": ("none",),
        "xla_bucket_options": ("none",),
        "moe_fold_compact": ("none",),
        "moe_replica_assign_cost": ("off",),
        "sampler_topp_row_chunk": ("0",),
        "sampler_topp_search_probes": ("0",),
        "dcp_send_merge": ("none",),
        "dcp_send_merge_pairs": ("none",),
        "dcp_send_merge_tight_vmem": ("1-512",),
        "dcp_send_merge_pair_defer": ("none",),
        "dcp_send_merge_pair_send_first": ("none",),
        "dcp_send_merge_pair_early": ("none",),
        "dcp_send_merge_pair_chunks": ("none",),
        "dcp_send_merge_order_select": ("none",),
        "msa_decode_small_sets": ("none",),
        "msa_decode_small_sets_lean": ("none",),
        "msa_decode_whole_sets_min_tokens": ("256",),
        "msa_decode_work_list_in_call": ("none",),
        "fused_residual_ar_rh_epilogue": ("off",),
        "kv4_gather_min_tokens": ("0",),
        "moe_rs_pieces": ("1",),
        "moe_rs_pieces_min_tokens": ("8192",),
        "route_before_gather": ("off",),
        "router_weight_bf16": ("off",),
        "sp_ag_qkv_min_tokens": ("0",),
        "sp_fp4_gather": ("off",),
        "sp_gather_words": ("off",),
        "sp_oproj_exchange_min_tokens": ("0",),
        "sp_oproj_exchange_quant": ("off",),
        "sp_pingpong": ("1",),
        "sp_pingpong_min_tokens": ("8192",),
    },
}


def _derive(base: str, pins: dict[str, str]) -> dict[str, tuple[str, ...]]:
    """Profile `base` with the knobs in `pins` set to one value each."""
    unknown = set(pins) - set(PROFILES[base])
    if unknown:
        raise KeyError(f"not slots of {base!r}: {sorted(unknown)}")
    return {**PROFILES[base], **{slot: (value,) for slot, value in pins.items()}}


# Mixed-mode (agentx-mixed) decode levers valid at TP 8 / DCP 8 decode. All
# bit-identical. Not here: dcp_fused_decode_* (DCP 2 only: one KV head per
# DCP pair), msa_index_split_* (needs TP / DCP >= 2 lanes; R1_DECODE_DCP4).
R1_DECODE: dict[str, str] = {
    # "merge": the reduce-scatter merge's partial weighting in one Pallas pass
    # (steps the HP all-to-all merge does not take).
    "decode_glue_k25": "merge+fold",
    # "heads": uniform 8-row decode steps scored without the head fold.
    "index_fold_opt": "gather+compose+lookup+heads",
    # 256-page groups, even chunk counts, dynamic slots, spread.
    "indexer_decode_opt": "noclamp+defer+lanes+ds+spread+pages256+even",
    # VMEM-weight split dot; acts within fp8_split_max_rows (96 rows).
    "fp8_split_vmem_linears": (
        "qkv_proj@48-96;o_proj@48-48;gate_up_proj@48-48;down_proj@48-48"
    ),
    # Dense candidate merge by a lane-axis max (DCP 2-sized merges only).
    "dcp_merge_lane_select": "on",
}
# Levers that need at least two DCP groups (index split over TP / DCP
# lanes): TP 8 / DCP 4.
R1_DECODE_DCP4: dict[str, str] = {
    "msa_index_split_min_tokens": "65",
    "msa_index_split_max_tokens": "224",
}
# Mixed-mode prefill kernels. The MSA_PREFILL_* tiles and the adaptive tiers
# act on msa_attend_dcp calls (steps below the head-parallel bound, 2048
# tokens at DCP 8); head-parallel calls keep dcp_hp_prefill_config, whose
# fifth field pins their page-cache tile at the prefill profile's 192.
R1_PREFILL: dict[str, str] = {
    "msa_prefill_adaptive": (
        "28:8:64:64:16.24.32.40.48.56.64;x94:8:96:64:8.16.24.32.40.48.56.64"
    ),
    "msa_prefill_widths": "2/4/6/8/12/16/20/24",
    "msa_prefill_pages_per_step": "32",
    "msa_prefill_page_cache_tile_pages": "64",
    "msa_prefill_block_q": "16",
    "dcp_hp_prefill_config": "8:64::1024:192",
    # Pallas row rotation of 4-bit writes of >= 2048 tokens (same bits).
    "msa_fp4_write_rot_min_tokens": "2048",
}

PROFILES["agentx-disagg-decode-r1"] = _derive("agentx-disagg-decode", R1_DECODE)
PROFILES["agentx-disagg-decode-r1-dcp4"] = _derive(
    "agentx-disagg-decode", {**R1_DECODE, **R1_DECODE_DCP4}
)
PROFILES["agentx-disagg-decode-r1-dcp4-fused"] = _derive(
    "agentx-disagg-decode",
    {**R1_DECODE, **R1_DECODE_DCP4, "dcp4_fused_decode_max_tokens": "256"},
)
PROFILES["agentx-disagg-prefill-r1"] = _derive("agentx-disagg-prefill", R1_PREFILL)

# Decode steps past 512 tokens (D mns > 64, mbt 1024) stay on the decode path:
# no sequence-parallel layers (sp_min_tokens above any decode bucket), the
# in-kernel write runs and the decode attention up to 1024 tokens. Steps of at
# most 512 tokens are unchanged.
WIDE_DECODE: dict[str, str] = {
    "sp_min_tokens": "4096",
    "msa_write_runs_in_kernel_max_tokens": "1024",
    "msa_wide_decode_max_tokens": "1024",
}
PROFILES["agentx-disagg-decode-wide"] = _derive("agentx-disagg-decode", WIDE_DECODE)
PROFILES["agentx-disagg-decode-r1-wide"] = _derive(
    "agentx-disagg-decode", {**R1_DECODE, **WIDE_DECODE}
)

# InferenceX AgentX rules: no integer all-reduce / reduce-scatter (sp_qrs runs
# qar_reduce_scatter, int8 on the wire) and no skipped indexer work (index
# reuse, IndexCache, is lossy and not native to the checkpoint). The recipe
# keeps the TP all-reduces in bf16 (TPU_TP_QAR_MIN_TOKENS=0,
# TPU_TP_PALLAS_ALL_REDUCE_RH_MODE=bf16).
COMPLIANT: dict[str, str] = {
    "sp_qrs": "off",
    "msa_index_reuse_decode": "none",
}
PROFILES["agentx-disagg-prefill-r1-c"] = _derive(
    "agentx-disagg-prefill", {**R1_PREFILL, **COMPLIANT}
)
# S2 (prefill compute): the SP row reduce-scatter with an e4m3 (float8)
# ring payload (sp_qrs e4m3; the int8 payload stays off: no integer
# collectives), and o_proj's full e4m3 weight held on every rank
# (sp_a2a_oproj replicate: no per-step o_proj weight all-gather).
S2_PREFILL_RS: dict[str, str] = {"sp_qrs": "on", "sp_qrs_payload": "e4m3"}
S2_PREFILL_OPROJ: dict[str, str] = {"sp_a2a_oproj": "replicate"}
PROFILES["agentx-disagg-prefill-r1-c-s2rs"] = _derive(
    "agentx-disagg-prefill", {**R1_PREFILL, **COMPLIANT, **S2_PREFILL_RS}
)
PROFILES["agentx-disagg-prefill-r1-c-s2or"] = _derive(
    "agentx-disagg-prefill", {**R1_PREFILL, **COMPLIANT, **S2_PREFILL_OPROJ}
)
PROFILES["agentx-disagg-prefill-r1-c-s2"] = _derive(
    "agentx-disagg-prefill",
    {**R1_PREFILL, **COMPLIANT, **S2_PREFILL_RS, **S2_PREFILL_OPROJ},
)
PROFILES["agentx-disagg-decode-r1-wide-c"] = _derive(
    "agentx-disagg-decode", {**R1_DECODE, **WIDE_DECODE, **COMPLIANT}
)
PROFILES["agentx-disagg-decode-r1-c"] = _derive(
    "agentx-disagg-decode", {**R1_DECODE, **COMPLIANT}
)

# DTAIL (D step time at served batch): q and the probabilistic draws on the
# vocab shards (no full-vocab gather of the draft logits) and the Raiden
# staging DMA path for the [16, 4, 1024] KV pages. Exact: same draws, q and
# KV bytes as agentx-disagg-decode-r1-wide-c.
DTAIL_DECODE: dict[str, str] = {
    "dspark_vp_q": "on",
    "raiden_wide_page_dma": "on",
}
PROFILES["agentx-disagg-decode-r1-wide-c-dt"] = _derive(
    "agentx-disagg-decode", {**R1_DECODE, **WIDE_DECODE, **COMPLIANT, **DTAIL_DECODE}
)

# DTAIL2: the verify's target logits as per-rank row blocks (all-to-all of
# the LM head shards) on top of DTAIL. Exact: same logits and draws.
DTAIL2_DECODE: dict[str, str] = {
    **DTAIL_DECODE,
    "spec_verify_logit_rows": "on",
}
PROFILES["agentx-disagg-decode-r1-wide-c-dt2"] = _derive(
    "agentx-disagg-decode", {**R1_DECODE, **WIDE_DECODE, **COMPLIANT, **DTAIL2_DECODE}
)

# DTAIL3: the 448-512-row verify all-reduces on the bf16 RH kernel instead of
# psum, on top of DTAIL2. Same bf16 all-reduce, another summation order.
DTAIL3_DECODE: dict[str, str] = {
    **DTAIL2_DECODE,
    "tp_ar_rh_bf16_rows": "512",
}
PROFILES["agentx-disagg-decode-r1-wide-c-dt3"] = _derive(
    "agentx-disagg-decode", {**R1_DECODE, **WIDE_DECODE, **COMPLIANT, **DTAIL3_DECODE}
)

# DTAIL4: the verify's bonus rows as per-rank row blocks too (same all-to-all),
# sampled inside the rejection-sampler program, on top of DTAIL3. Exact: same
# logits, params and uniforms.
DTAIL4_DECODE: dict[str, str] = {
    **DTAIL3_DECODE,
    "spec_verify_bonus_rows": "on",
}
PROFILES["agentx-disagg-decode-r1-wide-c-dt4"] = _derive(
    "agentx-disagg-decode", {**R1_DECODE, **WIDE_DECODE, **COMPLIANT, **DTAIL4_DECODE}
)

# r5 levers that keep COMPLIANT (bf16 all-reduces, no integer reduce-scatter,
# no index reuse; block verify, probabilistic drafts and the verify row split
# untouched). Exact unless noted.
# P: o_proj's e4m3 weight replicated at load instead of gathered per step
# (o_proj numerics as "gather"), the K29 prefill glue (head-major KV,
# 2-D unrotate, 8-row runs), the empty decode-bucket skip and 1024-token
# qk norm + rope blocks on large calls, prefill indexer picks v2 and the SC
# page exchange scheduled ahead of the indexer's scoring, per-run window 4-bit
# KV writes, the r5 page-major prefill kernel from 2.1 pairs per page (not
# bit-identical to the tiles: another summation order), qkv's KV columns
# projected first on 8192-token SP steps (same bits).
R5_PREFILL: dict[str, str] = {
    "idx_prefill_picks_v2": "on",
    "sc_exchange_sched_group": "on",
    "msa_fp4_window_write": "on",
    "msa_prefill_pairs_v2": "on",
    "msa_prefill_pairs": "2.1",
    "sp_kv_first_min_tokens": "8192",
    "sp_route_before_gather": "on",
    "sp_a2a_oproj": "replicate",
    "k29_glue": "kvhm+unrot2d+rs8+qsend+iqrot",
    "hp_skip_empty_decode_rows": "on",
    "qk_norm_rope_large_block": "on",
}
# D: steps of at most 96 rows merge the DCP head partials by all-to-all + f32
# merge (more precise than the bf16 reduce-scatter, not bit-identical), the
# K25 fold up to 2048 rows, whole-tile candidate merges, the 256-tile
# work-list kernel, whole-row page copies, four-tile paired decode bodies and
# their 4/8/12/16 step widths (the lse may differ in its last bit), decode
# candidates picked in the indexer's tile rows, q and index_q rotated by the
# qk norm + rope kernel, decode q streamed from HBM, the MoE routing metadata
# from one kernel (moe_route_plan, same bits), and under
# TPU_MOE_DECODE_STREAM_FOLD_COMBINE (decode env) the fold on buckets off
# whole tiles and in-kernel overflow windows.
R5_DECODE: dict[str, str] = {
    "dcp_heads_merge_a2a_max_tokens": "96",
    "k25_fold_max_rows": "2048",
    "dcp_merge_whole_tiles": "on",
    "msa_work_list_max_tiles": "256",
    "msa_whole_page_copy": "on",
    "msa_decode_pair4": "on",
    "msa_decode_pair_widths": "on",
    "dcp_tile_picks": "on",
    "decode_q_prerotate": "on",
    "msa_decode_q_in_hbm": "on",
    "moe_route_plan": "on",
    "moe_fold_partial_tiles": "on",
    "moe_fold_windows": "on",
}
PROFILES["agentx-disagg-prefill-r1-c-r5"] = _derive(
    "agentx-disagg-prefill", {**R1_PREFILL, **COMPLIANT, **R5_PREFILL}
)
# -r1-c-r5 with S2's e4m3 SP row reduce-scatter (R5_PREFILL already holds
# sp_a2a_oproj replicate).
PROFILES["agentx-disagg-prefill-r1-c-r5-rsfp8"] = _derive(
    "agentx-disagg-prefill", {**R1_PREFILL, **COMPLIANT, **R5_PREFILL, **S2_PREFILL_RS}
)
PROFILES["agentx-disagg-decode-r1-wide-c-dt3-r5"] = _derive(
    "agentx-disagg-decode",
    {**R1_DECODE, **WIDE_DECODE, **COMPLIANT, **DTAIL3_DECODE, **R5_DECODE},
)
# -dt3-r5 with the 512-row verify all-reduces back on async XLA psum: the
# psum leaves ~72 us/site exposed vs ~87 us for the synchronous RH kernel.
PROFILES["agentx-disagg-decode-r1-wide-c-dt3-r5-psum"] = _derive(
    "agentx-disagg-decode",
    {
        **R1_DECODE,
        **WIDE_DECODE,
        **COMPLIANT,
        **DTAIL3_DECODE,
        **R5_DECODE,
        "tp_ar_rh_bf16_rows": "0",
    },
)
# fp8 (e4m3) wire on the RH all-reduce legs (tp_ar_rh_wire) on top of
# -dt3-r5: up to 512 rows (-fp8), or up to 384 rows with the 448-512-row
# verify buckets on async XLA psum (-psum-fp8).
PROFILES["agentx-disagg-decode-r1-wide-c-dt3-r5-fp8"] = _derive(
    "agentx-disagg-decode",
    {
        **R1_DECODE,
        **WIDE_DECODE,
        **COMPLIANT,
        **DTAIL3_DECODE,
        **R5_DECODE,
        "tp_ar_rh_wire": "e4m3",
    },
)
PROFILES["agentx-disagg-decode-r1-wide-c-dt3-r5-psum-fp8"] = _derive(
    "agentx-disagg-decode",
    {
        **R1_DECODE,
        **WIDE_DECODE,
        **COMPLIANT,
        **DTAIL3_DECODE,
        **R5_DECODE,
        "tp_ar_rh_bf16_rows": "0",
        "tp_ar_rh_wire": "e4m3",
    },
)
# -dt3-r5 taking chunked Stage-3 pulls from a PP prefill that publishes them
# (pp_stage3_pull_chunk_tokens there): 32 MiB (2 x 16 MiB) of chunk
# transfers in flight per source controller.
PROFILES["agentx-disagg-decode-r1-wide-c-dt3-r5-cpull"] = _derive(
    "agentx-disagg-decode",
    {
        **R1_DECODE,
        **WIDE_DECODE,
        **COMPLIANT,
        **DTAIL3_DECODE,
        **R5_DECODE,
        "stage3_pull_inflight_mib": "32",
    },
)
# -cpull with 64 MiB in flight: two 4096-token chunks (31 MB each on the
# last stage) at once, so one chunk's RPC overlaps the other's transfer.
PROFILES["agentx-disagg-decode-r1-wide-c-dt3-r5-cpull64"] = _derive(
    "agentx-disagg-decode",
    {
        **R1_DECODE,
        **WIDE_DECODE,
        **COMPLIANT,
        **DTAIL3_DECODE,
        **R5_DECODE,
        "stage3_pull_inflight_mib": "64",
    },
)
# -cpull with 128 MiB in flight: four 4096-token chunks at once (the
# per-controller chunk cap), so a long pull takes a quarter of the D steps.
PROFILES["agentx-disagg-decode-r1-wide-c-dt3-r5-cpull128"] = _derive(
    "agentx-disagg-decode",
    {
        **R1_DECODE,
        **WIDE_DECODE,
        **COMPLIANT,
        **DTAIL3_DECODE,
        **R5_DECODE,
        "stage3_pull_inflight_mib": "128",
    },
)


# S1 early q gather: the DCP query all-gather issued before the scoring op
# (dcp_early_q_gather=1), so it runs under the indexer and the KV write
# instead of on the critical path (an XLA all-gather overlaps an independent
# Pallas kernel on v7x). Same queries: rotation is per row and head.
S1EQ_DECODE: dict[str, str] = {
    **DTAIL3_DECODE,
    "dcp_early_q_gather": "1",
}
PROFILES["agentx-disagg-decode-r1-wide-c-dt3-eq"] = _derive(
    "agentx-disagg-decode", {**R1_DECODE, **WIDE_DECODE, **COMPLIANT, **S1EQ_DECODE}
)
# -dt3-r5 with S1's early q gather.
PROFILES["agentx-disagg-decode-r1-wide-c-dt3-r5-eq"] = _derive(
    "agentx-disagg-decode",
    {
        **R1_DECODE,
        **WIDE_DECODE,
        **COMPLIANT,
        **DTAIL3_DECODE,
        **R5_DECODE,
        "dcp_early_q_gather": "1",
    },
)


def _pipeline_prefill() -> dict[str, tuple[str, ...]]:
    """``agentx-disagg-prefill-pp``: the prefill engine as a PP 8 x TP 1
    pipeline (one core per stage, DCP 1). The prefill profile's kernel
    levers, with what needs a TP or DCP group of several ranks back at the
    default (sequence parallelism, the fused residual / mega-MoE /
    shared-in-combine all-reduces, the DCP exchanges, index reuse, shared
    scale pages), several KV heads per rank, the cost-balanced stage split
    the DSpark context carried as one partial sum, the draft KV stored
    head-major for the decode's head x token split, and the e4m3 rows the SP
    profile's gathers carry quantized on the stage itself (local_e4m3_rows)."""
    base = PROFILES["agentx-disagg-prefill"]
    default = PROFILES[DEFAULT_PROFILE]
    group_slots = {
        slot
        for slot in base
        if slot.startswith(("dcp_", "sp_", "fused_residual_ar", "mega_moe"))
    } | {
        "ffn_ag_pieces",
        "ffn_ag_pieces_min_tokens",
        "hp_exchange_overlap_indexer",
        "kv4_shared_scales",
        "msa_index_reuse_decode",
        "msa_index_split_max_tokens",
        "msa_index_split_min_tokens",
        "shared_in_combine",
        "shared_in_combine_min_tokens",
    }
    profile = {
        slot: default[slot] if slot in group_slots else choices
        for slot, choices in base.items()
    }
    profile["msa_local_kv_heads"] = ("on",)
    profile["pp_layer_partition"] = ("cost",)
    profile["pp_dspark_carry"] = ("fc_partial",)
    profile["pp_draft_kv_head_major"] = ("on",)
    profile["pp_register_ahead"] = ("on",)
    profile["pp_packed_staging_slots"] = ("2",)
    profile["local_e4m3_rows"] = ("on",)
    return profile


PROFILES["agentx-disagg-prefill-pp"] = _pipeline_prefill()


# FP8AR: the target's RH TP all-reduce with e4m3 reduce-scatter and
# all-gather legs (f32 partial sums, bf16 output) on top of DTAIL3, with the
# recipe's TPU_TP_PALLAS_ALL_REDUCE_RH_MODE=bf16. Lossy, not an integer
# all-reduce (InferenceX allows it if both GSM8K gates pass and AL holds);
# the draft's all-reduce stays bf16.
PROFILES["agentx-disagg-decode-r1-wide-c-dt3-fp8ar"] = _derive(
    "agentx-disagg-decode",
    {**R1_DECODE, **WIDE_DECODE, **COMPLIANT, **DTAIL3_DECODE, "tp_ar_rh_wire": "e4m3"},
)


def _pipeline_prefill_send_arm(**knobs: str) -> dict[str, tuple[str, ...]]:
    """`agentx-disagg-prefill-pp` with its Stage-3 send policy changed."""
    profile = dict(PROFILES["agentx-disagg-prefill-pp"])
    for slot, value in knobs.items():
        profile[slot] = (value,)
    return profile


# Stage-3 send-policy arms of the pipeline prefill (one knob each).
PROFILES["agentx-disagg-prefill-pp-cap1"] = _pipeline_prefill_send_arm(
    pp_stage3_max_inflight_sends="1"
)
PROFILES["agentx-disagg-prefill-pp-cap2"] = _pipeline_prefill_send_arm(
    pp_stage3_max_inflight_sends="2"
)
PROFILES["agentx-disagg-prefill-pp-pafter"] = _pipeline_prefill_send_arm(
    pp_stage3_pack_after_forward="on"
)


# S2 prefill-stage kernel arms of the pipeline prefill (PP 8 x TP 1, DCP 1):
# the R1 / r5 prefill kernel levers that do not need a TP or DCP group.
# qk_norm_rope_large_block stays off: its 1024-token blocks with all 64 q
# heads of a TP 1 stage need 81.6 MiB of VMEM (64 MiB on v7x).
PP_PREFILL_R1K: dict[str, str] = {
    slot: value for slot, value in R1_PREFILL.items() if not slot.startswith("dcp_")
}
PP_PREFILL_R5K: dict[str, str] = {
    "msa_prefill_pairs_v2": "on",
    "msa_prefill_pairs": "2.1",
    "msa_fp4_window_write": "on",
}
PROFILES["agentx-disagg-prefill-pp-r1k"] = _pipeline_prefill_send_arm(**PP_PREFILL_R1K)
PROFILES["agentx-disagg-prefill-pp-r5k"] = _pipeline_prefill_send_arm(**PP_PREFILL_R5K)
PROFILES["agentx-disagg-prefill-pp-k"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K, **PP_PREFILL_R5K
)
# The pipeline prefill (PP 8 x TP 1) with the compliant R1 / r5 prefill
# kernel levers a TP 1 stage can run; default off (select it as the prefill
# profile). Pair it with a 16384-token prefill batch (recipe
# PREFILL_MAX_BATCHED_TOKENS, gpu memory utilization 0.88).
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K, **PP_PREFILL_R5K
)
# The PP 8 prefill profile with 4 packed Stage-3 staging slots. Under agentic
# load a stage packs a finished request into a free slot only, and a slot
# frees when the decode has pulled it (8-20 s for a 150-210k-token request),
# so with 2 slots every stage waits for the decode. Pair it with
# packed_staging_rows = 4 x max_request_blocks (recipe
# PREFILL_PACKED_STAGING_ROWS=32768 at max_model_len 1M).
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s4"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K, **PP_PREFILL_R5K, pp_packed_staging_slots="4"
)
# The 4-slot PP 8 prefill with the stage split taken from the vLLM helper,
# that is from VLLM_PP_LAYER_PARTITION, so a split can be swept per job
# without a profile each (e.g. fewer layers on the last stage, which also
# ships the draft KV).
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s4-pv"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="4",
    pp_layer_partition="vllm",
)
# As -s4-pv with one packed staging slot: each slot must hold a
# max_model_len request (8192 rows at 1M tokens), so one slot is the
# smallest P->D HBM reserve (~9.6 GiB per stage at the whole-row stage
# row instead of ~38 GiB with 4 slots), leaving that HBM to KV.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="1",
    pp_layer_partition="vllm",
)
# As -s1-pv with two packed staging slots (pair with packed_staging_rows =
# 2 x max_request_blocks, recipe PREFILL_PACKED_STAGING_ROWS=16384 at 1M):
# a stage packs a slot only once its sends are done, so a pack never waits
# on a send still streaming out of its buffer. With one slot, every pack,
# and the last stage's DSpark handoff behind it, waited for the stage's
# in-flight pulls.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s2-pv"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="2",
    pp_layer_partition="vllm",
)
# As -s1-pv with at most one Stage-3 send in flight per stage: the one slot
# is packed only when no send streams out of it (no extra staging HBM).
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-cap1"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="1",
    pp_layer_partition="vllm",
    pp_stage3_max_inflight_sends="1",
)
# -s2-pv whose last stage only enqueues the DSpark handoff writes.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s2-pv-ha"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="2",
    pp_layer_partition="vllm",
    pp_dspark_handoff_async="on",
)
# -s1-pv with the Stage-3 packed pool's host staging capped at 2048 blocks per
# lease (pp_stage3_staging_lease_blocks): a diagnostic of the bounded staging
# path on the last stage's long Stage-3 pushes.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-lease"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="1",
    pp_layer_partition="vllm",
    pp_stage3_staging_lease_blocks="2048",
)
# -s1-pv with chunked Stage-3 pulls (pp_stage3_pull_chunk_tokens): a request
# over 4096 tokens registers as 4096-token chunks (~31 MB each on the last
# stage), so the consumer's pull of a long request no longer holds the last
# stage's device queue for seconds. Pair with a consumer that pulls chunks.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-chunk"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="1",
    pp_layer_partition="vllm",
    pp_stage3_pull_chunk_tokens="4096",
)
# -s1-pv with fill levers from the GLM PP 8 prefill: the ring keeps 2 extra
# steps in flight instead of 4 (pp_ring_extra_steps) and at most one long
# uncached prompt (> 8192 tokens) prefills at a time while short and warm
# prompts fill the other microbatches (pp_max_long_running).
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-fill"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="1",
    pp_layer_partition="vllm",
    pp_ring_extra_steps="2",
    pp_max_long_running="1",
)
# -s1-pv with only the ring's extra steps changed (2 or 6 instead of 4).
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-x2"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="1",
    pp_layer_partition="vllm",
    pp_ring_extra_steps="2",
)
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-x6"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="1",
    pp_layer_partition="vllm",
    pp_ring_extra_steps="6",
)
# -s1-pv with only the long-prompt admission cap (one long prompt at a time).
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-ml1"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="1",
    pp_layer_partition="vllm",
    pp_max_long_running="1",
)
# The PP 8 prefill profile with bf16 rows instead of e4m3 rows on its local
# (TP 1) projections: a numerics control against the TP 8 prefill, whose
# steps under the sequence-parallel threshold stay bf16.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-bf16rows"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K, **PP_PREFILL_R5K, local_e4m3_rows="off"
)


# -s1-pv with the Stage-3 packed registration (span lowering plus the native
# register_request_blocks RPC) on a worker thread (pp_stage3_register_async):
# the last stage's registration of a long prompt leaves its step path.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-ra"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="1",
    pp_layer_partition="vllm",
    pp_stage3_register_async="on",
)
# The PP 8 prefill stack: -s1-pv with chunked Stage-3 pulls (4096 tokens),
# the packed registration on a worker thread (each chunk's register call on
# it, in order), the ring's extra steps at 2, and one long uncached prompt
# prefilling at a time. Pair with a consumer that pulls chunks (-cpull64).
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="1",
    pp_layer_partition="vllm",
    pp_stage3_pull_chunk_tokens="4096",
    pp_stage3_register_async="on",
    pp_ring_extra_steps="2",
    pp_max_long_running="1",
)
# -s18 with the ring's extra steps at 6 instead of 2.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18x6"] = _pipeline_prefill_send_arm(
    **PP_PREFILL_R1K,
    **PP_PREFILL_R5K,
    pp_packed_staging_slots="1",
    pp_layer_partition="vllm",
    pp_stage3_pull_chunk_tokens="4096",
    pp_stage3_register_async="on",
    pp_ring_extra_steps="6",
    pp_max_long_running="1",
)
# -s18 with the ring's extra steps at 6 (as -s18x6) and the bitwise MSA /
# indexer prefill levers of a TP 1 stage: prefill picks v2, 2048-row indexer
# tiles (and picks) with 8 pages per dot and one kernel body for all DMA ring
# slots (indexer_k20 "ds"; "ds+fb" fell off the overlay cliff at 2048 rows),
# the page-major kernel reading q and writing one out in place with the lse
# mask + unrotation as one pass (msa_local_heads_glue), one page-major call
# for the 4 KV heads (msa_local_heads_pairs_merge) and K^T / V unpacked once
# per page (msa_prefill_pairs_unpack_hoist). Same bits as -s18x6.
PP8_MSA_KERNELS: dict[str, str] = {
    "idx_prefill_picks_v2": "on",
    "indexer_prefill_opt": "unpair+chunk8",
    "kv4_indexer_large_block_q": "2048",
    "indexer_k20": "ds",
    # Pairs merge alone: -0.37 / -0.51 ms/layer (ctx 90112 / 0); with the glue on top it measured
    # less (-0.27 / -0.39), so the glue stays off.
    "msa_local_heads_pairs_merge": "on",
    # The unpack hoist is off: same bits but +0.95 ms/layer at TP 1 (exos, ctx 90112).
    # Indexer score levers D1 + D2 (same picks; D4 fused picks measured slower alone).
    "indexer_tile_clip": "on",
    "indexer_prescaled_keys": "2",
}
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18k"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18"],
    **{slot: (value,) for slot, value in PP8_MSA_KERNELS.items()},
    "pp_ring_extra_steps": ("6",),
    # Staging pack as DMA (needs TPU_RAIDEN_STAGING_DMA=1); without it the pack is an XLA gather/scatter.
    "raiden_wide_page_dma": ("on",),
}
# -s18k with the page-major MSA prefill kernel on every layer: at ctx 90112
# the run-time ratio test picks the tiles on most layers of some stages
# (layers 32-39: 218 vs 202 ms a forward), and the slowest stage sets the period.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kp"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18k"],
    "msa_prefill_pairs_always": ("on",),
}
# -s18kp with the stage's bf16-input e4m3 linears (o_proj, shared_experts.down_proj) run W8A8:
# per-token e4m3 activations x the e4m3 weight on the fp8 MXU (fp8_w8a8_*_rows), as qkv_proj and
# the shared gate_up already contract e4m3 rows (local_e4m3_rows). Changes numerics. Measured on
# one v7x TC (exos), ms bf16 -> W8A8: o_proj [T, 8192] x [8192, 6144] 1.12 -> 0.71 at T 8192,
# 2.05 -> 1.28 at T 16384; shared down [T, 3072] x [3072, 6144] 0.84 -> 0.56 at T 16384; W8A8 is
# faster at every bucket from 1024 rows, so it covers all of them up to the 16384-row step.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kpo8"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kp"],
    "fp8_w8a8_min_rows": ("1",),
    "fp8_w8a8_max_rows": ("16384",),
}
# -s18kpo8 with the bitwise TP 1 attention levers stacked: q/index_q rotated by the norm + rope
# kernel, the pairs v2 epilogue writing final token-major rows, and the "p" local-block mask.
# Pair with TPU_MOE_NONEP_ROWS=combine+e4m3 on the server.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kpo8"],
    "pp_prefill_q_prerotate": ("on",),
    "msa_pairs_fused_epilogue": ("on",),
    "msa_pairs_mask": ("p",),
}
# -s18kx with the last stage's Stage-3 registrations back on the step path
# (pp_stage3_register_async off). At c500 on the cloud-tpu-shared-capacity-cdk
# cluster the single register worker fell behind (PP7 registration lag 3 s ->
# ~1000 s), consumers gave up after TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S
# ("Missing producer block registration") and every request failed its KV load.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-nra"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx"],
    "pp_stage3_register_async": ("off",),
}
# -s18kx with the e4m3 prefill indexer scores (not bitwise; GSM8K gate): f1 = exact int4
# keys with the f32 slot scale per product (mode 1), f2 = power-of-two page scale (mode 2,
# faster). The -nra forms add pp_stage3_register_async off as in -s18kx-nra.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kxf1"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx"],
    "indexer_fp8_scores": ("1",),
}
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kxf2"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx"],
    "indexer_fp8_scores": ("2",),
}
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kxf1-nra"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-nra"],
    "indexer_fp8_scores": ("1",),
}
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kxf2-nra"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-nra"],
    "indexer_fp8_scores": ("2",),
}
# -s18kx with four Stage-3 register worker threads instead of one
# (pp_stage3_register_workers): the async registration (kept on, unlike
# -s18kx-nra, whose step-path registration cost ~30% P throughput at c192)
# keeps up with the last stage at c500/c900.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-rw4"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx"],
    "pp_stage3_register_workers": ("4",),
}
# -s18kx with the Stage-3 pack's host sync on the register worker instead of
# the step thread (pp_stage3_pack_sync_deferred): the step thread no longer
# waits for its forward in wait_for_save, so the next step's host work
# overlaps the device.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx"],
    "pp_stage3_pack_sync_deferred": ("on",),
}
# -s18kx-psd with Stage-3 staging rows taken per pull chunk, at most 8 of a
# request's chunks packed but not terminal (pp_stage3_chunk_staging): a huge
# prompt no longer holds the FIFO head while it waits for whole-request rows.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd"],
    "pp_stage3_chunk_staging": ("8",),
}
# -s18kx-psd-cs with a 16-chunk staging window per request instead of 8.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs"],
    "pp_stage3_chunk_staging": ("16",),
}


# -s18kx-psd-cs with four Stage-3 register workers (as -s18kx-rw4): the last
# stage's request-owned split registers one job per request, and one worker
# fell behind at every concurrency.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-rw4"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs"],
    "pp_stage3_register_workers": ("4",),
}

# -s18kx-psd-cs-rw4 with the Stage-3 cleanup and registry status probe RPCs
# on the register workers (pp_stage3_async_cleanup): every stage's step
# thread sat in recv() inside them to the one source controller.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-rw4-ac"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-rw4"],
    "pp_stage3_async_cleanup": ("on",),
}

# -s18kx-psd-cs16 with pp_stage3_async_cleanup (packed path: the same
# cleanup/probe RPCs move off the step thread).
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16-ac"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16"],
    "pp_stage3_async_cleanup": ("on",),
}


# Decode (D) engines of the DDP3 and s18c2 disaggregated decode recipes: the
# code path the D tree ran with these recipes' TPU_MINIMAX_M3_* environment
# (tests/models/minimax_m3/experimental/test_decode_profile_env_equivalence.py
# checks every slot against that environment). Every slot not named here is
# at its default, which is also the D tree's default for it.
# Recipe-side, not knobs:
# - TPU_RAIDEN_STAGE3_WIRE_DMA stays a recipe env var. It must be off on any
#   e2e D paired with the PP8 P (the producer lacks it and the wire layout
#   fingerprint fails closed); D-only legs may keep it. Off for DDP3
#   (request-owned + packed staging is refused).
# - Offload store_policy: the defaults are now the P opt-in ones
#   (store_ahead_factor 1, defer_loads false). A D recipe with the offloading
#   connector sets store_policy store_ahead_factor 2 and defer_loads true (the
#   D tree's defaults). The DDP3 D runs without offload.
# - TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER / TPU_SPEC_SYNTHETIC_ONE_ROW_VERIFY
#   keep the D tree's defaults (1 / 0); the D recipes also set them.
# The TPU_MINIMAX_M3_* values both D recipes set (same for both).
D_DECODE_RECIPE: dict[str, str] = {
    "combine_rs": "off",
    "dcp_candidates_slots": "6",
    "dcp_exchange_async": "on",
    "dcp_exchange_sc": "2",
    "dcp_exchange_scales": "on",
    "dcp_fused_comms": "none",
    "dcp_heads_merge_a2a_max_tokens": "96",
    "dcp_heads_merge_rh_i8_min_tokens": "0",
    "dcp_hp_decode_merge_a2a": "on",
    "dcp_hp_prefill_config": "8:64::1024",
    "dcp_hp_round_factor": "2",
    "dcp_hp_row_split": "on",
    "dcp_merge_lane_select": "on",
    "decode_glue_k25": "fold+merge",
    "dspark_context_kv_cat": "on",
    "dspark_one_kv_write": "on",
    "dspark_vp_q": "on",
    "fp8_split_bf16": "on",
    "fp8_split_max_rows": "96",
    "fp8_split_vmem_linears": (
        "qkv_proj@48-96;o_proj@48-48;gate_up_proj@48-48;down_proj@48-48"
    ),
    "fp8_widen_linears": (
        "qkv_proj@97-448;o_proj@97-448;shared_experts.gate_up_proj@64-512;"
        "mlp.gate_up_proj@97-192;mlp.down_proj@97-448"
    ),
    "fused_residual_ar": "32",
    "fused_residual_ar_rh_epilogue": "on",
    "hp_exchange_overlap_indexer": "on",
    "indexer_col_lookup": "on",
    "indexer_decode_k21": "cw",
    "indexer_decode_opt": (
        "noclamp+defer+lanes+ds+spread+pages256+even+oneclass+vout+half+unpair"
        "+pp3+pmin384+nb+cs34568+pair345+pairt768"
    ),
    "indexer_k20": "ds+fb",
    "indexer_large_pages_per_step": "64",
    "indexer_prefill_opt": "unpair+chunk16",
    "indexer_v2": "1",
    "index_fold_opt": "gather+compose+lookup+heads",
    "kv4_indexer_large_block_q": "1024",
    "kv4_shared_scales": "on",
    "moe_fold_dense_permute": "on",
    "msa_decode_one_call": "1",
    "msa_decode_opt": "pair+rows",
    "msa_decode_qk8_min_tokens": "16",
    "msa_decode_work_list_kernel": "1",
    "msa_index_reuse_decode": "none",
    "msa_max_free": "on",
    "msa_max_free_bound": "77.0",
    "msa_mxu_mask": "on",
    "msa_page_cache_sort": "packed",
    "msa_prefill_block_q": "32",
    "msa_prefill_k1": "split16+w56",
    "msa_prefill_k16": "1",
    "msa_prefill_k19": "1",
    "msa_prefill_k23": "srt64+rot",
    "msa_prefill_pages_per_step": "16",
    "msa_prefill_page_cache": "512",
    "msa_prefill_page_cache_tile_pages": "192",
    "msa_prefill_pairs": "2.1",
    "msa_prefill_precision": "qk8",
    "msa_prefill_widths": "2/4/6/8/12",
    "msa_write_runs_in_kernel_max_tokens": "512",
    "norm_weight_hoist": "on",
    "pt16": "on",
    "shared_in_combine": "on",
    "shared_in_combine_min_tokens": "4096",
    "spec_verify_bonus_rows": "on",
    "sp_a2a_e4m3": "on",
    "sp_a2a_oproj": "gather",
    "sp_e4m3_qkv": "on",
    "sp_e4m3_shared": "on",
    "sp_fp4_gather": "off",
    "sp_fp8_attn_gather": "on",
    "sp_fp8_gather": "on",
    "sp_fused_norm": "on",
    "sp_min_tokens": "1024",
    "sp_mode": "full",
    "sp_qrs": "off",
    "sp_qrs_min_tokens": "4096",
    "sp_qrs_parts": "4",
    "sp_quant_pallas": "2k",
}
# D-tree defaults of knobs the recipes leave unset where the knob default
# (P's) differs. sp_qrs_payload had no D default (unused with sp_qrs off);
# e4m3, the compliant payload.
D_DECODE_DEFAULTS: dict[str, str] = {
    "ar_norm_cost_estimate": "on",
    "ar_norm_max_rows": "512",
    "ar_norm_o_proj": "on",
    "ar_norm_qkv": "on",
    "ar_norm_qkv_max_rows": "448",
    "dcp_cand_exchange": "128-512",
    "dcp_gather_partners_min_bytes": "524288",
    "dcp_heads_merge_rh_cost_estimate": "on",
    "dcp_heads_merge_rh_max_tokens": "512",
    "dcp_kv_owner_write": "64-512",
    "dcp_pallas_gather": "rows=1-512,shared=1-512,cand=1-512,q=1-48,kvq=1-48,skvq=1-96",
    "dcp_q_after_kv": "on",
    "dcp_q_gather_fp8": "1-48,128-512",
    "kv4_gather_min_tokens": "1024",
    "msa_decode_packed_ids": "on",
    "router_weight_bf16": "on",
    "route_before_gather": "on",
    "sp_ag_qkv_min_tokens": "3072",
    "sp_gather_words": "on",
    "sp_kv_first_min_tokens": "8192",
    "sp_oproj_exchange_min_tokens": "4096",
    "sp_oproj_exchange_quant": "on",
    "sp_qrs_payload": "e4m3",
}
# Code the D tree ran unconditionally that is behind a knob here (gates and
# the D constants of P knobs). msa_decode_pair4 stays off (pair8 wins).
D_DECODE_ALWAYS: dict[str, str] = {
    # MSA decode attention / work list.
    "msa_decode_pair8": "on",
    "msa_decode_pv1": "on",
    "msa_work_list_v2": "on",
    "msa_decode_pair_lean": "on",
    "msa_decode_pair_widths": "on",
    "msa_decode_q_in_hbm": "on",
    "msa_whole_page_copy": "on",
    "msa_work_list_max_tiles": "256",
    "msa_fp4_window_write": "on",
    "msa_prefill_pairs_v3": "on",
    # DCP candidates, merges and head-parallel exchange.
    "dcp_stream_candidates": "on",
    "dcp_prefill_keys": "on",
    "dcp_merge_small_tiles": "on",
    "dcp_merge_net": "on",
    "dcp_lse_free_merge": "on",
    "dcp_hp_cand_words": "on",
    "dcp_hp_run_split_keys": "on",
    "dcp_q_send_exchange": "on",
    "dcp_hp_landed": "on",
    "dcp_hp_pairs_plan_ahead": "on",
    "dcp_tile_picks": "on",
    "hp_skip_empty_decode_rows": "on",
    "k25_fold_max_rows": "2048",
    # Head-major index query rotation (k29_glue "iqrot" only).
    "k29_glue": "iqrot",
    # Norm + rope and the indexer exchange.
    "qk_norm_rope_large_block": "on",
    "decode_q_prerotate": "on",
    "sc_exchange_sched_group": "on",
    # MoE route-plan fold (moe_fold_dense_permute comes from the recipe).
    "moe_route_plan": "on",
    "moe_fold_partial_tiles": "on",
    "moe_fold_windows": "on",
    "moe_fold_untiled_all": "on",
    "moe_fold_small_buckets": "on",
}
_D_DECODE = {**D_DECODE_RECIPE, **D_DECODE_DEFAULTS, **D_DECODE_ALWAYS}
# DDP3 (DCP 1, mns 48) D leg: no knob of its own beyond the shared set.
PROFILES["agentx-disagg-decode-ddp3"] = _derive("default", _D_DECODE)
# s18c2 (DCP 8) D gate: the shared set plus the hierarchical small all-reduce
# and the fused Stage-3 unpack (packed staging; DDP3 takes the owned path).
PROFILES["agentx-disagg-decode-s18c2"] = _derive(
    "default",
    {
        **_D_DECODE,
        "tp_ar_small_path": "hier",
        "staging_fused_unpack": "on",
        # Candidates and query heads in one Pallas gather (same bits; D legs
        # >= 0 at B1..B32), inherited by every derived s18c2 D profile.
        "dcp_cand_q_one_gather": "on",
    },
)
# -s18c2 with the two D levers of the 12-16 decode tree: every DCP group KV
# head projected on each rank (dcp_group_kv_proj: no K/V/index-query gather;
# +7.1 MB e4m3 qkv_proj a layer at TP8 / DCP8) and the row-scoped verify
# logits all-to-all of the keyed row-split verify
# (spec_verify_row_scoped_logits).
PROFILES["agentx-disagg-decode-s18c2-dk"] = _derive(
    "agentx-disagg-decode-s18c2",
    {"dcp_group_kv_proj": "on", "spec_verify_row_scoped_logits": "on"},
)
# One lever of -s18c2-dk each, for per-lever D legs.
PROFILES["agentx-disagg-decode-s18c2-gkv"] = _derive(
    "agentx-disagg-decode-s18c2", {"dcp_group_kv_proj": "on"}
)
PROFILES["agentx-disagg-decode-s18c2-rsl"] = _derive(
    "agentx-disagg-decode-s18c2", {"spec_verify_row_scoped_logits": "on"}
)
# Low-batch (interactivity) variants of -s18c2-dk for D legs at B4..B16:
# fused DCP comms up to 512 rows, NVFP4 dense MLP linears up to 256 rows,
# and both.
PROFILES["agentx-disagg-decode-s18c2-dk-fc"] = _derive(
    "agentx-disagg-decode-s18c2-dk", {"dcp_fused_comms": "1-512"}
)
PROFILES["agentx-disagg-decode-s18c2-dk-fp4"] = _derive(
    "agentx-disagg-decode-s18c2-dk",
    {"nvfp4_dense": "on", "nvfp4_dense_max_rows": "256"},
)
# -s18c2-dk with the fused residual all-reduce self-test's non-flat
# tolerance (the s18c2 tree had it): without it the hier small-row self-test
# fails at 8..32 rows and the RH epilogue is refused, so C is not armed.
PROFILES["agentx-disagg-decode-s18c2-dk-c"] = _derive(
    "agentx-disagg-decode-s18c2-dk", {"fused_residual_ar_selftest_nonflat_tol": "on"}
)
# -s18c2-dk (and -dk-c) with the standard row-split verify's logit rows
# (spec_verify_logit_rows), so spec_verify_bonus_rows is not left gathered.
PROFILES["agentx-disagg-decode-s18c2-dk-svlr"] = _derive(
    "agentx-disagg-decode-s18c2-dk", {"spec_verify_logit_rows": "on"}
)
PROFILES["agentx-disagg-decode-s18c2-dk-c-svlr"] = _derive(
    "agentx-disagg-decode-s18c2-dk-c", {"spec_verify_logit_rows": "on"}
)
# -s18c2-dk (-dk-e) and -s18c2-dk-c (-dk-ce) with the RH epilogue from 96
# rows: with tp_ar_small_path=hier the 64-row all-reduce takes the hier bf16
# path, not the e4m3-wire RH the epilogue fuses, so its self-test failed at
# 64 rows and refused every row.
PROFILES["agentx-disagg-decode-s18c2-dk-e"] = _derive(
    "agentx-disagg-decode-s18c2-dk", {"ar_norm_min_rows": "96"}
)
PROFILES["agentx-disagg-decode-s18c2-dk-ce"] = _derive(
    "agentx-disagg-decode-s18c2-dk-c", {"ar_norm_min_rows": "96"}
)
# Interactivity D: -s18c2-dk-e plus the two low-batch levers clipped to the
# rows where the B1..B32 D legs had them win: fused DCP comms up to 48 rows
# (B1/B4) and NVFP4 dense MLP linears up to 64 rows (B4/B8).
PROFILES["agentx-disagg-decode-s18c2-dk-lb"] = _derive(
    "agentx-disagg-decode-s18c2-dk-e",
    {"dcp_fused_comms": "1-48", "nvfp4_dense": "on", "nvfp4_dense_max_rows": "64"},
)
# Interactivity D without the RH epilogue (it measured slower than the
# widened e4m3 linears it displaces): -s18c2-dk plus fused DCP comms up to
# 48 rows and NVFP4 dense MLP linears up to 64 rows.
PROFILES["agentx-disagg-decode-s18c2-dk-lb2"] = _derive(
    "agentx-disagg-decode-s18c2-dk",
    {"dcp_fused_comms": "1-48", "nvfp4_dense": "on", "nvfp4_dense_max_rows": "64"},
)
# Mid/high-batch D: -s18c2-dk with W8A8 (e4m3 activations x e4m3 weights) dense
# linears at 256..512 rows (B32..B64 decode buckets).
PROFILES["agentx-disagg-decode-s18c2-dk-w8"] = _derive(
    "agentx-disagg-decode-s18c2-dk",
    {"fp8_w8a8_min_rows": "256", "fp8_w8a8_max_rows": "512"},
)
# -s18c2-dk without the 512-row (B64) cliffs: the group-KV qkv_proj's
# widened e4m3 matmul in two 256-row pieces at 448-512 rows (it does not fit
# VMEM whole) and o_proj's up to 512 rows, instead of the XLA dot; the
# sampler's top-p / top-k masks over 64 verify rows a rank in 2 x 32-row
# pieces, so their f32 probabilities stay in VMEM. Same bits.
PROFILES["agentx-disagg-decode-s18c2-dk-c512"] = _derive(
    "agentx-disagg-decode-s18c2-dk",
    {
        "fp8_widen_linears": (
            "qkv_proj@97-512;o_proj@97-512;shared_experts.gate_up_proj@64-512;"
            "mlp.gate_up_proj@97-192;mlp.down_proj@97-448"
        ),
        "fp8_widen_row_split": "on",
        "sampler_mask_row_chunk": "48",
    },
)
# Round-2 decode (v11a): -s18c2-dk-lb2 (fused DCP comms up to 48 rows, NVFP4
# dense MLP linears up to 64 rows) plus -s18c2-dk-c512's 512-row cliff fixes
# (widened qkv_proj / o_proj up to 512 rows in 256-row pieces, 48-row sampler
# mask chunks). The two touch disjoint row ranges (<=64 vs 97..512).
PROFILES["agentx-disagg-decode-s18c2-v11a"] = _derive(
    "agentx-disagg-decode-s18c2-dk-lb2",
    {
        "fp8_widen_linears": (
            "qkv_proj@97-512;o_proj@97-512;shared_experts.gate_up_proj@64-512;"
            "mlp.gate_up_proj@97-192;mlp.down_proj@97-448"
        ),
        "fp8_widen_row_split": "on",
        "sampler_mask_row_chunk": "48",
    },
)
# -s18c2-v11a with the DCP-attention candidates and query heads in one Pallas
# gather call at B1/B2 (dcp_cand_q_one_gather; same bits).
PROFILES["agentx-disagg-decode-s18c2-v11a-fa"] = _derive(
    "agentx-disagg-decode-s18c2-v11a", {"dcp_cand_q_one_gather": "on"}
)
# The 12-22 decode kernel set on -s18c2 (each item a knob; the shared ones
# drive shared hooks): DCP group KV projection, row-scoped verify logits,
# DCP send-merge attention (pairs / tight VMEM), the flat indexer decode
# kernels, MSA small sets (lean), the in-call work list, measured Pallas cost
# hints, per-bucket XLA dedup / options, stream fold compact, row-weighted
# replica moves, the top-p search chunk / probes and the all-reduce cost
# estimate.
D_DECODE_V12: dict[str, str] = {
    "dcp_group_kv_proj": "on",
    "spec_verify_row_scoped_logits": "on",
    "indexer_decode_opt": (
        "noclamp+defer+lanes+ds+spread+pages256+even+oneclass+vout+half+flat8"
        "+flatmin64+flat4max192"
    ),
    "dcp_send_merge": "16-16;32-32;192-512",
    "dcp_send_merge_pairs": "32-32;192-512",
    "dcp_send_merge_tight_vmem": "16-16;32-32;192-192;256-512",
    "msa_decode_small_sets": "48-128",
    "msa_decode_small_sets_lean": "64-128",
    "msa_decode_work_list_in_call": "32-32;64-64;160-160;256-512",
    "pallas_cost_hint": (
        "attend+scores+exchange+cands+send_words+qk_rope+split_dot+dense_moe"
    ),
    "pallas_cost_hint_rows": "128-256",
    "xla_dedup_min_bundles": (
        "16:100000000;32:100000000;48:100000000;64:100000000;96-128:100000000;160:3072;256:4096;512:1024"
    ),
    "xla_bucket_options": (
        "32:xla_tpu_flatten_conditional_in_emitter=true;"
        "48:xla_tpu_flatten_conditional_in_emitter=true+"
        "xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_lte:3145728}"
        "override_options{prefetch_eagerness:0.5}};"
        "64:xla_tpu_flatten_conditional_in_emitter=true+"
        "xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_lte:3145728}"
        "override_options{prefetch_eagerness:0.5}};"
        "96:xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_lte:262144}"
        "override_options{prefetch_eagerness:0.5}};"
        "128:xla_tpu_flatten_conditional_in_emitter=true;"
        "160:xla_tpu_flatten_conditional_in_emitter=true;"
        "192:xla_tpu_flatten_conditional_in_emitter=true;"
        "256:xla_tpu_preferred_prefetch_overrides=overrides{hlo_operand_filter{size_lte:3145728}"
        "override_options{prefetch_eagerness:0.5}}"
    ),
    "moe_fold_compact": "48-128:3;192-192:1;512-512",
    "moe_replica_assign_cost": "on",
    "sampler_topp_row_chunk": "32",
    "sampler_topp_search_probes": "3",
    "tp_ar_cost_estimate": "on",
}
PROFILES["agentx-disagg-decode-s18c2-v12"] = _derive(
    "agentx-disagg-decode-s18c2", D_DECODE_V12
)
# -s18c2-v12 plus the v11a levers that are not in the 12-22 set: fused DCP
# comms up to 48 rows (it takes those steps ahead of the send merge, so the
# send merge's 16 / 32-row steps run fused comms instead), NVFP4 dense MLP
# linears up to 64 rows, and the 512-row fixes (widened qkv_proj / o_proj up
# to 512 rows in 256-row pieces, 48-row sampler mask pieces, inside which the
# 32-row top-p chunk does not divide 48 and is skipped).
PROFILES["agentx-disagg-decode-s18c2-v12-v11a"] = _derive(
    "agentx-disagg-decode-s18c2-v12",
    {
        "dcp_fused_comms": "1-48",
        "nvfp4_dense": "on",
        "nvfp4_dense_max_rows": "64",
        "fp8_widen_linears": (
            "qkv_proj@97-512;o_proj@97-512;shared_experts.gate_up_proj@64-512;"
            "mlp.gate_up_proj@97-192;mlp.down_proj@97-448"
        ),
        "fp8_widen_row_split": "on",
        "sampler_mask_row_chunk": "48",
    },
)
# -s18c2-v12-v11a with the one-shot all-reduce at 40..64 rows (B6 / B8).
PROFILES["agentx-disagg-decode-s18c2-v12-v11a-os"] = _derive(
    "agentx-disagg-decode-s18c2-v12-v11a", {"tp_ar_oneshot_rows": "40-64"}
)
# WS3B compliant Decode (v12-w3): derived directly from the proven -s18c2-v12
# baseline (NOT -v11a-os, avoiding dcp_fused_comms displacing dcp_send_merge
# at 16/32 rows, lossy dual-weight nvfp4_dense, 40-64 high-VMEM/4x-ICI oneshot,
# and sampler_mask_row_chunk=48 breaking 32-row top-p chunking):
# - one-shot TP all-reduce at B1..B4 (8..32 rows: 2.0-5.1 MiB VMEM, 1 round,
#   exact rank-ordered f32, with cost_estimate and unchecked DMA), while
#   keeping tp_ar_small_path=hier at 40..64 rows (3.25-4.0 MiB VMEM, 1.5x ICI);
# - fused_residual_ar=0 / rh_epilogue=off so the newly passing 8..32 flat-bit
#   self-test cannot arm residual_ar and displace fp8_split (48..96) or
#   fp8_widen_linears (97..512) with XLA reference_matmul;
# - explicit compliant FP8 RH wire (tp_ar_rh_wire=e4m3, tp_ar_rh_bf16_rows=512);
# - bit-exact 512-row widened linears (qkv_proj/o_proj/mlp.down_proj@97-512 +
#   fp8_widen_row_split=on);
# - pt16=off (explicit pt32, 256 KiB <= 768 KiB SMEM at mns=64/1M/DCP8,
#   removes any 65,536-page ceiling cleanly for dgmu=0.92-0.94).
# Keeps fp8_draft_linears=off (preserves DSpark AR+MLP/QKV fusion) and
# msa_local_heads_glue=off (inert on TP8/DCP8 Decode).
PROFILES["agentx-disagg-decode-s18c2-v12-w3"] = _derive(
    "agentx-disagg-decode-s18c2-v12",
    {
        "tp_ar_oneshot_rows": "8-32",
        "tp_ar_rh_wire": "e4m3",
        "tp_ar_rh_bf16_rows": "512",
        "fused_residual_ar": "0",
        "fused_residual_ar_rh_epilogue": "off",
        "fp8_widen_linears": (
            "qkv_proj@97-512;o_proj@97-512;shared_experts.gate_up_proj@64-512;"
            "mlp.gate_up_proj@97-192;mlp.down_proj@97-512"
        ),
        "fp8_widen_row_split": "on",
        "pt16": "off",
    },
)
# Wave 8 Decode profile (built on GSM8K-certified 96.66%/0-garbles s18c2-v12-w3):
#   - staging_fused_unpack=on: bit-exact Pallas fused Stage-3 packed-row unpack;
#   - flat16min512: the indexer's flat stream walks 16 chunks per grid step
#     from 512 query rows (bit-exact; one MXU fill and drain per 512 pages);
#   - the pairs send pipeline of the 32- and 192-512-row sending attention
#     calls (bit-exact; send_first only from 288 rows, where the diagonal
#     chip's two-hop block is large enough to pay), and the sending steps'
#     selections put in the call's head order by a one-hot select (not at 256
#     rows, where the twin's program exposed an all-gather with it);
#   - TPU_TIGHT_VMEM's limit for the sending attention call at 224 rows too
#     (bit-exact; outside it XLA copies the call's received blocks);
#   - the attention call sends its partials at 40-160 rows too, in place of
#     the all-to-all (40 / 56 rows: raw blocks, the same bits) or the
#     recursive-halving bf16 merge (48, 64-160 rows: pairs, the merge the
#     192-512-row steps already take);
#   - picks1024: from 1024 query rows the flat stream picks the decode
#     candidates from its VMEM scores as their tiles complete, beside its
#     matmuls, instead of a separate candidates call (bit-exact), except at
#     1280 rows (320 tokens: nopicks1280);
#   - per-layer kernels of up to 8192 bundles inlined at 224, 288-320 and
#     416-448 tokens, up to 4096 at 192 and 6144 at 352-384
#     (xla_dedup_min_bundles; code placement only, same bits).
#   - conditionals flattened into the emitted code at 256-448 tokens
#     (xla_bucket_options; code placement only, same bits);
#   - the sending attention's rows padded to whole tile sets from 224 tokens
#     (msa_decode_whole_sets_min_tokens; same bits): no closing 4-tile set's
#     bodies in the 224-token call's code, which keeps it a shared function
#     (at 160 the served capture shows no overlay cost to remove, and the
#     padding itself costs ~2.3 us a call);
#   - the folded MoE kernel's cold loops rolled at 352-448 tokens
#     (moe_fold_compact level 2; code size only, same bits).
PROFILES["agentx-disagg-decode-s18c2-v12-w8"] = _derive(
    "agentx-disagg-decode-s18c2-v12-w3",
    {
        "dcp_send_merge": "16-16;32-512",
        "dcp_send_merge_pairs": "32-32;48-48;64-512",
        "dcp_send_merge_tight_vmem": "16-16;32-512",
        "staging_fused_unpack": "on",
        "indexer_decode_opt": (
            D_DECODE_V12["indexer_decode_opt"] + "+flat16min512+picks1024+nopicks1280"
        ),
        "dcp_send_merge_pair_defer": "32-32;48-48;64-512",
        "dcp_send_merge_pair_early": "32-32;48-48;64-512",
        "dcp_send_merge_pair_send_first": "288-512",
        "dcp_send_merge_order_select": "16-16;32-32;192-224;288-512",
        "msa_decode_whole_sets_min_tokens": "224",
        # Kernels of up to 8192 bundles inlined per layer at 192-224 and
        # 288-448 tokens (the compiler's default there called one shared
        # copy, whose code load landed in the short ops ahead of the block
        # scores), except: at 192 tokens kernels of 4096+ bundles stay shared
        # and at 352-384 those of 6144+ (fewer inlined kernels cross an
        # instruction overlay boundary each layer, while the shared copies
        # still stay loaded): code placement only, same bits.
        "xla_dedup_min_bundles": (
            D_DECODE_V12["xla_dedup_min_bundles"]
            + ";192:4096;224:8192;288-320:8192;352-384:6144;416-448:8192"
        ),
        # Conditionals flattened into the emitted code at 256-448 tokens too
        # (128-192 already are): the token-rows lax.cond's taken branch no
        # longer waits for its own code to load; code placement only, same bits.
        "xla_bucket_options": (
            D_DECODE_V12["xla_bucket_options"].replace(
                "256:", "256:xla_tpu_flatten_conditional_in_emitter=true+"
            )
            + ";288-448:xla_tpu_flatten_conditional_in_emitter=true"
        ),
        # The folded MoE kernel's cold loops rolled (compact level 2) at
        # 352-448 tokens too: its one shared copy, called by every MoE
        # layer, shrinks from 37k to 22k bundles at 448 and its code load
        # hides under the ops ahead of the call; same bits.
        "moe_fold_compact": "48-128:3;192-192:1;352-448;512-512",
    },
)
PROFILES["agentx-disagg-decode-s18c2-dk-lc"] = _derive(
    "agentx-disagg-decode-s18c2-dk",
    {"dcp_fused_comms": "1-512", "nvfp4_dense": "on", "nvfp4_dense_max_rows": "256"},
)

# -s18kx-psd-cs with the last-W draft KV window on the draft stage
# (pp_draft_kv_window): the last stage's pool no longer pays the draft pages
# per block; the side pool keeps 128 finished windows for prefix hits.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-dw"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs"],
    "pp_draft_kv_window": ("128",),
}
# -s18kx-psd-cs16 with the same last-W draft KV window (128 windows).
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16-dw"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16"],
    "pp_draft_kv_window": ("128",),
}
# -s18kx-psd-cs16-dw with pp_stage3_async_cleanup (as -s18kx-psd-cs16-ac): the
# packed r20 stack of the draft KV window and the off-step cleanup RPCs.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16-dw-ac"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16-dw"],
    "pp_stage3_async_cleanup": ("on",),
}
# -s18kx-psd-cs16-dw-ac with the scheduler-side host load finish (r21).
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16-dw-ac-sf"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16-dw-ac"],
    "staging_sched_finish": ("on",),
}
# -s18kx-psd-cs16-dw-ac-sf with two long prompts running at once.
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16-dw-ac-sf-mlr2"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16-dw-ac-sf"],
    "pp_max_long_running": ("2",),
}
# -pt32: int32 block tables (pt16 off), so the KV pool may pass 2^16 pages
# (the packed table holds 16-bit ids). The runner then fits the table in the
# 768 KiB int32 SMEM budget (24 requests at 1M per forward).
for _name in (
    "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16-dw-ac-sf",
    "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16-dw-ac-sf-mlr2",
    "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-rw4-ac",
):
    PROFILES[_name + "-pt32"] = {**PROFILES[_name], "pt16": ("off",)}
    # -pt32-b640: the same with a 640 KiB int32 table budget (20 requests at
    # 1M per forward), the fallback if the kernels run out of SMEM at 768 KiB.
    PROFILES[_name + "-pt32-b640"] = {
        **PROFILES[_name + "-pt32"],
        "page_table_smem_kib": ("640",),
    }
del _name

PROFILES["agentx-disagg-decode-ddp3-opt"] = _derive(
    "default",
    {
        **_D_DECODE,
        "spec_verify_logit_rows": "on",
        "ar_norm_max_rows": "640",
        "dcp_cand_exchange": "128-640",
        "dcp_heads_merge_rh_max_tokens": "640",
        "dcp_kv_owner_write": "64-640",
        "dcp_pallas_gather": (
            "rows=1-640,shared=1-640,cand=1-640,q=1-48,kvq=1-48,skvq=1-96"
        ),
        "dcp_q_gather_fp8": "1-48,128-640",
        "fp8_widen_linears": (
            "qkv_proj@97-448;o_proj@97-448;shared_experts.gate_up_proj@64-640;"
            "mlp.gate_up_proj@97-192;mlp.down_proj@97-448"
        ),
        "msa_write_runs_in_kernel_max_tokens": "1024",
    },
)
PROFILES["agentx-disagg-decode-ddp3-opt-tb128"] = _derive(
    "default",
    {
        **_D_DECODE,
        "msa_wide_decode_max_tokens": "1024",
        "spec_verify_logit_rows": "on",
        "ar_norm_max_rows": "1024",
        "dcp_cand_exchange": "128-1024",
        "dcp_heads_merge_rh_max_tokens": "1024",
        "dcp_kv_owner_write": "64-1024",
        "dcp_pallas_gather": (
            "rows=1-1024,shared=1-1024,cand=1-1024,q=1-48,kvq=1-48,skvq=1-96"
        ),
        "dcp_q_gather_fp8": "1-48,128-1024",
        "fp8_widen_linears": (
            "qkv_proj@97-448;o_proj@97-448;shared_experts.gate_up_proj@64-1024;"
            "mlp.gate_up_proj@97-192;mlp.down_proj@97-1024"
        ),
        "msa_write_runs_in_kernel_max_tokens": "1024",
    },
)
PROFILES["agentx-disagg-decode-ddp3-opt-r19a"] = dict(
    PROFILES["agentx-disagg-decode-ddp3-opt-tb128"]
)
PROFILES["agentx-disagg-decode-ddp3-opt-r20b-nvfp4d"] = {
    **PROFILES["agentx-disagg-decode-ddp3-opt-r19a"],
    "sp_a2a_oproj": ("off",),
    "nvfp4_dense": ("on",),
    "nvfp4_dense_linears": ("gate_up_proj,down_proj,o_proj,qkv_proj",),
    "nvfp4_dense_split": ("1",),
    "nvfp4_dense_max_rows": ("0",),
}
PROFILES["agentx-disagg-decode-ddp3-opt-r20b-nvfp4d-gated"] = {
    **PROFILES["agentx-disagg-decode-ddp3-opt-r20b-nvfp4d"],
    "nvfp4_dense_max_rows": ("256",),
}
PROFILES["agentx-disagg-decode-ddp3-opt-r21b-attnvfp4"] = {
    **PROFILES["agentx-disagg-decode-ddp3-opt-r19a"],
    "sp_a2a_oproj": ("off",),
    "nvfp4_dense": ("on",),
    "nvfp4_dense_linears": ("qkv_proj,o_proj,mlp.gate_up_proj,mlp.down_proj",),
    "nvfp4_dense_split": ("1",),
    "nvfp4_dense_max_rows": ("0",),
}
PROFILES["agentx-disagg-decode-ddp3-opt-r22b-gated32"] = {
    **PROFILES["agentx-disagg-decode-ddp3-opt-r21b-attnvfp4"],
    "nvfp4_dense_max_rows": ("32",),
}
PROFILES["agentx-disagg-decode-ddp3-opt-r23a-qkvonvfp4"] = {
    **PROFILES["agentx-disagg-decode-ddp3-opt-r19a"],
    "sp_a2a_oproj": ("off",),
    "nvfp4_dense": ("on",),
    "nvfp4_dense_linears": ("qkv_proj,o_proj",),
    "nvfp4_dense_split": ("1",),
    "nvfp4_dense_max_rows": ("0",),
}
PROFILES["agentx-disagg-decode-ddp3-opt-r23b-qkvogated48"] = {
    **PROFILES["agentx-disagg-decode-ddp3-opt-r23a-qkvonvfp4"],
    "nvfp4_dense_max_rows": ("48",),
}
PROFILES["agentx-disagg-decode-ddp3-opt-r19b"] = {
    **PROFILES["agentx-disagg-decode-ddp3-opt-tb128"],
    "pp_prefill_q_prerotate": ("on",),
    "msa_local_heads_glue": ("on",),
}
PROFILES["agentx-disagg-decode-ddp3-opt-r19c"] = {
    **PROFILES["agentx-disagg-decode-ddp3-opt-r19b"],
    "fp8_draft_linears": ("on",),
}
PROFILES["agentx-disagg-decode-ddp3-opt-r18a"] = {
    **PROFILES["agentx-disagg-decode-ddp3-opt-tb128"],
    "pp_prefill_q_prerotate": ("on",),
    "msa_local_heads_glue": ("on",),
}
PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-rw4-ac-sf-mlr2-pt32-b640"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-rw4-ac-pt32-b640"],
    "staging_sched_finish": ("on",),
    "pp_max_long_running": ("2",),
}
PROFILES["agentx-disagg-prefill-r24a-bitexact"] = {
    **PROFILES["agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-rw4-ac-sf-mlr2-pt32-b640"],
    "pp_stage3_chunk_staging": ("16",),
    "indexer_prefill_glue": ("rowmax+lanes",),
    "pp_dspark_handoff_async": ("on",),
}
# The fp8 large-class prefill tiles hold 4096 folded query rows (2048 on
# steps of fewer than 8192 rows): each page's keys are read and pushed for
# half as many tiles, the same candidates.
PROFILES["agentx-disagg-prefill-r24b-fp8idx"] = {
    **PROFILES["agentx-disagg-prefill-r24a-bitexact"],
    "indexer_fp8_scores": ("2",),
    "kv4_indexer_large_block_q": ("4096",),
}
PROFILES["agentx-disagg-prefill-r24a-dw256"] = {
    **PROFILES["agentx-disagg-prefill-r24a-bitexact"],
    "pp_draft_kv_window": ("256",),
}
PROFILES["agentx-disagg-prefill-r24b-fp8idx-dw256"] = {
    **PROFILES["agentx-disagg-prefill-r24b-fp8idx"],
    "pp_draft_kv_window": ("256",),
}
PROFILES["agentx-disagg-prefill-r24a-dw1024"] = {
    **PROFILES["agentx-disagg-prefill-r24a-bitexact"],
    "pp_draft_kv_window": ("1024",),
}
PROFILES["agentx-disagg-prefill-r24b-fp8idx-dw1024"] = {
    **PROFILES["agentx-disagg-prefill-r24b-fp8idx"],
    "pp_draft_kv_window": ("1024",),
}
PROFILES["agentx-eval-tp8-r23b-fp8idx"] = {
    **PROFILES["agentx-disagg-decode-ddp3-opt-r23b-qkvogated48"],
    "indexer_tile_clip": ("on",),
    "indexer_prescaled_keys": ("2",),
    "indexer_fp8_scores": ("2",),
    "indexer_fused_picks": ("off",),
}
PROFILES["agentx-disagg-prefill-r24a-dw1024-rw8"] = {
    **PROFILES["agentx-disagg-prefill-r24a-dw1024"],
    "pp_stage3_register_workers": ("8",),
}
# staging_fused_pack: the Stage-3 packed rows by one Pallas kernel (the same
# bytes), inherited by every r25 PP8 P profile. pp_ring_extra_steps 2: a step
# in flight holds its prompts' running slots until its output returns, so at
# max_num_seqs 10 a shorter queue of steps admits more prompts than the
# default 4 extra steps does.
PROFILES["agentx-disagg-prefill-r24b-fp8idx-dw1024-rw8"] = {
    **PROFILES["agentx-disagg-prefill-r24b-fp8idx-dw1024"],
    "pp_stage3_register_workers": ("8",),
    "staging_fused_pack": ("on",),
    "pp_ring_extra_steps": ("2",),
}
PROFILES["agentx-disagg-prefill-r25-pp8-roofline"] = {
    **PROFILES["agentx-disagg-prefill-r24b-fp8idx-dw1024-rw8"],
    "msa_prefill_k27": ("w512+i4+u32+b1+g1+q3+h1+r1+t0+c2+s2+f8+k2048",),
    "msa_local_heads_glue": ("on",),
    "sp_fused_norm": ("on",),
    "sp_quant_pallas": ("2k",),
}
PROFILES["agentx-disagg-prefill-r25b-clean"] = {
    **PROFILES["agentx-disagg-prefill-r24b-fp8idx-dw1024-rw8"],
    "msa_prefill_k27": ("0",),
    "msa_local_heads_glue": ("on",),
    "sp_fused_norm": ("on",),
    "sp_quant_pallas": ("2k",),
}
PROFILES["agentx-disagg-prefill-r25c-spnorm"] = {
    **PROFILES["agentx-disagg-prefill-r24b-fp8idx-dw1024-rw8"],
    "sp_fused_norm": ("on",),
}
PROFILES["agentx-disagg-prefill-r25d-spquant"] = {
    **PROFILES["agentx-disagg-prefill-r24b-fp8idx-dw1024-rw8"],
    "sp_quant_pallas": ("2k",),
}
# Wave 8 PP8 Prefill profile (built on GSM8K-certified 96.66%/0-garbles r25d-spquant):
#   - pp_stage3_pull_chunk_tokens=8192: halves Stage-3 chunk count and Decode
#     submit-queue RPCs per request (4096 -> 8192 tokens/chunk).
#   - msa_prefill_pairs_unpack_hoist stays off: on the TP1 PP8 call (4 KV heads
#     x 8192 tokens, 81,920- and 163,840-entry page tables) the per-block unpack
#     ran 7-27% faster than the hoisted one.
PROFILES["agentx-disagg-prefill-r25e-pp8-opt"] = {
    **PROFILES["agentx-disagg-prefill-r25d-spquant"],
    "pp_stage3_pull_chunk_tokens": ("8192",),
}
PROFILES["agentx-disagg-decode-ddp3-opt-r23c-fast"] = {
    **PROFILES["agentx-disagg-decode-ddp3-opt-r23b-qkvogated48"],
    "fp8_draft_linears": ("on",),
    "msa_local_heads_glue": ("on",),
}
