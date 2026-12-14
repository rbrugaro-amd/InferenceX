# vllm B=14 runs/20261211T0214Z_k31-vllm-c64-repro/analysis/vd_rank0.pkl

## KDA: 15 kernels, span 293 us, kernel sum 431 us, steps 30
     0.0    13.8  main allreduce_attnres_rmsnorm_h7168_ranks8_prefix_norm.kd
    13.8    24.5  main hgemm_bf16_t96x128x64x4_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
    38.3     4.7  main _kda_fb_gemm_kernel.kd
    43.2     5.1  main _causal_conv1d_update_kernel.kd
    48.4     9.1  main kda_verify_rmsnorm_h12_d128_t5_nw16.kd
    57.3     9.6  main hgemm_bf16_t64x64x64x6_ks1_w2x4x1_gm0_bias0_lnt_pft_0.kd
    66.9    13.7  main allreduce_attnres_rmsnorm_h7168_ranks8_prefix_norm.kd
    80.7    14.4  main router_fused_e896_h7168_mt5_ks8_w4n1_aux_row.kd
    95.3    14.7  main bf16_latent_down_mxfp4_quant_k7168_n3584_mt5_ks4_row_xcd.kd
   114.7    16.4  main hgemm_bf16_t64x64x64x6_kst4_w4x2x1_gm0_bias0_lnt_pft_0.kd
   117.1   146.9    s2 moe_experts_a4w4_situv2_h3584_i384_top16_bm16_kw4_pf3_tn256.kd
   131.3    17.0  main triton_poi_fused__to_copy_mul_sigmoid_slice_tanh_0.kd
   148.3   119.2  main hgemm_bf16_t64x64x64x6_ks1_w2x2x1_gm0_bias0_lnt_pft_0.kd
   265.0     4.2    s2 moe_reduce_slots_h3584_top16.kd
   275.4    17.7  main latent_tail_h3584_n896_fused_mpg1_rb4_g6_n2.kd

## DSA: 30 kernels, span 523 us, kernel sum 694 us, steps 29
     0.0    13.4  main allreduce_attnres_rmsnorm_h7168_ranks8_prefix_norm.kd
    17.6    10.0  main wvSplitKrc_<__hip_bfloat16, 64, 16, 4, 8, 1, 128, 4, 1, 1>
    20.4    14.8    s2 hgemm_bf16_t96x64x64x5_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
    27.5     9.4  main wvSplitKrc_<__hip_bfloat16, 64, 16, 4, 8, 1, 128, 4, 1, 1>
    35.3     4.0    s2 kernel.kd
    44.1     6.9    s2 hgemm_bf16_t32x32x64x8_ks1_w1x2x1_gm0_bias0_lnt_pft_0.kd
    46.8     7.6  main hgemm_bf16_t48x32x128x4_ks1_w1x2x2_gm0_bias0_lnt_pft_0.kd
    51.0     5.1    s2 vllm::concat_and_cache_mla_kernel<__hip_bfloat16, unsigned char, 
    54.6     5.0  main _norm_quantize_key.kd
    56.1     7.0    s2 Cijk_Ailk_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x48x64_MI16x16x1_SN_LDSB0_AFC
    60.0     5.8  main _quantize_query_weights.kd
    63.4     5.2    s2 at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_im
    66.0    19.4  main pa_mqa_logits_fp4_rowgroup_kernel_0.kd
    68.6    12.5    s2 triton_poi_fused__to_copy_clamp_mul_reciprocal_view_0.kd
    81.8    19.0    s2 aiter::allgather_lastdim<float, 8>
    85.2    38.9  main radix_topk_one_block_decode_mixed_k2048_b1024_w64_v1_s0.kd
   123.8   127.3  main dcp8_topk_gather_merge_top2048.kd
   255.5     9.8  main hgemm_bf16_t64x64x64x6_kst4_w4x2x1_gm0_bias0_lnt_pft_0.kd
   257.9    24.1    s2 sparse_mla_fp8ds_mh_gfx950_h96_g2_w2_l1_flydsl_qfp8_kv576_fp8pv.kd
   289.8    20.3  main dcp8_lse_combine_vup_mla_h12_kv512_m5_e_gate.kd
   308.4     9.1  main hgemm_bf16_t64x64x64x6_ks1_w2x4x1_gm0_bias0_lnt_pft_0.kd
   317.5    14.6  main allreduce_attnres_rmsnorm_h7168_ranks8_prefix_norm.kd
   332.0    14.4  main router_fused_e896_h7168_mt5_ks8_w4n1_aux_row.kd
   346.2    14.8  main bf16_latent_down_mxfp4_quant_k7168_n3584_mt5_ks4_row_xcd.kd
   366.3    16.5  main hgemm_bf16_t64x64x64x6_kst4_w4x2x1_gm0_bias0_lnt_pft_0.kd
   368.6   123.4    s2 moe_experts_a4w4_situv2_h3584_i384_top16_bm16_kw4_pf3_tn256.kd
   382.7    17.0  main triton_poi_fused__to_copy_mul_sigmoid_slice_tanh_0.kd
   400.0    95.6  main hgemm_bf16_t64x64x64x6_ks1_w2x2x1_gm0_bias0_lnt_pft_0.kd
   493.9     4.3    s2 moe_reduce_slots_h3584_top16.kd
   503.9    18.7  main latent_tail_h3584_n896_fused_mpg1_rb4_g6_n2.kd

## after verify (sampling, draft, prep of next step): 102 kernels, span 1512 us, kernel sum 1482 us, steps 30
     0.0     4.4  main __amd_rocclr_copyBuffer.kd
     4.4     4.5  main __amd_rocclr_copyBuffer.kd
     9.3     4.4  main __amd_rocclr_copyBuffer.kd
    14.3     4.5  main __amd_rocclr_copyBuffer.kd
    18.7     4.4  main __amd_rocclr_copyBuffer.kd
    23.4     3.8  main __amd_rocclr_copyBuffer.kd
    33.9     4.4  main _ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi32ELb0ELb0ELb1ELi1ELb0EE
    38.9    50.1  main bf16_gemm_n20480_k7168_band_tm80_bk128_gather.kd
    88.7    67.7  main all_to_all_bf16_n20480_ranks8_push_all.kd
   156.7     5.1  main all_to_all_bf16_n20480_ranks8_wait.kd
   162.5     4.4  main _gather_draft_sampled_kernel.kd
   167.2     5.1  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   172.5    15.2  main _compute_local_logits_stats_kernel.kd
   187.6     9.9  main _rejection_kernel.kd
   197.4    18.5  main _resample_kernel.kd
   215.8     4.6  main _insert_resampled_kernel.kd
   220.7     3.6  main _get_num_sampled_and_rejected_kernel.kd
   234.9     5.7  main _post_update_kernel.kd
   237.6     4.7    s2 __amd_rocclr_copyBuffer.kd
   240.7     5.4  main _scatter_num_accepted_kernel.kd
   242.8     4.0    s2 __amd_rocclr_copyBuffer.kd
   245.9     5.7  main _prepare_commit_plan_kernel.kd
   252.1    13.2  main _compact_conv_state_kernel.kd
   265.9   120.1  main _commit_kda_state_kernel.kd
   387.1     4.5  main _prepare_commit_plan_kernel.kd
   391.7    13.7  main _compact_conv_state_kernel.kd
   406.1   123.7  main _commit_kda_state_kernel.kd
   530.4     4.5  main _prepare_commit_plan_kernel.kd
   535.4    14.0  main _compact_conv_state_kernel.kd
   549.2   125.9  main _commit_kda_state_kernel.kd
   675.8     4.3  main _postprocess_recoverssm_align_kernel.kd
   680.2     4.3  main _postprocess_recoverssm_align_kernel.kd
   684.5     4.5  main _postprocess_recoverssm_align_kernel.kd
   689.5     5.1  main __amd_rocclr_copyBuffer.kd
   695.1    12.2  main postprocess_mamba_fused_kernel.kd
   707.1     7.1  main _prepare_dflash_inputs_kernel.kd
   714.3     5.2  main bf16_pack_rows_k35840.kd
   719.6    18.2  main bf16_linear_n896_k35840_mt5_g4_sk16_d4_w1x2.kd
   738.1    32.7  main bf16_reduce_gather_norm_n896_ranks8_sk16.kd
   770.2     9.6  main Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x96x64_MI16x16x1_SN_LDSB0_AFC
   779.9     6.1  main Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU16_VW4.kd
   786.0     4.4  main norm_rope_insert_d64_rot64_q0_kv2_l5_p1280_bf16.kd
   790.6     4.1  main _dcp_local_seq_lens_kernel.kd
   795.0     5.8  main vocab_gather_h7168_ranks8_i32_t128.kd
   800.8     4.4  main _ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi32ELb0ELb0ELb1ELi1ELb0EE
   805.5     8.1  main hgemm_bf16_t64x32x64x5_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
   813.3     4.7  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
   818.4    10.2  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
   828.6     4.9  main _swa_gqa_combine.kd
   833.5     5.6  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
   839.1    18.0  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   857.6     4.4  main _pack_tiles_kernel.kd
   862.7    17.9  main bf16_mlp_gemm_k7168_n3584_mt4_g4_sk4_d4_w1x4_m2.kd
   881.1    10.9  main bf16_mlp_gemm_k1792_n7168_mt4_g2_sk1_d4_w1x2_m1.kd
   892.2    13.5  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   905.7     8.0  main hgemm_bf16_t64x32x64x5_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
   913.7     4.2  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
   918.7    10.1  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
   928.8     4.7  main _swa_gqa_combine.kd
   933.4     5.2  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
   938.7    13.9  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   953.1     4.4  main _pack_tiles_kernel.kd
   958.1    15.7  main bf16_mlp_gemm_k7168_n3584_mt4_g4_sk4_d4_w1x4_m2.kd
   973.8    10.4  main bf16_mlp_gemm_k1792_n7168_mt4_g2_sk1_d4_w1x2_m1.kd
   984.3    14.0  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   998.4     7.9  main hgemm_bf16_t64x32x64x5_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
  1006.4     4.2  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
  1010.7     9.9  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
  1020.7     4.7  main _swa_gqa_combine.kd
  1025.4     5.2  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
  1030.5    13.5  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1044.0     4.4  main _pack_tiles_kernel.kd
  1048.4    16.0  main bf16_mlp_gemm_k7168_n3584_mt4_g4_sk4_d4_w1x4_m2.kd
  1064.4    10.6  main bf16_mlp_gemm_k1792_n7168_mt4_g2_sk1_d4_w1x2_m1.kd
  1074.9    13.0  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1087.9     7.8  main hgemm_bf16_t64x32x64x5_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
  1095.7     4.2  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
  1100.2    10.0  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
  1110.1     4.7  main _swa_gqa_combine.kd
  1115.2     5.3  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
  1120.7    13.4  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1133.8     4.4  main _pack_tiles_kernel.kd
  1138.8    15.8  main bf16_mlp_gemm_k7168_n3584_mt4_g4_sk4_d4_w1x4_m2.kd
  1154.7    10.2  main bf16_mlp_gemm_k1792_n7168_mt4_g2_sk1_d4_w1x2_m1.kd
  1165.3    13.2  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1178.4     7.9  main hgemm_bf16_t64x32x64x5_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
  1186.1     4.2  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
  1190.5     9.7  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
  1200.2     4.5  main _swa_gqa_combine.kd
  1205.2     5.3  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
  1211.1    14.0  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1224.9     4.4  main _pack_tiles_kernel.kd
  1229.6    15.6  main bf16_mlp_gemm_k7168_n3584_mt4_g4_sk4_d4_w1x4_m2.kd
  1245.2    10.2  main bf16_mlp_gemm_k1792_n7168_mt4_g2_sk1_d4_w1x2_m1.kd
  1255.4    13.5  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1269.8     4.8  main at::native::vectorized_gather_kernel<16, long>
  1274.5    47.8  main bf16_gemm_n20480_k7168_band_tm64_bk128_gather.kd
  1322.1    56.4  main all_to_all_bf16_n20480_ranks8_push_all.kd
  1379.3     4.8  main all_to_all_bf16_n20480_ranks8_wait.kd
  1384.6   115.4  main markov_gumbel_chain_v163840_r512_mt1_k4.kd
  1503.9     4.3  main at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<at::
  1508.2     4.3  main at::native::vectorized_gather_kernel<16, long>
