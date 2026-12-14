# vllm B=12 runs/20261211T0214Z_k31-vllm-c64-repro/analysis/vd_rank0.pkl

## KDA: 14 kernels, span 274 us, kernel sum 402 us, steps 19
     0.0    13.2  main allreduce_attnres_rmsnorm_h7168_ranks8_prefix_norm.kd
    13.2    22.0  main hgemm_bf16_t64x128x128x3_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
    35.2     4.8  main _kda_fb_gemm_kernel.kd
    40.4     5.0  main _causal_conv1d_update_kernel.kd
    45.5     9.0  main kda_verify_rmsnorm_h12_d128_t5_nw16.kd
    54.4     9.4  main _gemm_a16_w16_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SI
    63.8    13.0  main allreduce_attnres_rmsnorm_h7168_ranks8_prefix_norm.kd
    76.8    13.5  main router_fused_e896_h7168_mt4_ks8_w4n1_aux_row.kd
    90.8    13.8  main bf16_latent_down_mxfp4_quant_k7168_n3584_mt4_ks4_row_xcd.kd
   109.4    13.8  main hgemm_bf16_t64x64x64x6_kst4_w4x2x1_gm0_bias0_lnt_pft_0.kd
   112.3   138.8    s6 moe_experts_a4w4_situv2_h3584_i384_top16_bm16_kw4_pf3_tn256.kd
   123.1    14.4  main triton_poi_fused__to_copy_mul_sigmoid_slice_tanh_0.kd
   137.5   114.5  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
   257.7    16.2  main latent_tail_h3584_n896_fused_mpg1_rb1_g4_n2_slots.kd

## DSA: 29 kernels, span 486 us, kernel sum 631 us, steps 16
     0.0    12.7  main allreduce_attnres_rmsnorm_h7168_ranks8_prefix_norm.kd
    17.2     7.3  main wvSplitKrc_<__hip_bfloat16, 64, 16, 4, 8, 1, 64, 4, 1, 1>
    20.1    14.3    s6 hgemm_bf16_t64x64x64x5_kst4_w4x2x1_gm0_bias0_lnt_pft_0.kd
    24.5     6.2  main wvSplitKrc_<__hip_bfloat16, 64, 16, 4, 8, 1, 64, 4, 1, 1>
    34.4     3.8    s6 kernel.kd
    43.4     5.7    s6 hgemm_bf16_t16x32x128x5_ks1_w1x1x2_gm0_bias0_lnt_pft_0.kd
    46.2    10.9  main _gemm_a16_w16_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SI
    49.2     5.0    s6 vllm::concat_and_cache_mla_kernel<__hip_bfloat16, unsigned char, 
    54.1     6.9    s6 Cijk_Ailk_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x32x64_MI16x16x1_SN_LDSB0_AFC
    56.9     5.5  main _norm_quantize_key.kd
    61.2     5.3    s6 at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_im
    62.3     5.3  main _quantize_query_weights.kd
    66.8     5.2    s6 triton_poi_fused__to_copy_clamp_mul_reciprocal_view_0.kd
    68.0    16.6  main pa_mqa_logits_fp4_rowgroup_kernel_0.kd
    72.2    19.4    s6 aiter::allgather_lastdim<float, 8>
    84.6    38.7  main radix_topk_one_block_decode_mixed_k2048_b1024_w64_v1_s0.kd
   124.0   107.7  main dcp8_topk_gather_merge_top2048.kd
   236.5     8.1  main hgemm_bf16_t64x64x64x6_kst4_w4x2x1_gm0_bias0_lnt_pft_0.kd
   239.3    22.9    s6 sparse_mla_fp8ds_mh_gfx950_h96_g2_w2_l1_flydsl_qfp8_kv576_fp8pv.kd
   268.9    18.1  main dcp8_lse_combine_vup_mla_h12_kv512_m4_e_gate.kd
   287.4     8.8  main _gemm_a16_w16_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SI
   296.3    14.2  main allreduce_attnres_rmsnorm_h7168_ranks8_prefix_norm.kd
   310.0    13.6  main router_fused_e896_h7168_mt4_ks8_w4n1_aux_row.kd
   324.0    13.6  main bf16_latent_down_mxfp4_quant_k7168_n3584_mt4_ks4_row_xcd.kd
   342.3    13.4  main hgemm_bf16_t64x64x64x6_kst4_w4x2x1_gm0_bias0_lnt_pft_0.kd
   345.2   115.2    s6 moe_experts_a4w4_situv2_h3584_i384_top16_bm16_kw4_pf3_tn256.kd
   356.6    15.0  main triton_poi_fused__to_copy_mul_sigmoid_slice_tanh_0.kd
   371.7    92.0  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
   466.1    20.2  main latent_tail_h3584_n896_fused_mpg1_rb1_g4_n2_slots.kd

## after verify (sampling, draft, prep of next step): 101 kernels, span 1423 us, kernel sum 1391 us, steps 20
     0.0     4.5  main __amd_rocclr_copyBuffer.kd
     4.5     4.9  main __amd_rocclr_copyBuffer.kd
    10.0     4.7  main __amd_rocclr_copyBuffer.kd
    15.1     4.5  main __amd_rocclr_copyBuffer.kd
    19.6     4.6  main __amd_rocclr_copyBuffer.kd
    24.7     3.8  main __amd_rocclr_copyBuffer.kd
    35.1     5.0  main _ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi32ELb0ELb0ELb1ELi1ELb0EE
    40.2    48.6  main bf16_gemm_n20480_k7168_band_tm64_bk128_gather.kd
    89.1    59.7  main all_to_all_bf16_n20480_ranks8_push_all.kd
   148.8     5.4  main all_to_all_bf16_n20480_ranks8_wait.kd
   155.6     4.3  main _gather_draft_sampled_kernel.kd
   160.1     5.2  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   165.4    13.7  main _compute_local_logits_stats_kernel.kd
   179.1     9.2  main _rejection_kernel.kd
   188.4    16.9  main _resample_kernel.kd
   205.6     4.6  main _insert_resampled_kernel.kd
   210.6     3.6  main _get_num_sampled_and_rejected_kernel.kd
   223.4     5.9  main _post_update_kernel.kd
   226.4     4.7    s2 __amd_rocclr_copyBuffer.kd
   229.2     5.4  main _scatter_num_accepted_kernel.kd
   231.4     3.6    s2 __amd_rocclr_copyBuffer.kd
   234.8     5.7  main _prepare_commit_plan_kernel.kd
   240.4    12.2  main _compact_conv_state_kernel.kd
   253.2   105.2  main _commit_kda_state_kernel.kd
   358.8     4.5  main _prepare_commit_plan_kernel.kd
   363.5    12.4  main _compact_conv_state_kernel.kd
   375.9   108.6  main _commit_kda_state_kernel.kd
   484.6     4.5  main _prepare_commit_plan_kernel.kd
   490.1    13.1  main _compact_conv_state_kernel.kd
   503.1   111.3  main _commit_kda_state_kernel.kd
   613.9     4.5  main _postprocess_recoverssm_align_kernel.kd
   618.2     4.3  main _postprocess_recoverssm_align_kernel.kd
   623.1     4.7  main _postprocess_recoverssm_align_kernel.kd
   627.5     4.6  main __amd_rocclr_copyBuffer.kd
   633.1    11.1  main postprocess_mamba_fused_kernel.kd
   644.2     7.1  main _prepare_dflash_inputs_kernel.kd
   651.4     5.3  main bf16_pack_rows_k35840.kd
   657.4    18.4  main bf16_linear_n896_k35840_mt5_g4_sk16_d4_w1x2.kd
   675.3    33.2  main bf16_reduce_gather_norm_n896_ranks8_sk16.kd
   710.6    16.1  main Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x32x1024_MI16x16x1_SN_LDSB1_A
   726.6     4.6  main norm_rope_insert_d64_rot64_q0_kv2_l5_p1280_bf16.kd
   731.2     4.2  main _dcp_local_seq_lens_kernel.kd
   735.6     4.9  main vocab_gather_h7168_ranks8_i32_t128.kd
   740.3     4.8  main _ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi32ELb0ELb0ELb1ELi1ELb0EE
   745.3     7.5  main hgemm_bf16_t64x32x64x8_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
   755.2     4.7  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
   760.2     9.7  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
   769.8     4.6  main _swa_gqa_combine.kd
   774.4     5.7  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
   780.3    16.9  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   798.1     4.4  main _pack_tiles_kernel.kd
   802.9    16.5  main bf16_mlp_gemm_k7168_n3584_mt3_g4_sk4_d4_w1x4_m2.kd
   819.4     9.5  main bf16_mlp_gemm_k1792_n7168_mt3_g2_sk1_d4_w1x2_m1.kd
   828.8    12.9  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   841.8     7.5  main hgemm_bf16_t64x32x64x8_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
   849.3     4.3  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
   854.1     9.3  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
   863.2     4.5  main _swa_gqa_combine.kd
   867.8     5.0  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
   872.6    13.6  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   886.3     4.4  main _pack_tiles_kernel.kd
   890.6    14.6  main bf16_mlp_gemm_k7168_n3584_mt3_g4_sk4_d4_w1x4_m2.kd
   905.1     9.1  main bf16_mlp_gemm_k1792_n7168_mt3_g2_sk1_d4_w1x2_m1.kd
   914.2    13.2  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   927.2     7.5  main hgemm_bf16_t64x32x64x8_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
   934.7     4.4  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
   940.1     9.4  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
   949.4     4.5  main _swa_gqa_combine.kd
   953.8     5.1  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
   958.8    13.2  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   973.3     4.3  main _pack_tiles_kernel.kd
   977.6    14.6  main bf16_mlp_gemm_k7168_n3584_mt3_g4_sk4_d4_w1x4_m2.kd
   992.5     9.1  main bf16_mlp_gemm_k1792_n7168_mt3_g2_sk1_d4_w1x2_m1.kd
  1001.5    12.7  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1014.1     7.6  main hgemm_bf16_t64x32x64x8_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
  1021.8     4.3  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
  1026.2     9.3  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
  1035.4     4.5  main _swa_gqa_combine.kd
  1039.9     5.1  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
  1045.0    13.0  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1058.7     4.4  main _pack_tiles_kernel.kd
  1062.9    14.6  main bf16_mlp_gemm_k7168_n3584_mt3_g4_sk4_d4_w1x4_m2.kd
  1077.1     9.3  main bf16_mlp_gemm_k1792_n7168_mt3_g2_sk1_d4_w1x2_m1.kd
  1086.4    12.3  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1099.0     7.4  main hgemm_bf16_t64x32x64x8_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
  1106.5     4.3  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
  1111.3     9.3  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
  1120.7     4.7  main _swa_gqa_combine.kd
  1125.2     5.6  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
  1131.0    12.6  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1143.9     4.5  main _pack_tiles_kernel.kd
  1149.0    14.4  main bf16_mlp_gemm_k7168_n3584_mt3_g4_sk4_d4_w1x4_m2.kd
  1163.3     9.0  main bf16_mlp_gemm_k1792_n7168_mt3_g2_sk1_d4_w1x2_m1.kd
  1172.5    12.8  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1185.6     4.3  main at::native::vectorized_gather_kernel<16, long>
  1190.0    47.1  main bf16_gemm_n20480_k7168_band_tm48_bk128_gather.kd
  1237.5    49.8  main all_to_all_bf16_n20480_ranks8_push_all.kd
  1287.1     4.9  main all_to_all_bf16_n20480_ranks8_wait.kd
  1292.3   116.5  main markov_gumbel_chain_v163840_r512_mt1_k4.kd
  1413.8     4.3  main at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<at::
  1418.7     4.4  main at::native::vectorized_gather_kernel<16, long>
