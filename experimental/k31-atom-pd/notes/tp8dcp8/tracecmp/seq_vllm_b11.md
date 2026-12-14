# vllm B=11 runs/20261211T0214Z_k31-vllm-c64-repro/analysis/vd_rank0.pkl

## KDA: 14 kernels, span 262 us, kernel sum 378 us, steps 32
     0.0    12.9  main allreduce_attnres_rmsnorm_h7168_ranks8_prefix_norm.kd
    12.9    21.6  main hgemm_bf16_t64x128x128x3_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
    34.5     4.8  main _kda_fb_gemm_kernel.kd
    39.7     5.0  main _causal_conv1d_update_kernel.kd
    44.8     8.9  main kda_verify_rmsnorm_h12_d128_t5_nw16.kd
    53.7     9.3  main _gemm_a16_w16_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SI
    63.0    12.5  main allreduce_attnres_rmsnorm_h7168_ranks8_prefix_norm.kd
    75.6    13.5  main router_fused_e896_h7168_mt4_ks8_w4n1_aux_row.kd
    89.2    13.5  main bf16_latent_down_mxfp4_quant_k7168_n3584_mt4_ks4_row_xcd.kd
   107.6    14.0  main hgemm_bf16_t64x64x64x6_kst4_w4x2x1_gm0_bias0_lnt_pft_0.kd
   110.4   128.5    s8 moe_experts_a4w4_situv2_h3584_i384_top16_bm16_kw4_pf3_tn256.kd
   121.8    14.5  main triton_poi_fused__to_copy_mul_sigmoid_slice_tanh_0.kd
   136.7   103.3  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
   246.2    15.8  main latent_tail_h3584_n896_fused_mpg1_rb1_g4_n2_slots.kd

## DSA: 29 kernels, span 475 us, kernel sum 609 us, steps 23
     0.0    12.3  main allreduce_attnres_rmsnorm_h7168_ranks8_prefix_norm.kd
    16.6     7.4  main wvSplitKrc_<__hip_bfloat16, 64, 16, 4, 8, 1, 64, 4, 1, 1>
    19.7    13.8    s8 hgemm_bf16_t64x64x64x5_kst4_w4x2x1_gm0_bias0_lnt_pft_0.kd
    24.0     6.1  main wvSplitKrc_<__hip_bfloat16, 64, 16, 4, 8, 1, 64, 4, 1, 1>
    33.6     3.7    s8 kernel.kd
    42.5     5.9    s8 hgemm_bf16_t16x32x128x5_ks1_w1x1x2_gm0_bias0_lnt_pft_0.kd
    45.4    10.8  main _gemm_a16_w16_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SI
    48.5     5.1    s8 vllm::concat_and_cache_mla_kernel<__hip_bfloat16, unsigned char, 
    53.8     6.9    s8 Cijk_Ailk_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x32x64_MI16x16x1_SN_LDSB0_AFC
    55.9     5.8  main _norm_quantize_key.kd
    60.3     5.2    s8 at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_im
    61.4     5.6  main _quantize_query_weights.kd
    65.6     5.2    s8 triton_poi_fused__to_copy_clamp_mul_reciprocal_view_0.kd
    67.2    16.5  main pa_mqa_logits_fp4_rowgroup_kernel_0.kd
    71.8    17.6    s8 aiter::allgather_lastdim<float, 8>
    83.7    39.5  main radix_topk_one_block_decode_mixed_k2048_b1024_w64_v1_s0.kd
   123.4   110.9  main dcp8_topk_gather_merge_top2048.kd
   239.7     8.0  main hgemm_bf16_t64x64x64x6_kst4_w4x2x1_gm0_bias0_lnt_pft_0.kd
   242.5    22.5    s8 sparse_mla_fp8ds_mh_gfx950_h96_g2_w2_l1_flydsl_qfp8_kv576_fp8pv.kd
   272.8    17.7  main dcp8_lse_combine_vup_mla_h12_kv512_m4_e_gate.kd
   288.8     8.6  main _gemm_a16_w16_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SI
   297.5    13.3  main allreduce_attnres_rmsnorm_h7168_ranks8_prefix_norm.kd
   310.8    13.5  main router_fused_e896_h7168_mt4_ks8_w4n1_aux_row.kd
   324.3    13.3  main bf16_latent_down_mxfp4_quant_k7168_n3584_mt4_ks4_row_xcd.kd
   342.5    13.0  main hgemm_bf16_t64x64x64x6_kst4_w4x2x1_gm0_bias0_lnt_pft_0.kd
   344.9   106.4    s8 moe_experts_a4w4_situv2_h3584_i384_top16_bm16_kw4_pf3_tn256.kd
   355.6    15.3  main triton_poi_fused__to_copy_mul_sigmoid_slice_tanh_0.kd
   372.0    82.3  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
   457.9    17.2  main latent_tail_h3584_n896_fused_mpg1_rb1_g4_n2_slots.kd

## after verify (sampling, draft, prep of next step): 101 kernels, span 1370 us, kernel sum 1340 us, steps 32
     0.0     4.6  main __amd_rocclr_copyBuffer.kd
     4.6     4.7  main __amd_rocclr_copyBuffer.kd
     9.5     4.5  main __amd_rocclr_copyBuffer.kd
    14.5     4.6  main __amd_rocclr_copyBuffer.kd
    19.4     4.6  main __amd_rocclr_copyBuffer.kd
    24.1     3.8  main __amd_rocclr_copyBuffer.kd
    34.4     4.9  main _ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi32ELb0ELb0ELb1ELi1ELb0EE
    39.5    48.0  main bf16_gemm_n20480_k7168_band_tm64_bk128_gather.kd
    88.2    55.9  main all_to_all_bf16_n20480_ranks8_push_all.kd
   144.0     6.6  main all_to_all_bf16_n20480_ranks8_wait.kd
   151.7     4.5  main _gather_draft_sampled_kernel.kd
   156.8     5.1  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   162.2    13.6  main _compute_local_logits_stats_kernel.kd
   175.7     9.5  main _rejection_kernel.kd
   185.2    15.6  main _resample_kernel.kd
   200.7     4.7  main _insert_resampled_kernel.kd
   205.5     3.6  main _get_num_sampled_and_rejected_kernel.kd
   219.2     5.7  main _post_update_kernel.kd
   222.0     5.0    s2 __amd_rocclr_copyBuffer.kd
   224.6     5.4  main _scatter_num_accepted_kernel.kd
   226.8     3.8    s2 __amd_rocclr_copyBuffer.kd
   230.8     5.7  main _prepare_commit_plan_kernel.kd
   236.4    12.4  main _compact_conv_state_kernel.kd
   248.9    93.9  main _commit_kda_state_kernel.kd
   343.2     4.5  main _prepare_commit_plan_kernel.kd
   347.6    11.3  main _compact_conv_state_kernel.kd
   358.9    96.8  main _commit_kda_state_kernel.kd
   454.3     4.6  main _prepare_commit_plan_kernel.kd
   460.2    11.8  main _compact_conv_state_kernel.kd
   472.4    98.9  main _commit_kda_state_kernel.kd
   571.6     4.5  main _postprocess_recoverssm_align_kernel.kd
   575.9     4.4  main _postprocess_recoverssm_align_kernel.kd
   580.2     4.5  main _postprocess_recoverssm_align_kernel.kd
   584.9     4.7  main __amd_rocclr_copyBuffer.kd
   589.9    10.6  main postprocess_mamba_fused_kernel.kd
   600.6     7.0  main _prepare_dflash_inputs_kernel.kd
   607.8     5.3  main bf16_pack_rows_k35840.kd
   613.2    18.3  main bf16_linear_n896_k35840_mt5_g4_sk16_d4_w1x2.kd
   631.4    31.8  main bf16_reduce_gather_norm_n896_ranks8_sk16.kd
   665.1    16.1  main Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x32x1024_MI16x16x1_SN_LDSB1_A
   681.2     4.9  main norm_rope_insert_d64_rot64_q0_kv2_l5_p1280_bf16.kd
   686.3     4.3  main _dcp_local_seq_lens_kernel.kd
   691.1     5.2  main vocab_gather_h7168_ranks8_i32_t128.kd
   696.4     4.7  main _ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi32ELb0ELb0ELb1ELi1ELb0EE
   701.3     7.4  main hgemm_bf16_t64x32x64x8_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
   708.6     4.9  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
   714.7     9.5  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
   724.2     4.9  main _swa_gqa_combine.kd
   729.4     5.6  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
   735.1    16.7  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   753.8     4.7  main _pack_tiles_kernel.kd
   758.6    16.7  main bf16_mlp_gemm_k7168_n3584_mt3_g4_sk4_d4_w1x4_m2.kd
   775.7     9.7  main bf16_mlp_gemm_k1792_n7168_mt3_g2_sk1_d4_w1x2_m1.kd
   785.4    12.2  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   797.6     7.6  main hgemm_bf16_t64x32x64x8_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
   805.2     4.3  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
   809.9     9.4  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
   819.4     4.6  main _swa_gqa_combine.kd
   824.2     4.9  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
   829.3    12.7  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   842.9     4.4  main _pack_tiles_kernel.kd
   847.3    14.6  main bf16_mlp_gemm_k7168_n3584_mt3_g4_sk4_d4_w1x4_m2.kd
   862.3     8.8  main bf16_mlp_gemm_k1792_n7168_mt3_g2_sk1_d4_w1x2_m1.kd
   871.0    13.0  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   883.0     7.4  main hgemm_bf16_t64x32x64x8_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
   890.4     4.3  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
   894.9     9.1  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
   904.2     4.7  main _swa_gqa_combine.kd
   909.6     4.9  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
   914.6    12.9  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   927.3     4.4  main _pack_tiles_kernel.kd
   932.1    14.6  main bf16_mlp_gemm_k7168_n3584_mt3_g4_sk4_d4_w1x4_m2.kd
   946.8     9.2  main bf16_mlp_gemm_k1792_n7168_mt3_g2_sk1_d4_w1x2_m1.kd
   955.5    12.1  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
   967.6     7.4  main hgemm_bf16_t64x32x64x8_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
   975.0     4.5  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
   979.2     9.2  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
   988.3     4.5  main _swa_gqa_combine.kd
   993.1     5.1  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
   998.2    13.0  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1011.8     4.4  main _pack_tiles_kernel.kd
  1016.1    14.5  main bf16_mlp_gemm_k7168_n3584_mt3_g4_sk4_d4_w1x4_m2.kd
  1030.8     9.0  main bf16_mlp_gemm_k1792_n7168_mt3_g2_sk1_d4_w1x2_m1.kd
  1040.0    12.0  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1052.2     7.5  main hgemm_bf16_t64x32x64x8_kst4_w2x2x1_gm0_bias0_lnt_pft_0.kd
  1059.7     4.3  main norm_rope_insert_d64_rot64_q12_kv2_l1_p1280_bf16_f32rope.kd
  1064.3     9.2  main swa_gqa_qg6_nt2_tpc8_w2048_bf16.kd
  1073.4     4.8  main _swa_gqa_combine.kd
  1078.4     5.2  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0.kd
  1083.8    12.2  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1095.8     4.5  main _pack_tiles_kernel.kd
  1100.2    14.3  main bf16_mlp_gemm_k7168_n3584_mt3_g4_sk4_d4_w1x4_m2.kd
  1114.3     8.9  main bf16_mlp_gemm_k1792_n7168_mt3_g2_sk1_d4_w1x2_m1.kd
  1122.8    12.2  main _ZN5aiter30allreduce_fusion_kernel_2stageIDF16bDF16bLi8ELb0EEEvPNS_8RankDataEN
  1136.2     4.3  main at::native::vectorized_gather_kernel<16, long>
  1140.7    46.6  main bf16_gemm_n20480_k7168_band_tm48_bk128_gather.kd
  1187.9    46.6  main all_to_all_bf16_n20480_ranks8_push_all.kd
  1234.0     4.9  main all_to_all_bf16_n20480_ranks8_wait.kd
  1239.0   116.8  main markov_gumbel_chain_v163840_r512_mt1_k4.kd
  1360.2     4.4  main at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<at::
  1365.8     4.5  main at::native::vectorized_gather_kernel<16, long>
