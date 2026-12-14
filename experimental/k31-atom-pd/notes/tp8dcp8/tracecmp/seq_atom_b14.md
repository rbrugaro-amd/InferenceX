# atom B=14 runs/20261211T1713Z_k31-tp8dcp8-c64-r11-1h/analysis/r11_rank0.pkl

## KDA: 17 kernels, span 282 us, kernel sum 376 us, steps 80
     0.0    11.2  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
    11.2    12.2  main _attn_res_fused_kernel
    23.4    24.8  main ck::kernel_gemm_xdl_cshuffle_v3_multi_d_b_preshuffle_2lds<ck::GridwiseGemmMult
    48.3    23.8  main _replayssm_kda_fused_kernel
    72.1     4.3  main _rmsnorm_gated_fp8_per_token_kernel
    76.4     7.0  main kernel_gemm_0
    83.4    11.1  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
    94.5    10.4  main _attn_res_fused_kernel
   104.9    13.0  main router_fused_e896_h7168_mt5_ks8_w4n1_aux_row
   117.9    14.7  main bf16_latent_down_mxfp4_quant_k7168_n3584_mt5_ks4_row_xcd
   136.9     2.6  main _ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li32EEEvPT0_PfPT_PKf
   139.5    83.2  main kernel_gemm_0
   139.7   112.9   s27 moe_experts_a4w4_situv2_h3584_i384_top16_bm16_kw4_pf3_tn256
   223.3     7.4  main _ZN5aiter27situv2_and_mul_quant_kernelILi64ELi16ELi768ELb1ELb0EEEvPDB8_PKDF16b
   230.5    14.2  main kernel_gemm_0
   253.0     3.6   s27 moe_reduce_slots_h3584_top16
   262.3    19.4  main latent_tail_h3584_n896_fused_mpg1_rb4_g6_n2

## DSA: 33 kernels, span 501 us, kernel sum 655 us, steps 68
     0.0    11.2  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
    11.2     9.1  main _attn_res_fused_kernel
    20.4    12.9  main hgemm_bf16_t96x64x64x4_kst5_w2x2x1_gm0_bias0_lnt_pft_0
    33.3     4.2  main _ZN5aiter35fused_qk_rmsnorm_group_quant_kernelIDF16bDB8_Li256ELi8ELi1ELb0ELb0E
    37.4     5.0  main kernel_gemm_0
    42.5     4.1  main _indexer_nope_quant_and_cache
    51.0    46.5  main _gluon_deepgemm_fp8_paged_mqa_logits_preshuffle
    54.7     8.2   s27 _ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li32EEEvPT0_PfPT_PKf
    63.1    24.4   s27 kernel_gemm_0
    87.5    11.6   s27 kernel_gemm_0
    97.5    47.0  main topk_per_row_decode_split_k2048_w64_v1_s1_pe16384
    99.0    17.3   s27 _batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant_kerne
   116.3     6.0   s27 _ZN5aiter45fused_qk_rope_concat_and_cache_mla_seg_kernelIDF16bDB8_S1_Li512ELi6
   144.4    19.8  main aiter::allgather_lastdim<float, 8>
   164.9    38.5  main select_kernel_0
   203.5     3.5  main pack_kernel_1
   211.4     2.5  main _patch_work_kv_ranges
   213.9    32.5  main aiter::mla_a8w8_qh32_qseqlen4_gqaratio32_lse_ps
   246.5     4.2  main kn_mla_reduce_v1_ps<MlaReduceKernelV1Traits<512, 96, 1>, float, std::bfloat16_
   250.6    33.7  main dcp8_lse_combine_vup_mla_h12_kv512_m5_e_gate
   284.1     4.3  main _ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li8EEEvPT0_PfPT_PKfi
   288.4     7.0  main kernel_gemm_0
   295.3    11.6  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   307.0     8.6  main _attn_res_fused_kernel
   315.5    13.7  main router_fused_e896_h7168_mt5_ks8_w4n1_aux_row
   329.3    15.2  main bf16_latent_down_mxfp4_quant_k7168_n3584_mt5_ks4_row_xcd
   348.8     2.6  main _ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li32EEEvPT0_PfPT_PKf
   351.3    86.2  main kernel_gemm_0
   351.9   120.0   s27 moe_experts_a4w4_situv2_h3584_i384_top16_bm16_kw4_pf3_tn256
   437.0     7.8  main _ZN5aiter27situv2_and_mul_quant_kernelILi64ELi16ELi768ELb1ELb0EEEvPDB8_PKDF16b
   444.9    15.2  main kernel_gemm_0
   475.0     3.6   s27 moe_reduce_slots_h3584_top16
   484.0    16.7  main latent_tail_h3584_n896_fused_mpg1_rb4_g6_n2

## after verify (sampling, draft, prep of next step): 167 kernels, span 1818 us, kernel sum 1418 us, steps 171
     3.9     4.5  main at::native::vectorized_elementwise_kernel<4, at::native::
     8.4     7.3  main at::native::
    15.8    20.5  main Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x80x128_MI16x16x1_SN_LDSB0_A
    36.4     8.8  main Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU16_VW4
    49.5     8.8  main aiter::allgather_lastdim<std::bfloat16_t, 8>
    58.4     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, fal
    62.8    16.5  main Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT32x16x1024_MI16x16x1_SN_LDSB1_A
    79.4     4.8  main _ctx_kv_norm_rope_cache_kernel
    84.3     4.4  main at::native::vectorized_elementwise_kernel<4, at::native::compare_scalar_kernel
    88.7     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<long>, st
    92.6     4.3  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
    97.0     4.4  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   101.3     4.4  main at::native::index_elementwise_kernel<128, 4, at::native::index_copy_kernel_imp
   105.8    49.5  main gemm_band_stream_0
   155.3     4.4  main _lm_head_argmax_pack_kernel
   163.9     5.4  main aiter::allgather_vec<float, 8>
   169.3     6.4  main at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::ArgM
   175.8     3.9  main at::native::_scatter_gather_elementwise_kernel<256, 4, at::native::_cuda_scatt
   179.6     4.3  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   183.9     4.0  main _verify_ids_kernel
   196.4     2.8  main at::native::_scatter_gather_elementwise_kernel<256, 4, at::native::_cuda_scatt
   199.2     4.2  main _stage_anchors_kernel
   203.5     4.2  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   207.8     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   212.0     4.4  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   216.4     4.1  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   220.6     4.7  main at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<long, l
   225.3     4.4  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   229.7     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   233.7     4.3  main at::native::vectorized_elementwise_kernel<4, at::native::compare_scalar_kernel
   238.0     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   241.8     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::compare_scalar_kernel
   245.8     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<long>, st
   249.6     4.1  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   253.8     3.9  main at::native::index_elementwise_kernel<128, 4, at::native::index_fill_kernel_imp
   257.7     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   261.5     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   265.5     4.2  main at::native::vectorized_elementwise_kernel<4, at::native::
   269.7     4.0  main 
   273.7     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   277.6     3.8  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   281.4     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::
   285.3     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<long, l
   289.2     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   293.2     4.2  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   297.4     5.9  main at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<at::
   303.3     7.6  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   311.0     7.2  main at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<long, l
   318.3     7.8  main at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_im
   326.2     7.8  main at::native::vectorized_elementwise_kernel<16, at::native::BinaryFunctor<bool, 
   334.1     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<long>, st
   337.9     4.3  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   342.2     7.8  main at::native::reduce_kernel<512, 1, at::native::ReduceOp<long, at::native::func_
   349.9     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   354.0     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<long, l
   357.9     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   361.7     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   365.6     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::
   369.5     3.9  main at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_im
   373.4     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   377.3     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   381.3     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   385.3     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   389.2     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   393.1     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   397.1     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<long, l
   401.0     3.9  main 
   404.9     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   408.8     3.8  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   412.7     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::compare_scalar_kernel
   416.5     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::
   420.4     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<long, l
   424.3     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   428.2     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   432.2     5.2  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   437.4     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<long, l
   441.5     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<long>
   445.3     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   449.1     4.0  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   453.1     4.0  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   457.0     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   461.1     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>, std
   465.1     4.3  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   469.4     4.4  main _masked_embedding_kernel
   473.8    24.7  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   498.7     4.2  main at::native::vectorized_elementwise_kernel<4, at::native::
   502.8     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, fal
   507.3     8.0  main hgemm_bf16_t64x32x64x5_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   515.4     4.3  main _block_qkv_norm_rope_cache_kernel
   519.8    31.0  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   550.6     5.7  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   556.4    10.0  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   566.5     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   571.0    15.3  main hgemm_bf16_t64x64x64x8_kst5_w4x2x1_gm0_bias0_lnt_pft_0
   586.4     4.3  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   590.6     9.3  main _gemm_a16_w16_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SI
   599.9     9.8  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   610.0     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   614.5     7.1  main hgemm_bf16_t64x32x64x5_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   621.5     4.3  main _block_qkv_norm_rope_cache_kernel
   625.8    30.6  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   656.4     5.4  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   661.8     9.8  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   671.8     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   676.3    13.1  main hgemm_bf16_t64x64x64x8_kst5_w4x2x1_gm0_bias0_lnt_pft_0
   689.4     4.3  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   693.7     9.0  main _gemm_a16_w16_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SI
   702.6    11.0  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   713.5     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   718.0     7.0  main hgemm_bf16_t64x32x64x5_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   725.0     4.3  main _block_qkv_norm_rope_cache_kernel
   729.3    30.9  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   760.4     5.4  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   765.8    10.1  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   775.8     4.4  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   780.3    13.0  main hgemm_bf16_t64x64x64x8_kst5_w4x2x1_gm0_bias0_lnt_pft_0
   793.4     4.3  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   797.7     8.9  main _gemm_a16_w16_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SI
   806.6    11.1  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   817.8     4.4  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   822.2     7.0  main hgemm_bf16_t64x32x64x5_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   829.3     4.4  main _block_qkv_norm_rope_cache_kernel
   833.8    29.7  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   863.4     5.5  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   868.9    11.5  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   880.5     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   885.0    14.7  main hgemm_bf16_t64x64x64x8_kst5_w4x2x1_gm0_bias0_lnt_pft_0
   899.8     4.4  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   904.1     8.9  main _gemm_a16_w16_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SI
   913.1     9.6  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   922.7     4.6  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   927.4     6.9  main hgemm_bf16_t64x32x64x5_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   934.2     4.4  main _block_qkv_norm_rope_cache_kernel
   938.7    29.6  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   968.3     5.4  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   973.7    11.9  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   985.7     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   990.3    14.7  main hgemm_bf16_t64x64x64x8_kst5_w4x2x1_gm0_bias0_lnt_pft_0
  1005.1     4.4  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
  1009.5     8.9  main _gemm_a16_w16_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SI
  1018.4     9.6  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
  1028.0     4.6  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
  1032.6    54.1  main hgemm_bf16_t64x96x128x3_ks1_w1x2x2_gm0_bias0_lnt_pft_0
  1086.9    49.4  main aiter::allgather_lastdim<std::bfloat16_t, 8>
  1136.5     4.4  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
  1140.9    34.8  main _markov_stage1
  1175.8     4.5  main _dspark_markov_argmax_stage2
  1180.3    26.0  main _markov_stage1
  1206.3     4.6  main _dspark_markov_argmax_stage2
  1210.8    25.5  main _markov_stage1
  1236.4     4.6  main _dspark_markov_argmax_stage2
  1240.9    25.5  main _markov_stage1
  1266.4     3.5  main _dspark_markov_argmax_stage2
  1277.8     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
  1293.5     4.7  main scatter_packed_words
  1298.3     4.1  main _fill_deferred_decode_ids_kernel
  1323.1     3.1  main scatter_packed_words
  1365.1     4.8  main kv_indices_generate_kernel
  1457.5   109.1  main kn_get_mla_metadata_v1_2<MlaMetadataV12Traits<128, true, 0, true, false> >
  1567.6    22.0  main kn_get_mla_metadata_v1_2_parallel<MlaMetadataV12Traits<128, false, 1, true, fa
  1592.5     3.3  main at::native::vectorized_elementwise_kernel<4, at::native::
  1611.3     3.3  main at::native::vectorized_gather_kernel<16, int>
  1663.3     3.2  main at::native::vectorized_elementwise_kernel<16, at::native::FillFunctor<bool>, s
  1771.1     3.5  main _replayssm_commit_kernel
  1777.7     2.9  main at::native::vectorized_elementwise_kernel<2, at::native::FillFunctor<bool>, st
  1802.9     2.4  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
  1815.9     2.2  main at::native::vectorized_elementwise_kernel<2, at::native::FillFunctor<int>, std
