# atom B=11 runs/20261211T1713Z_k31-tp8dcp8-c64-r11-1h/analysis/r11_rank0.pkl

## KDA: 17 kernels, span 275 us, kernel sum 261 us, steps 46
     0.0     9.7  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
     9.7    12.1  main _attn_res_fused_kernel
    21.7    18.5  main kernel_gemm_0
    40.2    23.7  main _replayssm_kda_fused_kernel
    64.0     4.1  main _rmsnorm_gated_fp8_per_token_kernel
    68.1     5.1  main kernel_gemm_0
    73.2     9.6  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
    82.9    10.2  main _attn_res_fused_kernel
    93.1    12.5  main router_fused_e896_h7168_mt4_ks8_w4n1_aux_row
   105.6    13.4  main bf16_latent_down_mxfp4_quant_k7168_n3584_mt4_ks4_row_xcd
   123.2     2.5  main _ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li32EEEvPT0_PfPT_PKf
   125.8     7.7  main kernel_gemm_0
   133.6     4.2  main _ZN5aiter27situv2_and_mul_quant_kernelILi64ELi16ELi768ELb1ELb0EEEvPDB8_PKDF16b
   137.8     3.5  main kernel_gemm_0
   145.4   102.7   s30 moe_experts_a4w4_situv2_h3584_i384_top16_bm16_kw4_pf3_tn256
   248.2     3.5   s30 moe_reduce_slots_h3584_top16
   257.9    17.6  main latent_tail_h3584_n896_fused_mpg1_rb2_g4_n1

## DSA: 33 kernels, span 512 us, kernel sum 483 us, steps 46
     0.0     9.7  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
     9.7     9.1  main _attn_res_fused_kernel
    18.8    10.7  main hgemm_bf16_t64x64x64x7_kst5_w4x2x1_gm0_bias0_lnt_pft_0
    29.5     4.1  main _ZN5aiter35fused_qk_rmsnorm_group_quant_kernelIDF16bDB8_Li256ELi8ELi1ELb0ELb0E
    33.6     4.5  main kernel_gemm_0
    38.1     4.3  main _indexer_nope_quant_and_cache
    46.8    29.1  main _gluon_deepgemm_fp8_paged_mqa_logits_preshuffle
    75.9    42.3  main topk_per_row_decode_split_k2048_w64_v1_s1_pe16384
   118.3    15.5  main aiter::allgather_lastdim<float, 8>
   134.0    38.3  main select_kernel_0
   172.3     3.5  main pack_kernel_1
   180.1     2.5   s30 _ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li32EEEvPT0_PfPT_PKf
   182.7     7.8   s30 kernel_gemm_0
   190.5     9.4   s30 kernel_gemm_0
   199.9    12.4   s30 _batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant_kerne
   212.4     4.4   s30 _ZN5aiter45fused_qk_rope_concat_and_cache_mla_seg_kernelIDF16bDB8_S1_Li512ELi6
   223.1     3.0  main _patch_work_kv_ranges
   226.1    32.1  main aiter::mla_a8w8_qh32_qseqlen4_gqaratio32_lse_ps
   257.8     4.0  main kn_mla_reduce_v1_ps<MlaReduceKernelV1Traits<512, 96, 1>, float, std::bfloat16_
   261.8    33.9  main dcp8_lse_combine_vup_mla_h12_kv512_m4_e_gate
   295.8     4.2  main _ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li8EEEvPT0_PfPT_PKfi
   300.0     5.3  main kernel_gemm_0
   305.3     9.5  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   314.6     8.5  main _attn_res_fused_kernel
   323.3    13.1  main router_fused_e896_h7168_mt4_ks8_w4n1_aux_row
   336.4    13.7  main bf16_latent_down_mxfp4_quant_k7168_n3584_mt4_ks4_row_xcd
   354.3     2.5  main _ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li32EEEvPT0_PfPT_PKf
   356.7     7.7  main kernel_gemm_0
   364.5     4.2  main _ZN5aiter27situv2_and_mul_quant_kernelILi64ELi16ELi768ELb1ELb0EEEvPDB8_PKDF16b
   368.7     3.5  main kernel_gemm_0
   376.4   110.7   s30 moe_experts_a4w4_situv2_h3584_i384_top16_bm16_kw4_pf3_tn256
   486.0     3.5   s30 moe_reduce_slots_h3584_top16
   495.6    16.0  main latent_tail_h3584_n896_fused_mpg1_rb2_g4_n1

## after verify (sampling, draft, prep of next step): 162 kernels, span 1770 us, kernel sum 1348 us, steps 45
     3.9     4.5  main at::native::vectorized_elementwise_kernel<4, at::native::
     8.5     7.0  main at::native::
    15.4    18.9  main Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x64x128_MI16x16x1_SN_LDSB1_A
    34.4     8.8  main Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU16_VW4
    47.6     8.1  main aiter::allgather_lastdim<std::bfloat16_t, 8>
    55.7     4.4  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, fal
    60.2    16.5  main Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT32x16x1024_MI16x16x1_SN_LDSB1_A
    76.6     4.7  main _ctx_kv_norm_rope_cache_kernel
    81.2     4.4  main at::native::vectorized_elementwise_kernel<4, at::native::compare_scalar_kernel
    85.8     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<long>, st
    89.7     4.3  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
    94.0     4.2  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
    98.2     4.2  main at::native::index_elementwise_kernel<128, 4, at::native::index_copy_kernel_imp
   102.4    67.1  main atom::mono_lm_head_s55_n20480_h7168_tp8_nm0_rq5_tl0
   169.7     4.3  main _verify_ids_kernel
   182.5     2.7  main at::native::_scatter_gather_elementwise_kernel<256, 4, at::native::_cuda_scatt
   185.2     4.2  main _stage_anchors_kernel
   189.4     4.2  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   193.6     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   197.8     4.4  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   202.4     4.1  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   206.4     4.5  main at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<long, l
   211.3     4.4  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   215.6     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   219.5     4.3  main at::native::vectorized_elementwise_kernel<4, at::native::compare_scalar_kernel
   223.8     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   227.6     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::compare_scalar_kernel
   231.5     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<long>, st
   235.4     4.1  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   239.6     3.9  main at::native::index_elementwise_kernel<128, 4, at::native::index_fill_kernel_imp
   243.5     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   247.4     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   251.4     4.2  main at::native::vectorized_elementwise_kernel<4, at::native::
   255.5     4.1  main 
   259.7     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   263.6     3.8  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   267.5     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::
   271.3     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<long, l
   275.2     4.2  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   279.4     4.2  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   283.4     5.9  main at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<at::
   289.2     7.6  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   296.8     5.0  main at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<long, l
   301.8     7.6  main at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_im
   309.4     5.2  main at::native::vectorized_elementwise_kernel<16, at::native::BinaryFunctor<bool, 
   314.6     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<long>, st
   319.0     4.2  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   323.3     7.5  main at::native::reduce_kernel<512, 1, at::native::ReduceOp<long, at::native::func_
   330.9     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   334.9     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<long, l
   338.7     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   342.6     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   346.4     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::
   350.2     3.9  main at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_im
   354.2     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   358.0     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   362.0     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   366.0     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   369.8     3.8  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   373.7     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   377.8     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<long, l
   381.7     3.9  main 
   385.6     4.0  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   389.7     3.8  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   393.5     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::compare_scalar_kernel
   397.4     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::
   401.2     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<long, l
   405.2     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   409.0     4.0  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   413.0     7.7  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   420.9     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<long, l
   424.9     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<long>
   428.8     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   432.6     4.0  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   436.7     5.4  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   442.2     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   446.1     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>, std
   450.2     4.4  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   454.5     4.4  main _masked_embedding_kernel
   458.9    23.4  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   481.9     4.2  main at::native::vectorized_elementwise_kernel<4, at::native::
   486.2     4.6  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, fal
   490.8     7.3  main hgemm_bf16_t64x32x64x8_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   498.2     4.4  main _block_qkv_norm_rope_cache_kernel
   502.5    30.5  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   533.0     5.5  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   538.6     9.4  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   547.9     4.6  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   552.6    14.4  main hgemm_bf16_t48x64x128x4_kst5_w1x4x1_gm0_bias0_lnt_pft_0
   567.0     4.4  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   571.3     7.8  main hgemm_bf16_t48x32x128x4_ks1_w1x2x2_gm0_bias0_lnt_pft_0
   579.1     8.9  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   587.9     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   592.4     6.4  main hgemm_bf16_t64x32x64x8_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   599.1     4.4  main _block_qkv_norm_rope_cache_kernel
   603.5    30.3  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   633.9     5.0  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   638.9     8.6  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   647.9     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   652.4    12.4  main hgemm_bf16_t48x64x128x4_kst5_w1x4x1_gm0_bias0_lnt_pft_0
   664.8     4.3  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   669.1     7.5  main hgemm_bf16_t48x32x128x4_ks1_w1x2x2_gm0_bias0_lnt_pft_0
   676.6    11.3  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   687.9     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   692.4     6.5  main hgemm_bf16_t64x32x64x8_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   699.0     4.3  main _block_qkv_norm_rope_cache_kernel
   703.2    30.1  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   733.6     5.1  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   738.8     9.4  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   748.4     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   752.9    13.2  main hgemm_bf16_t48x64x128x4_kst5_w1x4x1_gm0_bias0_lnt_pft_0
   766.2     4.3  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   770.6     8.0  main hgemm_bf16_t48x32x128x4_ks1_w1x2x2_gm0_bias0_lnt_pft_0
   778.6     9.6  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   788.4     4.6  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   792.9     6.6  main hgemm_bf16_t64x32x64x8_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   799.8     4.4  main _block_qkv_norm_rope_cache_kernel
   804.1    29.5  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   833.6     5.2  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   838.8     9.6  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   848.3     4.7  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   853.0    13.4  main hgemm_bf16_t48x64x128x4_kst5_w1x4x1_gm0_bias0_lnt_pft_0
   866.7     4.4  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   871.2     8.0  main hgemm_bf16_t48x32x128x4_ks1_w1x2x2_gm0_bias0_lnt_pft_0
   879.2     8.4  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   887.3     4.6  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   892.0     6.4  main hgemm_bf16_t64x32x64x8_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   898.5     4.3  main _block_qkv_norm_rope_cache_kernel
   902.8    29.2  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   932.1     5.0  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   937.5     9.8  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   947.5     4.6  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   952.3    13.1  main hgemm_bf16_t48x64x128x4_kst5_w1x4x1_gm0_bias0_lnt_pft_0
   965.4     4.4  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   969.7     7.4  main hgemm_bf16_t48x32x128x4_ks1_w1x2x2_gm0_bias0_lnt_pft_0
   977.1     8.6  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   985.7     4.6  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   990.3    46.3  main gemm_band_stream_0
  1037.0    40.0  main aiter::allgather_lastdim<std::bfloat16_t, 8>
  1077.0     4.4  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
  1081.4    34.4  main _markov_stage1
  1116.0     4.6  main _dspark_markov_argmax_stage2
  1120.7    26.0  main _markov_stage1
  1146.8     4.6  main _dspark_markov_argmax_stage2
  1151.3    25.4  main _markov_stage1
  1176.7     4.6  main _dspark_markov_argmax_stage2
  1181.4    25.4  main _markov_stage1
  1206.7     3.5  main _dspark_markov_argmax_stage2
  1218.0     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
  1234.0     5.0  main scatter_packed_words
  1239.2     3.8  main _fill_deferred_decode_ids_kernel
  1277.5     3.2  main scatter_packed_words
  1323.3     4.3  main kv_indices_generate_kernel
  1404.0   102.0  main kn_get_mla_metadata_v1_2<MlaMetadataV12Traits<128, true, 0, true, false> >
  1509.3    17.8  main kn_get_mla_metadata_v1_2_parallel<MlaMetadataV12Traits<128, false, 1, true, fa
  1540.5     3.0  main at::native::vectorized_elementwise_kernel<4, at::native::
  1560.8     3.2  main at::native::vectorized_gather_kernel<16, int>
  1608.1     3.2  main at::native::vectorized_elementwise_kernel<16, at::native::FillFunctor<bool>, s
  1727.3     3.4  main _replayssm_commit_kernel
  1731.6     2.4  main at::native::unrolled_elementwise_kernel<at::native::FillFunctor<bool>, std::ar
  1753.2     2.4  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
  1768.3     2.1  main at::native::unrolled_elementwise_kernel<at::native::FillFunctor<int>, std::arr
