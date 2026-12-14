# atom B=12 runs/20261211T1713Z_k31-tp8dcp8-c64-r11-1h/analysis/r11_rank0.pkl

## KDA: 17 kernels, span 263 us, kernel sum 353 us, steps 63
     0.0    10.4  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
    10.4    12.1  main _attn_res_fused_kernel
    22.5    18.6  main kernel_gemm_0
    41.0    23.8  main _replayssm_kda_fused_kernel
    64.8     4.1  main _rmsnorm_gated_fp8_per_token_kernel
    68.9     5.1  main kernel_gemm_0
    74.0    10.3  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
    84.4    10.3  main _attn_res_fused_kernel
    94.7    12.7  main router_fused_e896_h7168_mt4_ks8_w4n1_aux_row
   107.4    13.8  main bf16_latent_down_mxfp4_quant_k7168_n3584_mt4_ks4_row_xcd
   125.4     2.6  main _ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li32EEEvPT0_PfPT_PKf
   127.9   107.8   s29 moe_experts_a4w4_situv2_h3584_i384_top16_bm16_kw4_pf3_tn256
   128.0    81.0  main kernel_gemm_0
   209.4     6.8  main _ZN5aiter27situv2_and_mul_quant_kernelILi64ELi16ELi768ELb1ELb0EEEvPDB8_PKDF16b
   216.4    12.3  main kernel_gemm_0
   236.2     3.5   s29 moe_reduce_slots_h3584_top16
   245.8    17.4  main latent_tail_h3584_n896_fused_mpg1_rb2_g4_n1

## DSA: 33 kernels, span 473 us, kernel sum 620 us, steps 56
     0.0    10.4  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
    10.4     9.0  main _attn_res_fused_kernel
    19.4    11.0  main hgemm_bf16_t64x64x64x7_kst5_w4x2x1_gm0_bias0_lnt_pft_0
    30.6     4.2  main _ZN5aiter35fused_qk_rmsnorm_group_quant_kernelIDF16bDB8_Li256ELi8ELi1ELb0ELb0E
    34.8     4.5  main kernel_gemm_0
    39.3     4.3  main _indexer_nope_quant_and_cache
    47.9    43.6  main _gluon_deepgemm_fp8_paged_mqa_logits_preshuffle
    51.4     8.2   s29 _ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li32EEEvPT0_PfPT_PKf
    59.7    17.1   s29 kernel_gemm_0
    77.0    12.5   s29 kernel_gemm_0
    89.5    13.4   s29 _batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant_kerne
    91.4    45.5  main topk_per_row_decode_split_k2048_w64_v1_s1_pe16384
   103.1     5.6   s29 _ZN5aiter45fused_qk_rope_concat_and_cache_mla_seg_kernelIDF16bDB8_S1_Li512ELi6
   137.0    16.1  main aiter::allgather_lastdim<float, 8>
   153.5    38.6  main select_kernel_0
   192.1     3.5  main pack_kernel_1
   199.9     2.4  main _patch_work_kv_ranges
   202.4    32.5  main aiter::mla_a8w8_qh32_qseqlen4_gqaratio32_lse_ps
   234.8     4.0  main kn_mla_reduce_v1_ps<MlaReduceKernelV1Traits<512, 96, 1>, float, std::bfloat16_
   238.8    32.9  main dcp8_lse_combine_vup_mla_h12_kv512_m4_e_gate
   270.7     4.2  main _ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li8EEEvPT0_PfPT_PKfi
   274.9     5.3  main kernel_gemm_0
   280.2    10.4  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   291.1     8.4  main _attn_res_fused_kernel
   299.6    13.4  main router_fused_e896_h7168_mt4_ks8_w4n1_aux_row
   313.0    14.4  main bf16_latent_down_mxfp4_quant_k7168_n3584_mt4_ks4_row_xcd
   331.3     2.7  main _ZN5aiter37dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li32EEEvPT0_PfPT_PKf
   333.9   114.3   s29 moe_experts_a4w4_situv2_h3584_i384_top16_bm16_kw4_pf3_tn256
   334.1    88.4  main kernel_gemm_0
   423.7     7.3  main _ZN5aiter27situv2_and_mul_quant_kernelILi64ELi16ELi768ELb1ELb0EEEvPDB8_PKDF16b
   430.7    13.0  main kernel_gemm_0
   448.8     3.6   s29 moe_reduce_slots_h3584_top16
   458.4    15.0  main latent_tail_h3584_n896_fused_mpg1_rb2_g4_n1

## after verify (sampling, draft, prep of next step): 162 kernels, span 1754 us, kernel sum 1369 us, steps 62
     3.9     4.5  main at::native::vectorized_elementwise_kernel<4, at::native::
     8.4     7.2  main at::native::
    15.7    19.4  main Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x64x128_MI16x16x1_SN_LDSB1_A
    35.0     8.9  main Cijk_SB_BiasS_HAS_ScaleAlphaVec_PostGSU16_VW4
    48.2     7.9  main aiter::allgather_lastdim<std::bfloat16_t, 8>
    56.2     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, fal
    60.8    16.6  main Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT32x16x1024_MI16x16x1_SN_LDSB1_A
    77.3     4.8  main _ctx_kv_norm_rope_cache_kernel
    82.1     4.4  main at::native::vectorized_elementwise_kernel<4, at::native::compare_scalar_kernel
    86.5     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<long>, st
    90.5     4.3  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
    94.8     4.2  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
    99.1     4.2  main at::native::index_elementwise_kernel<128, 4, at::native::index_copy_kernel_imp
   103.3    67.5  main atom::mono_lm_head_s60_n20480_h7168_tp8_nm0_rq5_tl0
   171.1     4.6  main _verify_ids_kernel
   184.1     2.7  main at::native::_scatter_gather_elementwise_kernel<256, 4, at::native::_cuda_scatt
   186.8     4.2  main _stage_anchors_kernel
   191.1     4.2  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   195.4     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   199.3     4.4  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   203.8     4.1  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   208.1     4.6  main at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<long, l
   212.7     4.4  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   217.0     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   221.0     4.2  main at::native::vectorized_elementwise_kernel<4, at::native::compare_scalar_kernel
   225.4     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   229.3     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::compare_scalar_kernel
   233.2     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<long>, st
   237.1     4.1  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   241.2     3.9  main at::native::index_elementwise_kernel<128, 4, at::native::index_fill_kernel_imp
   245.2     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   249.0     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   253.0     4.2  main at::native::vectorized_elementwise_kernel<4, at::native::
   257.2     4.0  main 
   261.2     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   265.1     3.8  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   268.9     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::
   272.8     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<long, l
   276.7     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   280.9     4.2  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   285.1     5.9  main at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<at::
   291.0     7.6  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   298.4     6.9  main at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<long, l
   305.2     7.6  main at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_im
   313.2     7.3  main at::native::vectorized_elementwise_kernel<16, at::native::BinaryFunctor<bool, 
   320.4     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<long>, st
   324.3     4.3  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   328.6     7.7  main at::native::reduce_kernel<512, 1, at::native::ReduceOp<long, at::native::func_
   336.2     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   340.2     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<long, l
   344.1     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   347.9     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   351.8     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::
   355.6     3.8  main at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_im
   359.6     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   363.4     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   367.5     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   371.4     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   375.2     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   379.1     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   383.1     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<long, l
   386.9     3.8  main 
   390.8     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   394.7     3.8  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   398.5     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::compare_scalar_kernel
   402.3     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::
   406.3     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<long, l
   410.2     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<long, l
   414.0     4.0  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   418.1     5.2  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   423.3     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<long, l
   427.4     3.9  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<long>
   431.3     3.8  main at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add
   435.2     4.0  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   439.3     4.0  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   443.3     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   447.3     4.0  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>, std
   451.4     4.5  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
   456.0     4.4  main _masked_embedding_kernel
   460.3    24.4  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   484.8     4.3  main at::native::vectorized_elementwise_kernel<4, at::native::
   489.1     4.6  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, fal
   493.8     7.3  main hgemm_bf16_t64x32x64x8_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   501.2     4.5  main _block_qkv_norm_rope_cache_kernel
   505.6    30.4  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   536.3     5.5  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   541.6     9.6  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   551.2     4.7  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   556.0    14.7  main hgemm_bf16_t48x64x128x4_kst5_w1x4x1_gm0_bias0_lnt_pft_0
   570.7     4.4  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   575.1     7.8  main hgemm_bf16_t48x32x128x4_ks1_w1x2x2_gm0_bias0_lnt_pft_0
   583.0     9.4  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   592.4     4.6  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   597.0     6.4  main hgemm_bf16_t64x32x64x8_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   603.5     4.4  main _block_qkv_norm_rope_cache_kernel
   608.0    29.9  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   638.0     5.1  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   643.0     9.7  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   652.7     4.6  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   657.2    12.8  main hgemm_bf16_t48x64x128x4_kst5_w1x4x1_gm0_bias0_lnt_pft_0
   670.1     4.4  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   674.4     7.7  main hgemm_bf16_t48x32x128x4_ks1_w1x2x2_gm0_bias0_lnt_pft_0
   682.3    11.1  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   693.5     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   698.0     6.6  main hgemm_bf16_t64x32x64x8_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   704.7     4.4  main _block_qkv_norm_rope_cache_kernel
   709.3    29.7  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   738.8     5.2  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   744.1    10.2  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   754.3     4.6  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   759.0    13.4  main hgemm_bf16_t48x64x128x4_kst5_w1x4x1_gm0_bias0_lnt_pft_0
   772.5     4.4  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   776.9     8.3  main hgemm_bf16_t48x32x128x4_ks1_w1x2x2_gm0_bias0_lnt_pft_0
   785.0     9.6  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   795.1     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   799.5     6.8  main hgemm_bf16_t64x32x64x8_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   806.4     4.4  main _block_qkv_norm_rope_cache_kernel
   810.7    30.2  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   840.9     5.5  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   846.8     9.0  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   855.8     4.6  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   860.4    14.2  main hgemm_bf16_t48x64x128x4_kst5_w1x4x1_gm0_bias0_lnt_pft_0
   874.7     4.3  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   879.0     8.3  main hgemm_bf16_t48x32x128x4_ks1_w1x2x2_gm0_bias0_lnt_pft_0
   887.3     8.6  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   896.1     4.4  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   900.5     6.6  main hgemm_bf16_t64x32x64x8_kst5_w2x2x1_gm0_bias0_lnt_pft_0
   907.1     4.5  main _block_qkv_norm_rope_cache_kernel
   911.6    30.3  main kernel_unified_attention_2d_num_query_heads_12_num_queries_per_kv_6_BLOCK_SIZE
   942.0     5.3  main hgemm_bf16_t32x64x64x6_ks1_w1x4x1_gm0_bias0_lnt_pft_0
   947.4     9.9  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   957.5     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
   961.9    13.7  main hgemm_bf16_t48x64x128x4_kst5_w1x4x1_gm0_bias0_lnt_pft_0
   975.4     4.3  main _ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16b
   979.8     7.5  main hgemm_bf16_t48x32x128x4_ks1_w1x2x2_gm0_bias0_lnt_pft_0
   987.4     9.3  main aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 8, false>
   996.6     4.5  main aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 32, tru
  1001.1    46.9  main gemm_band_stream_0
  1048.1    43.2  main aiter::allgather_lastdim<std::bfloat16_t, 8>
  1091.7     4.3  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
  1096.0    34.4  main _markov_stage1
  1130.4     4.4  main _dspark_markov_argmax_stage2
  1134.8    26.0  main _markov_stage1
  1160.7     4.4  main _dspark_markov_argmax_stage2
  1165.1    25.5  main _markov_stage1
  1190.5     4.5  main _dspark_markov_argmax_stage2
  1195.2    25.5  main _markov_stage1
  1220.6     3.5  main _dspark_markov_argmax_stage2
  1231.9     3.9  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
  1247.7     5.0  main scatter_packed_words
  1252.9     4.2  main _fill_deferred_decode_ids_kernel
  1267.4     3.4  main scatter_packed_words
  1306.5     4.5  main kv_indices_generate_kernel
  1397.7   104.5  main kn_get_mla_metadata_v1_2<MlaMetadataV12Traits<128, true, 0, true, false> >
  1507.8    19.0  main kn_get_mla_metadata_v1_2_parallel<MlaMetadataV12Traits<128, false, 1, true, fa
  1535.7     3.3  main at::native::vectorized_elementwise_kernel<4, at::native::
  1543.1     3.2  main at::native::vectorized_gather_kernel<16, int>
  1594.8     3.2  main at::native::vectorized_elementwise_kernel<16, at::native::FillFunctor<bool>, s
  1705.0     3.5  main _replayssm_commit_kernel
  1712.8     3.4  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<bool>, st
  1737.8     2.5  main at::native::elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_im
  1751.8     2.6  main at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>, std
