source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
O=/shared_nfs/rbrugaro/infx_k31_atom/notes/pdfinish/aiter_src
docker run --rm -v $O:/o --entrypoint bash $IMG_NIGHTLY -c 'cd /app/aiter-test/aiter/ops/triton; ls kimi_delta_attn _triton_kernels/kimi_delta_attn; cp -r kimi_delta_attn /o/kda_py; cp -r _triton_kernels/kimi_delta_attn /o/kda_kernels; grep -rn "tolist\|\.cpu()\|\.item()\|prepare_chunk_indices\|cu_seqlens_cpu\|lru_cache\|tensor_cache" kimi_delta_attn _triton_kernels/kimi_delta_attn | head -40'
