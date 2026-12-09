IMG=sha256:b25115cc3d0ff34dc9d5736e247ef244cabb99e253457da803339b8fa02311d6; P7=/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/p7
MC=/app/aiter-test/aiter/configs/model_configs; F=a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv
docker run --rm --name infx-g9-p7l --device /dev/kfd --device /dev/dri --group-add video --ipc host -e HIP_VISIBLE_DEVICES=0 -v /shared_nfs:/shared_nfs \
  -v /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/v3/work/cand_v3_pruned_before_67584_drop.csv:$MC/$F:ro -w /app/aiter-test --entrypoint python3 $IMG $P7/lookup.py 2>&1 | grep -v '^\[aiter\]'
