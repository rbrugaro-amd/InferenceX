IMG=sha256:b25115cc3d0ff34dc9d5736e247ef244cabb99e253457da803339b8fa02311d6; P=/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill
MC=/app/aiter-test/aiter/configs/model_configs; F=a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv
for v in v3 v3_1; do echo "== $v"; docker run --rm --name infx-g9-p7v --device /dev/kfd --device /dev/dri --group-add video --ipc host -e HIP_VISIBLE_DEVICES=0 -v /shared_nfs:/shared_nfs \
  -v $P/$v/$F:$MC/$F:ro -w /app/aiter-test --entrypoint python3 $IMG $P/p7/val31.py 2>&1 | grep -v '^\[aiter\]'; done
