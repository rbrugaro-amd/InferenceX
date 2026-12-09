# sourced by the G9 job scripts (node 168, runner x0)
IMG=sha256:b25115cc3d0ff34dc9d5736e247ef244cabb99e253457da803339b8fa02311d6   # k3pd-atom-pp8-radix:main-pp (= $IMG_PREFILL)
P=/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill; W=$P/work
F=a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv
MC=/app/aiter-test/aiter/configs/model_configs; J=/app/aiter-test/aiter/jit
S=/mnt/m2m_nobackup/rbrugaro/infx_k31/g9; mkdir -p $S   # node-local NVMe (any node)
GPU="--device /dev/kfd --device /dev/dri --group-add video --ipc host --network host --security-opt seccomp=unconfined"
RUN="docker run --rm $GPU -v $P:$P -v $S:$S -w /app/aiter-test --entrypoint python3"
mounts_fp8() { echo "-v $1:$MC/$F:ro -v $2/module_gemm_a8w8_bpreshuffle.so:$J/module_gemm_a8w8_bpreshuffle.so:ro -v $2/module_gemm_a8w8_bpreshuffle_cktile.so:$J/module_gemm_a8w8_bpreshuffle_cktile.so:ro"; }
