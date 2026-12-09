source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env   # GEMM_MOUNTS (decode K3 dp16 tables + rebuilt fp8 .so)
IMG_D=sha256:b9badaf5fb780a6288e6e04b1c46fcfc2fb2c4743dc9ead4156ac31cf52ec59c   # infx-k31-atom-decode:main-ar
IMG_P=sha256:b25115cc3d0ff34dc9d5736e247ef244cabb99e253457da803339b8fa02311d6   # infx-k31-atom-prefill:main-pp
D=/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-decode; W=$D/work; PB=/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/bf16
G9=/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work   # val.py (fp8) lives here
MC=/app/aiter-test/aiter/configs/model_configs; J=/app/aiter-test/aiter/jit
FB=kimik31decode_bf16_tuned_gemm.csv; F8=a8w8_bpreshuffle_tuned_gemm_kimik31decode.csv; FPB=kimik31prefill_bf16_tuned_gemm.csv
S=/mnt/m2m_nobackup/rbrugaro/infx_k31/g9dec; mkdir -p $S $S/flydsl_cache
GPU="--device /dev/kfd --device /dev/dri --group-add video --ipc host --network host --security-opt seccomp=unconfined"
RUN="docker run --rm $GPU -v /shared_nfs:/shared_nfs -v $S:$S -w /app/aiter-test --entrypoint python3"
