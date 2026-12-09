# tune_moe.sh: tune the K3.1 PP8xTP1 prefill routed-MoE shape (E=896, model_dim 3584, inter 3072, top-16, SiTUv2, A4W4)
# with the image's own aiter MXMOE tuner. Run ON A GPU NODE (one node, 8 GPUs). Template, not yet run.
# Output: tuned_k31_tp1_a4w4_fmoe.csv -> mount as $MC/kimik31_tp1_a4w4_tuned_fmoe.csv (aiter merges model_configs/*tuned_fmoe*.csv).
IMG=sha256:b25115cc3d0ff34dc9d5736e247ef244cabb99e253457da803339b8fa02311d6   # k3pd-atom-pp8-radix:main-pp (= G9 image, aiter 0f8e5c18d)
W=/shared_nfs/rbrugaro/infx_k31_atom/src/moe-k31-prefill
GPU="--device /dev/kfd --device /dev/dri --group-add video --ipc host --network host --security-opt seccomp=unconfined"
# Same activation/stage-2 env as the prefill server (tuning, AOT and production must agree).
ENV="-e AITER_SITUV2_A4W4=1 -e AITER_FLYDSL_STAGE2_FP8=1 -e PYTHONUNBUFFERED=1"
docker rm -f infx-moe-tune 2>/dev/null
docker run -d --name infx-moe-tune $GPU --shm-size 64g -v $W:$W $ENV --entrypoint sleep $IMG infinity || exit 1
X="docker exec -w /app/aiter-test infx-moe-tune"
# 0) sanity: the 4 GiB per-expert W re-base (aiter #8297) must be in the image (GSM8K says yes); expect >=1
$X grep -c _expert_i32_buffer_tiles aiter/ops/flydsl/kernels/mxfp4_gemm1.py
$X python3 csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py --help > $W/tune_help.txt 2>&1
# 1) staged search (default), 8192 bucket first (all full prefill chunks land there), then 4096/16384/2048
t=$(date +%s)
$X bash -c "python3 csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py -i $W/untuned_k31_tp1_a4w4_fmoe.csv \
  -o $W/tuned_k31_tp1_a4w4_fmoe.csv -o2 $W/profile_k31_tp1_a4w4_fmoe.csv --mxfp4-flydsl --mp 8 --errRatio 0.05 2>&1" > $W/tune.log 2>&1
echo "tune rc=$? $(( $(date +%s)-t ))s"; tail -5 $W/tune.log
# 2) production-op timing of the chosen rows (the log prints us per row); compare with the heuristic (gemm1 ~2660 us + gemm2 ~1444 us at 8192)
$X bash -c "python3 csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py --mxfp4-flydsl --run_config $W/tuned_k31_tp1_a4w4_fmoe.csv 2>&1" > $W/run_config.log 2>&1
docker exec infx-moe-tune bash -c "chmod a+rw $W/*"; docker rm -f infx-moe-tune
